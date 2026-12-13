# -*- coding: utf-8 -*-
"""
camera_runtime.py —— 海康相机同步采集封装（校内调试版）

说明：
  - Windows 和 Linux 共用这一份采集逻辑，只是导入的 SDK 绑定不同；
  - 采用【同步】方式：capture_once 一次软触发、取一帧、返回 BGR 图像，
    相比旧版"后台线程连续采集 + 队列"的方式更简单、也更容易掌控时序。
"""
import ctypes
import logging
import platform
import cv2
import numpy as np

# 按运行平台导入对应的海康 SDK Python 绑定（Windows / Linux 目录不同）
if platform.system() == 'Windows':
    from HikRobot.MvCameraControl_class import MvCamera
    from HikRobot.CameraParams_const import MV_GIGE_DEVICE, MV_USB_DEVICE
    from HikRobot.CameraParams_header import (MV_CC_DEVICE_INFO_LIST, MV_CC_DEVICE_INFO, MV_FRAME_OUT_INFO_EX,
                                             MVCC_INTVALUE, MV_CC_PIXEL_CONVERT_PARAM,
                                             MV_TRIGGER_MODE_ON, MV_TRIGGER_SOURCE_SOFTWARE)
    from HikRobot.PixelType_header import PixelType_Gvsp_Mono8, PixelType_Gvsp_RGB8_Packed, PixelType_Gvsp_BGR8_Packed
else:
    from HikRobot_linux.MvCameraControl_class import MvCamera
    from HikRobot_linux.CameraParams_const import MV_GIGE_DEVICE, MV_USB_DEVICE
    from HikRobot_linux.CameraParams_header import (MV_CC_DEVICE_INFO_LIST, MV_CC_DEVICE_INFO, MV_FRAME_OUT_INFO_EX,
                                                   MVCC_INTVALUE, MV_CC_PIXEL_CONVERT_PARAM,
                                                   MV_TRIGGER_MODE_ON, MV_TRIGGER_SOURCE_SOFTWARE)
    from HikRobot_linux.PixelType_header import PixelType_Gvsp_Mono8, PixelType_Gvsp_RGB8_Packed, PixelType_Gvsp_BGR8_Packed

LOGGER = logging.getLogger('camera')
devDict = {}            # 相机字典：index -> {'dev_info':..., 'device':ip, 'MvCamera':句柄}
_sdk_initialized = False


def check_ret(ret, action):
    """检查 SDK 返回值，非 0 说明失败，抛异常并带 16 进制错误码。"""
    if ret != 0:
        raise RuntimeError(f'{action}失败：0x{ret & 0xffffffff:08x}')


def enum_devices():
    """枚举所有 GigE / USB 相机，把设备信息存进 devDict。"""
    devices = MV_CC_DEVICE_INFO_LIST()
    check_ret(MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, devices), '枚举相机')
    if devices.nDeviceNum == 0:
        raise RuntimeError('未找到相机，请检查连接、网段和网口')
    devDict.clear()
    for i in range(devices.nDeviceNum):
        # 枚举列表持有源内存，这里拷贝一份结构体，避免悬空指针
        info = MV_CC_DEVICE_INFO.from_buffer_copy(
            ctypes.string_at(devices.pDeviceInfo[i], ctypes.sizeof(MV_CC_DEVICE_INFO)))
        ip = None
        if info.nTLayerType == MV_GIGE_DEVICE:
            address = info.SpecialInfo.stGigEInfo.nCurrentIp
            ip = '.'.join(str((address >> shift) & 255) for shift in (24, 16, 8, 0))
        devDict[i] = {'dev_info': info, 'device': ip}
        LOGGER.info('相机 %s，IP=%s', i, ip or 'USB')
    return 0


def camera_init(camera_index=0, camera_ip=None):
    """
    初始化相机：初始化 SDK、枚举、按 IP 或索引选一台、创建句柄并打开、
    设网络包大小、设软触发模式、开始采集。
    """
    global _sdk_initialized
    try:
        if hasattr(MvCamera, 'MV_CC_Initialize'):
            check_ret(MvCamera.MV_CC_Initialize(), '初始化 SDK')
            _sdk_initialized = True

        enum_devices()

        # 指定了 IP 就按 IP 选，否则按索引选
        selected = camera_index
        if camera_ip:
            selected = next((i for i, d in devDict.items() if d['device'] == camera_ip), None)
        if selected not in devDict:
            raise RuntimeError(f'找不到指定相机：index={camera_index}, IP={camera_ip}')

        device = devDict[selected]
        # 把选中的设备固定到请求的索引上，供 capture_once 按索引取
        devDict.clear()
        devDict[camera_index] = device

        cam = MvCamera()
        check_ret(cam.MV_CC_CreateHandle(device['dev_info']), '创建相机句柄')
        device['MvCamera'] = cam
        check_ret(cam.MV_CC_OpenDevice(), '打开相机')

        # GigE 相机设最优网络包大小，降低丢帧/提高带宽利用率
        if device['dev_info'].nTLayerType == MV_GIGE_DEVICE:
            packet_size = cam.MV_CC_GetOptimalPacketSize()
            if packet_size > 0:
                ret = cam.MV_CC_SetIntValue('GevSCPSPacketSize', packet_size)
                if ret:
                    LOGGER.warning('设置网络包大小失败：0x%x', ret)

        # 软触发模式：由程序发 TriggerSoftware 命令才拍一张
        check_ret(cam.MV_CC_SetEnumValue('TriggerMode', MV_TRIGGER_MODE_ON), '设置触发模式')
        check_ret(cam.MV_CC_SetEnumValue('TriggerSource', MV_TRIGGER_SOURCE_SOFTWARE), '设置软件触发')
        check_ret(cam.MV_CC_StartGrabbing(), '启动采集')
        LOGGER.info('相机初始化完成')
        return 0
    except Exception:
        camera_close()
        raise


def trigger_once(dev_num=0):
    """发一次软件触发命令。"""
    cam = devDict[dev_num]['MvCamera']
    check_ret(cam.MV_CC_SetCommandValue('TriggerSoftware'), '软件触发')


def frame_to_bgr(cam, data, frame):
    """把相机吐出的原始帧数据转成 BGR 图像（numpy）。"""
    width, height = frame.nWidth, frame.nHeight
    size = frame.nFrameLen
    if not width or not height or size > len(data):
        raise RuntimeError('相机帧尺寸或数据长度无效')
    pixels = np.frombuffer(data, dtype=np.uint8, count=size)
    if frame.enPixelType == PixelType_Gvsp_Mono8:
        return cv2.cvtColor(pixels[:width * height].reshape(height, width), cv2.COLOR_GRAY2BGR)
    if frame.enPixelType == PixelType_Gvsp_RGB8_Packed:
        return cv2.cvtColor(pixels[:width * height * 3].reshape(height, width, 3), cv2.COLOR_RGB2BGR)
    if frame.enPixelType == PixelType_Gvsp_BGR8_Packed:
        return pixels[:width * height * 3].reshape(height, width, 3).copy()
    # 其他格式（Bayer 等）交给 SDK 转换，而不是静默丢弃
    output = (ctypes.c_ubyte * (width * height * 3))()
    convert = MV_CC_PIXEL_CONVERT_PARAM()
    convert.nWidth, convert.nHeight = width, height
    convert.enSrcPixelType = frame.enPixelType
    convert.pSrcData = ctypes.cast(data, ctypes.POINTER(ctypes.c_ubyte))
    convert.nSrcDataLen = size
    convert.enDstPixelType = PixelType_Gvsp_BGR8_Packed
    convert.pDstBuffer = ctypes.cast(output, ctypes.POINTER(ctypes.c_ubyte))
    convert.nDstBufferSize = len(output)
    check_ret(cam.MV_CC_ConvertPixelType(convert), '像素格式转换')
    if convert.nDstLen != len(output):
        raise RuntimeError('SDK 像素转换长度不匹配')
    return np.frombuffer(output, dtype=np.uint8).reshape(height, width, 3).copy()


def capture_once(camera_index=0, timeout=3.0):
    """
    同步取一帧：清空旧帧缓存 -> 软触发 -> 等待一帧 -> 转 BGR 返回。

    返回的是一张 BGR 彩色图（numpy 数组），可直接喂给模型。
    """
    cam = devDict[camera_index]['MvCamera']
    size = MVCC_INTVALUE()
    check_ret(cam.MV_CC_GetIntValue('PayloadSize', size), '读取图像缓冲区大小')
    data = (ctypes.c_ubyte * size.nCurValue)()
    frame = MV_FRAME_OUT_INFO_EX()
    # 先清掉缓存里的旧帧，保证拿到的是刚触发的那一帧
    if hasattr(cam, 'MV_CC_ClearImageBuffer'):
        check_ret(cam.MV_CC_ClearImageBuffer(), '清理旧帧')
    trigger_once(camera_index)
    check_ret(cam.MV_CC_GetOneFrameTimeout(data, len(data), frame, int(timeout * 1000)), '获取图像')
    return frame_to_bgr(cam, data, frame)


def camera_close():
    """关闭相机并释放 SDK。"""
    global _sdk_initialized
    for device in devDict.values():
        cam = device.get('MvCamera')
        if cam:
            for action in ('MV_CC_StopGrabbing', 'MV_CC_CloseDevice', 'MV_CC_DestroyHandle'):
                try:
                    ret = getattr(cam, action)()
                    if ret:
                        LOGGER.warning('%s 返回 0x%x', action, ret)
                except Exception:
                    LOGGER.exception('关闭相机失败：%s', action)
    devDict.clear()
    if _sdk_initialized:
        try:
            check_ret(MvCamera.MV_CC_Finalize(), '释放 SDK')
        finally:
            _sdk_initialized = False
