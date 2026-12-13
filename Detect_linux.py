# -*- coding: utf-8 -*-
"""
Detect_linux.py —— 视觉分拣检测主程序（onnxruntime 推理）

============================================================
这个程序干什么（一句话）
============================================================
PLC 发来"拍一张"触发信号 → 海康相机软触发拍照 → onnx 模型识别缺陷类别
→ 把类别对应的【位置号】写回 PLC → PLC 驱动三轴机械臂把料放到对应仓位。

============================================================
推理引擎说明（为什么用 onnxruntime 而不是 torch）
============================================================
推理用 onnxruntime 跑 weights/best.onnx（YOLO11s，4 类：QS / PS / HH / ZW）：
  - 不用 torch / ultralytics，镜像体积更小；
  - 在边缘端 CPU 上推理更轻量，部署时资源占用更小。
代价是：原来 ultralytics 帮我们做的"预处理 + 后处理"要自己补上，
    即下面的 letterbox()（等比缩放补灰边）和 detect()（解码 + NMS）。

============================================================
整体流程（同步握手，一次触发处理一块料）
============================================================
主循环 run_plc 里，每轮：
  1. 读 PLC 触发变量（Rsc_xExecute），是 False 就睡 50ms 继续轮询；
  2. 一旦读到 True，立刻把触发变量写回 False（复位，告诉 PLC 已收到）；
  3. 相机软触发拍一张，同步取回图像；
  4. onnx 推理，经 NMS 与"非 1 即 3"决策后排序，拼成 key（如 'QS'、'HH+PS+QS' 或 'HH+QS+QS'）；
  5. 用 key 去 POSITIONS 表查位置号；查不到就不发（避免写错仓位）；
  6. 查到就把位置号写进 PLC 结果变量，保持 RESULT_HOLD 秒后归零。

============================================================
为什么这样设计（相比旧版的改进）
============================================================
- 同步握手：新赛题 PLC 工程是"触发即复位、等结果写回"，所以用同步阻塞
  流程，而不是旧版那种"连续采集 + 多线程 + 闸门 + 冷却期"的异步架构，
  后者对本赛题的握手协议是过度设计。
- 配置分离：所有参数在 config.py，现场 vim 改配置即可，不用动代码。
- 组合类别：一块料可能同时有几种缺陷，按 '+' 拼接查表（顺序无关）。
- 健壮性：PLC 长连接 + 保险丝（见 plcnext.py）、断线自动重连、
  Ctrl+C 优雅退出、采集/推理失败不发送错误位置号。

============================================================
调试用法（校内反复验证常用）
============================================================
  python Detect_linux.py --check      # 自检：只验证 SDK 和模型，不连相机/PLC
  python Detect_linux.py -web         # 连相机/PLC，并开网页看实时结果
  python Detect_linux.py              # 正式运行
"""

import argparse
import logging
import os
from pathlib import Path
import signal
import threading
import time

import cv2
import numpy as np
import onnxruntime as ort

import config
from plcnext import PlcClient
from PyPlcnextRsc import RscType

LOGGER = logging.getLogger('detect')
CURRENT_DIR = Path(__file__).resolve().parent


def resolve_weights_path(weights_cfg):
    """将配置或命令行中的权重路径转换为跨平台可用路径（兼容 Windows 反斜杠与相对路径）。"""
    normalized = str(weights_cfg).replace('\\', '/')
    path = Path(normalized)
    if path.is_absolute() or path.is_file():
        return path
    candidate = CURRENT_DIR / path
    if candidate.is_file():
        return candidate
    fallback = CURRENT_DIR / 'weights' / path.name
    if fallback.is_file():
        return fallback
    return candidate


# ---------------------------------------------------------------------------
# 组合类别标准化：把 'QS+PS' 和 'PS+QS' 归一成同一种 key
# 这样检测到的类别顺序不影响查表结果。
# ---------------------------------------------------------------------------
raw_position = config.POSITIONS


def standardize_key(key_str):
    """把 'a+b' 拆开排序再拼回，让组合顺序无关（保留重复缺陷次数，如 'QS+QS+HH' -> 'HH+QS+QS'）。"""
    parts = [part.strip() for part in key_str.split('+') if part.strip()]
    return '+'.join(sorted(parts))


def normalize_slots(value):
    """把配置中的单个库位号（如 3）或库位列表（如 [1, 2]）统一转换为 1~12 整数列表。"""
    if isinstance(value, int):
        slots = [value]
    elif isinstance(value, (list, tuple)):
        slots = [int(v) for v in value]
    else:
        raise ValueError(f'无效的库位配置：{value!r}')
    if not slots or any(not (1 <= s <= 12) for s in slots):
        raise ValueError(f'库位号必须在 1~12 范围内：{slots}')
    return slots


position = {standardize_key(key): normalize_slots(value) for key, value in raw_position.items()}


class LatestFrame:
    """
    最新帧共享容器。

    网页访问者不能阻塞推理主流程，所以这里只保存"最新一帧"的 JPEG 字节，
    所有网页访问者都读同一个对象，谁也不会卡住推理。
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.jpeg = None

    def publish(self, image):
        """推理线程把新结果图编码成 JPEG 存进来。"""
        ok, encoded = cv2.imencode('.jpg', image)
        if ok:
            with self.lock:
                self.jpeg = encoded.tobytes()

    def get(self):
        """网页线程取最新一帧（可能为 None）。"""
        with self.lock:
            return self.jpeg


def web(frames, port):
    """Flask 网页：/ 显示页面，/image_feed 推 JPEG 流。"""
    from flask import Flask, Response, render_template
    app = Flask(__name__)

    @app.route('/')
    def index():
        return render_template('index.html', time=time)

    @app.route('/image_feed')
    def image_feed():
        def generate():
            while True:
                frame = frames.get()
                if frame is not None:
                    yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n'
                time.sleep(0.1)
        return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame',
                        headers={'Cache-Control': 'no-store'})

    app.run(host='0.0.0.0', port=port, debug=False, use_reloader=False)


# ===========================================================================
# onnx 推理：预处理 letterbox() + 后处理 detect()
# ===========================================================================
def letterbox(img, new_shape=640):
    """
    预处理第 1 步：把图片等比缩放、再用灰边补齐成 new_shape x new_shape 的正方形。
    这是 YOLO 训练/导出时对图片做的同样处理，推理必须一致，否则检测不准。

    返回：
      - padded：处理好的正方形图
      - (r, left, top)：缩放比、左边补的宽度、上边补的高度（后处理反算坐标用）
    """
    h, w = img.shape[:2]
    r = min(new_shape / h, new_shape / w)          # 取长宽里较小的缩放比，保证整图不裁剪
    new_h, new_w = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    # 算上下左右各要补多少灰边，让尺寸正好变成 new_shape x new_shape
    pad_h = new_shape - new_h
    pad_w = new_shape - new_w
    top, bottom = pad_h // 2, pad_h - pad_h // 2
    left, right = pad_w // 2, pad_w - pad_w // 2
    # 用灰色 (114,114,114) 补边（YOLO 约定俗成的填充色）
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, (r, left, top)


def detect(session, image_bgr):
    """
    onnx 推理一张 BGR 图，返回 (类别索引数组, 置信度数组, 框坐标 xyxy 数组)。

    YOLO11 导出的 onnx 输出是 [1, 4+nc, N]：
      前 4 行是框的 cx,cy,w,h（中心点+宽高，已是像素坐标），
      后面 nc 行是每类的置信度（已过 sigmoid），N 是候选框数（8400）。
    这里把"解码 + 置信度过滤 + 反 letterbox + NMS"补齐，等价于原来的 model.predict()。
    """
    img, (ratio, left, top) = letterbox(image_bgr, config.IMAGE_SIZE)

    # 预处理第 2 步：BGR -> RGB -> 归一化到 0~1 -> 转成 (C,H,W) -> 加 batch 维度
    x = img[:, :, ::-1].astype(np.float32) / 255.0
    x = x.transpose(2, 0, 1)[None]

    input_name = session.get_inputs()[0].name
    output = session.run(None, {input_name: x})[0]
    o = output[0]                      # 去掉 batch 维，得到 [4+nc, N]
    boxes_cxcywh = o[:4].T             # [N, 4]，每行一个框的中心点坐标和宽高
    scores = o[4:].T                   # [N, nc]，每行是这个框属于各类的置信度

    # 每个框取置信度最高的那个类，作为它的类别和置信度。
    conf = scores.max(axis=1)          # [N]，每框的最大置信度
    cls = scores.argmax(axis=1)        # [N]，每框对应的类别索引

    # 先用较低的候选阈值过滤无效框，保留弱目标供"非 1 即 3"纠错决策使用。
    conf_thres = getattr(config, 'LOW_CONFIDENCE', config.CONFIDENCE)
    mask = conf > conf_thres
    if not mask.any():
        return np.array([], dtype=int), np.array([], dtype=float), np.array([], dtype=float)
    boxes_cxcywh = boxes_cxcywh[mask]
    conf = conf[mask]
    cls = cls[mask]

    # 把中心点+宽高 (cx,cy,w,h) 转成左上角+右下角 (x1,y1,x2,y2)。
    x1 = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2
    y1 = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2
    x2 = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2
    y2 = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2

    # 反 letterbox：把坐标从"补边图"映射回"原图"。
    x1 = (x1 - left) / ratio
    y1 = (y1 - top) / ratio
    x2 = (x2 - left) / ratio
    y2 = (y2 - top) / ratio

    # 跨类 NMS：同一目标可能被多个框（甚至不同类别）框住，只留置信度最高的。
    boxes_xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)
    idx = cv2.dnn.NMSBoxes(boxes_xywh.tolist(), conf.tolist(), conf_thres, config.IOU)
    if len(idx) == 0:
        return np.array([], dtype=int), np.array([], dtype=float), np.array([], dtype=float)
    idx = np.array(idx).flatten()[:config.MAX_DETECTIONS]

    boxes_xyxy = np.stack([x1[idx], y1[idx], x2[idx], y2[idx]], axis=1)
    return cls[idx].astype(int), conf[idx], boxes_xyxy


def select_one_or_three(classes, confs):
    """
    "非 1 即 3" 缺陷自纠错决策。

    赛题先验：每块物料只可能包含 1 个缺陷或 3 个缺陷（允许同类缺陷重复出现，如 QS+QS+HH）。
    策略：
      1. 保留 NMS 后的全部有效检测框（不再按类别强行去重），按置信度降序排列；
      2. 若 Top-1 低于 MIN_SINGLE_CONF，判定为无有效目标；
      3. 若候选框数 >= 3，且 Top-2 + Top-3 >= TRIPLE_SUM_THRESHOLD 且 Top-3 >= MIN_TRIPLE_THIRD_CONF，
         判定为 3 缺陷（取前 3 个框，自动召回弱目标或剔除第 4+ 个误检框）；
      4. 否则判定为 1 缺陷（只取 Top-1，自动剔除低分误检，消除 2 缺陷无匹配）。

    返回：(排序后的最终类别列表, 选中的检测框索引集合, 候选详情列表, 判定模式说明)
    """
    ranked = []
    for i, (cls_id, score) in enumerate(zip(classes, confs)):
        cid = int(cls_id)
        if not (0 <= cid < len(config.CLASS_NAMES)):
            continue
        label = config.CLASS_NAMES[cid]
        ranked.append((label, float(score), i))

    ranked.sort(key=lambda item: item[1], reverse=True)
    candidates = [(label, round(score, 3)) for label, score, _ in ranked]

    if not ranked:
        return [], set(), candidates, '无目标'

    if not getattr(config, 'ENABLE_ONE_OR_THREE', True):
        chosen = [item for item in ranked if item[1] >= config.CONFIDENCE]
        if not chosen:
            return [], set(), candidates, '低于置信度阈值'
        detected = sorted(label for label, _, _ in chosen)
        selected_indices = {idx for _, _, idx in chosen}
        return detected, selected_indices, candidates, f'{len(chosen)}缺陷'

    min_single = getattr(config, 'MIN_SINGLE_CONF', 0.35)
    triple_sum_th = getattr(config, 'TRIPLE_SUM_THRESHOLD', 0.90)
    min_triple_third = getattr(config, 'MIN_TRIPLE_THIRD_CONF', 0.20)

    if ranked[0][1] < min_single:
        return [], set(), candidates, '低于单缺陷下限'

    if (len(ranked) >= 3
            and (ranked[1][1] + ranked[2][1]) >= triple_sum_th
            and ranked[2][1] >= min_triple_third):
        chosen = ranked[:3]
        mode = '3缺陷' if len(ranked) == 3 else '3缺陷纠偏'
    else:
        chosen = ranked[:1]
        mode = '1缺陷' if len(ranked) == 1 else '1缺陷纠偏'

    detected = sorted(label for label, _, _ in chosen)
    selected_indices = {idx for _, _, idx in chosen}
    return detected, selected_indices, candidates, mode


def choose_available_slot(plc, candidate_slots, local_occupied):
    """
    方案 2B：从候选库位列表（1~12）中选择第一个空库位。

    优先实时读取 PLC 的 MainChain1.MatState[slot]（0=空，非0=已有料），
    这样在 eHMI 点"一键清空仓库"后会自动同步；
    如果读取 MatState 失败，自动降级使用本地已占用集合，保证不中断分拣。
    """
    sync_plc = getattr(config, 'SYNC_PLC_MATSTATE', True)
    mat_prefix = getattr(config, 'PLC_MATSTATE_PREFIX', 'Arp.Plc.Eclr/MainChain1.MatState')

    if sync_plc and plc is not None:
        try:
            for slot in candidate_slots:
                state = plc.read(f'{mat_prefix}[{slot}]')
                if int(state) == 0:
                    return slot
            LOGGER.warning('候选库位 %s 在 PLC 中均已被占用（MatState 非 0），本次不发料', candidate_slots)
            return None
        except Exception as exc:
            LOGGER.warning('读取 PLC 仓位状态 %s 失败（%s），降级为本地空位记录', mat_prefix, exc)

    for slot in candidate_slots:
        if slot not in local_occupied:
            return slot
    LOGGER.warning('候选库位 %s 本地记录均已满，本次不发料', candidate_slots)
    return None


def infer(session, image, show_web, frames):
    """
    推理一张图，经"非 1 即 3"纠错后返回 (缺陷组合 key, 候选库位列表)，查不到则返回 (key, None)。

    步骤：detect → select_one_or_three 纠错 → 排序成 key → 查 POSITIONS 得候选库位列表。
    """
    start = time.time()

    classes, confs, boxes = detect(session, image)
    detected, selected_indices, candidates, mode = select_one_or_three(classes, confs)

    if show_web:
        # 网页展示：绿框表示最终采纳的缺陷，橙框表示被"非1即3"纠错剔除的候选框
        try:
            out = image.copy()
            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes[i].astype(int)
                label = config.CLASS_NAMES[int(classes[i])]
                if i in selected_indices:
                    color, thickness, text = (0, 255, 0), 2, f"{label} {confs[i]:.2f}"
                else:
                    color, thickness, text = (0, 165, 255), 1, f"drop:{label} {confs[i]:.2f}"
                cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
                cv2.putText(out, text, (x1, max(15, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thickness)
            frames.publish(out)
        except Exception:
            LOGGER.exception('Web 图像更新失败')

    key = '+'.join(detected)
    slots = position.get(key)

    # 调试打印：输出全部候选类别及置信度，便于现场微调阈值
    elapsed = (time.time() - start) * 1000
    if detected:
        LOGGER.info('候选=%s -> [%s] %s -> 候选库位 %s（%.0fms）',
                    candidates, mode, key, slots if slots is not None else '无匹配', elapsed)
    else:
        LOGGER.info('本帧未检测到有效目标（候选=%s，%.0fms）', candidates, elapsed)

    if slots is None:
        LOGGER.error('检测结果无对应库位配置，不发送库位号：%s（候选=%s）', detected, candidates)
    return key, slots


def parse_args(argv=None):
    """解析命令行参数；都提供默认值，可从 config.py 或环境变量覆盖。"""
    parser = argparse.ArgumentParser(description='ARM64/Linux/Windows 相机检测与 PLC 通信')
    parser.add_argument('-web', '--web', action=argparse.BooleanOptionalAction, default=config.WEB)
    parser.add_argument('--plc-ip', default=os.getenv('PLC_IP') or config.PLC_IP)
    parser.add_argument('--trigger-path', default=os.getenv('PLC_TRIGGER_PATH', config.PLC_TRIGGER_PATH))
    parser.add_argument('--result-path', default=os.getenv('PLC_RESULT_PATH', config.PLC_RESULT_PATH))
    parser.add_argument('--weights', type=Path, default=None)
    parser.add_argument('--camera-index', type=int, default=config.CAMERA_INDEX)
    parser.add_argument('--camera-ip', default=os.getenv('CAMERA_IP', config.CAMERA_IP))
    parser.add_argument('--capture-timeout', type=float, default=config.CAPTURE_TIMEOUT)
    parser.add_argument('--result-hold', type=float, default=config.RESULT_HOLD)
    parser.add_argument('--web-port', type=int, default=config.WEB_PORT)
    parser.add_argument('--check', action='store_true', help='检查 SDK 和模型，不连接相机或 PLC')
    args = parser.parse_args(argv)
    args.weights = resolve_weights_path(args.weights or config.WEIGHTS)
    if args.capture_timeout <= 0 or args.result_hold <= 0:
        parser.error('capture-timeout 和 result-hold 必须大于 0')
    return args


def run_plc(plc, args, session, camera, frames, stop):
    """
    与 PLC 的同步握手主循环（方案 2B：Python 直接发送 1~12 号目标库位）。

    时序关键点：先复位触发信号，再采集推理，读取 PLC MatState 挑出空库位（1~12），
    最后写入库位号并保持 RESULT_HOLD 秒后归零。
    """
    # 启动时先把库位号归零，两边对好初始状态
    plc.write(args.result_path, 0, RscType.Int16)
    local_occupied = set()
    LOGGER.info('PLC 握手就绪（1~12 库位直控模式），等待触发...')

    while not stop.is_set():
        requested = plc.read(args.trigger_path)
        if not isinstance(requested, bool):
            raise RuntimeError('PLC 拍照变量必须为 BOOL')
        if not requested:
            stop.wait(0.05)
            continue

        # 收到触发：立即复位，避免 PLC 反复触发
        plc.write(args.trigger_path, False, RscType.Bool)
        LOGGER.info('收到触发，开始采集推理')

        try:
            image = camera.capture_once(args.camera_index, args.capture_timeout)
            key, candidate_slots = infer(session, image, args.web, frames)
        except Exception:
            LOGGER.exception('本次采集或推理失败，不发送新库位号')
            continue

        if candidate_slots is None or stop.is_set():
            continue

        target_slot = choose_available_slot(plc, candidate_slots, local_occupied)
        if target_slot is not None and not stop.is_set():
            plc.write(args.result_path, target_slot, RscType.Int16)
            local_occupied.add(target_slot)
            LOGGER.info('缺陷 [%s] -> 发送目标库位号：%s（候选=%s）', key, target_slot, candidate_slots)
            try:
                # 保持 RESULT_HOLD 秒，覆盖 PLC Step 6(1.2s) 后的读取窗口，再归零
                stop.wait(args.result_hold)
            finally:
                plc.write(args.result_path, 0, RscType.Int16)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

    if not args.weights.is_file():
        raise FileNotFoundError(f'模型不存在：{args.weights}')

    import platform

    # 按平台导入对应相机封装（Windows 用 HikRobot，Linux 用 HikRobot_linux）
    if platform.system() == 'Windows':
        from HikRobot import camera
    elif platform.system() == 'Linux':
        from HikRobot_linux import camera
    else:
        raise RuntimeError('仅支持 Windows 和 Linux')

    # 加载 onnx 模型（CPU 推理，按 config.ORT_THREADS 限制线程数以兼顾 vPLC 实时性）
    ort_threads = int(getattr(config, 'ORT_THREADS', 2))
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = ort_threads
    sess_options.inter_op_num_threads = 1
    LOGGER.info('加载模型：%s（onnxruntime，CPU，threads=%d）', args.weights, ort_threads)
    LOGGER.info('类别映射：%s | 仓位映射：%s',
                {i: name for i, name in enumerate(config.CLASS_NAMES)},
                config.POSITIONS)
    session = ort.InferenceSession(str(args.weights), sess_options=sess_options, providers=['CPUExecutionProvider'])

    # --check：只验证 SDK 和模型能跑，不连相机/PLC，用于赛前自检
    if args.check:
        dummy = np.zeros((config.IMAGE_SIZE, config.IMAGE_SIZE, 3), dtype=np.uint8)
        detect(session, dummy)
        LOGGER.info('检查通过：%s/%s，SDK=0x%x，onnx 模型可完成 CPU 推理',
                    platform.system(), platform.machine(),
                    camera.MvCamera.MV_CC_GetSDKVersion())
        return

    frames = LatestFrame()
    stop = threading.Event()

    # 捕获 Ctrl+C / SIGTERM，优雅退出（会走到 finally 关闭相机）
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    try:
        camera.camera_init(args.camera_index, args.camera_ip)
        LOGGER.info('相机初始化完成')

        if args.web:
            threading.Thread(target=web, args=(frames, args.web_port), daemon=True).start()

        # 外层循环负责断线重连：PLC 掉线后等 2 秒再连，不退出
        while not stop.is_set():
            try:
                with PlcClient(args.plc_ip) as plc:
                    LOGGER.info('PLC 已连接：%s', args.plc_ip)
                    run_plc(plc, args, session, camera, frames, stop)
            except Exception:
                LOGGER.exception('PLC 通信失败，2 秒后重连；请检查 IP、认证和变量路径')
                stop.wait(2)
    finally:
        camera.camera_close()
        LOGGER.info('程序已退出，相机已关闭')


if __name__ == '__main__':
    main()
