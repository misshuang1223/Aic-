# -*- coding: utf-8 -*-
"""
plcnext.py —— PLCnext 的 RSC 通信封装（无头/容器环境）

============================================================
设计说明（融合了新旧两版的优点）
============================================================
1. 带认证（来自新版 SJU_DIGIX_2026）：
   比赛设备 PLC 需要用户名/密码认证（admin / plcnext），
   通过 secureInfoSupplier 把 (用户名, 密码) 喂给 Device。
   旧版用 GUISupplierExample 弹登录框，容器里没有 GUI，跑不起来。

2. 长连接 + 保险丝（来自旧版 deepl）：
   - 进程内保持一条 TLS 长连接，不每次读写都重建连接；
   - 保险丝：PyPlcnextRsc 底层 socket 没有超时，连接死掉时 sendall/recv
     会永久阻塞（实测看门狗抓到主线程卡死在 ssl.sendall）。
     所以把每次 RSC 调用放进子线程，RPC_TIMEOUT 秒不返回就强制
     dispose 旧连接（关掉 socket，卡住的线程立刻报错退出）、重连、重试。
   新版只有简单长连接、没有这条保险丝，网络抖动时可能卡死。

3. 对外接口同时保留两套风格，兼容两种调用方式：
   - PlcClient 类（with 语法，新版 Detect_linux.py 在用）；
   - read_plc / write_plc 便捷函数（旧版风格，方便单独调试 PLC）。
"""
import os
import threading
import time

import config
from PyPlcnextRsc import Device, ExtraConfigure, RscVariant
from PyPlcnextRsc.Arp.Plc.Gds.Services import IDataAccessService, WriteItem

# 连接与超时参数（可调）
CONNECT_TIMEOUT = 5      # 秒，TCP/TLS 建立连接的超时
KEEPALIVE_MS = 30000     # 毫秒，底层 keep-alive 间隔
RPC_TIMEOUT = 8          # 秒，单次 RSC 调用超过这个时间就视为卡死、强制重连
MAX_RETRY = 3            # 每次调用最多重试次数


class PlcClient:
    """带认证的长连接 PLC 客户端，内置保险丝（卡死自动重连）。"""

    def __init__(self, ip, username=None, password=None):
        self.ip = ip
        # 用户名/密码优先级：显式参数 > 环境变量 > config.py
        self.username = username or os.getenv('PLC_USER', config.PLC_USER)
        self.password = password if password is not None else os.getenv('PLC_PASSWORD', config.PLC_PASSWORD)
        self.device = None
        self.service = None

    def credentials(self):
        """secureInfoSupplier 需要的回调：返回 (用户名, 密码)。"""
        return self.username, self.password

    def _connect(self):
        """建立一条到 PLC 的 RSC 连接（带认证 + 超时配置）。"""
        cfg = ExtraConfigure()
        cfg.timeout = CONNECT_TIMEOUT
        cfg.keepAlive_ms = KEEPALIVE_MS
        self.device = Device(self.ip, config=cfg, secureInfoSupplier=self.credentials)
        self.device.connect()
        self.service = IDataAccessService(self.device)

    def __enter__(self):
        self._connect()
        return self

    def _reconnect(self):
        """丢弃当前连接。dispose 会关闭底层 socket，卡在读写上的子线程立刻报错退出。"""
        if self.device is not None:
            try:
                self.device.dispose()
            except Exception:
                pass
        self.device = None
        self.service = None

    def _call(self, fn):
        """
        保险丝：在子线程里执行一次 RSC 调用，超时则强制重连后重试。

        fn 接收 service 参数、返回结果；抛异常表示本次调用失败。
        最多重试 MAX_RETRY 次，全部失败则抛出最后一次的错误。
        """
        last_err = None
        for attempt in range(1, MAX_RETRY + 1):
            if self.service is None:
                self._connect()

            box = []

            def _run(svc):
                try:
                    box.append(('ok', fn(svc)))
                except Exception as e:  # noqa: BLE001 需要兜住所有异常
                    box.append(('err', e))

            t = threading.Thread(target=_run, args=(self.service,), daemon=True)
            t.start()
            t.join(RPC_TIMEOUT)

            if t.is_alive():
                # 调用卡死：连接已废，强制断开，稍后重试
                last_err = TimeoutError(f'RSC 调用 {RPC_TIMEOUT}s 无响应（第 {attempt} 次尝试）')
                self._reconnect()
                time.sleep(0.3)
                continue

            kind, val = box[0]
            if kind == 'ok':
                return val

            # 调用抛异常：重连后重试
            last_err = val
            self._reconnect()

        raise last_err

    def read(self, variable):
        """读一个 PLC 变量，返回其原始值。"""
        items = self._call(lambda svc: svc.Read([variable]))
        if len(items) != 1 or int(items[0].Error) != 0:
            raise RuntimeError(f'PLC 读取失败: {variable}; {items}')
        return items[0].Value.GetValue()

    def write(self, variable, value, rsc_type):
        """写一个 PLC 变量。rsc_type 用 RscType.Bool / RscType.Int16 等。"""
        errors = self._call(lambda svc: svc.Write([WriteItem(variable, RscVariant(value, rsc_type))]))
        if len(errors) != 1 or int(errors[0]) != 0:
            raise RuntimeError(f'PLC 写入失败: {variable}; {errors}')

    def close(self):
        self._reconnect()

    def __exit__(self, *args):
        self.close()


# ---------------------------------------------------------------------------
# 便捷函数（旧版风格），方便单独调试：python -c "from plcnext import read_plc; ..."
# ---------------------------------------------------------------------------
def read_plc(ip, variable):
    """读一个变量并返回原始 RSC 读取结果（与旧版接口一致）。"""
    with PlcClient(ip) as plc:
        return plc._call(lambda svc: svc.Read([variable]))  # noqa: SLF001


def write_plc(ip, variable, value, rsc_type):
    """写一个变量（与旧版接口一致）。"""
    with PlcClient(ip) as plc:
        plc.write(variable, value, rsc_type)


if __name__ == '__main__':
    # 自测：连续读 5 次，观察耗时和重连是否正常
    IP = config.PLC_IP
    VAR = config.PLC_TRIGGER_PATH
    for i in range(5):
        t0 = time.time()
        try:
            v = read_plc(IP, VAR)
            print(f'  #{i}  {time.time() - t0:.3f}s  -> {v}')
        except Exception as e:  # noqa: BLE001
            print(f'  #{i}  失败 {type(e).__name__}: {e}')
