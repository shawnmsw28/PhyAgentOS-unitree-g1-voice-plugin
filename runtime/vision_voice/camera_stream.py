"""
camera_stream.py — G1 teleimager 图像流订阅封装
===============================================

职责：
  - 后台线程持续 zmq.SUB 订阅 G1 teleimager 推的 JPEG 帧
  - 主线程 `get_latest_jpeg()` / `get_latest_bgr()` 随时拿最新一帧
  - 不关心任何 teleimager 高层 API（不依赖该库），只依赖 pyzmq + opencv

teleimager 的 ZMQ 协议（看过源码确认，v2025.x）：
  - 每条 zmq message 就是一份 cv2.imencode(".jpg", bgr).tobytes() 原始字节
  - 无多部分、无 msgpack、无 topic 前缀
  - SUBSCRIBE "" 即可收全

实际测到（siwen 的 G1，head_camera, 2026-04）：
  - tcp://192.168.123.164:55555
  - 单目 848×480（RealSense D435/D455 RGB 流）
  - 单帧 JPEG ~80 KB，端到端 <50ms
"""

from __future__ import annotations

import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import zmq


class CameraStream:
    def __init__(self, host: str = "192.168.123.164",
                 port: int = 55555,
                 name: str = "head") -> None:
        self.host = host
        self.port = port
        self.name = name

        self._ctx: Optional[zmq.Context] = None
        self._sock: Optional[zmq.Socket] = None

        self._latest_jpeg: Optional[bytes] = None
        self._latest_ts: float = 0.0
        self._lock = threading.Lock()

        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._frame_count = 0
        self._start_time = 0.0

    def start(self) -> None:
        if self._thread is not None:
            return
        self._ctx = zmq.Context.instance()
        self._sock = self._ctx.socket(zmq.SUB)
        self._sock.setsockopt(zmq.RCVHWM, 1)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.setsockopt_string(zmq.SUBSCRIBE, "")
        endpoint = f"tcp://{self.host}:{self.port}"
        self._sock.connect(endpoint)

        self._start_time = time.time()
        self._thread = threading.Thread(
            target=self._run, name=f"CameraStream-{self.name}", daemon=True,
        )
        self._thread.start()
        print(f"[cam:{self.name}] subscribed {endpoint}")

    def _run(self) -> None:
        poller = zmq.Poller()
        poller.register(self._sock, zmq.POLLIN)
        while not self._stop.is_set():
            try:
                socks = dict(poller.poll(200))
                if self._sock in socks and socks[self._sock] == zmq.POLLIN:
                    data = self._sock.recv(zmq.NOBLOCK)
                    with self._lock:
                        self._latest_jpeg = data
                        self._latest_ts = time.time()
                        self._frame_count += 1
            except zmq.ZMQError:
                time.sleep(0.05)

    def wait_first_frame(self, timeout_sec: float = 5.0) -> bool:
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            with self._lock:
                if self._latest_jpeg is not None:
                    return True
            time.sleep(0.02)
        return False

    def get_latest_jpeg(self, max_age_sec: float = 1.0
                        ) -> Tuple[Optional[bytes], float]:
        """
        返回 (jpeg_bytes, age_sec)。如果 max_age_sec > 0 且最新帧更旧，则返回 (None, age)。
        这样调用方能判断是否"帧太旧"要报错。
        """
        with self._lock:
            if self._latest_jpeg is None:
                return None, float("inf")
            age = time.time() - self._latest_ts
            if max_age_sec > 0 and age > max_age_sec:
                return None, age
            return self._latest_jpeg, age

    def get_latest_bgr(self, max_age_sec: float = 1.0
                       ) -> Tuple[Optional[np.ndarray], float]:
        jpeg, age = self.get_latest_jpeg(max_age_sec=max_age_sec)
        if jpeg is None:
            return None, age
        arr = np.frombuffer(jpeg, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return bgr, age

    def stats(self) -> dict:
        elapsed = max(time.time() - self._start_time, 1e-6)
        with self._lock:
            return {
                "name": self.name,
                "frames_total": self._frame_count,
                "fps_avg": round(self._frame_count / elapsed, 2),
                "latest_age_sec": (
                    round(time.time() - self._latest_ts, 3)
                    if self._latest_jpeg else None
                ),
                "latest_bytes": len(self._latest_jpeg) if self._latest_jpeg else 0,
            }

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._sock is not None:
            try:
                self._sock.close(linger=0)
            except Exception:
                pass


def encode_for_vlm(bgr: np.ndarray,
                   max_long_side: int = 896,
                   jpeg_quality: int = 85) -> bytes:
    """
    给 VLM 用的重编码：
      - 如果长边超过 max_long_side，按比例缩小（默认 896，Qwen3-VL 28×28 patch 友好）
      - 重新 JPEG 编码，quality=85（质量和体积平衡点）
    返回 JPEG bytes。
    """
    h, w = bgr.shape[:2]
    long_side = max(h, w)
    if long_side > max_long_side:
        scale = max_long_side / long_side
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    if not ok:
        raise RuntimeError("cv2.imencode JPEG failed")
    return buf.tobytes()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="持续订阅 G1 摄像头 10 秒，统计 FPS"
    )
    parser.add_argument("--host", default="192.168.123.164")
    parser.add_argument("--port", type=int, default=55555)
    parser.add_argument("--duration", type=float, default=10.0)
    args = parser.parse_args()

    cam = CameraStream(args.host, args.port)
    cam.start()
    if not cam.wait_first_frame(5.0):
        print("[cam] 5 秒内没拿到第一帧，退出")
        raise SystemExit(1)

    end = time.time() + args.duration
    while time.time() < end:
        time.sleep(1.0)
        print(f"[cam] {cam.stats()}")
    cam.stop()
    print("[cam] done.")
