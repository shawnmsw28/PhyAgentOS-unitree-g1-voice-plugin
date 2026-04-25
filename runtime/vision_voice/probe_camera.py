"""
G1 摄像头取帧探针脚本
======================

作用：
  - 直接 zmq 订阅 G1 上 teleimager-server 推的图像流
  - 拿到一帧 JPEG 后：
      1) 保存整张原图    → cam_probe_raw.jpg
      2) 如果是双目拼接（常见 1280x480），自动切半保存 left/right
  - 打印分辨率 / 通道 / 字节数等元信息

teleimager 的 ZMQ 消息格式（看过源码确认）：
  - 每条 zmq message 就是一份 cv2.imencode(".jpg", bgr) 出来的 raw bytes
  - 不套 msgpack / 不多部分
  - 订阅时 SUBSCRIBE "" 接收全部

默认值：
  head_camera    zmq_port=55555  binocular 1280x480
  wrist cameras  一般在其它端口，见 G1 上的 cam_config_server.yaml

依赖：
  pip install pyzmq opencv-python numpy
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2
import numpy as np
import zmq


def recv_one_frame(host: str, port: int, timeout_sec: float) -> bytes:
    """订阅指定 zmq 端口，阻塞等一帧 JPEG bytes 回来。"""
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.SUB)
    sock.setsockopt(zmq.RCVHWM, 1)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt_string(zmq.SUBSCRIBE, "")
    endpoint = f"tcp://{host}:{port}"
    print(f"[probe] connect {endpoint} ...")
    sock.connect(endpoint)

    poller = zmq.Poller()
    poller.register(sock, zmq.POLLIN)

    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        socks = dict(poller.poll(200))
        if sock in socks and socks[sock] == zmq.POLLIN:
            data = sock.recv(zmq.NOBLOCK)
            sock.close(linger=0)
            return data
        remaining = deadline - time.time()
        print(f"[probe] waiting frame... remaining {remaining:.1f}s")

    sock.close(linger=0)
    raise TimeoutError(
        f"{timeout_sec:.0f}s 内没收到任何帧。检查："
        "(1) G1 上 teleimager-server 是否在跑；"
        "(2) 端口是否正确（默认 55555，wrist 可能不同）；"
        "(3) cam_config_server.yaml 里 enable_zmq 是否为 true；"
        "(4) agent 主机是否和 G1 在同一局域网（ping 192.168.123.164 能通吗）。"
    )


def decode_and_save(jpeg_bytes: bytes, out_prefix: str, binocular_split: bool) -> None:
    """解码 + 保存；如果横向拼接双目就顺手切半。"""
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        sys.exit(f"[probe] 收到了 {len(jpeg_bytes)} bytes 但 cv2.imdecode 解不出来，"
                 f"可能不是 jpeg。前 16 字节 hex: {jpeg_bytes[:16].hex()}")

    h, w = bgr.shape[:2]
    raw_path = f"{out_prefix}_raw.jpg"
    cv2.imwrite(raw_path, bgr)
    print(f"[probe] saved {raw_path}  shape={bgr.shape}  bytes={len(jpeg_bytes)}")

    if binocular_split and w >= 2 * h:
        mid = w // 2
        left = bgr[:, :mid]
        right = bgr[:, mid:]
        left_path = f"{out_prefix}_left.jpg"
        right_path = f"{out_prefix}_right.jpg"
        cv2.imwrite(left_path, left)
        cv2.imwrite(right_path, right)
        print(f"[probe] 检测到双目横向拼接（w={w}, h={h}），已切半：")
        print(f"        {left_path}   shape={left.shape}")
        print(f"        {right_path}  shape={right.shape}")
    else:
        print(f"[probe] 单目或非横向拼接（w={w}, h={h}），未切分。")


def main() -> None:
    parser = argparse.ArgumentParser(description="G1 teleimager ZMQ 单帧探针")
    parser.add_argument("--host", default="192.168.123.164", help="G1 的 IP")
    parser.add_argument("--port", type=int, default=55555,
                        help="ZMQ 端口：head_camera 默认 55555，wrist 见 cam_config_server.yaml")
    parser.add_argument("--timeout", type=float, default=10.0, help="最多等多少秒")
    parser.add_argument("--out", default="cam_probe",
                        help="输出文件前缀，会生成 {prefix}_raw.jpg 等")
    parser.add_argument("--no-split", action="store_true",
                        help="禁用双目自动切半（默认开启）")
    args = parser.parse_args()

    t0 = time.time()
    try:
        jpeg = recv_one_frame(args.host, args.port, args.timeout)
    except TimeoutError as e:
        sys.exit(f"[probe] 超时：{e}")

    print(f"[probe] 收到一帧，耗时 {(time.time()-t0)*1000:.0f} ms，大小 {len(jpeg)} bytes")
    decode_and_save(jpeg, args.out, binocular_split=not args.no_split)
    print("[probe] done.")


if __name__ == "__main__":
    main()
