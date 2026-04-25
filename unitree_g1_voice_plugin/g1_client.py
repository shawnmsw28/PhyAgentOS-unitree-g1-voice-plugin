"""g1_client.py — agent 主机端调用 G1 action server 的 HTTP 客户端
============================================================

只暴露一个 ``G1Client`` 类，封装 ``g1_action_server.py`` 的四个端点：

- ``GET  /health``          - 探活 + 拿状态
- ``POST /execute``         - 执行 skill（可带 reply 走服务端 TTS）
- ``POST /speak``           - 单纯播 TTS，不动作
- ``POST /stop``            - 急停 ``LocoClient.StopMove()``（不退出主控）

调用方约定：

- ``timeout`` 默认 60s。单个 arm_action 约 2.5s，macro 套路（dance/kungfu）
  5 个子动作 + sleep 下来 ~15s；TTS 同步阶段再算进去要给足 buffer。
- ``allow_unsafe=True`` 会自动给每次 ``/execute`` 加上 ``"allow_unsafe": true``，
  让 ``voice_safe=false`` 的 skill 通过服务端校验。
- ``g1_speak`` —— 客户端自己已经在 ``_speak_and_wait`` 里把 reply 同步播完时，
  传 ``g1_speak=False`` 让服务端别再起一次 TTS，避免叠音。
- ``step_replies`` —— macro 专用，让服务端在每个子动作执行瞬间触发对应那段
  TTS，实现"边做边说"的分段解说。

本文件在 ``unitree_g1_voice_plugin`` 包里是 **唯一一份**；两个 runtime
（voice_only / vision_voice）都通过 ``from unitree_g1_voice_plugin import G1Client``
来用，不要再在 runtime/ 下复制副本。
"""

from __future__ import annotations

from typing import Optional

import requests


class G1Client:
    def __init__(self, base: str, timeout: float = 60.0,
                 allow_unsafe: bool = False) -> None:
        self.base = base.rstrip("/")
        self.timeout = timeout
        self.allow_unsafe = allow_unsafe

    def health(self) -> dict:
        r = requests.get(f"{self.base}/health", timeout=3)
        r.raise_for_status()
        return r.json()

    def execute(self, skill: Optional[str], reply: str = "",
                g1_speak: bool = True,
                step_replies: Optional[list[str]] = None) -> dict:
        payload: dict = {"speak": g1_speak}
        if self.allow_unsafe:
            payload["allow_unsafe"] = True
        if skill:
            payload["skill"] = skill
        if reply:
            payload["reply"] = reply
        if step_replies:
            payload["step_replies"] = step_replies
        r = requests.post(
            f"{self.base}/execute",
            json=payload,
            timeout=self.timeout,
        )
        try:
            return r.json()
        except ValueError:
            return {"status": "failed", "http_code": r.status_code,
                    "body": r.text}

    def speak(self, text: str) -> dict:
        r = requests.post(f"{self.base}/speak",
                          json={"text": text},
                          timeout=self.timeout)
        try:
            return r.json()
        except ValueError:
            return {"status": "failed", "http_code": r.status_code,
                    "body": r.text}

    def stop(self) -> dict:
        r = requests.post(f"{self.base}/stop", timeout=5)
        return r.json()
