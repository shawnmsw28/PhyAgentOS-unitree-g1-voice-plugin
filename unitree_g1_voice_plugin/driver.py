"""PhyAgentOS HAL driver for the Unitree G1 voice + vision plugin.

This driver is the entry point loaded by ``hal_watchdog --driver g1_voice``.
It is deliberately **thin**:

* Implements the standard :class:`hal.base_driver.BaseDriver` contract
  (``get_profile_path``, ``load_scene``, ``get_scene``, ``execute_action``,
  ``get_runtime_state``, plus the optional ``connect/disconnect/health_check``
  helpers).  When ``hal.base_driver`` is not importable (e.g. running outside
  PhyAgentOS for offline tests) we fall back to an in-file ABC stub.

* Exposes three coarse-grained ``action_type`` values:

  - ``voice_skill``    — single skill execution; ``params={"skill": ..., ...}``.
  - ``voice_speak``    — TTS only, no action; ``params={"text": "..."}``.
  - ``voice_stop``     — emergency StopMove; no params.
  - ``voice_session``  — start the **voice_only** runtime as a child process.
  - ``vlm_session``    — start the **vision_voice** runtime as a child process.

* Owns no realtime control loop. All audio / vision / LLM work happens in the
  runtime processes (``runtime/voice_only/voice_bridge.py`` and
  ``runtime/vision_voice/vlm_bridge.py``), launched on demand.

Configuration (passed in via ``driver_config`` from
``configs/g1_voice.driver.json`` or by ``hal_watchdog`` as kwargs):

    {
        "server_url": "http://192.168.123.164:8090",   # G1 action server
        "allow_unsafe": false,                          # whether to enable
                                                        # unsafe skills server-side
        "timeout": 60.0,                                # HTTP timeout seconds
        "workspace": "~/.PhyAgentOS/workspace",        # injected by watchdog;
                                                        # forwarded to runtimes
        "python_bin": "python",                         # interpreter for runtime
                                                        # subprocess (override to
                                                        # use a specific conda env)
        "cam_host": "192.168.123.164",                  # vlm_session only
        "cam_port": 55555,                              # vlm_session only
    }
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

try:
    from hal.base_driver import BaseDriver
except Exception:  # pragma: no cover -- offline / out-of-PhyAgentOS fallback
    from abc import ABC, abstractmethod

    class BaseDriver(ABC):  # type: ignore[no-redef]
        @abstractmethod
        def get_profile_path(self) -> Path: ...
        @abstractmethod
        def load_scene(self, scene: dict[str, dict]) -> None: ...
        @abstractmethod
        def execute_action(self, action_type: str, params: dict) -> str: ...
        @abstractmethod
        def get_scene(self) -> dict[str, dict]: ...

        def connect(self) -> bool:
            return True

        def disconnect(self) -> None: ...

        def is_connected(self) -> bool:
            return True

        def health_check(self) -> bool:
            return self.is_connected()

        def get_runtime_state(self) -> dict[str, Any]:
            return {}

        def close(self) -> None: ...


from .g1_client import G1Client
from .skills import is_voice_safe, list_skill_names, load_skills


log = logging.getLogger("unitree_g1_voice_plugin.driver")

_PLUGIN_ROOT = Path(__file__).resolve().parent.parent
_PROFILE_REL = "unitree_g1_voice_plugin/profiles/g1_voice.md"
_RUNTIME_DIR = _PLUGIN_ROOT / "runtime"

_VALID_ACTION_TYPES = {
    "voice_skill",
    "voice_speak",
    "voice_stop",
    "voice_session",
    "vlm_session",
}


def _ok(msg: str) -> str:
    return f"OK: {msg}"


def _err(msg: str) -> str:
    return f"ERROR: {msg}"


class UnitreeG1VoiceDriver(BaseDriver):
    """Coarse-grained HAL driver for Unitree G1 voice + vision plugin."""

    def __init__(
        self,
        gui: bool = False,
        *,
        driver_config: Optional[dict[str, Any]] = None,
        client: Optional[G1Client] = None,
        **kwargs: Any,
    ) -> None:
        self._gui = gui
        cfg: dict[str, Any] = dict(driver_config or {})
        cfg.update(kwargs)

        self.server_url: str = str(
            cfg.get("server_url") or cfg.get("base") or "http://192.168.123.164:8090"
        ).rstrip("/")
        self.allow_unsafe: bool = bool(cfg.get("allow_unsafe", False))
        self.timeout: float = float(cfg.get("timeout", 60.0))
        self.workspace: Optional[Path] = (
            Path(os.path.expanduser(str(cfg["workspace"]))) if cfg.get("workspace") else None
        )
        self.python_bin: str = str(cfg.get("python_bin") or sys.executable or "python")
        self.cam_host: str = str(cfg.get("cam_host") or "192.168.123.164")
        self.cam_port: int = int(cfg.get("cam_port") or 55555)
        self.vlm_max_steps: int = int(cfg.get("vlm_max_steps", 10))
        self.vlm_mode: str = str(cfg.get("vlm_mode", "multi_step"))

        self._client: G1Client = client or G1Client(
            base=self.server_url,
            timeout=self.timeout,
            allow_unsafe=self.allow_unsafe,
        )

        self._scene: dict[str, dict] = {}
        self._connected: bool = False
        self._sessions: dict[str, subprocess.Popen[bytes]] = {}

    # ------------------------------------------------------ BaseDriver API

    def get_profile_path(self) -> Path:
        return (_PLUGIN_ROOT / _PROFILE_REL).resolve()

    def load_scene(self, scene: dict[str, dict]) -> None:
        self._scene = dict(scene or {})

    def get_scene(self) -> dict[str, dict]:
        return dict(self._scene)

    def execute_action(self, action_type: str, params: dict) -> str:
        if action_type not in _VALID_ACTION_TYPES:
            return _err(
                f"unknown action_type {action_type!r}; "
                f"valid={sorted(_VALID_ACTION_TYPES)}"
            )
        params = dict(params or {})
        try:
            if action_type == "voice_skill":
                return self._do_voice_skill(params)
            if action_type == "voice_speak":
                return self._do_voice_speak(params)
            if action_type == "voice_stop":
                return self._do_voice_stop(params)
            if action_type == "voice_session":
                return self._do_voice_session(params)
            if action_type == "vlm_session":
                return self._do_vlm_session(params)
        except Exception as exc:  # noqa: BLE001
            log.exception("execute_action %s crashed", action_type)
            return _err(f"{action_type}: {type(exc).__name__}: {exc}")
        return _err(f"unhandled action_type {action_type!r}")

    def get_runtime_state(self) -> dict[str, Any]:
        sessions = {
            name: {"pid": p.pid, "alive": p.poll() is None}
            for name, p in self._sessions.items()
        }
        try:
            health = self._client.health()
            connected = bool(health.get("status") == "ok")
        except Exception as exc:  # noqa: BLE001
            health = {"error": f"{type(exc).__name__}: {exc}"}
            connected = False
        return {
            "server_url": self.server_url,
            "allow_unsafe": self.allow_unsafe,
            "connected": connected,
            "health": health,
            "sessions": sessions,
            "skills_total": len(list_skill_names()),
            "skills_voice_safe": len(list_skill_names(voice_safe_only=True)),
        }

    # ----------------------------------------------------------- lifecycle

    def connect(self) -> bool:
        try:
            health = self._client.health()
        except Exception as exc:  # noqa: BLE001
            log.warning("connect: G1 /health failed: %s", exc)
            self._connected = False
            return False
        self._connected = bool(health.get("status") == "ok")
        return self._connected

    def disconnect(self) -> None:
        for name, proc in list(self._sessions.items()):
            if proc.poll() is None:
                log.info("disconnect: terminating session %s pid=%s", name, proc.pid)
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
            self._sessions.pop(name, None)
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def health_check(self) -> bool:
        try:
            return bool(self._client.health().get("status") == "ok")
        except Exception:
            return False

    def close(self) -> None:
        self.disconnect()

    # ----------------------------------------------------- action helpers

    def _do_voice_skill(self, params: dict) -> str:
        skill = str(params.get("skill") or "").strip()
        if not skill:
            return _err("voice_skill: missing 'skill'")
        skills_map = (load_skills().get("skills") or {})
        if skill not in skills_map:
            return _err(f"voice_skill: unknown skill {skill!r}")
        if not self.allow_unsafe and not is_voice_safe(skills_map[skill]):
            return _err(
                f"voice_skill: {skill!r} is not voice_safe; "
                f"set allow_unsafe=true in driver config to enable"
            )

        reply = str(params.get("reply") or "").strip()
        g1_speak = bool(params.get("speak", True))
        step_replies = params.get("step_replies") or None
        result = self._client.execute(
            skill=skill,
            reply=reply,
            g1_speak=g1_speak,
            step_replies=step_replies,
        )
        return _ok(f"voice_skill {skill}: {json.dumps(result, ensure_ascii=False)}")

    def _do_voice_speak(self, params: dict) -> str:
        text = str(params.get("text") or "").strip()
        if not text:
            return _err("voice_speak: missing 'text'")
        result = self._client.speak(text)
        return _ok(f"voice_speak: {json.dumps(result, ensure_ascii=False)}")

    def _do_voice_stop(self, _params: dict) -> str:
        result = self._client.stop()
        return _ok(f"voice_stop: {json.dumps(result, ensure_ascii=False)}")

    def _do_voice_session(self, params: dict) -> str:
        return self._spawn_session(
            session_name="voice_only",
            script_rel=Path("voice_only") / "voice_bridge.py",
            extra_args=self._voice_session_args(params),
        )

    def _do_vlm_session(self, params: dict) -> str:
        return self._spawn_session(
            session_name="vision_voice",
            script_rel=Path("vision_voice") / "vlm_bridge.py",
            extra_args=self._vlm_session_args(params),
        )

    def _voice_session_args(self, params: dict) -> list[str]:
        args = [
            "--server", str(params.get("server_url", self.server_url)),
        ]
        if bool(params.get("allow_unsafe", self.allow_unsafe)):
            args.append("--allow-unsafe")
        if bool(params.get("no_wake") or params.get("no-wake")):
            args.append("--no-wake")
        if self.workspace:
            args += ["--workspace", str(self.workspace)]
        for extra_key in ("memory_root", "asr_backend", "wake_word", "speaker", "mode"):
            v = params.get(extra_key)
            if v is not None:
                args += [f"--{extra_key.replace('_', '-')}", str(v)]
        return args

    def _vlm_session_args(self, params: dict) -> list[str]:
        args = [
            "--server", str(params.get("server_url", self.server_url)),
            "--cam-host", str(params.get("cam_host", self.cam_host)),
            "--cam-port", str(params.get("cam_port", self.cam_port)),
            "--mode", str(params.get("mode", self.vlm_mode)),
            "--max-steps", str(int(params.get("max_steps", self.vlm_max_steps))),
        ]
        if bool(params.get("allow_unsafe", self.allow_unsafe)):
            args.append("--allow-unsafe")
        if self.workspace:
            args += ["--workspace", str(self.workspace)]
        for extra_key in ("memory_root", "save_frames", "input_mode"):
            v = params.get(extra_key)
            if v is not None:
                args += [f"--{extra_key.replace('_', '-')}", str(v)]
        return args

    def _spawn_session(
        self,
        *,
        session_name: str,
        script_rel: Path,
        extra_args: list[str],
    ) -> str:
        existing = self._sessions.get(session_name)
        if existing and existing.poll() is None:
            return _err(
                f"{session_name} session already running (pid={existing.pid}); "
                "stop it first via close() / disconnect()"
            )

        script_abs = (_RUNTIME_DIR / script_rel).resolve()
        if not script_abs.exists():
            return _err(f"runtime script not found: {script_abs}")

        cmd = [self.python_bin, str(script_abs), *extra_args]
        log.info("spawn %s: %s", session_name, " ".join(shlex.quote(c) for c in cmd))
        proc = subprocess.Popen(
            cmd,
            cwd=str(script_abs.parent),
            env=os.environ.copy(),
        )
        self._sessions[session_name] = proc
        time.sleep(0.2)  # let it bind ports / print banner
        return _ok(
            f"{session_name} session started (pid={proc.pid}); "
            f"cmd={' '.join(shlex.quote(c) for c in cmd)}"
        )


__all__ = ["UnitreeG1VoiceDriver"]
