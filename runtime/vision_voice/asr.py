"""asr.py — 麦克风录音 + 中文 ASR
==================================

从 voice_only_app/voice_client.py 抽出来的 ASR 整段，独立成模块供
vision_voice_app/vlm_client.py 复用（vlm 模式的 voice 输入直接走这里）。

支持三种后端，由环境变量 ``ASR_BACKEND`` 选：

- ``sensevoice`` (默认) - 阿里 SenseVoice-Small（本地、最快、中文最准，模型 ~900MB）
- ``faster`` / ``whisper`` - 本地 faster-whisper
- ``auto`` - 先 sensevoice，失败 fallback faster

录音优先用 ``sounddevice`` 的默认麦克风（macOS / Windows / Linux 通用），
再 fallback 到 ``rec`` (sox) 或按系统选择输入源的 ``ffmpeg``。所有路径都强制
16kHz / mono / 16-bit —— ASR 模型都期望这个采样率，sox 默认 44.1k 双声道
会让 SenseVoice 识别异常。

> 这份代码与 voice_only_app/voice_client.py 里的 ASR 段是同源的两份副本（方案 2
> 的"独立子目录"哲学接受这种重复）。改其中一份记得同步另一份。
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Optional


# ---------------------------------------------------------------------------
# 录音
# ---------------------------------------------------------------------------

def _check_cmd(name: str) -> bool:
    return shutil.which(name) is not None


def _record_with_sounddevice(
    path: str,
    max_s: float,
    min_s: float,
) -> Optional[bool]:
    """Cross-platform default-mic recorder.

    Returns ``None`` when sounddevice/soundfile is unavailable so callers can
    fall back to external tools.
    """
    try:
        import numpy as np
        import sounddevice as sd
        import soundfile as sf
    except Exception:
        return None

    chunks = []
    stop_event = threading.Event()

    def wait_second_enter():
        try:
            input()
        except (KeyboardInterrupt, EOFError):
            pass
        stop_event.set()

    def callback(indata, _frames, _time_info, status):
        if status:
            print(f"[WARN] recorder status: {status}")
        chunks.append(indata.copy())

    t = threading.Thread(target=wait_second_enter, daemon=True)
    t.start()
    start = time.time()

    try:
        with sd.InputStream(
            samplerate=16000,
            channels=1,
            dtype="int16",
            callback=callback,
        ):
            while True:
                elapsed = time.time() - start
                if elapsed >= max_s:
                    break
                if stop_event.is_set() and elapsed >= min_s:
                    break
                time.sleep(0.05)
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] sounddevice 录音不可用：{exc}；fallback 到 rec/ffmpeg。")
        return None

    if not chunks:
        return False
    audio = np.concatenate(chunks, axis=0)
    sf.write(path, audio, 16000, subtype="PCM_16")
    return os.path.exists(path) and os.path.getsize(path) > 1024


def _ffmpeg_input_args() -> list[str]:
    """Return an OS-appropriate ffmpeg input spec for the default microphone."""
    device = os.getenv("FFMPEG_AUDIO_DEVICE")
    system = platform.system().lower()
    if system == "darwin":
        return ["-f", "avfoundation", "-i", device or ":0"]
    if system == "linux":
        backend = os.getenv("FFMPEG_AUDIO_BACKEND", "pulse").strip().lower()
        if backend == "alsa":
            return ["-f", "alsa", "-i", device or "default"]
        return ["-f", "pulse", "-i", device or "default"]
    if system == "windows":
        return ["-f", "dshow", "-i", f"audio={device or 'default'}"]
    return []


def _spawn_recorder(path: str, max_s: float) -> Optional[subprocess.Popen]:
    """后台启动录音子进程，返回 Popen（失败返回 None）。

    强制 16kHz / 16-bit / mono。
    """
    if _check_cmd("rec"):
        return subprocess.Popen(
            [
                "rec", "-q",
                "-c", "1",          # mono
                "-r", "16000",      # 16kHz
                "-b", "16",         # 16-bit
                path,
                "trim", "0", str(max_s),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    if _check_cmd("ffmpeg"):
        input_args = _ffmpeg_input_args()
        if not input_args:
            print(f"[ERR] 当前系统 {platform.system()!r} 没有内置 ffmpeg 麦克风输入配置。")
            return None
        return subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                *input_args,
                "-t", str(max_s),
                "-ac", "1", "-ar", "16000",
                path,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.PIPE,  # 允许我们发 'q' 优雅停
        )
    print("[ERR] 没找到 sounddevice/rec/ffmpeg，无法录音。")
    return None


def record_wav_interruptible(
    path: str,
    max_s: float = 30.0,
    min_s: float = 0.5,
) -> bool:
    """按下一次 Enter 停止（或到达 max_s 自动停止）的录音。"""
    sd_result = _record_with_sounddevice(path, max_s=max_s, min_s=min_s)
    if sd_result is not None:
        if not sd_result:
            print("[WARN] 录音文件为空或太小，忽略本轮。")
        return sd_result

    proc = _spawn_recorder(path, max_s)
    if proc is None:
        return False

    start = time.time()
    stop_event = threading.Event()

    def wait_second_enter():
        try:
            input()  # 阻塞直到再按一次 Enter
        except (KeyboardInterrupt, EOFError):
            pass
        stop_event.set()

    t = threading.Thread(target=wait_second_enter, daemon=True)
    t.start()

    try:
        while True:
            if stop_event.is_set():
                break
            if proc.poll() is not None:
                break
            if time.time() - start >= max_s + 1.0:
                break
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass

    elapsed = time.time() - start
    if elapsed < min_s:
        time.sleep(max(0.0, min_s - elapsed))

    if proc.poll() is None:
        try:
            if proc.stdin is not None:
                try:
                    proc.stdin.write(b"q")
                    proc.stdin.flush()
                except Exception:
                    pass
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        except Exception:
            pass

    ok = os.path.exists(path) and os.path.getsize(path) > 1024
    if not ok:
        print("[WARN] 录音文件为空或太小，忽略本轮。")
    return ok


# ---------------------------------------------------------------------------
# ASR 后端
# ---------------------------------------------------------------------------

_FW_MODEL = None       # faster-whisper 模型单例
_SV_MODEL = None       # SenseVoice 模型单例
_SV_TAG_RE = None      # 延迟导入 re
_ASR_LOAD_LOCK = threading.Lock()  # 防后台预加载 + transcribe() 并发重复加载


def _transcribe_faster_whisper(path: str) -> str:
    """本地 faster-whisper（首次会下载模型 ~500MB，完全离线、免费）。"""
    _ensure_faster_whisper_loaded()
    segments, _ = _FW_MODEL.transcribe(path, language="zh", beam_size=1)
    return "".join(s.text for s in segments).strip()


def _ensure_sensevoice_loaded() -> None:
    """加载 SenseVoice 模型到进程内存。幂等、线程安全。"""
    global _SV_MODEL, _SV_TAG_RE
    if _SV_MODEL is not None:
        return
    with _ASR_LOAD_LOCK:
        if _SV_MODEL is not None:
            return
        from funasr import AutoModel  # pip install funasr
        import re
        _SV_TAG_RE = re.compile(r"<\|[^|]+\|>")
        model_id = os.getenv("SENSEVOICE_MODEL", "iic/SenseVoiceSmall")
        device = os.getenv("SENSEVOICE_DEVICE", "cpu")
        print(f"[ASR] loading SenseVoice '{model_id}' on {device}（首次下载 ~900MB）")
        _SV_MODEL = AutoModel(
            model=model_id,
            trust_remote_code=False,
            disable_update=True,
            device=device,
        )
        print("[ASR] SenseVoice ready.")


def _ensure_faster_whisper_loaded() -> None:
    """幂等、线程安全。"""
    global _FW_MODEL
    if _FW_MODEL is not None:
        return
    with _ASR_LOAD_LOCK:
        if _FW_MODEL is not None:
            return
        from faster_whisper import WhisperModel
        size = os.getenv("LOCAL_WHISPER_SIZE", "small")
        print(f"[ASR] loading faster-whisper '{size}' ...")
        _FW_MODEL = WhisperModel(size, device="auto", compute_type="auto")
        print("[ASR] faster-whisper ready.")


def preload_asr() -> None:
    """按当前 ASR_BACKEND 提前加载模型。给启动时后台线程用。"""
    backend = (os.getenv("ASR_BACKEND") or "sensevoice").strip().lower()
    try:
        if backend in {"sensevoice", "sv", "auto"}:
            _ensure_sensevoice_loaded()
        elif backend in {"faster", "whisper", "local", "faster-whisper"}:
            _ensure_faster_whisper_loaded()
    except Exception as exc:  # noqa: BLE001
        print(f"[ASR] preload failed: {exc}")


def _transcribe_sensevoice(path: str) -> str:
    """阿里 SenseVoice-Small（FunASR）。模型已缓存则直接推理。"""
    _ensure_sensevoice_loaded()
    res = _SV_MODEL.generate(
        input=path,
        cache={},
        language="zh",       # "auto" / "zh" / "en" / "ja" / "ko" / "yue"
        use_itn=True,
        batch_size_s=60,
        merge_vad=False,
    )
    if not res:
        return ""
    raw = (res[0].get("text") or "").strip()
    return _SV_TAG_RE.sub("", raw).strip()


def transcribe(path: str) -> str:
    """ASR 入口。环境变量 ``ASR_BACKEND`` 控制后端：

    - sensevoice (默认): 阿里 SenseVoice-Small（本地，最快、中文最准）
    - faster / whisper : 本地 faster-whisper（备选）
    - auto             : sensevoice 失败就 fallback faster-whisper
    """
    backend = (os.getenv("ASR_BACKEND") or "sensevoice").strip().lower()

    if backend in {"sensevoice", "sv"}:
        return _transcribe_sensevoice(path)

    if backend in {"faster", "whisper", "local", "faster-whisper"}:
        return _transcribe_faster_whisper(path)

    if backend == "auto":
        try:
            return _transcribe_sensevoice(path)
        except Exception as exc:  # noqa: BLE001
            print(f"[ASR] SenseVoice 失败：{exc}；fallback 到 faster-whisper。")
            return _transcribe_faster_whisper(path)

    raise RuntimeError(f"Unknown ASR_BACKEND: {backend!r}")


def record_and_transcribe(max_s: float, min_s: float = 0.5) -> str:
    """按 Enter 录音 + ASR 转文字 一站式。"""
    tmp = tempfile.mktemp(suffix=".wav")
    try:
        ok = record_wav_interruptible(tmp, max_s=max_s, min_s=min_s)
        if not ok:
            return ""
        return transcribe(tmp)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
