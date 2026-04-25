"""
voice_client.py
================

Agent 主机侧的语音交互主循环。

链路：
    [按 Enter / 唤醒词] → 录音 → Whisper ASR → llm_intent.match_intent
        → HTTP POST G1 /execute → edge-tts 反馈

可选模式（通过 --mode 控制）：
    voice  : 默认，麦克风录音
    text   : 纯键盘输入文字（开发期、无麦/无网络时用）
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

# --- ensure unitree_g1_voice_plugin AND sibling modules are importable ---
# Works in both invocation styles:
#   python runtime/voice_only/voice_bridge.py        (driver-spawned, cwd=here)
#   python -m runtime.voice_only.voice_bridge        (manual / dev)
import sys as _sys
from pathlib import Path as _Path
_THIS_DIR = _Path(__file__).resolve().parent
_PLUGIN_ROOT = _THIS_DIR.parents[1]
for _p in (_PLUGIN_ROOT, _THIS_DIR):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import llm_intent  # 为了读 llm_intent.LAST_TIMING
from unitree_g1_voice_plugin import G1Client
from llm_intent import match_intent
from memory_store import VoiceSessionMemory


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

DEFAULT_SERVER = os.getenv("G1_SERVER", "http://192.168.123.164:8090")
DEFAULT_WAKE = os.getenv("WAKE_WORD", "你好")  # 简化版：在 ASR 文本里检测
DEFAULT_MAX_RECORD_SEC = float(os.getenv("MAX_RECORD_SEC", "30"))
DEFAULT_MIN_RECORD_SEC = float(os.getenv("MIN_RECORD_SEC", "0.5"))


# ---------------------------------------------------------------------------
# 耗时统计（--profile 启用）
# ---------------------------------------------------------------------------

class StepTimer:
    """单轮耗时记录器。"""
    def __init__(self, round_id: int) -> None:
        self.round_id = round_id
        self.steps: list[tuple[str, float]] = []      # (name, seconds)
        self.meta: dict = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def step(self, name: str):
        """with timer.step('asr'): ..."""
        return _StepCtx(self, name)

    def record(self, name: str, seconds: float) -> None:
        self.steps.append((name, float(seconds)))

    def total(self) -> float:
        return sum(d for _, d in self.steps)

    def dump(self) -> None:
        total = self.total()
        print()
        print(f"┌─── 第 {self.round_id} 轮耗时（总 {total*1000:.0f} ms）", end="")
        if self.meta:
            pairs = "  ".join(f"{k}={v}" for k, v in self.meta.items())
            print(f"    [{pairs}]")
        else:
            print()
        print(f"│ {'阶段':<18}  {'耗时':>8}  {'占比':>6}  {'进度条':<25}")
        for name, d in self.steps:
            pct = (d / total * 100) if total > 0 else 0
            bar = "█" * min(25, int(pct / 4))
            print(f"│ {name:<18}  {d*1000:>6.0f}ms  {pct:>4.1f}%  {bar}")
        print("└" + "─" * 70)


class _StepCtx:
    def __init__(self, parent: StepTimer, name: str):
        self.parent = parent
        self.name = name

    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *args):
        self.parent.record(self.name, time.time() - self.t0)


class ProfileSession:
    """跨轮汇总。"""
    def __init__(self) -> None:
        self.rounds: list[StepTimer] = []

    def new_round(self) -> StepTimer:
        t = StepTimer(len(self.rounds) + 1)
        self.rounds.append(t)
        return t

    def dump_summary(self) -> None:
        if not self.rounds:
            return
        from collections import defaultdict
        agg: dict[str, list[float]] = defaultdict(list)
        for r in self.rounds:
            for n, d in r.steps:
                agg[n].append(d * 1000)  # ms

        print("\n╔══════════════════════════════════════════════════════════════════════╗")
        print(f"║ 会话总结：共 {len(self.rounds)} 轮")
        print("╠══════════════════════════════════════════════════════════════════════╣")
        print(f"║ {'阶段':<18}  {'次数':>4}  {'平均':>7}  {'最快':>7}  {'最慢':>7}  {'中位':>7}")
        print("║" + "─" * 68)
        for name, vals in agg.items():
            avg = sum(vals) / len(vals)
            vals_sorted = sorted(vals)
            med = vals_sorted[len(vals_sorted) // 2]
            print(f"║ {name:<18}  {len(vals):>4}  {avg:>5.0f}ms  {min(vals):>5.0f}ms  "
                  f"{max(vals):>5.0f}ms  {med:>5.0f}ms")
        print("║" + "─" * 68)
        total_avg = sum(sum(vals) / len(vals) for vals in agg.values())
        print(f"║ 每轮平均总耗时：{total_avg:.0f} ms = {total_avg/1000:.2f} s")
        print("╚══════════════════════════════════════════════════════════════════════╝")


_SESSION: Optional[ProfileSession] = None


# ---------------------------------------------------------------------------
# 录音 + ASR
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

    强制录 ``16kHz / 16-bit / mono`` —— ASR 模型（SenseVoice / faster-whisper）
    全部期望这个采样率，sox 默认 44.1kHz 双声道会让 SenseVoice 识别异常。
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
    """按下一次 Enter 停止（或到达 max_s 自动停止）的录音。

    返回 True 表示文件非空；False 表示录音失败或几乎没声音。
    """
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
        # 轮询：用户按 Enter / 进程自己结束 / 主线程被 Ctrl+C
        while True:
            if stop_event.is_set():
                break
            if proc.poll() is not None:
                break
            if time.time() - start >= max_s + 1.0:  # 超一点点保险
                break
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass

    # 保证至少录到 min_s，不然 whisper 识别不准
    elapsed = time.time() - start
    if elapsed < min_s:
        time.sleep(max(0.0, min_s - elapsed))

    # 终止录音进程（对 rec/ffmpeg 都有效：SIGTERM 会让它收尾写 header）
    if proc.poll() is None:
        try:
            # ffmpeg 优先用 'q' 优雅退出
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


_FW_MODEL = None       # faster-whisper 模型单例
_SV_MODEL = None       # SenseVoice 模型单例
_SV_TAG_RE = None      # 延迟导入 re
_ASR_LOAD_LOCK = threading.Lock()  # 防止后台预加载线程 + transcribe() 并发重复加载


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
        if _SV_MODEL is not None:  # 双重检查：拿锁后再验证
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
        # openai 后端没本地模型可 preload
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
    # 剥掉 <|zh|><|NEUTRAL|><|Speech|><|withitn|> 这种 tag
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
    tmp = tempfile.mktemp(suffix=".wav")
    try:
        ok = record_wav_interruptible(tmp, max_s=max_s, min_s=min_s)
        if not ok:
            return ""
        return transcribe(tmp)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


# ---------------------------------------------------------------------------
# TTS
# ---------------------------------------------------------------------------

def speak(text: str) -> None:
    if not text:
        return
    # 优先 edge-tts（自然），次选 macOS 自带 say
    if _check_cmd("edge-tts") and _check_cmd("afplay"):
        tmp = tempfile.mktemp(suffix=".mp3")
        try:
            subprocess.call(
                [
                    "edge-tts",
                    "--voice", os.getenv("TTS_VOICE", "zh-CN-XiaoyiNeural"),
                    "--text", text,
                    "--write-media", tmp,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            subprocess.call(["afplay", tmp])
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return
    if _check_cmd("say"):
        subprocess.call(["say", "-v", os.getenv("SAY_VOICE", "Tingting"), text])
        return
    print(f"[TTS] {text}")


# ---------------------------------------------------------------------------
# G1 server 调用 —— G1Client 抽到 g1_client.py，这里只导入
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 主循环
# ---------------------------------------------------------------------------

def handle_text(g1: G1Client, user_text: str, *, require_wake: bool, wake_word: str,
                speaker: str, timer: Optional[StepTimer] = None,
                memory: Optional[VoiceSessionMemory] = None) -> None:
    """
    speaker:
      - "g1"    : 让 G1 机载 TTS 说 reply（默认）
      - "mac"   : 只让 agent 主机本地扬声器说（edge-tts / say；参数名沿用 mac 兼容旧 CLI）
      - "both"  : G1 机载 + 主机本地同时说（调试对比）

    memory:
      传了的话，会把本轮对话（用户文字 / 意图 / 执行结果）写进 conversation.md，
      并在调用 LLM 前把最近 N 轮上下文塞进 prompt，让 LLM 能理解指代。
      没通过唤醒词检测的那轮**不会**写进记忆。
    """
    raw_text = (user_text or "").strip()
    if not raw_text:
        print("(空输入，跳过)")
        return

    # -- 唤醒词闸门（没说唤醒词就啥也不做，连记忆都不记，避免噪声污染上下文）
    if require_wake and wake_word and wake_word not in raw_text:
        print(f"(未检测到唤醒词 '{wake_word}'，跳过)")
        return

    # 剥掉唤醒词后再送 LLM，避免模型把"你好"当成礼貌打招呼动作而乱选
    effective_text = raw_text
    if require_wake and wake_word:
        effective_text = raw_text.replace(wake_word, "").strip()
        if not effective_text:
            # 只说了"你好"没别的 → 当成打招呼的意图仍然送给 LLM，给个最小兜底
            effective_text = "你好"

    # ------------ 意图识别（带会话记忆；含 LLM 细分打点）------------
    mem_md = memory.read_history() if memory is not None else ""

    if timer is not None:
        with timer.step("intent_total"):
            intent = match_intent(effective_text, memory_md=mem_md)
        lt = dict(llm_intent.LAST_TIMING or {})
        timer.meta["source"] = lt.get("source")
        if lt.get("source") == "llm":
            timer.record("llm_first_token", lt.get("llm_request_ms", 0) / 1000)
            timer.record("llm_stream", lt.get("llm_stream_ms", 0) / 1000)
            timer.meta["llm_chunks"] = lt.get("llm_tokens")
    else:
        intent = match_intent(effective_text, memory_md=mem_md)

    print(f"意图: {json.dumps(intent, ensure_ascii=False)}")

    reply = intent.get("reply") or intent.get("tts_before") or ""
    skills_list: list[str] = intent.get("skills") or (
        [intent["skill"]] if intent.get("skill") else []
    )
    # step_replies 只对 macro（即 skills 里是一个组合技）有效；传下去后由
    # 服务端按 sequence 顺序在每个子动作下发瞬间触发对应 TTS。
    step_replies: list[str] = intent.get("step_replies") or []

    g1_onboard_speak = speaker in ("g1", "both")    # G1 机载 TTS
    mac_local_speak = speaker in ("mac", "both")    # 主机本地扬声器（变量名沿用 mac_*）

    def _time_or_run(name: str, fn):
        if timer is not None:
            with timer.step(name):
                return fn()
        return fn()

    # 这一轮所有 /execute 的返回值，结束时一起写进记忆
    exec_results: list[dict] = []
    last_status = "ok"

    try:
        # 没动作（闲聊 / 问答）
        if not skills_list:
            if g1_onboard_speak:
                print(f"-> G1 纯聊天回复（机载 TTS）: {reply!r}")
                res = _time_or_run(
                    "g1_chat_reply",
                    lambda: g1.execute(None, reply=reply, g1_speak=True),
                )
                exec_results.append(res)
            if mac_local_speak:
                speak(reply)
            return

        # 有动作：多 skill 时只在第一个动作发 reply，避免 G1 重复读同一句话
        print(f"-> 调用 G1: skills={skills_list}  speaker={speaker}  reply={reply!r}"
              + (f"  step_replies={step_replies}" if step_replies else ""))
        for i, skill_name in enumerate(skills_list):
            step_reply = reply if i == 0 else ""
            step_speak = g1_onboard_speak and (i == 0)
            # macro 只能单独出现在 skills_list 里（prompt 已约束），对应第 0 步
            pass_step_replies = step_replies if (i == 0 and step_replies) else None
            step_label = "g1_execute" if len(skills_list) == 1 else f"g1_execute[{i+1}]"
            result = _time_or_run(
                step_label,
                lambda s=skill_name, r=step_reply, sp=step_speak, sr=pass_step_replies:
                    g1.execute(s, reply=r, g1_speak=sp, step_replies=sr),
            )
            exec_results.append(result)
            print(f"-> [{i+1}/{len(skills_list)}] {skill_name}: {result}")
            last_status = result.get("status", "failed")
            if last_status not in ("ok", "done"):
                print(f"-> skill '{skill_name}' 失败，中断剩余 {len(skills_list)-i-1} 个。")
                break
            if i < len(skills_list) - 1:
                time.sleep(0.4)  # 动作之间呼吸 400ms，避免 RPC 撞车

        if mac_local_speak:
            _time_or_run("mac_speak", lambda: speak(reply))

        if last_status not in ("ok", "done"):
            fail_msg = "动作执行失败，看一下控制台。"
            if g1_onboard_speak:
                g1.execute(None, reply=fail_msg, g1_speak=True)
            if mac_local_speak:
                speak(fail_msg)
    finally:
        # 无论成功 / 失败 / 提前 return，都把这轮记一笔，方便 LLM 回看
        if memory is not None:
            try:
                memory.log_turn(
                    user_text=effective_text,
                    intent=intent,
                    exec_results=exec_results or None,
                    wake_matched=True,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[memory] log_turn failed: {exc}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default=DEFAULT_SERVER, help="G1 action server base URL")
    ap.add_argument("--mode", choices=["voice", "text"], default="voice")
    ap.add_argument(
        "--wake", "--wake-word",
        dest="wake",
        default=DEFAULT_WAKE,
        help="唤醒词；置空字符串则关闭检测",
    )
    ap.add_argument(
        "--asr-backend",
        default=os.getenv("ASR_BACKEND", "sensevoice"),
        help="ASR 后端：sensevoice / faster-whisper / auto。",
    )
    ap.add_argument(
        "--max-record-sec",
        type=float,
        default=DEFAULT_MAX_RECORD_SEC,
        help="单次录音最长秒数（按 Enter 停止；到达上限自动停）。默认 30。",
    )
    ap.add_argument(
        "--min-record-sec",
        type=float,
        default=DEFAULT_MIN_RECORD_SEC,
        help="单次录音最短秒数（低于此秒数的录音会被忽略）。默认 0.5。",
    )
    ap.add_argument("--no-wake", action="store_true", help="跳过唤醒词强制要求")
    ap.add_argument(
        "--profile",
        action="store_true",
        help="打开耗时统计：每轮打印阶段耗时表，退出时打印总结。",
    )
    ap.add_argument(
        "--speaker",
        choices=["g1", "mac", "both"],
        default=os.getenv("SPEAKER", "g1"),
        help="谁来说 reply：g1=G1机载TTS（默认）/ mac=Mac本地扬声器 / both=两边都说",
    )
    ap.add_argument(
        "--allow-unsafe",
        action="store_true",
        default=os.getenv("ALLOW_UNSAFE", "").strip() in {"1", "true", "yes"},
        help="每次 /execute 请求自动带 allow_unsafe=true，允许语音触发"
             " damp/squat/walk 等危险动作。服务端也有全局开关 --allow-unsafe，"
             "任一端开启即生效。",
    )
    ap.add_argument(
        "--memory-root",
        default=os.getenv("VOICE_MEMORY_ROOT", "./voice_memory"),
        help="语音模式会话记忆的根目录。"
             "./voice_memory/current/conversation.md 每轮实时写；"
             "进程退出时归档到 ./voice_memory/archive/<ts>/。",
    )
    ap.add_argument(
        "--no-memory",
        action="store_true",
        help="关闭会话记忆（不写 conversation.md，也不把历史拼进 LLM 上下文）。",
    )
    ap.add_argument(
        "--workspace",
        default=os.getenv("PAOS_WORKSPACE") or None,
        help="PhyAgentOS workspace 路径（由 hal_watchdog --workspace 传入）。"
             "若提供，每轮对话会同步追加到 <workspace>/LESSONS.md。",
    )
    args = ap.parse_args()

    os.environ["ASR_BACKEND"] = args.asr_backend

    g1 = G1Client(args.server, allow_unsafe=args.allow_unsafe)
    global _SESSION
    if args.profile:
        _SESSION = ProfileSession()
    asr_backend = (os.getenv("ASR_BACKEND") or "sensevoice").strip().lower()

    # 会话记忆：voice 模式下全程写 conversation.md；text / --no-memory 关掉
    memory: Optional[VoiceSessionMemory] = None
    if not args.no_memory:
        memory = VoiceSessionMemory(root=args.memory_root, workspace=args.workspace)
        memory.start_session()

    print("=" * 60)
    print("G1 Voice Demo")
    print(f"  server     : {args.server}")
    print(f"  mode       : {args.mode}")
    print(f"  speaker    : {args.speaker}")
    print(f"  allow_unsafe: {args.allow_unsafe}")
    print(f"  profile    : {args.profile}")
    print(f"  wake_word  : {args.wake!r} (require={not args.no_wake})")
    print(f"  asr_backend: {asr_backend}")
    print(f"  intent     : LLM only")
    if memory is not None:
        print(f"  memory     : {args.memory_root}  "
              f"(live={memory.conv_path}, archive={memory.archive_root})")
    else:
        print(f"  memory     : disabled (--no-memory)")
    if args.workspace:
        print(f"  workspace  : {args.workspace}  (LESSONS.md 旁路写入)")
    print("=" * 60)

    try:
        h = g1.health()
        print(f"G1 /health  : {h}")
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] G1 server 不可达: {exc}")
        print("       请先在 G1 上启动 g1_action_server.py")

    # 同步加载 ASR 模型；加载完成后再进入主循环显示"按 Enter 开始录音"，
    # 避免加载日志夹在输入提示中间、干扰用户。
    if args.mode == "voice":
        print()
        preload_asr()

    require_wake = not args.no_wake and bool(args.wake)

    def _shutdown(reason: str) -> None:
        """退出前收尾：归档记忆 + 打印 profiler 汇总。"""
        if memory is not None:
            archive = memory.finalize(reason=reason)
            if archive is not None:
                print(f"[memory] conversation archived -> {archive}")
        if _SESSION:
            _SESSION.dump_summary()

    try:
        if args.mode == "text":
            # 键盘模式：没有麦克风不走唤醒词（否则每句都要打"你好"很烦）。
            # 但如果用户明确加了 --wake/未加 --no-wake，这里照常要求唤醒词，
            # 因为这是他自己要的"调试 prompt"节流阀。
            text_require_wake = False
            print("\n键盘模式：直接输入指令，Ctrl+C 退出。"
                  + ("（已启用唤醒词检查，需以 '你好' 开头）" if text_require_wake else ""))
            while True:
                try:
                    text = input("\n>> ").strip()
                except (KeyboardInterrupt, EOFError):
                    print("\n再见！")
                    _shutdown("exit")
                    return
                timer = _SESSION.new_round() if _SESSION else None
                handle_text(g1, text,
                            require_wake=text_require_wake, wake_word="",
                            speaker=args.speaker, timer=timer,
                            memory=memory)
                if timer:
                    timer.dump()
            return

        wake_hint = (
            f"\n语音模式：按 Enter 开始说话，说完再按 Enter 停止"
            f"（单次最长 {args.max_record_sec:.0f} 秒）。"
        )
        if require_wake:
            wake_hint += (
                f"\n**每句话都要以唤醒词 '{args.wake}' 开头**（否则本轮直接跳过）。"
            )
        wake_hint += " Ctrl+C 退出。"
        print(wake_hint)

        while True:
            try:
                input("\n[1] 按 Enter 开始录音 → ")
            except (KeyboardInterrupt, EOFError):
                print("\n再见！")
                _shutdown("exit")
                return
            print(f"[2] 录音中...说完再按 Enter 停止（最长 {args.max_record_sec:.0f}s）")

            timer = _SESSION.new_round() if _SESSION else None

            # 录音阶段
            tmp = tempfile.mktemp(suffix=".wav")
            try:
                if timer is not None:
                    with timer.step("record"):
                        ok = record_wav_interruptible(
                            tmp, max_s=args.max_record_sec, min_s=args.min_record_sec,
                        )
                else:
                    ok = record_wav_interruptible(
                        tmp, max_s=args.max_record_sec, min_s=args.min_record_sec,
                    )
                if not ok:
                    print("（没录到内容，跳过）")
                    if os.path.exists(tmp):
                        os.unlink(tmp)
                    continue

                # ASR 阶段
                if timer is not None:
                    with timer.step("asr"):
                        text = transcribe(tmp)
                    timer.meta["text_len"] = len(text)
                else:
                    text = transcribe(tmp)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)

            if not text:
                print("（没识别到内容，跳过）")
                if timer:
                    timer.dump()
                continue
            print(f"[3] 识别: {text!r}")

            handle_text(g1, text,
                        require_wake=require_wake, wake_word=args.wake,
                        speaker=args.speaker, timer=timer,
                        memory=memory)
            if timer:
                timer.dump()
    except KeyboardInterrupt:
        print("\n再见！")
        _shutdown("keyboard_interrupt")


if __name__ == "__main__":
    main()
