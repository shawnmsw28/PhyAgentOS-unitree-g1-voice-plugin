"""
vlm_client.py — G1 视觉-语言对话模式主循环
==========================================

两种模式（--mode）：
  - single      （默认）每句用户指令 = 采 1 帧 → VLM 规划一次 → 执行 steps → 结束。
                 适合单一动作或需要立即反馈的对话。
  - multi_step  每句用户指令启动一个人在回路循环：
                 1. 采最新帧 → VLM
                 2. VLM 返回 action（每轮只 1 个）+ reply
                 3. G1 先把 reply 说完（同步等 TTS 播完）
                 4. 再执行 action；执行期间每 2 秒后台采一帧
                 5. 执行结束 → 带着"动作期间的帧 + 最新帧"（最多 5 张）回到 1
                 6. 直到 VLM 返回 action=null / done=true / 达到 --max-steps

输入（--input-mode）：
  - voice  （默认）按 Enter 开始说话 → 再按 Enter 停 → SenseVoice → 送 VLM
  - text   打字

TTS 同步约束（重要）：
  机载 G1 TtsMaker 是**异步**的——POST /speak 请求一下发就立刻返回，
  声音还在机器人嘴里往外吐。如果这时候马上发 /execute，就会出现
  "新动作已经做完了，上一句话还在说"的错位。

  所以所有"先说话，再动作"的链路，client 侧统一走 ``_speak_and_wait``：
  发完 /speak 之后按 ``0.22 秒/字 + 0.5s 延迟`` 估算机载 TTS 播完时间并
  sleep，等嘴闭上了再下发动作。估算常数和 g1_action_server._estimate_tts_sec
  保持一致。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from typing import Any, Optional

# --- ensure unitree_g1_voice_plugin AND sibling modules are importable ---
# Works for both invocation styles:
#   python runtime/vision_voice/vlm_bridge.py        (driver-spawned)
#   python -m runtime.vision_voice.vlm_bridge        (manual / dev)
import sys as _sys
from pathlib import Path as _Path
_THIS_DIR = _Path(__file__).resolve().parent
_PLUGIN_ROOT = _THIS_DIR.parents[1]
for _p in (_PLUGIN_ROOT, _THIS_DIR):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

from asr import preload_asr, record_and_transcribe
from camera_stream import CameraStream, encode_for_vlm
from unitree_g1_voice_plugin import G1Client
from memory_store import TaskMemory
from vlm_intent import vlm_plan


# ---------------------------------------------------------------------------
# TTS 同步：先把嘴里的话说完，再去动
# ---------------------------------------------------------------------------

# 和 g1_action_server._estimate_tts_sec 完全同构，保证两端估时一致。
# 10 字 ≈ 2.7s，20 字 ≈ 4.9s；机载 zh-CN 经验值。
_TTS_SEC_PER_CHAR = 0.22
_TTS_TAIL_SEC = 0.5
# 额外保险余量：不同模型的 TTS 尾音长短不一，多等一点点避免"最后一字被动作盖掉"
_TTS_EXTRA_SAFETY_SEC = 0.15


def _estimate_tts_sec(text: str) -> float:
    """估算机载 TTS 播完 ``text`` 需要多少秒。text 为空则 0。"""
    if not text:
        return 0.0
    return len(text) * _TTS_SEC_PER_CHAR + _TTS_TAIL_SEC + _TTS_EXTRA_SAFETY_SEC


def _speak_and_wait(g1: G1Client, text: str,
                    log_prefix: str = "  [speak]") -> Optional[dict]:
    """同步说话：下发 TTS 后阻塞到估算的播完时间再返回。

    为什么不靠服务端阻塞：机载 TtsMaker 是 fire-and-forget，服务端只能入队
    拿不到"真正播完"的事件；放客户端估算又能精确控制"说完再动"的节奏，
    对 multi_step 里让 reply 和 action 严格串行特别关键。
    """
    if not text:
        return None
    t0 = time.time()
    res = g1.speak(text)
    wait_s = _estimate_tts_sec(text)
    elapsed = time.time() - t0
    remaining = max(0.0, wait_s - elapsed)
    print(f"{log_prefix} {text!r}  → http {int(elapsed*1000)}ms "
          f"+ wait_tts {remaining:.2f}s (est {wait_s:.2f}s)")
    if remaining > 0:
        time.sleep(remaining)
    return res


# ---------------------------------------------------------------------------
# 辅助：动作执行期间后台采帧
# ---------------------------------------------------------------------------

class ActionFrameRecorder:
    """
    执行一个 G1 动作时（阻塞的 HTTP 请求）后台每 interval 秒从 CameraStream
    取一帧，放入内部 ring buffer。调用方动作结束后 stop() → drain() 取帧列表。

    - max_frames: 环形缓冲保留最新的多少张（默认 4，再加上动作结束后的 1 张
      最新帧，总共送给 VLM 的就是 5 张，匹配用户需求「上限 5 张」）
    - 帧已经按 encode_for_vlm 压缩过，省掉主线程里再处理的开销
    """

    def __init__(self, cam: CameraStream, interval: float = 2.0,
                 max_frames: int = 4, jpeg_long_side: int = 896) -> None:
        self.cam = cam
        self.interval = interval
        self.max_frames = max_frames
        self.jpeg_long_side = jpeg_long_side
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._frames: list[bytes] = []
        self._lock = threading.Lock()

    def start(self) -> None:
        self._stop.clear()
        with self._lock:
            self._frames = []
        self._thread = threading.Thread(target=self._run,
                                        name="frame-recorder", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        # 动作刚开始时先采一张作为"动作起点"画面
        self._capture_once()
        while not self._stop.wait(self.interval):
            self._capture_once()

    def _capture_once(self) -> None:
        bgr, age = self.cam.get_latest_bgr(max_age_sec=2.0)
        if bgr is None:
            return
        try:
            jpeg = encode_for_vlm(bgr, max_long_side=self.jpeg_long_side)
        except Exception:
            return
        with self._lock:
            self._frames.append(jpeg)
            # 滑动保留最新 max_frames 张
            if len(self._frames) > self.max_frames:
                self._frames = self._frames[-self.max_frames:]

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def drain(self) -> list[bytes]:
        with self._lock:
            return list(self._frames)


def _save_frames_if_needed(frames: list[bytes], out_dir: Optional[str],
                           tag: str) -> None:
    if not out_dir:
        return
    os.makedirs(out_dir, exist_ok=True)
    for i, jpeg in enumerate(frames):
        path = f"{out_dir}/{tag}_{i:02d}.jpg"
        with open(path, "wb") as f:
            f.write(jpeg)


# ---------------------------------------------------------------------------
# 单次 (single-shot) 模式
# ---------------------------------------------------------------------------

def run_single_shot(user_text: str, cam: CameraStream, g1: G1Client,
                    allow_unsafe: bool, jpeg_long_side: int,
                    save_frames_dir: Optional[str]) -> None:
    print("\n" + "─" * 72)
    print(f"[single] 用户: {user_text}")

    bgr, age = cam.get_latest_bgr(max_age_sec=2.0)
    if bgr is None:
        print(f"  !! 没拿到有效帧（age={age:.2f}s），跳过本轮")
        return
    print(f"  帧 shape={bgr.shape}  age={age*1000:.0f} ms")

    jpeg = encode_for_vlm(bgr, max_long_side=jpeg_long_side)
    print(f"  重编码 JPEG → {len(jpeg)} bytes (long_side<={jpeg_long_side})")
    _save_frames_if_needed([jpeg], save_frames_dir, tag="single")

    print("  调用 VLM ...")
    try:
        plan = vlm_plan(user_text, jpeg, allow_unsafe=allow_unsafe,
                        mode="single")
    except Exception as e:
        print(f"  !! VLM 调用失败: {e}")
        return

    lat = plan.get("latency_ms", {})
    print(f"  VLM 耗时: first_token={lat.get('request_ms')}ms "
          f"stream={lat.get('stream_ms')}ms total={lat.get('total_ms')}ms")
    print(f"  observation : {plan['observation']}")
    print(f"  reason      : {plan['reason']}")
    print(f"  reply       : {plan['reply']}")
    print(f"  steps       : {[s['skill'] for s in plan['steps']]}")
    if plan.get("dropped_unknown_skills"):
        print(f"  !! 丢弃的未知 skill: {plan['dropped_unknown_skills']}")
    if plan.get("parse_error"):
        print(f"  !! JSON 解析失败，raw 前 200 字: {plan['raw'][:200]!r}")

    steps = plan["steps"]
    reply = plan["reply"]

    # 1. 纯问答（没动作、只有 reply）→ 让 G1 说 reply，说完就结束
    if not steps and reply:
        _speak_and_wait(g1, reply, log_prefix="\n  [speak-only]")
        return

    # 2. 有 reply + 有动作 → 先把开场白说完，再开始第一个动作
    if steps and reply:
        _speak_and_wait(g1, reply, log_prefix="\n  [speak-prelude]")

    # 3. 按顺序执行 steps：每步都是「先把这步的 say 说完 → 再下发动作 → 再等 wait_after_sec」
    #    把 say 从 /execute 的 reply 字段里剥出来，避免服务端把 TTS 和动作同时开跑。
    for i, step in enumerate(steps, 1):
        say = (step.get("say") or "").strip()
        print(f"\n  [step {i}] skill={step['skill']}  "
              f"say={say!r}  wait_after={step['wait_after_sec']}s")

        # 3a. 先把这步的台词说完
        if say:
            _speak_and_wait(g1, say, log_prefix=f"  [step{i}.say]")

        # 3b. 再执行动作；reply/g1_speak 故意留空，避免 server 侧又起一次 TTS
        t = time.time()
        res = g1.execute(step["skill"], reply="", g1_speak=False)
        print(f"    -> exec {(time.time()-t)*1000:.0f}ms  "
              f"{json.dumps(res, ensure_ascii=False)[:200]}")

        # 3c. 动作之间的呼吸时间（prompt 里让 VLM 自己填）
        time.sleep(max(0.0, float(step["wait_after_sec"])))


# ---------------------------------------------------------------------------
# 多步 (multi_step) 模式 — 人在回路
# ---------------------------------------------------------------------------

def run_multi_step(initial_user_text: str, cam: CameraStream, g1: G1Client,
                   allow_unsafe: bool, max_steps: int, jpeg_long_side: int,
                   save_frames_dir: Optional[str],
                   memory: TaskMemory,
                   frame_interval: float = 2.0,
                   max_frames_per_round: int = 5) -> None:
    """
    自主多步模式：
      用户说一句目标 → 循环采帧/VLM/执行，直到 VLM done=true 或达 max_steps。
      中途不再弹确认。任何风险由 VLM 在 prompt 里的安全守则下自行拒绝
      （action=null + reply 说明原因）。用户要打断请 Ctrl+C。

    长期记忆：
      每轮开始前把 memory 里 environment.md + action.md 的当前内容拼进 prompt，
      结束时归档到 vlm_memory/archive/<ts>/。
    """
    print("\n" + "═" * 72)
    print(f"[multi-step] 初始目标: {initial_user_text}")
    user_text = initial_user_text
    history: list[dict[str, Any]] = []
    recorder = ActionFrameRecorder(
        cam, interval=frame_interval,
        max_frames=max_frames_per_round - 1,  # 给"动作结束后的最新帧"留一个名额
        jpeg_long_side=jpeg_long_side,
    )
    last_action_frames: list[bytes] = []  # 上一个动作期间录到的帧

    memory.start_task(initial_user_text)
    finalize_reason = "done"

    try:
        for step_idx in range(1, max_steps + 1):
            print("\n" + "─" * 72)
            print(f"[multi-step iter {step_idx}/{max_steps}] 当前目标: {user_text!r}")

            bgr, age = cam.get_latest_bgr(max_age_sec=2.0)
            if bgr is None:
                print(f"  !! 没拿到有效帧（age={age:.2f}s），结束本任务")
                finalize_reason = "no_frame"
                break
            latest_jpeg = encode_for_vlm(bgr, max_long_side=jpeg_long_side)
            cam_stats = cam.stats()
            print(f"  最新帧 shape={bgr.shape} jpeg={len(latest_jpeg)}B  "
                  f"age={age*1000:.0f}ms  "
                  f"cam.frames_total={cam_stats['frames_total']} "
                  f"fps≈{cam_stats['fps_avg']}")

            frames_for_vlm = list(last_action_frames) + [latest_jpeg]
            if len(frames_for_vlm) > max_frames_per_round:
                frames_for_vlm = frames_for_vlm[-max_frames_per_round:]
            print(f"  送 VLM 帧数 = {len(frames_for_vlm)}  "
                  f"(之前动作期 {len(last_action_frames)} 张 + 最新 1 张)")

            _save_frames_if_needed(
                frames_for_vlm, save_frames_dir,
                tag=f"iter{step_idx:02d}_input",
            )

            memory_md = memory.read_history()
            print(f"  记忆长度 = {len(memory_md)} chars")

            try:
                plan = vlm_plan(user_text, frames_for_vlm, history=history,
                                allow_unsafe=allow_unsafe, mode="multi_step",
                                memory_md=memory_md)
            except Exception as e:
                print(f"  !! VLM 调用失败: {e}")
                finalize_reason = f"vlm_error: {e}"
                break

            lat = plan.get("latency_ms", {})
            print(f"  VLM 耗时: first_token={lat.get('request_ms')}ms "
                  f"stream={lat.get('stream_ms')}ms total={lat.get('total_ms')}ms"
                  f"  frames_sent={plan.get('n_frames_sent')}")
            print(f"  observation : {plan['observation']}")
            print(f"  reason      : {plan['reason']}")
            print(f"  reply       : {plan['reply']}")
            print(f"  action      : {plan['action']}")
            print(f"  done        : {plan['done']}")
            if plan.get("dropped_unknown_skills"):
                print(f"  !! 丢弃的未知 skill: {plan['dropped_unknown_skills']}")
            if plan.get("parse_error"):
                print(f"  !! JSON 解析失败，raw 前 200 字: {plan['raw'][:200]!r}")

            memory.log_round(
                round_idx=step_idx, plan=plan,
                n_frames_sent=plan.get("n_frames_sent", len(frames_for_vlm)),
                frames_age_note=f"(latest frame age={int(age*1000)}ms)",
            )

            reply = plan["reply"]
            action = plan["action"]

            # 让 G1 把 reply **说完**再继续（安全拒绝时这段就是拒绝理由）。
            # 关键：这里阻塞等 TTS 播完，避免"新动作开跑、上句话还在嘴里"的错位。
            if reply:
                _speak_and_wait(g1, reply, log_prefix=f"\n  [iter{step_idx}.speak]")

            # action=null 的轮 = 纯结束轮，不管 done 什么值都直接收工
            if action is None:
                print("\n  ✓ VLM 判定任务结束（action=null）")
                memory.log_action(round_idx=step_idx, action=None,
                                  exec_result=None, duration_ms=0.0)
                finalize_reason = "vlm_done"
                break

            # 有 action 就必须执行，**即使 VLM 同时塞了 done=true**。
            # 历史 bug：之前 `if plan["done"] or action is None: break` 会把
            # VLM "最后再做一步就收工" 的语义当成 action=null 处理，把动作吞了。
            # 例：iter N 返回 {action: turn_left_short, done: true} 时
            # 旧代码只说话不转头。现在改成先转完头再按 done 收尾。
            will_finish_after = bool(plan["done"])
            exec_label = f"[iter{step_idx}.exec]"
            if will_finish_after:
                exec_label += "（done=true，执行完就收尾）"

            # 自主执行当前动作（recorder 同时在后台 2s/张 采帧）。
            # 此时 TTS 已经播完，可以安心下发动作。
            print(f"\n  {exec_label} skill={action['skill']}  "
                  f"（执行期间每 {frame_interval:.1f}s 采一帧）")
            recorder.start()
            t = time.time()
            exec_res: dict[str, Any] = {}
            try:
                # g1_speak=False：reply 已在上面 speak_and_wait 过了，
                # 这里再让 server 走 TTS 会立刻冒出新话叠在还没散的尾音上
                exec_res = g1.execute(action["skill"], reply="", g1_speak=False)
            finally:
                recorder.stop()
            dur_ms = (time.time() - t) * 1000
            print(f"    -> 动作 {dur_ms:.0f}ms  "
                  f"{json.dumps(exec_res, ensure_ascii=False)[:200]}")

            memory.log_action(round_idx=step_idx, action=action,
                              exec_result=exec_res, duration_ms=dur_ms)

            last_action_frames = recorder.drain()
            print(f"  动作期间采到 {len(last_action_frames)} 帧（供下一轮 VLM 回放）")

            history.append({
                "observation": plan["observation"],
                "action": action,
                "done": will_finish_after,
            })

            if will_finish_after:
                print("\n  ✓ VLM 判定任务结束（done=true + 最后一步已执行完）")
                finalize_reason = "vlm_done"
                break
        else:
            print(f"\n  达到 max_steps={max_steps}，强制结束本任务")
            finalize_reason = f"max_steps={max_steps}"
    except KeyboardInterrupt:
        print("\n  ^C 用户强制中断本任务，停止后台采帧")
        # 不额外下发停止指令：Move 在 server 侧自带 StopMove 收尾；
        # 这里只要让 recorder/HTTP 走完就行。
        finalize_reason = "keyboard_interrupt"
    finally:
        recorder.stop()
        archive = memory.finalize(reason=finalize_reason)
        if archive is not None:
            print(f"  ✎ 本轮记忆已归档到 {archive}")


# ---------------------------------------------------------------------------
# 用户输入（顶层指令）
# ---------------------------------------------------------------------------

def _read_text_once() -> Optional[str]:
    try:
        line = input("\n[cmd-text] > ").strip()
    except EOFError:
        return None
    if line.lower() in {"q", "quit", "exit"}:
        return None
    return line


def _read_voice_once(max_s: float, min_s: float) -> Optional[str]:
    try:
        input(f"\n[cmd-voice] 按 Enter 开始说话（最长 {max_s:.0f}s，Ctrl+C 退出）→ ")
    except EOFError:
        return None
    print("[cmd-voice] 录音中... 说完再按 Enter 停止")
    text = (record_and_transcribe(max_s=max_s, min_s=min_s) or "").strip()
    if not text:
        print("[cmd-voice] (没识别出内容，跳过)")
        return ""
    print(f"[cmd-voice] 识别: {text!r}")
    return text


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="G1 VLM 视觉对话模式")
    p.add_argument("--server", default="http://192.168.123.164:8090")
    p.add_argument("--cam-host", default="192.168.123.164")
    p.add_argument("--cam-port", type=int, default=55555)
    p.add_argument("--allow-unsafe", action="store_true",
                   help="允许 VLM 选脚部移动类动作；默认关闭")
    p.add_argument("--mode", choices=["single", "multi_step"], default="single",
                   help="single=每句指令规划一次（默认）；"
                        "multi_step=人在回路多步循环，每步确认")
    p.add_argument("--max-steps", type=int, default=10,
                   help="multi_step 模式下一条指令最多跑几步")
    p.add_argument("--frame-interval", type=float, default=2.0,
                   help="multi_step 动作执行期间每隔几秒采一帧")
    p.add_argument("--jpeg-long-side", type=int, default=896)
    p.add_argument("--save-frames", default=None,
                   help="保存每轮送给 VLM 的帧到此目录（调试用）")
    p.add_argument("--memory-root", default="./vlm_memory",
                   help="multi_step 长期记忆的存放根目录")
    p.add_argument("--input-mode", choices=["voice", "text"], default="voice")
    p.add_argument("--max-record-sec", type=float, default=30.0)
    p.add_argument("--min-record-sec", type=float, default=0.5)
    p.add_argument(
        "--workspace",
        default=os.getenv("PAOS_WORKSPACE") or None,
        help="PhyAgentOS workspace 路径（由 hal_watchdog --workspace 传入）。"
             "若提供，每轮观察追加到 <workspace>/ENVIRONMENT.md，"
             "每个动作追加到 <workspace>/ACTION.md。",
    )
    args = p.parse_args()

    print("=" * 66)
    print("G1 VLM Visual Dialog Mode")
    print(f"  server         : {args.server}")
    print(f"  camera         : tcp://{args.cam_host}:{args.cam_port}")
    print(f"  mode           : {args.mode}")
    print(f"  input mode     : {args.input_mode}")
    print(f"  allow_unsafe   : {args.allow_unsafe}")
    if args.mode == "multi_step":
        print(f"  max_steps      : {args.max_steps}")
        print(f"  frame_interval : {args.frame_interval}s")
    print(f"  jpeg long side : {args.jpeg_long_side}")
    print("=" * 66)

    g1 = G1Client(args.server, allow_unsafe=args.allow_unsafe)
    try:
        h = g1.health()
        print(f"G1 /health : {h}")
    except Exception as e:
        sys.exit(f"G1 server 不可达：{e}")

    cam = CameraStream(args.cam_host, args.cam_port)
    cam.start()
    if not cam.wait_first_frame(8.0):
        cam.stop()
        sys.exit("8 秒内没有从摄像头拿到任何帧，请检查 teleimager-server 是否在跑")
    print(f"cam stats : {cam.stats()}")

    if args.input_mode == "voice":
        print("[asr] 加载 SenseVoice 模型（首次 ~900MB 可能较慢，之后本地缓存）...")
        t0 = time.time()
        preload_asr()
        print(f"[asr] ready. 用时 {time.time()-t0:.1f}s")
        print("\n交互：按 Enter 开始说话 → 说完再按 Enter 停。Ctrl+C 退出。")
    else:
        print("\n交互：输入指令回车发送；输入 'q' 或 Ctrl+C 退出。")

    memory = TaskMemory(root=args.memory_root, workspace=args.workspace)
    if args.mode == "multi_step":
        print(f"memory root : {args.memory_root}（归档到 {args.memory_root}/archive/）")
    if args.workspace:
        print(f"workspace   : {args.workspace}  (ENVIRONMENT.md / ACTION.md 旁路写入)")

    try:
        while True:
            user_text = (_read_voice_once(args.max_record_sec, args.min_record_sec)
                         if args.input_mode == "voice" else _read_text_once())
            if user_text is None:
                break
            if not user_text:
                continue

            if args.mode == "multi_step":
                run_multi_step(
                    user_text, cam=cam, g1=g1,
                    allow_unsafe=args.allow_unsafe,
                    max_steps=args.max_steps,
                    jpeg_long_side=args.jpeg_long_side,
                    save_frames_dir=args.save_frames,
                    memory=memory,
                    frame_interval=args.frame_interval,
                )
            else:
                run_single_shot(
                    user_text, cam=cam, g1=g1,
                    allow_unsafe=args.allow_unsafe,
                    jpeg_long_side=args.jpeg_long_side,
                    save_frames_dir=args.save_frames,
                )
    except KeyboardInterrupt:
        pass
    finally:
        cam.stop()
        print("\n再见！")


if __name__ == "__main__":
    main()
