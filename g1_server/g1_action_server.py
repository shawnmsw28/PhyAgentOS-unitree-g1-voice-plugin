"""
g1_action_server.py
====================

部署位置: G1 Linux (192.168.123.164)
监听端口: 8090（与已有的 8082 lowcmd 服务并存，互不影响）

职责:
  - 接收 agent 主机端 HTTP /execute 请求
  - 调度 Unitree 官方高层 RPC 客户端：
      * LocoClient        ：全身 FSM / 速度 / 内置 wave & shake
      * G1ArmActionClient ：官方手臂动作库（hug / clap / heart / kiss / ...）
  - 严格走 Unitree 官方示例 (g1_loco_client_example.py / g1_arm_action_example.py)
    里出现过的调用方式，避免自创低层 lowcmd 序列。

启动:
    conda activate pi05_g1
    python g1_action_server.py --iface enP8p1s0 --port 8090
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

from flask import Flask, jsonify, request

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
from unitree_sdk2py.g1.arm.g1_arm_action_client import (
    G1ArmActionClient,
    action_map as ARM_ACTION_MAP,
)
from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (
    MotionSwitcherClient,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("g1_action_server")


# ---------------------------------------------------------------------------
# 全局状态
# ---------------------------------------------------------------------------

app = Flask(__name__)

_loco: Optional[LocoClient] = None
_arm: Optional[G1ArmActionClient] = None
_msc: Optional[MotionSwitcherClient] = None
_audio: Optional[AudioClient] = None
_iface: str = "enP8p1s0"
_skills_path: Path = Path(__file__).with_name("skills.json")
_skills: dict[str, Any] = {}
_action_lock = threading.Lock()  # 同一时刻只允许一个动作下发
_tts_lock = threading.Lock()      # 避免并发 TTS 被机载服务合并
_global_allow_unsafe: bool = False  # 启动时设 True 则全局放开 voice_safe=false


def init_clients(iface: str, autoselect_mode: Optional[str] = None) -> None:
    """初始化 DDS 工厂 + 三个客户端。

    高层 RPC（LocoClient / G1ArmActionClient）依赖 G1 上挂着 motion control
    服务（mode = "ai" / "normal" / "advanced"）。如果之前用过 lowcmd 工作流
    （比如 8082 那套服务）会把 mode Release 掉，此时所有高层动作都会回 7404。
    通过 ``autoselect_mode`` 可以在启动时自动 SelectMode 把它挂回来。
    """
    global _loco, _arm, _msc, _iface
    _iface = iface
    log.info("ChannelFactoryInitialize on %s", iface)
    ChannelFactoryInitialize(0, iface)

    log.info("MotionSwitcherClient.Init() ...")
    _msc = MotionSwitcherClient()
    _msc.SetTimeout(5.0)
    _msc.Init()
    try:
        code, data = _msc.CheckMode()
        log.info("Current motion mode: code=%s data=%s", code, data)
    except Exception as exc:  # noqa: BLE001
        log.warning("CheckMode failed: %s", exc)

    if autoselect_mode:
        log.info("Auto SelectMode(%r) on startup", autoselect_mode)
        try:
            code, _ = _msc.SelectMode(autoselect_mode)
            log.info("SelectMode -> code=%s, sleeping 3s for service to come up", code)
            time.sleep(3.0)
            code2, data2 = _msc.CheckMode()
            log.info("After select, CheckMode: code=%s data=%s", code2, data2)
        except Exception as exc:  # noqa: BLE001
            log.warning("SelectMode failed: %s", exc)

    log.info("LocoClient.Init() ...")
    _loco = LocoClient()
    _loco.SetTimeout(10.0)
    _loco.Init()

    log.info("G1ArmActionClient.Init() ...")
    _arm = G1ArmActionClient()
    _arm.SetTimeout(10.0)
    _arm.Init()

    log.info("AudioClient.Init() ...")
    global _audio
    _audio = AudioClient()
    _audio.SetTimeout(10.0)
    _audio.Init()
    try:
        code, data = _audio.GetVolume()
        log.info("Audio volume: code=%s data=%s", code, data)
    except Exception as exc:  # noqa: BLE001
        log.warning("GetVolume failed: %s", exc)

    log.info("All clients ready.")


def tts_speak(text: str) -> int:
    """让 G1 机载 TTS 说一段话。返回 SDK code（0=成功）。

    绕开官方 SDK ``self.tts_index += self.tts_index`` 的 ``*=`` bug：
    每次调用前显式写入一个唯一递增 index，避免机载服务按 index 去重把
    请求丢掉（那是为什么 example 里那句 "大家好" 不响的根因）。
    """
    if not text or _audio is None:
        return -1
    with _tts_lock:
        try:
            _audio.tts_index = int(time.time() * 1000) & 0x7FFFFFFF
            code = _audio.TtsMaker(text, 0)
            log.info("TTS -> code=%s  text=%r", code, text)
            return int(code) if code is not None else 0
        except Exception as exc:  # noqa: BLE001
            log.warning("TtsMaker failed: %s", exc)
            return -1


def load_skills() -> None:
    global _skills
    with open(_skills_path, "r", encoding="utf-8") as f:
        _skills = json.load(f)
    log.info("skills.json loaded: %d skills", len(_skills.get("skills", {})))


# ---------------------------------------------------------------------------
# 动作执行
# ---------------------------------------------------------------------------

def _hint_for_code(code: int) -> str:
    """把 SDK code 翻译成 human-readable 提示。code==0 才是成功。"""
    if code == 0:
        return "ok"
    common = {
        3102: "API 不存在或版本不匹配",
        3203: "RPC 超时，机载 motion_control 服务可能没起",
        7404: (
            "机载 motion control 服务未挂载（mode 被 release 了），高层 RPC 无法生效。"
            " 处置：POST /mode {\"name\":\"ai\"} 把它挂回来，等 3s，再 /fsm 看 fsm_id 是否回到 500"
        ),
        7405: "参数越界",
    }
    base = common.get(code, "SDK 返回非零，请查机载日志")
    return f"code={code} ({base})"


def _query_mode() -> dict[str, Any]:
    """返回 motion mode 的当前状态。"""
    if _msc is None:
        return {"available": False}
    try:
        code, data = _msc.CheckMode()
        return {"available": True, "code": code, "data": data}
    except Exception as exc:  # noqa: BLE001
        return {"available": True, "error": str(exc)}


def _exec_loco(skill: dict[str, Any]) -> dict[str, Any]:
    """LocoClient 路径：严格按 g1_loco_client_example.py 的写法。

    特殊分支：
      - two_stage_shake=true：ShakeHand 必须连续两段（伸手 -> 收手）
      - pre_damp=true       ：站起类动作前先 Damp
      - move_duration_sec   ：Move 类动作用"连续速度 + hold + StopMove"替代
                              默认 1s 固定 duration，避免 0.4rad/s×1s=23° 转不明显
      - post_stop_move=true ：Move 后补一次 StopMove（老参数，保留兼容）
    """
    method = skill["method"]
    args = skill.get("args", []) or []
    codes: list[tuple[str, int]] = []

    if skill.get("pre_damp"):
        log.info("pre_damp -> Damp()")
        codes.append(("Damp", _loco.Damp() or 0))
        time.sleep(0.5)

    if skill.get("two_stage_shake"):
        interval = float(skill.get("stage_interval_sec", 3.0))
        log.info("ShakeHand stage 1")
        codes.append(("ShakeHand@1", _loco.ShakeHand() or 0))
        time.sleep(interval)
        log.info("ShakeHand stage 2")
        codes.append(("ShakeHand@2", _loco.ShakeHand() or 0))
        return _wrap_codes("ShakeHand", codes)

    # Move 类的时间控制：用 continous_move=True 拉长速度持续时间，
    # 然后手动 sleep + StopMove。比 Move() 默认 duration=1s 更灵活。
    if method == "Move" and "move_duration_sec" in skill and len(args) >= 3:
        vx, vy, vyaw = float(args[0]), float(args[1]), float(args[2])
        hold = float(skill["move_duration_sec"])
        log.info("Move continous vx=%.2f vy=%.2f vyaw=%.2f hold=%.1fs",
                 vx, vy, vyaw, hold)
        codes.append(("Move", _loco.Move(vx, vy, vyaw, True) or 0))
        time.sleep(hold)
        codes.append(("StopMove", _loco.StopMove() or 0))
        return _wrap_codes(f"Move+hold{hold}", codes)

    if not hasattr(_loco, method):
        return {"status": "error", "message": f"LocoClient has no method '{method}'"}
    log.info("LocoClient.%s%s", method, tuple(args))
    code = getattr(_loco, method)(*args) or 0
    codes.append((method, code))

    if skill.get("post_stop_move"):
        time.sleep(1.0)
        log.info("StopMove()")
        codes.append(("StopMove", _loco.StopMove() or 0))

    return _wrap_codes(method, codes)


def _exec_arm(skill: dict[str, Any]) -> dict[str, Any]:
    """G1ArmActionClient 路径：用官方 action_map 的字符串名换 id。"""
    name = skill["action"]
    if name not in ARM_ACTION_MAP:
        return {
            "status": "error",
            "message": f"unknown arm action '{name}', available: {list(ARM_ACTION_MAP)}",
        }
    aid = ARM_ACTION_MAP[name]
    codes: list[tuple[str, int]] = []
    log.info("ArmAction.ExecuteAction(%s -> id=%d)", name, aid)
    codes.append((f"{name}#{aid}", _arm.ExecuteAction(aid) or 0))

    hold = float(skill.get("hold_sec", 0.0))
    if hold > 0:
        time.sleep(hold)

    if skill.get("auto_release", False) and name != "release arm":
        rid = ARM_ACTION_MAP["release arm"]
        log.info("ArmAction auto-release -> id=%d", rid)
        codes.append((f"release arm#{rid}", _arm.ExecuteAction(rid) or 0))

    res = _wrap_codes(name, codes)
    res["action"] = name
    res["id"] = aid
    return res


def _wrap_codes(label: str, codes: list[tuple[str, int]]) -> dict[str, Any]:
    """根据所有 SDK 调用的返回 code 综合判定 status。任一非零即 failed。"""
    bad = [(n, c) for n, c in codes if c != 0]
    if not bad:
        return {"status": "ok", "method": label, "codes": codes}
    n, c = bad[0]
    return {
        "status": "failed",
        "method": label,
        "codes": codes,
        "first_error": {"step": n, "code": c, "hint": _hint_for_code(c)},
    }


def _estimate_tts_sec(text: str) -> float:
    """机载中文 TTS 播放时长估算：~0.22s/字 + 0.5s 服务响应/落音延迟。

    这个常数是实测 G1 zh-CN TTS 的经验值：
      - 10 字 ≈ 2.7s
      - 20 字 ≈ 4.9s
    保守一点总是好，宁可多留 100ms 等尾音。
    """
    if not text:
        return 0.0
    return len(text) * 0.22 + 0.5


def _estimate_arm_action_inflight_sec(sub_skill: dict[str, Any]) -> float:
    """arm_action 的 _exec_arm 调用过程中已经自己消耗掉的时间。

    `_exec_arm` 内部顺序是：
      ExecuteAction(aid)   # 立即返回
      sleep(hold_sec)      # ← 这段期间动作正在机体上执行
      if auto_release: ExecuteAction(99)  # release arm，大约再 0.8s

    这个函数返回 `_exec_arm` 从入到出、我们**已经花过**的秒数；
    用来估算"TTS 还剩多久说完"的时候要扣掉已经覆盖的部分。
    """
    hold = float(sub_skill.get("hold_sec", 0.0))
    if sub_skill.get("auto_release"):
        hold += 0.8
    return hold


def _exec_macro(
    skill: dict[str, Any],
    skill_name: str,
    step_replies: Optional[list[str]] = None,
) -> dict[str, Any]:
    """macro 调度：按 ``sequence`` 顺序依次执行已有原子 skill。

    官方 SDK 没有 G1 Dance / Kungfu API（LocoClient 只有 WaveHand/ShakeHand，
    G1ArmActionClient 也只到 shake hand 为止），所以"跳舞 / 功夫"这类表演
    一律用 macro 形式，把已经验证过的原子动作串成套路。

    sequence item: {"skill": "<atomic_skill_name>", "min_after_sec": 0.3}
      - skill 必须指向 skills.json 里另一个 client=loco/arm_action 的技能
      - min_after_sec 是"本步完成后到下步启动"的**最小**间隔；实际等待
        = max(min_after_sec, 本步 TTS 剩余未播完的时间)
      - 不允许 macro 嵌套 macro（深度只有 1 层，避免循环和死锁）
      - 上一个动作非 ok 就中止剩余步骤（避免 half-done 套路）

    分段 TTS（step_replies）：
      - 长度可以小于 sequence 长度，后面的步骤就没台词
      - 每段在**对应动作下发瞬间**入队播放，尽量让动作和台词同步开始
      - 等待策略：TTS 估算 0.22s/字 + 0.5s 延迟；_exec_arm 已消耗 hold_sec
        + release arm ≈ 0.8s；差额补 sleep 保证 TTS 播完再进下一步

    设计选择：不混用 loco + arm_action。LocoClient.WaveHand 等会占用机载
    ai_sport 全身通道，紧跟 arm_action 必 3104。所以 macro 的 sequence
    推荐只放 arm_action（skills.json 里的 dance/kungfu 都遵循这点）。
    """
    sequence = skill.get("sequence") or []
    if not sequence:
        return {"status": "error",
                "message": f"macro '{skill_name}' has no sequence"}

    atomic_skills = _skills.get("skills", {})
    sub_results: list[dict[str, Any]] = []
    step_replies = step_replies or []

    for i, step in enumerate(sequence):
        sub_name = step.get("skill")
        if not sub_name:
            sub_results.append({"step": i, "status": "error",
                                "message": "step missing 'skill'"})
            break
        sub_skill = atomic_skills.get(sub_name)
        if sub_skill is None:
            sub_results.append({"step": i, "sub_skill": sub_name,
                                "status": "error",
                                "message": f"unknown sub-skill '{sub_name}'"})
            break
        sub_client = sub_skill.get("client", "loco")

        # 本步的台词（LLM 生成），先异步入队，让机载 TTS 尽早开口
        line = step_replies[i] if i < len(step_replies) else None
        if line:
            tts_speak(line)

        log.info("macro[%s] step %d/%d -> %s (%s)  line=%r",
                 skill_name, i + 1, len(sequence), sub_name, sub_client, line)
        if sub_client == "loco":
            r = _exec_loco(sub_skill)
        elif sub_client == "arm_action":
            r = _exec_arm(sub_skill)
        elif sub_client == "macro":
            r = {"status": "error",
                 "message": "macro cannot nest another macro"}
        else:
            r = {"status": "error",
                 "message": f"unknown client '{sub_client}' in sub-skill"}
        r["step"] = i
        r["sub_skill"] = sub_name
        r["client"] = sub_client
        r["reply"] = line
        sub_results.append(r)

        if r.get("status") not in ("ok", "done"):
            log.warning("macro[%s] step %d failed, abort remaining %d steps",
                        skill_name, i + 1, len(sequence) - i - 1)
            break

        # 下一步前的等待：取 min_after_sec 和 "TTS 还剩多久" 的较大值
        min_after = float(step.get("min_after_sec", 0.0))
        wait_sec = min_after
        if line and sub_client == "arm_action":
            tts_total = _estimate_tts_sec(line)
            in_flight = _estimate_arm_action_inflight_sec(sub_skill)
            tts_remaining = max(0.0, tts_total - in_flight)
            wait_sec = max(wait_sec, tts_remaining)
        if wait_sec > 0 and i < len(sequence) - 1:
            log.info("macro[%s] wait %.2fs before next step", skill_name, wait_sec)
            time.sleep(wait_sec)

    all_ok = sub_results and all(
        s.get("status") in ("ok", "done") for s in sub_results
    )
    return {
        "status": "ok" if all_ok else "failed",
        "method": skill_name,
        "macro": True,
        "steps_total": len(sequence),
        "steps_done": len(sub_results),
        "sequence_results": sub_results,
    }


def execute_skill(
    skill_name: str,
    step_replies: Optional[list[str]] = None,
) -> dict[str, Any]:
    skills = _skills.get("skills", {})
    if skill_name not in skills:
        return {"status": "error", "message": f"unknown skill '{skill_name}'"}
    skill = skills[skill_name]
    client = skill.get("client", "loco")

    with _action_lock:
        try:
            if client == "loco":
                result = _exec_loco(skill)
            elif client == "arm_action":
                result = _exec_arm(skill)
            elif client == "macro":
                result = _exec_macro(skill, skill_name, step_replies=step_replies)
            else:
                return {"status": "error", "message": f"unknown client '{client}'"}
            result["skill"] = skill_name
            result["client"] = client
            return result
        except Exception as exc:  # noqa: BLE001
            log.exception("execute_skill failed: %s", exc)
            return {"status": "failed", "skill": skill_name, "error": str(exc)}


# ---------------------------------------------------------------------------
# HTTP 路由
# ---------------------------------------------------------------------------

@app.route("/health", methods=["GET"])
def health():
    fsm = _query_fsm_id()
    mode = _query_mode()
    mode_name = None
    if isinstance(mode.get("data"), dict):
        mode_name = mode["data"].get("name") or None
    # FSM 可用集合：500=静态主控/平衡；801=AI locomotion（遥控/gait）。
    # 两者都已"站稳可接受高层指令"，但 801 下个别 arm_action 可能被拒。
    usable_fsms = {500, 801}
    return jsonify(
        {
            "status": "ok",
            "interface": _iface,
            "loco_initialized": _loco is not None,
            "arm_initialized": _arm is not None,
            "msc_initialized": _msc is not None,
            "audio_initialized": _audio is not None,
            "allow_unsafe": _global_allow_unsafe,
            "skills_loaded": len(_skills.get("skills", {})),
            "fsm_id": fsm,
            "main_control": fsm == 500,
            "fsm_usable": fsm in usable_fsms,
            "motion_mode": mode_name,
            "motion_mode_active": bool(mode_name),
            "motion_mode_raw": mode,
        }
    )


@app.route("/mode", methods=["GET"])
def get_mode():
    return jsonify(_query_mode())


@app.route("/mode", methods=["POST"])
def set_mode():
    """选择/切换机载 motion control 服务模式。

    body: {"name": "ai"}      # ai / normal / advanced / ai-w
    body: {"release": true}   # 释放，回到 lowcmd 工作流
    """
    if _msc is None:
        return jsonify({"status": "error", "message": "MSC not initialized"}), 500
    data = request.get_json(silent=True) or {}
    with _action_lock:
        try:
            if data.get("release"):
                code, _ = _msc.ReleaseMode()
                time.sleep(1.0)
                return jsonify({"status": "ok", "op": "release", "code": code,
                                "current": _query_mode()})
            name = (data.get("name") or "ai").strip()
            code, _ = _msc.SelectMode(name)
            time.sleep(3.0)  # 等机载服务挂起来
            return jsonify({"status": "ok", "op": "select", "name": name, "code": code,
                            "current": _query_mode(), "fsm_id": _query_fsm_id()})
        except Exception as exc:  # noqa: BLE001
            log.exception("set_mode failed")
            return jsonify({"status": "failed", "error": str(exc)}), 500


def _query_fsm_id() -> Optional[int]:
    """直接走底层 _Call 拿当前 FSM_ID（LocoClient 没暴露高层方法）。"""
    if _loco is None:
        return None
    try:
        from unitree_sdk2py.g1.loco.g1_loco_api import (
            ROBOT_API_ID_LOCO_GET_FSM_ID,
        )
        code, data = _loco._Call(ROBOT_API_ID_LOCO_GET_FSM_ID, "{}")
        if code != 0 or not data:
            return None
        return int(json.loads(data).get("data"))
    except Exception:
        return None


@app.route("/fsm", methods=["GET"])
def fsm():
    """诊断：返回当前 FSM ID（500=主控/平衡 ; 1=Damp ; 0=ZeroTorque ; 706=Squat ; ...）。"""
    return jsonify({"fsm_id": _query_fsm_id()})


@app.route("/skills", methods=["GET"])
def list_skills():
    """返回 skills.json 的全部技能元信息（去掉私有 _meta）。"""
    return jsonify({k: v for k, v in _skills.items() if not k.startswith("_")})


@app.route("/actions/loco", methods=["GET"])
def list_loco():
    """LocoClient 提供的全部 public 方法（参考官方示例可用 id 列表）。"""
    methods = sorted(m for m in dir(LocoClient) if not m.startswith("_"))
    return jsonify({"methods": methods})


@app.route("/actions/arm", methods=["GET"])
def list_arm():
    """G1ArmActionClient 官方 action_map（与 g1_arm_action_example.py 一致）。"""
    return jsonify({"action_map": ARM_ACTION_MAP})


@app.route("/execute", methods=["POST"])
def execute():
    data = request.get_json(silent=True) or {}
    skill_name = data.get("skill") or data.get("skill_name")
    reply = (data.get("reply") or "").strip()
    speak_flag = bool(data.get("speak", True))  # 默认让 G1 说 reply
    # macro 专用：每一步的对应台词。长度 <= sequence 长度；空串/None 表示该步不说话
    step_replies_raw = data.get("step_replies")
    step_replies: Optional[list[str]] = None
    if isinstance(step_replies_raw, list):
        step_replies = [str(x or "").strip() for x in step_replies_raw]
    # 全局启动开关 or 单请求 override，任一满足即放行
    allow_unsafe = _global_allow_unsafe or bool(data.get("allow_unsafe", False))

    if not skill_name and not reply:
        return jsonify({"status": "error", "message": "missing 'skill' or 'reply'"}), 400

    # 安全闸门：voice_safe=false 的技能默认被拒执行，只说话（避免 ASR 错误
    # 把机器人送回 Damp/Squat 之类会丢主控状态）。允许手动 curl 时通过
    # allow_unsafe=true 强制执行。
    blocked = False
    blocked_reason = None
    sk_meta: Optional[dict[str, Any]] = None
    if skill_name:
        sk_meta = _skills.get("skills", {}).get(skill_name)
        if sk_meta is None:
            return jsonify({"status": "error",
                            "message": f"unknown skill '{skill_name}'"}), 400
        if sk_meta.get("voice_safe", True) is False and not allow_unsafe:
            blocked = True
            blocked_reason = (
                f"skill '{skill_name}' is marked voice_safe=false "
                f"(would change FSM / lose main-control). "
                f"Pass allow_unsafe=true to override."
            )
            log.warning(blocked_reason)

    # macro + step_replies 时：**不要**在这里把整段 reply 提前播，否则会和
    # step_replies[0] 叠在一起。只有非 macro 或没 step_replies 时，顶层 reply
    # 才作为开场白播。
    is_macro_with_steps = (
        not blocked
        and sk_meta is not None
        and sk_meta.get("client") == "macro"
        and step_replies
    )

    tts_code = None
    spoken_text = reply
    if blocked and not spoken_text:
        spoken_text = "这个动作我得先确认一下再做。"
    if speak_flag and spoken_text and not is_macro_with_steps:
        tts_code = tts_speak(spoken_text)

    # skill 不给 或 被安全闸门拦住 → 只说话不做动作
    if not skill_name or blocked:
        return jsonify({
            "status": "ok",
            "mode": "blocked" if blocked else "chat_only",
            "skill": skill_name,
            "blocked_reason": blocked_reason,
            "reply": spoken_text,
            "tts_code": tts_code,
        }), 200

    # step_replies 只在 macro 路径下生效；非 macro 的 skill 即使传了也忽略
    pass_step_replies = step_replies if sk_meta.get("client") == "macro" else None
    result = execute_skill(skill_name, step_replies=pass_step_replies)
    result["reply"] = reply or None
    result["tts_code"] = tts_code
    if is_macro_with_steps:
        result["step_replies"] = step_replies
    if result.get("status") not in ("ok", "done"):
        return jsonify(result), 500
    return jsonify(result), 200


@app.route("/speak", methods=["POST"])
def speak_only():
    """纯 TTS：只让 G1 说一段话，不做动作。

    body: {"text": "大家好！"}
    """
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"status": "error", "message": "missing 'text'"}), 400
    code = tts_speak(text)
    return jsonify({"status": "ok" if code == 0 else "failed",
                    "code": code, "text": text})


@app.route("/volume", methods=["GET"])
def get_volume():
    """返回机载 TTS 当前音量（0~100）。"""
    if _audio is None:
        return jsonify({"status": "error", "message": "audio not initialized"}), 500
    try:
        code, data = _audio.GetVolume()
        return jsonify({"status": "ok", "code": code, "data": data})
    except Exception as exc:  # noqa: BLE001
        return jsonify({"status": "failed", "error": str(exc)}), 500


@app.route("/volume", methods=["POST"])
def set_volume():
    """设置机载 TTS 音量（0~100）。body: {"volume": 90}"""
    if _audio is None:
        return jsonify({"status": "error", "message": "audio not initialized"}), 500
    data = request.get_json(silent=True) or {}
    try:
        vol = int(data.get("volume"))
    except (TypeError, ValueError):
        return jsonify({"status": "error", "message": "'volume' must be int 0-100"}), 400
    vol = max(0, min(100, vol))
    try:
        code = _audio.SetVolume(vol)
        log.info("SetVolume(%d) -> code=%s", vol, code)
        _, cur = _audio.GetVolume()
        return jsonify({"status": "ok", "code": code, "volume": vol, "current": cur})
    except Exception as exc:  # noqa: BLE001
        return jsonify({"status": "failed", "error": str(exc)}), 500


@app.route("/raw/loco", methods=["POST"])
def raw_loco():
    """直接调用任意 LocoClient 方法，用于调试。

    body: {"method": "Move", "args": [0.3, 0, 0]}
    """
    data = request.get_json(silent=True) or {}
    method = data.get("method")
    args = data.get("args", []) or []
    if not method or not hasattr(_loco, method):
        return jsonify({"status": "error", "message": f"bad method '{method}'"}), 400
    with _action_lock:
        try:
            code = getattr(_loco, method)(*args)
            return jsonify({"status": "ok", "method": method, "code": code})
        except Exception as exc:  # noqa: BLE001
            log.exception("raw_loco failed")
            return jsonify({"status": "failed", "error": str(exc)}), 500


@app.route("/raw/arm", methods=["POST"])
def raw_arm():
    """直接执行 G1ArmActionClient 动作。

    body: {"action": "hug", "hold_sec": 2.0, "auto_release": true}
    """
    data = request.get_json(silent=True) or {}
    name = data.get("action")
    if name not in ARM_ACTION_MAP:
        return jsonify(
            {"status": "error", "message": f"unknown action '{name}'"}
        ), 400
    aid = ARM_ACTION_MAP[name]
    hold = float(data.get("hold_sec", 0.0))
    auto_rel = bool(data.get("auto_release", False))
    with _action_lock:
        try:
            code = _arm.ExecuteAction(aid)
            if hold > 0:
                time.sleep(hold)
            if auto_rel and name != "release arm":
                _arm.ExecuteAction(ARM_ACTION_MAP["release arm"])
            return jsonify({"status": "ok", "action": name, "id": aid, "code": code})
        except Exception as exc:  # noqa: BLE001
            log.exception("raw_arm failed")
            return jsonify({"status": "failed", "error": str(exc)}), 500


@app.route("/stop", methods=["POST"])
def stop():
    """急停：StopMove + Damp + 释放手臂。"""
    with _action_lock:
        try:
            _loco.StopMove()
            _loco.Damp()
            _arm.ExecuteAction(ARM_ACTION_MAP["release arm"])
            return jsonify({"status": "ok"})
        except Exception as exc:  # noqa: BLE001
            return jsonify({"status": "failed", "error": str(exc)}), 500


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--iface", default="enP8p1s0", help="DDS 网卡名 (G1 实测 enP8p1s0)")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument(
        "--skills",
        default=str(Path(__file__).with_name("skills.json")),
        help="skills.json 路径",
    )
    p.add_argument(
        "--auto-mode",
        default=None,
        choices=["ai", "normal", "advanced", "ai-w"],
        help="启动时自动 SelectMode 把机载 motion control 挂上 "
             "(常用: ai = 默认整机控制，normal = 不含 AI 行为)",
    )
    p.add_argument(
        "--volume",
        type=int,
        default=None,
        help="启动时把 G1 机载 TTS 音量设到这个值（0~100）。"
             "不传则保持当前值（默认 85）。常用：95 外放响，50 室内。",
    )
    p.add_argument(
        "--allow-unsafe",
        action="store_true",
        default=os.getenv("G1_ALLOW_UNSAFE", "").strip() in {"1", "true", "yes"},
        help="全局放开 voice_safe=false 的技能（damp/squat/walk 等）。"
             "仅在周围空旷、有人值守、脚踩地等安全条件下开。"
             "也可用环境变量 G1_ALLOW_UNSAFE=1 开启。",
    )
    return p.parse_args()


def main():
    global _skills_path, _global_allow_unsafe
    args = parse_args()
    _skills_path = Path(args.skills)
    _global_allow_unsafe = args.allow_unsafe
    if _global_allow_unsafe:
        log.warning("!! GLOBAL allow_unsafe=TRUE: voice channel can trigger "
                    "damp/squat/walk etc. Ensure physical safety. !!")
    load_skills()
    init_clients(args.iface, autoselect_mode=args.auto_mode)
    if args.volume is not None and _audio is not None:
        vol = max(0, min(100, args.volume))
        try:
            code = _audio.SetVolume(vol)
            log.info("Startup SetVolume(%d) -> code=%s", vol, code)
        except Exception as exc:  # noqa: BLE001
            log.warning("SetVolume failed: %s", exc)
    log.info("Serving on %s:%d", args.host, args.port)
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
