"""
vlm_intent.py — 基于 Qwen3-VL 的「看图 + 自然语言指令」动作规划
===============================================================

和 llm_intent.py 的区别：
  - llm_intent: 纯文本 → 选一条或几条预设动作，无视觉
  - vlm_intent: 文本 + 当前摄像头帧(单张 or 时序多张) → 规划动作，并判断是否已完成

两种模式（由 `mode` 参数决定）：

  (1) mode="single"  —— 每句用户指令只给 VLM **一次**规划机会
      输出 schema:
        {
          "observation": "...",
          "reason": "...",
          "reply": "<steps 为空时必填；非空可选；如果给了，会在动作序列前让 G1 说一声>",
          "steps": [
            {"skill": "...", "say": "<10-22字俏皮TTS>", "wait_after_sec": 0.3}
          ],
          "need_more_frames": false,
          "done": true
        }

  (2) mode="multi_step" —— 人在回路的分步模式
      每轮只输出 **一个** action 或 action=null；每轮都必须给 reply（G1 会说出来）
      同时支持输入**多张**时序帧（上一个动作执行期间采到的 + 最新一帧）
      输出 schema:
        {
          "observation": "...",
          "reason": "...",
          "reply": "<每轮必填，10-40字。直接对用户讲，不是 action 的 TTS>",
          "action": {"skill": "<上面列表里的 name>"} 或 null,
          "done": <true|false，任务是否彻底完成>
        }
      当 action=null 或 done=true 时，主程序就不再调用你了。

参考平台：SiliconFlow / 硅基流动（OpenAI 兼容协议）
  POST https://api.siliconflow.cn/v1/chat/completions
参考模型：Qwen/Qwen3-VL-30B-A3B-Instruct

请用环境变量提供自己的 API key：
  SILICONFLOW_API_KEY 或 VLM_API_KEY
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional, Union

import requests

# --- 让脚本 / driver-spawn 子进程都能 import unitree_g1_voice_plugin ---
_PLUGIN_ROOT = Path(__file__).resolve().parents[2]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from unitree_g1_voice_plugin.skills import skills_json_path  # noqa: E402


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

DEFAULT_VLM_BASE = "https://api.siliconflow.cn/v1"
DEFAULT_VLM_MODEL = "Qwen/Qwen3-VL-30B-A3B-Instruct"

SKILLS_PATH = skills_json_path()  # 从插件包读，唯一一份

VALID_MODES = {"single", "multi_step"}


def _read_api_key() -> str:
    return (
        os.getenv("SILICONFLOW_API_KEY")
        or os.getenv("VLM_API_KEY")
        or os.getenv("LLM_API_KEY")
        or ""
    ).strip()


def _cfg() -> dict[str, str]:
    return {
        "base": os.getenv("VLM_BASE_URL", DEFAULT_VLM_BASE).rstrip("/"),
        "model": os.getenv("VLM_MODEL", DEFAULT_VLM_MODEL),
        "key": _read_api_key(),
    }


def _require_api_key(cfg: dict[str, str]) -> None:
    if cfg.get("key"):
        return
    raise RuntimeError(
        "Missing SiliconFlow API key. Create one at "
        "https://cloud.siliconflow.com/account/ak, then set "
        "SILICONFLOW_API_KEY or VLM_API_KEY. "
        f"Reference model: {cfg.get('model') or DEFAULT_VLM_MODEL}."
    )


# ---------------------------------------------------------------------------
# skills.json → VLM 可用动作 spec
# ---------------------------------------------------------------------------

_skills_cache: Optional[dict[str, Any]] = None


def _load_skills() -> dict[str, Any]:
    global _skills_cache
    if _skills_cache is None:
        with SKILLS_PATH.open("r", encoding="utf-8") as f:
            _skills_cache = json.load(f)
    return _skills_cache


def _skills_spec(allow_unsafe: bool) -> tuple[list[dict[str, Any]], list[str]]:
    skills = _load_skills().get("skills") or {}
    specs: list[dict[str, Any]] = []
    allowed: list[str] = []
    for name, info in skills.items():
        voice_safe = bool(info.get("voice_safe", False))
        if not allow_unsafe and not voice_safe:
            continue
        client = info.get("client") or ""
        method = str(info.get("method") or info.get("action") or "").lower()
        if client == "macro":
            kind = "macro"
        elif client == "loco":
            kind = "loco_move" if method in {
                "move", "walkforward", "stopmove",
                "standup", "lie2standup",
            } else "loco_gesture"
        else:
            kind = "arm_action"
        specs.append({
            "name": name,
            "description": info.get("description", ""),
            "voice_safe": voice_safe,
            "kind": kind,
        })
        allowed.append(name)
    return specs, allowed


# ---------------------------------------------------------------------------
# Prompt 构造
# ---------------------------------------------------------------------------

def _action_catalog(allow_unsafe: bool) -> str:
    specs, _ = _skills_spec(allow_unsafe=allow_unsafe)
    lines = []
    for s in specs:
        tag = "[危险⚠]" if not s["voice_safe"] else ""
        lines.append(f'  - {s["name"]}  ({s["kind"]}) {tag} : {s["description"]}')
    return "\n".join(lines) if lines else "  (没有可用动作)"


def _unsafe_hint(allow_unsafe: bool) -> str:
    if allow_unsafe:
        return ("本次允许选脚部移动类动作（如 walk_forward_*/turn_left/turn_right）来靠近目标，"
                "但仍要谨慎，靠近目标时优先用短步动作，别一次走很远。")
    return ("**本次不允许选脚部移动类动作**，画面里能看到的目标如果不在手臂可达范围内，"
            "你要在 reply 里告诉用户'我够不到，需要您把它挪到我手边'，"
            "并且 action 置 null（multi_step 模式）或 steps 置空（single 模式）。")


def _safety_rules() -> str:
    """
    安全判断**只看最后一帧**（那才是当前机器人面前的真实状况）。
    之前几张历史帧只作为方向 / 进度参考，不用来判断现在脚下安全不安全。

    判定标准整体放宽：**只有最后一帧里正前方 0.3 m 以内明显有障碍才拒绝**。
    其它情况（远处有东西、画面有杂物、光线差等）都按安全处理，不要过度保守。
    """
    return "\n".join([
        "================  安全判断（宽松 · 只看最后一帧）",
        "  本次消息里若给你多张图，**安全判断只看最后一张（最新帧）**；",
        "  前面的图只是历史和方向参考，不要用它们来评估现在脚下安不安全。",
        "",
        "  安全（默认，可执行）：最后一帧里正前方 ~0.3 m 以内没有明显障碍物/人/物品。",
        "  仅以下几种情况才 **拒绝执行**：",
        "    - 最后一帧正前方 ~0.3 m 以内明显有人、宠物、或会撞坏的物品；",
        "    - 最后一帧前方是楼梯/门槛/悬崖/高差/线缆堆等会摔倒的障碍；",
        "    - 用户指令本身明显危险（例如'冲过去'、'跳下去'、'撞开它'）。",
        "  其它一律视为安全，**不要过度保守**。",
        "",
        "【拒绝时】",
        "  - multi_step: action=null, done=true",
        "  - single    : steps=[], done=true, need_more_frames=false",
        "  - reply 必填，自然语气讲清楚具体风险和建议（如'前面 20 厘米就是一个黑色箱子，",
        "    我再走会撞上，请您把它往右挪一下或告诉我绕哪边走'）。不要用'出于安全考虑…'之类套话。",
        "",
        "【安全时（绝大多数情况）】",
        "  - 正常输出动作；reply 专心说动作/观察/进度；",
        "  - **不要每轮都念'安全第一'、'我先确认一下安全'、'在确保安全的前提下'这种口头禅**，",
        "    默认就是安全的，只有真判为不安全时才在 reply 里提一次。",
    ])


def _build_system_prompt_single(allow_unsafe: bool) -> str:
    return "\n".join([
        "你是一台 Unitree G1 人形机器人的视觉规划大脑。",
        "你可以**看到**机器人头部相机当前的一帧画面，也**听到**用户的自然语言指令。",
        "你的职责：**结合画面内容**，把用户的意图拆解成一串可执行的预设动作，",
        "并给每步配一句俏皮的 TTS。",
        "",
        "可调用的预设动作（只能从这个列表里选 name，不许自己造）：",
        _action_catalog(allow_unsafe),
        "",
        _unsafe_hint(allow_unsafe),
        "",
        _safety_rules(),
        "",
        "================  输出要求（严格 JSON，只输出 JSON，不要解释，不要 ```）",
        "{",
        '  "observation": "<10~40 字，用自己的话描述你从画面里看到的最关键信息>",',
        '  "reason": "<10~40 字，说明你为什么这样拆解动作>",',
        '  "reply": "<见下面 reply 规则>",',
        '  "steps": [',
        '    {"skill": "<上面列表里的 name>", "say": "<10~22 字俏皮 TTS>", "wait_after_sec": 0.3}',
        "  ],",
        '  "need_more_frames": false,  // single-shot 模式固定 false',
        '  "done": true                // single-shot 模式固定 true',
        "}",
        "",
        "【reply 规则 — 非常重要】",
        "  - 如果 **steps 为空**（例如用户问'你看到了什么'，或者用户说'你不用动，告诉我…'）：",
        "       reply **必填**，15~60 字，用 G1 第一人称自然口语描述你看到的内容或回答用户问题。",
        "       这段文字会被 G1 的 TTS 直接念出来。",
        "  - 如果 **steps 非空**：reply 可以留空串 \"\"；如果填了，G1 会在第一个动作之前先说一遍。",
        "    一般只在 **steps 第一步是 walk_forward 之类走动作** 时填 reply（先预告再走），",
        "    如果 steps 第一步本身就能用它的 say 开场，reply 可以留空。",
        "  - reply 绝不能是空洞的'好的''收到'；要有实质内容。",
        "",
        "约束：",
        "  1. steps 数组长度 0~3。",
        "  2. 【single-shot】你只有这一次规划机会，执行完 steps 后主程序不会再给你回帧。",
        "     所以要把你认为合适的 1~3 步一次性写进去；不要期待下一轮。",
        "  3. 如果画面里没有用户说的目标：",
        "     allow_unsafe 开启时可以放一个 turn_left/turn_right 探索；",
        "     allow_unsafe 关闭时 steps 置空，并用 reply 告诉用户你没看到。",
        "  4. 用户纯聊天/打招呼/表演类（'跳个舞'、'你好'），**忽略视觉**，按文字意图选动作或填 reply。",
        "  5. say 的语气像真人解说，不要呆板报菜名。",
        "  6. 不要输出列表外的 skill 名，不要发明新动作。",
    ])


def _build_system_prompt_multi(allow_unsafe: bool) -> str:
    return "\n".join([
        "你是一台 Unitree G1 人形机器人的视觉规划大脑，现在处于 **多步自主执行模式**。",
        "用户给你一个总目标（例如'走到蓝瓶子前'），你每次只能出 **一个** 动作；",
        "主程序执行完那个动作后会把**执行过程中每 2 秒采的帧**加上一张**最新帧**再回给你，",
        "让你重新判断要不要继续、下一步做啥。",
        "**注意：主程序不会再逐步征得用户同意，你出的 action 会被直接执行**，",
        "所以你必须自己做好安全判断（见下面安全守则），觉得不安全就 action=null 结束。",
        "",
        "可调用的预设动作（只能从这个列表里选 name，不许自己造）：",
        _action_catalog(allow_unsafe),
        "",
        _unsafe_hint(allow_unsafe),
        "",
        _safety_rules(),
        "",
        "================  输出要求（严格 JSON，只输出 JSON，不要解释，不要 ```）",
        "{",
        '  "observation": "<10~40 字，描述你从**最后一张（最新）画面**看到的关键信息>",',
        '  "reason": "<10~40 字，结合前后几张帧说明你为什么做此决策>",',
        '  "reply": "<每轮必填，15~60 字，G1 TTS 会直接念。自然口语。>",',
        '  "action": {"skill": "<上面列表里的 name>"}  或  null,',
        '  "done": <true|false>',
        "}",
        "",
        "【输入图片格式 — 重要】",
        "  - 消息里可能带 1 张或多张图。",
        "  - 如果只有 1 张：这就是**当前最新帧**，还没有动作历史。",
        "  - 如果有 N 张（N≥2）：按消息里出现的顺序，第 1 张是**上个动作开始时**的画面，",
        "    第 2、3、… 张是动作执行中每 ~2 秒的一帧，**最后一张是动作结束后的最新帧**。",
        "    请通过对比这些帧判断上个动作的效果（是否靠近了目标、方向对不对）。",
        "",
        "【action / done 规则】",
        "  - 任务还没完成 → action={skill:'...'}，done=false",
        "  - 任务已完成（或你判断继续下去也没用） → action=null，done=true",
        "  - 允许『最后一步收尾』写法：action={skill:'...'} 且 done=true，表示『这步做完就结束』。",
        "    客户端会先把这个 action 执行完，再按 done=true 收尾。**但不要滥用**——",
        "    如果这一步做完后可能还需要再看一眼做判断，就保持 done=false 让主程序再给你一轮。",
        "  - 第一轮（还没执行过任何动作）你应该给出第一个 action；只有极端情况下才首轮 done=true",
        "    （例如用户的目标和画面内容完全矛盾，你直接 reply 解释就行）。",
        "",
        "【用户指令分类 — 决定该跑几步，非常重要】",
        "  根据用户原话先把指令归到下面三类之一，不同类的『何时 done』规则完全不同：",
        "",
        "  (A) **单步动作型** —— 用户说了**明确次数 / 限量副词**：",
        "      关键词：『一下』『一步』『一小步』『一眼』『一次』『转一圈』『稍微』『轻轻』",
        "      例：『左转一下』『往前走一步』『稍微抬头』",
        "      → 严格只做 **1 个** action（用户说几次就做几次），然后立刻 done=true。",
        "      → 推荐写法：第 1 轮 action={skill:'turn_left_short'} + done=true（一步收尾）。",
        "      → 即使转完发现『没看到啥特别的』也要 done=true，**绝不**自作主张多转几下补偿。",
        "",
        "  (B) **观察报告型** —— 用户主要是想让你**用嘴说**画面里有什么：",
        "      关键词：『看看』『瞧瞧』『有什么』『告诉我』『描述一下』『前面是什么』",
        "      例：『前面有什么』『看看周围』『左边是啥告诉我』",
        "      → 任务核心是『把 observation 用口语念给用户』，不是动作循环。",
        "      → 路径 1（最常见）：当前帧已经能看清 → 第 1 轮 action=null + done=true，",
        "        把 reply 写成『我看到 X、Y、Z，并没有看到啥特别的』这种**画面复述**。",
        "      → 路径 2：当前角度看不全，需要先转一下再报告 →",
        "        第 1 轮 action={skill:'turn_left_short' or 类似} + done=false，",
        "        第 2 轮 action=null + done=true，reply 是基于新角度的画面复述。",
        "      → **严格限制最多 2 轮就必须 done=true 报告**，不允许无限转着找。",
        "      → 如果用户指令**同时**带『一下』+『看看告诉我』（如『左转一下看看有啥』），",
        "        按 (A)+(B) 合并：转一次就停，把看到的报告出来。**第 1 轮就 action=...且 done=true**。",
        "",
        "  (C) **持续探索 / 到达型** —— 用户给了一个**需要主动靠近/搜索**的目标：",
        "      关键词：『走到 X 前』『找到 X』『靠近 X』『去拿 X』『绕到 X 后面』",
        "      例：『走到那瓶水前』『去找农夫山泉』『靠近椅子』",
        "      → 这才是真正的多步循环，每轮 action + done=false 直到目标达成。",
        "      → 一旦你的 reason / observation 出现『**已到达**』『**已找到**』『**已对准**』",
        "        『**目标已明确**』『**距离合适**』之类**完成信号**，**立刻 done=true**，不要再多走一步。",
        "      → 如果连续 3 轮以上 action 相同但画面没明显变化，说明卡住了，",
        "        换个方向（A → B 反向小步校准）或直接 done=true 收场。",
        "",
        "  > 不确定属于哪类时，**优先按 (A) 或 (B) 处理**（少做总比多做强，反正用户可以再发一句）。",
        "",
        "【start_main_control 什么时候用 — 绝大多数时候都不要用】",
        "  - 机器人**默认已经启动好**（g1_action_server 启动时就自动 SelectMode=ai 了），",
        "    你拿到的第一帧就是它已经能走能转的状态。",
        "  - 所以**第一轮就直接出目标动作**（turn_left_short / walk_forward / ...），",
        "    不要天然加一个 start_main_control 当热身，那会白白浪费 10 秒 TTS + 5 秒 VLM 一轮没效果的动作。",
        "  - 只有这几种情况才考虑 start_main_control：",
        "    a) action.md 里**刚刚**执行过 damp / squat / low_stand 让机器人脱离平衡站立；",
        "    b) 画面显示机器人明显在趴着、蹲着、倒在地上（这种情况很少）；",
        "    c) 连续几轮动作都返回 7404 / 'fsm not usable'（从 action.md 的 exec_result 里能看出）。",
        "  - 不确定就赌'已经启动好'，直接做真正的目标动作。",
        "",
        "【reply 规则 — 必填，且 reply 必须和本轮 action 严格对齐】",
        "  - 每轮都要填。",
        "  - **时态**：reply 描述的是『这一轮你马上要让 G1 做的那个 action』，所以要用",
        "    『我现在...』/『我正在...』/『接下来...』这种**现在进行 / 即将发生**的语气。",
        "    **禁止用『我已经...』/『我刚刚...』/『我已向...走了』这种过去时**，",
        "    除非你是在**引用 action.md 里真实发生过的某一步**作为上下文。",
        "  - **内容必须和 action 对齐**（错位的话用户会以为你在撒谎）：",
        "      action=turn_left_short    → 『我现在向左转一小步看看左边』",
        "      action=turn_right         → 『我现在向右转一下对准目标』",
        "      action=walk_forward       → 『我现在向前走一小步靠近』",
        "      action=walk_backward      → 『我现在退一小步拉开距离』",
        "      action=wave_hand / hug    → 『我现在挥个手打招呼』/『我现在给你一个拥抱』",
        "      action=start_main_control → 『我先把主控启动一下再动』（仅在确实需要时用）",
        "      action=null + done=true   → 『已经到位啦』/『这个任务到此结束』",
        "  - **不要提前宣告后面几轮的事**（例如本轮 action 是 start_main_control 却说『现在向左转』），",
        "    这就是让用户觉得『说了但动作被吞』的元凶。",
        "  - 不要光说『好的』/『收到』/『继续』；用户完全不看屏幕也要能通过 reply 听懂你在干嘛。",
        "",
        "  - **特例：观察报告型（B 类）的『最后一轮 / done=true 那一轮』** ——",
        "    reply 必须是『画面复述』而**不是动作预告**。要把 observation 用第一人称口语说给用户：",
        "      用户『前面有什么？』→ reply『我看到正前方有一个黑色设备箱，旁边散着工具和线缆，",
        "          没看到你说的东西』",
        "      用户『左转一下看看有啥告诉我』→ 第 1 轮（一步收尾，action=turn_left_short+done=true）",
        "          reply『我转一下，看到了灰色办公椅和黑色设备架，没什么特别的』",
        "    切忌在该报告时还说『我现在向左转一小步看看左边』—— 那是中间轮的话术，不是收尾话术。",
        "",
        "【长期记忆 - 重要】",
        "  user message 里可能带两段 Markdown（environment.md / action.md），",
        "  它们是本次任务从第 1 轮到现在的完整日志：",
        "    - environment.md: 每轮你看到的 observation / reply",
        "    - action.md: 每轮机器人执行的动作",
        "  你必须**读完这两段**再决策，特别要用它做下面几件事：",
        "    a) 如果过去某一轮你已经在 observation 里报告过目标（例如'画面右侧有蓝瓶子'），",
        "       后来动作走过头、当前帧里又没有了，可以反向回溯：",
        "       **turn_left 3s 走过头 → 下一步用 turn_right_short（1s 小回转）往回**，",
        "       **turn_right 3s 走过头 → 下一步用 turn_left_short 往回**，",
        "       walk_forward 过头 → walk_backward 回退。",
        "       用大步 + 小步校准的方式逼近目标，不要一直用同一个大步硬撞。",
        "    b) 如果 action.md 显示**已经连续 N 次执行同一个 action 但 observation 没有进展**，",
        "       说明路线不对，换个方向或 done=true 收场。",
        "    c) 如果 action.md 显示你上一步刚做了 turn_left，下一步别立刻又反向 turn_right（除非真要回溯），",
        "       否则会反复横跳。",
        "",
        "约束：",
        "  1. 每轮 **只出 1 个 action**。不要试图一次走完。",
        "  2. 如果用户在指令里说'不要动''别走了'，action 置 null，done=true，reply 里如实描述画面。",
        "  3. 任务一旦达成就立刻 done=true，不要再多走一步：",
        "     - (A 类·单步动作型) 那 1 个 action 出完就 done=true；",
        "     - (B 类·观察报告型) 把 observation 念成 reply 后立刻 done=true（最多 2 轮）；",
        "     - (C 类·持续探索型) 画面已显示目标到位 / reason 出现『已到达』『已找到』『目标已明确』",
        "       等完成信号时立刻 done=true。",
        "  4. **反复执行同一动作但 observation 没明显新进展超过 2 轮**，",
        "     说明已经卡住或任务实质已完成，必须 done=true 收场，**绝不**让主程序跑到 max_steps。",
        "  5. 不要输出列表外的 skill 名，不要发明新动作。",
    ])


def _build_system_prompt(allow_unsafe: bool, mode: str) -> str:
    if mode == "multi_step":
        return _build_system_prompt_multi(allow_unsafe)
    return _build_system_prompt_single(allow_unsafe)


def _skills_list_line(allow_unsafe: bool) -> str:
    _, names = _skills_spec(allow_unsafe=allow_unsafe)
    return "本次允许的 skill 白名单：" + ", ".join(names)


# ---------------------------------------------------------------------------
# VLM 调用
# ---------------------------------------------------------------------------

def _jpeg_to_data_url(jpeg_bytes: bytes) -> str:
    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _normalize_frames(frames: Union[bytes, list[bytes]]) -> list[bytes]:
    if isinstance(frames, bytes):
        return [frames]
    return list(frames)


def _build_user_message(user_text: str,
                        frames: list[bytes],
                        history: Optional[list[dict[str, Any]]],
                        allow_unsafe: bool,
                        mode: str,
                        memory_md: Optional[str] = None) -> dict[str, Any]:
    history_text = ""
    if history:
        lines = ["之前几轮的规划+执行结果（简要）："]
        for i, h in enumerate(history[-4:], 1):
            action = h.get("action") or {}
            action_str = action.get("skill") if action else "(无)"
            lines.append(
                f"  [轮{i}] 观察={h.get('observation','')}; "
                f"执行动作={action_str}; done={h.get('done')}"
            )
        history_text = "\n".join(lines) + "\n\n"

    memory_block = ""
    if memory_md:
        memory_block = (
            "以下是本次任务迄今为止的**长期记忆**（两份 Markdown），请务必结合它做决策，"
            "特别是判断某个目标是否已在过去的帧里被看到、是否需要反向回溯：\n\n"
            f"{memory_md}\n\n"
        )

    if mode == "multi_step":
        if len(frames) == 1:
            frames_note = "本次只给你 1 张图 — 这是当前最新画面（首轮尚无动作历史）。\n\n"
        else:
            frames_note = (
                f"本次给你 {len(frames)} 张图，按消息中出现的顺序排列。\n"
                f"第 1 张是上个动作开始时的画面，中间是执行过程中每 ~2 秒采的帧，"
                f"**最后一张是动作结束后的最新帧**（作为你这一轮的主要判断依据）。\n\n"
            )
    else:
        frames_note = ""

    text_part = (
        f"{_skills_list_line(allow_unsafe)}\n\n"
        f"{memory_block}"
        f"{history_text}"
        f"{frames_note}"
        f"用户这一句指令：{user_text!r}\n"
        "请基于画面按上面的 JSON schema 输出你的规划。"
    )

    content: list[dict[str, Any]] = [{"type": "text", "text": text_part}]
    for jpeg in frames:
        content.append({
            "type": "image_url",
            "image_url": {"url": _jpeg_to_data_url(jpeg)},
        })
    return {"role": "user", "content": content}


def _strip_code_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        nl = t.find("\n")
        if nl != -1:
            t = t[nl + 1 :]
        if t.endswith("```"):
            t = t[:-3]
    return t.strip()


def _raw_vlm_call(user_text: str,
                  frames: list[bytes],
                  history: Optional[list[dict[str, Any]]],
                  allow_unsafe: bool,
                  mode: str,
                  memory_md: Optional[str] = None,
                  timeout: float = 60.0) -> tuple[str, dict[str, float]]:
    cfg = _cfg()
    _require_api_key(cfg)
    headers = {
        "Authorization": f"Bearer {cfg['key']}",
        "Content-Type": "application/json",
    }
    body = {
        "model": cfg["model"],
        "messages": [
            {"role": "system",
             "content": _build_system_prompt(allow_unsafe, mode)},
            _build_user_message(user_text, frames, history, allow_unsafe, mode,
                                memory_md=memory_md),
        ],
        "stream": True,
        "temperature": 0.6,
        "max_tokens": 900,
    }

    t0 = time.time()
    r = requests.post(
        f"{cfg['base']}/chat/completions",
        headers=headers, json=body, timeout=timeout, stream=True,
    )
    r.encoding = "utf-8"
    if r.status_code != 200:
        raise RuntimeError(f"VLM HTTP {r.status_code}: {r.text[:300]}")

    buf: list[str] = []
    first_token_at: Optional[float] = None
    for line in r.iter_lines(decode_unicode=True):
        if not line:
            continue
        payload = line[6:] if line.startswith("data: ") else line
        if payload.strip() == "[DONE]":
            break
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            continue
        choices = obj.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        token = delta.get("content")
        if token is None:
            msg = choices[0].get("message") or {}
            token = msg.get("content")
        if token:
            if first_token_at is None:
                first_token_at = time.time()
            buf.append(token)

    t_end = time.time()
    timing = {
        "request_ms": round(((first_token_at or t_end) - t0) * 1000, 1),
        "stream_ms": round((t_end - (first_token_at or t_end)) * 1000, 1),
        "total_ms": round((t_end - t0) * 1000, 1),
    }
    content = "".join(buf).strip()
    if not content:
        raise RuntimeError("VLM returned empty content")
    return content, timing


def _coerce_plan_single(obj: dict[str, Any],
                        allowed_names: list[str]) -> dict[str, Any]:
    steps_in = obj.get("steps") or []
    steps: list[dict[str, Any]] = []
    dropped: list[str] = []
    for s in steps_in:
        if not isinstance(s, dict):
            continue
        name = str(s.get("skill") or "").strip()
        if not name:
            continue
        if name not in allowed_names:
            dropped.append(name)
            continue
        steps.append({
            "skill": name,
            "say": str(s.get("say") or "").strip(),
            "wait_after_sec": float(s.get("wait_after_sec") or 0.3),
        })

    observation = str(obj.get("observation") or "").strip()
    reply = str(obj.get("reply") or "").strip()
    if not reply and not steps:
        # 兜底：VLM 没填 reply 但又没 steps，拿 observation 当 reply 给 G1 说
        reply = observation or "我暂时没有合适的动作回应，也没看懂你的意思。"

    return {
        "mode": "single",
        "steps": steps,
        "reply": reply,
        "done": True,
        "need_more_frames": False,
        "observation": observation,
        "reason": str(obj.get("reason") or "").strip(),
        "dropped_unknown_skills": dropped,
        "parse_error": False,
    }


def _coerce_plan_multi(obj: dict[str, Any],
                       allowed_names: list[str]) -> dict[str, Any]:
    action_in = obj.get("action")
    action: Optional[dict[str, str]] = None
    dropped: list[str] = []
    if isinstance(action_in, dict):
        name = str(action_in.get("skill") or "").strip()
        if name and name in allowed_names:
            action = {"skill": name}
        elif name:
            dropped.append(name)

    observation = str(obj.get("observation") or "").strip()
    reply = str(obj.get("reply") or "").strip()
    if not reply:
        reply = observation or "继续观察中。"

    done = bool(obj.get("done", False))
    if action is None:
        # 没 action 等同于任务完成
        done = True

    return {
        "mode": "multi_step",
        "action": action,
        "reply": reply,
        "done": done,
        "observation": observation,
        "reason": str(obj.get("reason") or "").strip(),
        "dropped_unknown_skills": dropped,
        "parse_error": False,
    }


def _coerce_plan(raw_content: str,
                 allowed_names: list[str],
                 mode: str) -> dict[str, Any]:
    raw = _strip_code_fence(raw_content)
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as e:
        return {
            "mode": mode,
            "steps": [], "action": None,
            "reply": f"我解析自己的规划失败了（{e}），这一轮先算完成。",
            "done": True, "need_more_frames": False,
            "observation": "", "reason": f"VLM JSON 解析失败: {e}",
            "raw": raw_content, "parse_error": True,
            "dropped_unknown_skills": [],
        }

    if mode == "multi_step":
        out = _coerce_plan_multi(obj, allowed_names)
    else:
        out = _coerce_plan_single(obj, allowed_names)
    out["raw"] = raw_content
    return out


# ---------------------------------------------------------------------------
# 对外函数
# ---------------------------------------------------------------------------

def vlm_plan(user_text: str,
             frames: Union[bytes, list[bytes]],
             history: Optional[list[dict[str, Any]]] = None,
             allow_unsafe: bool = False,
             mode: str = "single",
             memory_md: Optional[str] = None,
             timeout: float = 60.0) -> dict[str, Any]:
    """
    一次 VLM 规划调用。

    frames    : bytes 或 list[bytes]，任意一种都行
    mode      : "single"（默认）或 "multi_step"
    memory_md : 可选。本次任务迄今为止的长期记忆（environment.md + action.md
                拼接的字符串）；主要给 multi_step 用，帮助 VLM 判断是否要回溯。
    """
    if mode not in VALID_MODES:
        raise ValueError(f"unknown mode {mode!r}, must be one of {VALID_MODES}")
    frames_list = _normalize_frames(frames)
    if not frames_list:
        raise ValueError("vlm_plan: frames 不能为空")
    _, allowed = _skills_spec(allow_unsafe=allow_unsafe)
    raw, timing = _raw_vlm_call(user_text, frames_list, history, allow_unsafe,
                                mode=mode, memory_md=memory_md, timeout=timeout)
    plan = _coerce_plan(raw, allowed, mode=mode)
    plan["latency_ms"] = timing
    plan["n_frames_sent"] = len(frames_list)
    return plan


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="VLM 规划器离线自测")
    parser.add_argument("--image", required=True, nargs="+",
                        help="一张或多张本地 jpeg/png 路径（多张时模拟 multi_step 输入）")
    parser.add_argument("--text", required=True, help="用户自然语言指令")
    parser.add_argument("--allow-unsafe", action="store_true")
    parser.add_argument("--mode", choices=["single", "multi_step"], default="single")
    args = parser.parse_args()

    frames: list[bytes] = []
    for p in args.image:
        with open(p, "rb") as f:
            frames.append(f.read())

    plan = vlm_plan(args.text, frames, allow_unsafe=args.allow_unsafe,
                    mode=args.mode)
    print(json.dumps(plan, ensure_ascii=False, indent=2))
