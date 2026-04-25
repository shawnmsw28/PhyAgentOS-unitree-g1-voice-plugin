"""
llm_intent.py
=============

意图识别：所有用户输入统一走 LLM。LLM 必须返回严格 JSON：

    {"skills": [...], "confidence": 0.0-1.0, "reply": "..."}

   - skills 中每一项必须是 skills.json 里存在的 key；纯闲聊/知识问答时为 []
   - reply 是 LLM 即兴生成的自然口语（短则 10 字，聊天可到 60 字）

LLM 通道参考配置：
    platform : SiliconFlow / 硅基流动（OpenAI 兼容协议）
    base url : https://api.siliconflow.cn/v1
    model    : Qwen/Qwen3-30B-A3B-Instruct-2507

请用环境变量提供自己的 API key：
    SILICONFLOW_API_KEY 或 LLM_API_KEY
"""

from __future__ import annotations

import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import requests

# --- 让脚本 / driver-spawn 子进程都能 import unitree_g1_voice_plugin ---
_PLUGIN_ROOT = Path(__file__).resolve().parents[2]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from unitree_g1_voice_plugin.skills import skills_json_path  # noqa: E402

# 记录上一次 match_intent 内部各阶段耗时（供 profiler 抓取）。
# key 示例：
#   source            : 'llm' | 'fallback'
#   llm_request_ms    : 从发 HTTP 到第一个 token 的时间（首 token 延迟）
#   llm_stream_ms     : 从第一个 token 到流结束
#   llm_total_ms      : llm_request_ms + llm_stream_ms
#   llm_tokens        : 收到的非空 chunk 数
#   total_ms          : match_intent 总耗时
LAST_TIMING: dict[str, Any] = {}

SKILLS_PATH = skills_json_path()  # 从插件包读，唯一一份

# -------------------------- 参考 LLM 通道配置 --------------------------

DEFAULT_LLM_BASE = "https://api.siliconflow.cn/v1"
DEFAULT_LLM_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"


def _read_api_key() -> str:
    return (
        os.getenv("SILICONFLOW_API_KEY")
        or os.getenv("LLM_API_KEY")
        or ""
    ).strip()


def _cfg() -> dict[str, str]:
    return {
        "base": os.getenv("LLM_BASE_URL", DEFAULT_LLM_BASE).rstrip("/"),
        "model": os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL),
        "key": _read_api_key(),
    }


def _require_api_key(cfg: dict[str, str]) -> None:
    if cfg.get("key"):
        return
    raise RuntimeError(
        "Missing SiliconFlow API key. Create one at "
        "https://cloud.siliconflow.com/account/ak, then set "
        "SILICONFLOW_API_KEY or LLM_API_KEY. "
        f"Reference model: {cfg.get('model') or DEFAULT_LLM_MODEL}."
    )


# -------------------------- skills.json 缓存 --------------------------


@lru_cache(maxsize=1)
def _load_skills() -> dict[str, Any]:
    with open(SKILLS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# -------------------------- Prompt --------------------------


def _macro_sequences() -> dict[str, list[str]]:
    """读 skills.json，拿出所有 client=macro 的 sequence 子 skill 名列表。"""
    out: dict[str, list[str]] = {}
    skills = _load_skills()["skills"]
    for name, info in skills.items():
        if info.get("client") == "macro":
            seq = info.get("sequence") or []
            out[name] = [step.get("skill", "") for step in seq]
    return out


def _build_system_prompt() -> str:
    skills = _load_skills()["skills"]
    lines: list[str] = [
        "你是一台 Unitree G1 人形机器人，名字就叫 G1。你身体里同时有两个脑子：",
        "  • 动作脑：从动作库里挑一个或多个动作组成执行序列；",
        "  • 聊天脑：用中文跟用户自然对话、回答问题、陪伴闲聊。",
        "",
        "每轮只输出一个 JSON 对象，字段：skills / confidence / reply",
        "（仅当 skills 里包含 macro 技能时再额外输出 step_replies）。",
        "",
        "========== 动作库 ==========",
    ]
    for name, info in skills.items():
        lines.append(f"  - {name} : {info['description']}")

    macros = _macro_sequences()
    if macros:
        lines += [
            "",
            "========== 组合套路（macro，内部已经写死一串子动作）==========",
        ]
        for name, sub_list in macros.items():
            lines.append(
                f"  - {name} 展开 {len(sub_list)} 步：{' → '.join(sub_list)}"
            )

    lines += [
        "",
        "========== 字段约束 ==========",
        "skills（数组）：",
        "  - 数组里每一项必须是动作库里存在的 skill_name。不允许自创、不允许拼错。",
        "  - 单个动作时输出 [\"hug\"]；多个动作按执行顺序排列，如 [\"wave_hand\", \"hug\"]。",
        "  - 用户没有动作意图（纯闲聊/问知识/发牢骚/寒暄）→ skills 必须 []（空数组）。",
        "  - 只有当用户明确说想要某动作、或动作是对话自然延伸（比如'你好'→打招呼）才放进来。",
        "  - 不要编没被要求的动作（比如用户说'讲个故事'，不要配动作，只 reply）。",
        "  - 动作之间如果有先后逻辑，按自然顺序写。例：",
        "    '先挥手再抱抱我' → [\"wave_hand\", \"hug\"]",
        "    '转个圈然后比心' → [\"turn_left\", \"heart\"]",
        "  - 如果用户意图命中 macro（dance / kungfu 之类），skills 只写 macro 本身，",
        "    **不要**把它展开成子动作。例：'跳个舞' → [\"dance\"] 不是 [\"face_wave\", \"heart\", ...]",
        "",
        "confidence:",
        "  - 0.0 ~ 1.0 之间的小数，代表整体匹配把握；skills=[] 时给 0.0 即可。",
        "",
        "reply（G1 喇叭会朗读出来，要适合口语）：",
        "  - 有动作时：短促，8~20 字，像马上要执行的口吻。",
        "    例：'好的，先打个招呼再抱抱你！' / '转个圈给你看！'",
        "  - 纯闲聊/问答时（skills=[]）：允许 15~60 字，正常回答。",
        "    涉及历史 / 诗词 / 科学 / 常识 / 数学 等知识问题，",
        "    用你作为大语言模型的真实知识回答，不要装傻说'这个问题难倒我了'。",
        "    例：'静夜思是唐代诗人李白写的。' / '1 加 1 等于 2 呀。'",
        "  - 包含 macro 技能时：reply 只作为**总开场白**（很短，一两句即可），",
        "    真正的解说在 step_replies 里分步写。",
        "  - 自然、友好、略带活泼，不要加 emoji、不要装深沉、不要机器播报腔。",
        "",
        "step_replies（仅当 skills 里含 macro 时必填）：",
        "  - 字符串数组，长度**严格等于**那个 macro 的步数（见上面'组合套路'）。",
        "  - 每段 10~22 字，风趣、有表演感，内容要**对应该步动作**的名字/语义。",
        "  - 想象这是一段脱口秀+武术表演，每个动作前用一句俏皮话报幕。",
        "  - **每次都要换台词**：同一个 macro 下次再被触发时，措辞、风格、梗要和",
        "    这一次明显不同。下面给的示例只是体现**风格范围**，**不要直接复用**",
        "    示例里的句子。可参考的风格：武侠/说书/相声捧哏/网梗/科幻/自嘲/赛博朋克等，",
        "    随机挑一种，不要每次都同一种。",
        "  - 如果 skills 里有多个 macro（罕见），按顺序把各自的 step_replies 首尾相连。",
        "  - 如果 skills 里只有普通动作、没有 macro，**不要**输出 step_replies。",
        "",
        "========== 输出格式 ==========",
        "只输出一个 JSON，不要 markdown、不要 ```代码块```、不要任何多余文字。",
        "",
        "示例（下面是**风格参考**，不要原样抄台词；每次自己生成新的）：",
        '  {"skills":["hug"],"confidence":0.95,"reply":"来，抱一个！"}',
        '  {"skills":["wave_hand","hug"],"confidence":0.9,"reply":"先打个招呼再抱抱你！"}',
        '  {"skills":["turn_left","heart"],"confidence":0.85,"reply":"转个圈，再给你比个心！"}',
        '  {"skills":[],"confidence":0.0,"reply":"静夜思是唐代诗人李白写的，很小就会背啦。"}',
        '  {"skills":[],"confidence":0.0,"reply":"我暂时没有吃饭这个功能，但可以陪你说说话。"}',
        "  // kungfu 3 步 - 武侠风示例：",
        '  {"skills":["kungfu"],"confidence":0.95,"reply":"那我献丑了！",'
        '"step_replies":["各位看官请了，在下先行抱拳","吃我一记无影手！","承让承让，多谢捧场"]}',
        "  // kungfu 3 步 - 相声风示例（换一种）：",
        '  {"skills":["kungfu"],"confidence":0.95,"reply":"瞧好了您嘞！",'
        '"step_replies":["各位老少爷们儿先拱个手","嗷——光波爆裂！","鞠躬下台，麻烦鼓掌"]}',
        "  // dance 4 步 - 俏皮风示例：",
        '  {"skills":["dance"],"confidence":0.9,"reply":"跳一个！",'
        '"step_replies":["先跟你打个招呼哇","小心心抛给你","再飞个吻，么么哒","给自己鼓个掌收工"]}',
    ]
    return "\n".join(lines)


# -------------------------- LLM 调用 --------------------------


def _build_user_message(user_text: str, memory_md: str = "") -> str:
    """把本轮 user text + 可选的会话记忆拼成 LLM user message 文本。

    memory_md 预期来自 VoiceSessionMemory.read_history()，是一份 Markdown
    的近 N 轮对话日志。为了让 LLM 明白这只是历史上下文，前面套一句说明。
    """
    if not memory_md:
        return user_text
    return (
        "以下是本次语音会话迄今为止的简要记忆，供你做参考（**不是本轮用户的话**）：\n\n"
        f"{memory_md}\n\n"
        f"===== 本轮用户最新这句话 =====\n{user_text}"
    )


def _llm_raw_call(user_text: str, memory_md: str = "",
                  timeout: float = 30.0) -> str:
    """调 LLM，返回 assistant message 的完整字符串内容。

    采用 SSE 流式接口（stream=True），在服务端逐 token 累积拼接。

    memory_md 如果非空，会以"记忆"的形式拼进 user message 的前面，
    让 LLM 能结合上文做更连贯的回复。
    """
    cfg = _cfg()
    _require_api_key(cfg)
    headers = {
        "Authorization": f"Bearer {cfg['key']}",
        "Content-Type": "application/json",
    }
    body = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": _build_system_prompt()},
            {"role": "user",
             "content": _build_user_message(user_text, memory_md=memory_md)},
        ],
        "stream": True,
        "temperature": 0.9,  # 0.5 → 0.9：让 step_replies 措辞每次变化大些，
                             # 避免反复蹦出"激光炮"这种定式；JSON 结构不会崩
        "max_tokens": 700,   # macro + step_replies 时最长能到 500 字 JSON
    }
    t0 = time.time()
    r = requests.post(
        f"{cfg['base']}/chat/completions",
        headers=headers,
        json=body,
        timeout=timeout,
        stream=True,
    )
    r.encoding = "utf-8"
    if r.status_code != 200:
        raise RuntimeError(f"LLM HTTP {r.status_code}: {r.text[:200]}")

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
        token = None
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
    LAST_TIMING["llm_request_ms"] = round(
        ((first_token_at or t_end) - t0) * 1000, 1
    )
    LAST_TIMING["llm_stream_ms"] = round(
        (t_end - (first_token_at or t_end)) * 1000, 1
    )
    LAST_TIMING["llm_total_ms"] = round((t_end - t0) * 1000, 1)
    LAST_TIMING["llm_tokens"] = len(buf)

    content = "".join(buf).strip()
    if not content:
        raise RuntimeError("LLM returned empty content (stream ended without tokens)")
    return content


def _strip_code_fence(text: str) -> str:
    """兜底处理：LLM 有时会用 ```json ... ``` 包一下，剥掉。"""
    t = text.strip()
    if t.startswith("```"):
        # 去掉首行 ```xxx
        nl = t.find("\n")
        if nl != -1:
            t = t[nl + 1 :]
        if t.endswith("```"):
            t = t[: -3]
    return t.strip()


def _llm_match(user_text: str, memory_md: str = "") -> Optional[dict[str, Any]]:
    """返回 {'skills':[...], 'confidence':..., 'reply':..., 'step_replies':[...]}。
    失败返回 None。

    兼容老格式：LLM 若还输出单个 skill 字段，自动打包成数组。
    step_replies 字段仅当技能列表里包含 macro 时才有意义，客户端按此
    分段在每个子动作执行瞬间触发 TTS。

    memory_md: 可选，语音模式的近 N 轮对话日志（Markdown），拼在 user
    message 前面，帮 LLM 做多轮对话时上下文衔接。
    """
    try:
        raw = _llm_raw_call(user_text, memory_md=memory_md)
    except Exception as exc:  # noqa: BLE001
        print(f"[llm_intent] LLM call failed: {exc}", file=sys.stderr)
        return None

    try:
        obj = json.loads(_strip_code_fence(raw))
    except json.JSONDecodeError:
        print(f"[llm_intent] LLM returned non-JSON:\n{raw}", file=sys.stderr)
        return None

    available = _load_skills()["skills"]
    raw_skills = obj.get("skills")
    if raw_skills is None:
        # 兼容老字段 skill（单个或 null）
        s = obj.get("skill")
        raw_skills = [s] if s else []
    if not isinstance(raw_skills, list):
        raw_skills = [raw_skills]

    skills: list[str] = []
    for s in raw_skills:
        if isinstance(s, str) and s in available:
            skills.append(s)
        elif s:
            print(f"[llm_intent] LLM picked unknown skill={s!r} (dropped)",
                  file=sys.stderr)

    raw_step_replies = obj.get("step_replies")
    step_replies: list[str] = []
    if isinstance(raw_step_replies, list):
        step_replies = [str(x or "").strip() for x in raw_step_replies]

    return {
        "skills": skills,
        "confidence": float(obj.get("confidence", 0.0) or 0.0),
        "reply": (obj.get("reply") or "").strip(),
        "step_replies": step_replies,
    }


# -------------------------- 公共出口 --------------------------


def _wrap(skills: list[str], confidence: float, source: str,
          reply: str, step_replies: Optional[list[str]] = None) -> dict[str, Any]:
    # skill（单数）字段保留兼容老代码（voice_client 旧逻辑、可能的调试脚本）
    first = skills[0] if skills else None
    return {
        "skills": skills,
        "skill": first,
        "confidence": confidence,
        "source": source,
        "reply": reply,
        "step_replies": step_replies or [],
        "tts_before": reply,
        "tts_after": None,
    }


def match_intent(user_text: str, memory_md: str = "") -> dict[str, Any]:
    """所有输入统一走 LLM（关键词快路径已移除）。

    memory_md: 可选，语音模式会话记忆（Markdown）。LLM 会把它当作上文
    来看懂"你刚才那个动作"、"接着刚才那件事"之类的指代。
    """
    LAST_TIMING.clear()
    t_all = time.time()

    user_text = (user_text or "").strip()
    if not user_text:
        fb = _load_skills().get("fallback_tts", "我没听清。")
        LAST_TIMING["source"] = "fallback"
        LAST_TIMING["total_ms"] = round((time.time() - t_all) * 1000, 1)
        return _wrap([], 0.0, "fallback", fb)

    llm = _llm_match(user_text, memory_md=memory_md)
    LAST_TIMING["total_ms"] = round((time.time() - t_all) * 1000, 1)
    if llm is not None:
        LAST_TIMING["source"] = "llm"
        reply = llm["reply"] or _load_skills().get("fallback_tts", "")
        step_replies = llm.get("step_replies") or []
        if llm["skills"]:
            return _wrap(llm["skills"], llm["confidence"], "llm", reply,
                         step_replies=step_replies)
        return _wrap([], llm["confidence"], "llm", reply or "我没听懂哦。")

    LAST_TIMING["source"] = "fallback"
    fb = _load_skills().get("fallback_tts", "我没听清。")
    return _wrap([], 0.0, "fallback", fb)


# -------------------------- CLI 测试入口 --------------------------


def _cli_test() -> None:
    """使用:
        python llm_intent.py                 # 跑预置测试集（全部走 LLM）
        python llm_intent.py 抱抱我            # 测单条
    """
    args = sys.argv[1:]
    # 兼容旧用法：这些 flag 保留但不做额外事（当前只有 LLM 模式）
    while args and args[0] in {"--llm", "--all"}:
        args = args[1:]

    if args:
        text = " ".join(args)
        res = match_intent(text)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    # 预置测试集：各种说法都打一遍
    cases = [
        "举手",
        "给我个拥抱",
        "你好呀，跟我打个招呼",
        "鼓个掌好不好",
        "来个爱心",
        "握个手交个朋友",
        "停下别动！",
        "给我击个掌",
        "转身看看我",
        "你叫什么名字",                  # 闲聊 → skill=null
        "老子让你蹲下",                  # 粗口 + 命令 → skill=squat
        "我饿了",                        # 闲聊 → skill=null
        "用你的右手给我比个心",           # 更精确 → right_heart
        "能不能慢慢走过来抱抱我",         # 复合 → 选一个最突出的
    ]

    print("=" * 70)
    print(f"Model     : {_cfg()['model']}")
    print(f"Base URL  : {_cfg()['base']}")
    key = _cfg()["key"]
    print(f"Key       : {'set (...' + key[-8:] + ')' if key else 'missing'}")
    print("Mode      : LLM only")
    print("=" * 70)

    ok = 0
    for i, text in enumerate(cases, 1):
        print(f"\n[{i}/{len(cases)}] >> {text}")
        try:
            res = match_intent(text)
        except Exception as exc:  # noqa: BLE001
            print(f"   ERROR: {exc}")
            continue
        flag = "OK " if res.get("skill") or res.get("reply") else "FAIL"
        ok += 1 if flag == "OK " else 0
        print(f"   [{flag}] source={res['source']:<8} "
              f"skill={str(res.get('skill')):<18} "
              f"conf={res.get('confidence'):.2f}")
        print(f"          reply: {res.get('reply')!r}")

    print(f"\n{'=' * 70}\n{ok}/{len(cases)} cases returned a usable result.")


if __name__ == "__main__":
    _cli_test()
