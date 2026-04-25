"""memory_store.py — 语音模式的"会话级运行期记忆"
==================================================

只包含 ``VoiceSessionMemory``：一份"进程级"对话日志，所有
**成功唤醒**的对话轮都记到同一份 ``conversation.md`` 里，下一轮调 LLM 时
拼进 user message 当上下文，让模型能理解"刚才那个动作再来一遍"之类的指代。

进程退出时自动归档到 ``archive/<ts>/``。

文件布局::

    ./voice_memory/
      current/
        conversation.md    — 所有成功唤醒的 turn
      archive/
        20260424_223010/
          conversation.md
          summary.md       — 起止时间 / turns / 退出原因

典型用法::

    vmem = VoiceSessionMemory(root="./voice_memory")
    vmem.start_session()
    for each 唤醒/识别成功的 turn:
        ctx_md = vmem.read_history()        # 送给 LLM 当上下文
        # ...LLM 出 intent，执行动作...
        vmem.log_turn(user_text=asr_text, intent=intent, exec_results=[...])
    vmem.finalize(reason="exit")

> 这份代码与 runtime/vision_voice/memory_store.py 是分裂的两份姊妹模块。
> 这一份只管语音模式；vision 那份只有 TaskMemory（管 VLM multi_step 每个任务的
> environment.md / action.md）。两边互不引用，独立演进。

PhyAgentOS workspace 旁路（v0.3+）
----------------------------------
构造时若传入 ``workspace=...``，每个 ``log_turn`` 会**额外**追加到
``<workspace>/LESSONS.md``，让 hal_watchdog 上层 planner 能直接读到对话历史。
旁路写入是**纯追加**，不会清空文件；本地 ``conversation.md`` 的归档逻辑保持不变。
"""

from __future__ import annotations

import json
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


class VoiceSessionMemory:
    """语音模式的"进程级记忆"。每个进程 run 只有一个会话。"""

    def __init__(
        self,
        root: str | Path = "./voice_memory",
        workspace: str | Path | None = None,
    ) -> None:
        self.root = Path(root)
        self.cur_dir = self.root / "current"
        self.archive_root = self.root / "archive"
        self.conv_path = self.cur_dir / "conversation.md"
        self._session_started_at: Optional[float] = None
        self._turn_count: int = 0
        self._ws: Optional[Path] = Path(workspace).expanduser() if workspace else None
        self._ws_lessons: Optional[Path] = (
            (self._ws / "LESSONS.md") if self._ws else None
        )

    def _ws_append(self, text: str) -> None:
        """Append plain text to ``<workspace>/LESSONS.md`` if configured."""
        if self._ws_lessons is None:
            return
        try:
            self._ws_lessons.parent.mkdir(parents=True, exist_ok=True)
            with self._ws_lessons.open("a", encoding="utf-8") as f:
                f.write(text)
        except OSError as exc:
            print(f"[memory] workspace LESSONS.md append failed: {exc}")

    # ---------- 控制 ----------

    def start_session(self) -> None:
        self.cur_dir.mkdir(parents=True, exist_ok=True)
        self._session_started_at = time.time()
        self._turn_count = 0
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        header = (
            f"# Voice session log\n\n"
            f"- session_started_at: {ts}\n\n"
            f"这个文件记录语音模式本次进程所有**成功唤醒**（说过唤醒词之后）的对话。\n"
            f"每个 Turn 对应一次 ASR → LLM → G1 执行。最新轮在最下面。\n"
            f"LLM 下一轮决策时会把这份记忆当上下文，所以尽量保持结构化。\n\n"
        )
        self.conv_path.write_text(header, encoding="utf-8")
        self._ws_append(
            f"\n---\n# Voice session started at {ts}\n"
            f"(unitree_g1_voice_plugin / voice_only)\n\n"
        )

    def finalize(self, reason: str = "exit") -> Optional[Path]:
        """把 current/conversation.md 归档到 archive/<ts>/，并清空 current。
        没开过会话就返回 None。
        """
        if self._session_started_at is None:
            return None
        folder = datetime.fromtimestamp(self._session_started_at).strftime(
            "%Y%m%d_%H%M%S"
        )
        dst = self.archive_root / folder
        dst.mkdir(parents=True, exist_ok=True)
        if self.conv_path.exists():
            shutil.copy2(self.conv_path, dst / self.conv_path.name)
        ended_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        duration_s = round(time.time() - self._session_started_at, 1)
        summary = (
            f"# Voice session summary\n\n"
            f"- started_at: "
            f"{datetime.fromtimestamp(self._session_started_at).strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"- ended_at: {ended_at}\n"
            f"- duration_s: {duration_s}\n"
            f"- turns: {self._turn_count}\n"
            f"- reason: {reason}\n"
        )
        (dst / "summary.md").write_text(summary, encoding="utf-8")
        if self.conv_path.exists():
            self.conv_path.unlink()
        self._session_started_at = None
        self._turn_count = 0
        return dst

    # ---------- 写入 ----------

    def log_turn(self, user_text: str, intent: dict[str, Any],
                 exec_results: Optional[list[dict[str, Any]]] = None,
                 wake_matched: bool = True) -> None:
        """在一次"成功唤醒 → 动作执行完"之后调用。

        exec_results: 一条或多条（多 skill 时按顺序）执行结果，
          每条只保留 status / codes / method / client / tts_code / error / reply。
        wake_matched: 是否通过唤醒词检测。没过的话这轮不会被 log（调用方就别传）。
        """
        if self._session_started_at is None:
            self.start_session()
        self._turn_count += 1
        now = datetime.now().strftime("%H:%M:%S")
        skills = intent.get("skills") or []
        reply = intent.get("reply") or ""
        step_replies = intent.get("step_replies") or []
        confidence = intent.get("confidence")
        source = intent.get("source")

        def _slim(res: dict[str, Any]) -> dict[str, Any]:
            return {
                k: res.get(k)
                for k in ("status", "skill", "method", "codes", "client",
                          "tts_code", "error", "blocked_reason", "message")
                if k in res
            }

        lines: list[str] = []
        lines.append(f"## Turn {self._turn_count}  [{now}]\n")
        lines.append(f"- user: `{user_text}`\n")
        if source is not None:
            lines.append(f"- intent_source: {source}\n")
        if confidence is not None:
            try:
                lines.append(f"- confidence: {float(confidence):.2f}\n")
            except (TypeError, ValueError):
                pass
        lines.append(f"- skills: {json.dumps(skills, ensure_ascii=False)}\n")
        if step_replies:
            lines.append(
                f"- step_replies: "
                f"{json.dumps(step_replies, ensure_ascii=False)}\n"
            )
        lines.append(f"- robot_said (reply): {reply}\n")
        if exec_results:
            slim_list = [_slim(r) for r in exec_results]
            lines.append(
                f"- exec_results: "
                f"`{json.dumps(slim_list, ensure_ascii=False)}`\n"
            )
        lines.append("\n")
        block = "".join(lines)
        with self.conv_path.open("a", encoding="utf-8") as f:
            f.write(block)
        self._ws_append(block)

    # ---------- 读出 ----------

    def read_history(self, max_chars: int = 3000) -> str:
        """返回 conversation.md 的当前内容，拼进 LLM 上下文。
        超过 max_chars 时只保留最近的那段（近的更重要）。
        """
        if not self.conv_path.exists():
            return ""
        text = self.conv_path.read_text(encoding="utf-8")
        if len(text) > max_chars:
            text = "...(older truncated)...\n" + text[-max_chars:]
        return text

    def has_started(self) -> bool:
        return self._session_started_at is not None

    @property
    def turn_count(self) -> int:
        return self._turn_count
