"""memory_store.py — VLM multi_step 模式的"任务级运行期记忆"
============================================================

只包含 ``TaskMemory``：VLM multi_step 跨轮容易遗忘"之前看到过什么、
做过什么动作"，这里把每个**任务**期间的观察 / 回复 / 动作 / 执行结果
分别记到两个 Markdown 文件，下一轮调 VLM 时拼进 prompt 当上下文。

任务结束（done=true / max_steps / Ctrl+C / VLM 出错）会归档到
``archive/<ts>/`` 并清空 current。

文件布局::

    ./vlm_memory/
      current/
        environment.md   — 每轮 observation / reason / reply
        action.md        — 每轮实际执行的 skill 和结果
      archive/
        20260424_223010/
          environment.md
          action.md
          summary.md     — task / 起止时间 / rounds / 退出原因

典型用法::

    mem = TaskMemory(root="./vlm_memory")
    mem.start_task(user_text)
    for each round:
        history_md = mem.read_history()
        # ...调 VLM，拿到 plan...
        mem.log_round(round_idx, plan, n_frames_sent)
        # ...执行 action...
        mem.log_action(round_idx, action, exec_result, duration_ms)
    mem.finalize(reason="done")

> 这份代码与 runtime/voice_only/memory_store.py 是分裂的两份姊妹模块。
> 这一份只管 VLM 任务级记忆；voice 那份只有 VoiceSessionMemory（管语音模式
> 的进程级 conversation.md）。两边互不引用，独立演进。

PhyAgentOS workspace 旁路（v0.3+）
----------------------------------
构造时若传入 ``workspace=...``，每个 ``log_round`` 会**额外**追加到
``<workspace>/ENVIRONMENT.md``，每个 ``log_action`` 同步追加到
``<workspace>/ACTION.md``，让 hal_watchdog 上层 planner 能直接读到当前任务
的感知 / 动作日志。旁路写入是**纯追加**，不会清空文件；本地
``vlm_memory/`` 的归档逻辑保持不变。
"""

from __future__ import annotations

import json
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


class TaskMemory:
    """VLM multi_step 每个任务一份的记忆。"""

    def __init__(
        self,
        root: str | Path = "./vlm_memory",
        workspace: str | Path | None = None,
    ) -> None:
        self.root = Path(root)
        self.cur_dir = self.root / "current"
        self.archive_root = self.root / "archive"
        self.env_path = self.cur_dir / "environment.md"
        self.action_path = self.cur_dir / "action.md"
        self._task_started_at: Optional[float] = None
        self._task_text: Optional[str] = None
        self._round_count: int = 0
        self._ws: Optional[Path] = Path(workspace).expanduser() if workspace else None
        self._ws_env: Optional[Path] = (
            (self._ws / "ENVIRONMENT.md") if self._ws else None
        )
        self._ws_action: Optional[Path] = (
            (self._ws / "ACTION.md") if self._ws else None
        )

    def _ws_append(self, target: Optional[Path], text: str) -> None:
        if target is None:
            return
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as f:
                f.write(text)
        except OSError as exc:
            print(f"[memory] workspace {target.name} append failed: {exc}")

    # ---------- 控制 ----------

    def start_task(self, user_text: str) -> None:
        self.cur_dir.mkdir(parents=True, exist_ok=True)
        self._task_started_at = time.time()
        self._task_text = user_text
        self._round_count = 0
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        env_header = (
            f"# Environment log\n\n"
            f"- task: `{user_text}`\n"
            f"- started_at: {ts}\n\n"
            f"这个文件按轮次记录 VLM 每次看到画面的观察 / reason / 对用户说的话。\n"
            f"每个 round 对应一次 VLM 调用。最新一轮在最下面。\n\n"
        )
        act_header = (
            f"# Action log\n\n"
            f"- task: `{user_text}`\n"
            f"- started_at: {ts}\n\n"
            f"这个文件按轮次记录机器人实际执行的动作和结果。\n"
            f"可以结合 environment.md 判断：某一步是否走过了 / 需不需要反向回溯。\n\n"
        )
        self.env_path.write_text(env_header, encoding="utf-8")
        self.action_path.write_text(act_header, encoding="utf-8")
        ws_banner = (
            f"\n---\n# VLM task started at {ts}\n"
            f"- task: `{user_text}`\n"
            f"(unitree_g1_voice_plugin / vision_voice)\n\n"
        )
        self._ws_append(self._ws_env, ws_banner)
        self._ws_append(self._ws_action, ws_banner)

    def finalize(self, reason: str = "done") -> Optional[Path]:
        """把 current 的两份文件归档到 archive/<timestamp>/，并清空 current。
        返回归档目录路径（没有开过任务则返回 None）。
        """
        if self._task_started_at is None:
            return None
        folder = datetime.fromtimestamp(self._task_started_at).strftime("%Y%m%d_%H%M%S")
        dst = self.archive_root / folder
        dst.mkdir(parents=True, exist_ok=True)
        for p in (self.env_path, self.action_path):
            if p.exists():
                shutil.copy2(p, dst / p.name)
        ended_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        duration_s = round(time.time() - self._task_started_at, 1)
        summary = (
            f"# Task summary\n\n"
            f"- task: `{self._task_text}`\n"
            f"- started_at: "
            f"{datetime.fromtimestamp(self._task_started_at).strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"- ended_at: {ended_at}\n"
            f"- duration_s: {duration_s}\n"
            f"- reason: {reason}\n"
            f"- rounds: {self._round_count}\n"
        )
        (dst / "summary.md").write_text(summary, encoding="utf-8")
        for p in (self.env_path, self.action_path):
            if p.exists():
                p.unlink()
        self._task_started_at = None
        self._task_text = None
        self._round_count = 0
        return dst

    # ---------- 写入 ----------

    def log_round(self, round_idx: int, plan: dict[str, Any],
                  n_frames_sent: int,
                  frames_age_note: str = "") -> None:
        """在 VLM 返回 plan 之后调用。写 observation/reason/reply。"""
        if self._task_started_at is None:
            return
        self._round_count = max(self._round_count, round_idx)
        now = datetime.now().strftime("%H:%M:%S")
        lat = plan.get("latency_ms", {}) or {}
        lines: list[str] = [f"## Round {round_idx}  [{now}]\n"]
        lines.append(
            f"- frames_sent: {n_frames_sent}"
            f"{(' ' + frames_age_note) if frames_age_note else ''}\n"
        )
        lines.append(f"- observation: {plan.get('observation','')}\n")
        lines.append(f"- reason: {plan.get('reason','')}\n")
        lines.append(f"- robot_said (reply): {plan.get('reply','')}\n")
        lines.append(f"- vlm_latency_ms: {json.dumps(lat, ensure_ascii=False)}\n")
        if plan.get("parse_error"):
            lines.append("- parse_error: true\n")
        if plan.get("dropped_unknown_skills"):
            lines.append(
                f"- dropped_unknown_skills: {plan['dropped_unknown_skills']}\n"
            )
        lines.append("\n")
        block = "".join(lines)
        with self.env_path.open("a", encoding="utf-8") as f:
            f.write(block)
        self._ws_append(self._ws_env, block)

    def log_action(self, round_idx: int,
                   action: Optional[dict[str, Any]],
                   exec_result: dict[str, Any] | None,
                   duration_ms: float) -> None:
        """在动作执行完（或 action=null 时）调用。"""
        if self._task_started_at is None:
            return
        now = datetime.now().strftime("%H:%M:%S")
        lines: list[str] = [f"## Round {round_idx}  [{now}]\n"]
        if action is None:
            lines.append("- action: (none, task finished this round)\n\n")
        else:
            lines.append(f"- skill: `{action.get('skill','?')}`\n")
            lines.append(f"- duration_ms: {round(duration_ms, 1)}\n")
            if exec_result is not None:
                slim = {k: exec_result.get(k) for k in
                        ("status", "codes", "method", "client",
                         "tts_code", "message")
                        if k in exec_result}
                lines.append(
                    f"- exec_result: `{json.dumps(slim, ensure_ascii=False)}`\n"
                )
            lines.append("\n")
        block = "".join(lines)
        with self.action_path.open("a", encoding="utf-8") as f:
            f.write(block)
        self._ws_append(self._ws_action, block)

    # ---------- 读出 ----------

    def read_history(self, max_chars: int = 8000) -> str:
        """拼两份 MD 的内容，塞进 VLM prompt。
        超过 max_chars 时**保留末尾**（最近的记忆更重要）。
        """
        parts: list[str] = []
        for label, p in (("environment.md", self.env_path),
                         ("action.md", self.action_path)):
            if p.exists():
                text = p.read_text(encoding="utf-8")
                parts.append(f"===== {label} =====\n{text}")
            else:
                parts.append(f"===== {label} =====\n(empty)")
        joined = "\n\n".join(parts)
        if len(joined) > max_chars:
            joined = "...(older truncated)...\n" + joined[-max_chars:]
        return joined

    def has_started(self) -> bool:
        return self._task_started_at is not None
