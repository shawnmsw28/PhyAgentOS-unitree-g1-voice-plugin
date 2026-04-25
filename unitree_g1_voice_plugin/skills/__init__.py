"""Helpers to access the packaged ``skills.json`` (single source of truth).

Both runtimes (voice_only / vision_voice) read skills via this module so that
the JSON file lives in exactly **one** place inside the plugin package
(``unitree_g1_voice_plugin/skills/skills.json``).

The ``g1_server/skills.json`` is a **deployed copy** that has to be shipped
with the on-board action server; it is regenerated from the package copy by
``scripts/deploy_g1_voice_plugin.py`` (and a CI check, see ``tests/``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_SKILLS_JSON = Path(__file__).resolve().parent / "skills.json"

_cache: dict[str, Any] | None = None


def skills_json_path() -> Path:
    """Absolute path to the packaged skills.json."""
    return _SKILLS_JSON


def load_skills(force: bool = False) -> dict[str, Any]:
    """Load and cache the packaged skills.json contents."""
    global _cache
    if force or _cache is None:
        with _SKILLS_JSON.open("r", encoding="utf-8") as f:
            _cache = json.load(f)
    return _cache


def is_voice_safe(skill_info: dict[str, Any]) -> bool:
    """Return whether a single skill entry is allowed in voice/LLM channels.

    Convention (matches the comment in ``skills.json::_meta.note`` and the
    behavior of the legacy ``voice_only_app`` demo): a skill is considered
    voice_safe **unless** it explicitly carries ``voice_safe: false``.
    Missing field == safe by default; that's why most "harmless" actions
    (wave_hand, clap, postures, hand poses, …) don't repeat the field.
    Only walk / turn / start / damp / stand-up etc. are tagged ``false``.
    """
    return skill_info.get("voice_safe", True) is not False


def list_skill_names(*, voice_safe_only: bool = False) -> list[str]:
    """Return all skill names defined in skills.json.

    With ``voice_safe_only=True`` the returned list is restricted to skills
    that pass :func:`is_voice_safe` — i.e. anything **not** explicitly
    flagged ``voice_safe: false``.
    """
    skills = (load_skills().get("skills") or {})
    if not voice_safe_only:
        return list(skills.keys())
    return [name for name, info in skills.items() if is_voice_safe(info)]


__all__ = ["skills_json_path", "load_skills", "list_skill_names", "is_voice_safe"]
