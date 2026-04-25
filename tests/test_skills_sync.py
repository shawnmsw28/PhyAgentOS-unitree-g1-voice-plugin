"""Guarantee that ``g1_server/skills.json`` (the on-board action server's
deployed copy) is byte-identical to the source of truth in
``unitree_g1_voice_plugin/skills/skills.json``.

If this test fails, run::

    python scripts/deploy_g1_voice_plugin.py --no-register --no-install-deps

to refresh the mirror, then commit both files together.
"""

from __future__ import annotations

import filecmp
import json
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
SOURCE = PLUGIN_ROOT / "unitree_g1_voice_plugin" / "skills" / "skills.json"
MIRROR = PLUGIN_ROOT / "g1_server" / "skills.json"


def test_both_files_exist():
    assert SOURCE.exists(), f"source missing: {SOURCE}"
    assert MIRROR.exists(), f"mirror missing: {MIRROR}"


def test_byte_identical():
    assert filecmp.cmp(SOURCE, MIRROR, shallow=False), (
        "skills.json mirror is out of sync. Run "
        "`python scripts/deploy_g1_voice_plugin.py --no-register --no-install-deps` "
        "to refresh it."
    )


def test_skills_json_valid():
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    assert "skills" in data
    skills = data["skills"]
    assert len(skills) > 0, "skills.json must declare at least one skill"
    for name, info in skills.items():
        assert isinstance(name, str) and name
        assert "description" in info, f"{name}: missing 'description'"
        assert "client" in info, f"{name}: missing 'client'"
        # voice_safe is optional; absence means "unsafe by default"
        if "voice_safe" in info:
            assert isinstance(info["voice_safe"], bool)
    # Sanity floor: at least one voice_safe skill exists, otherwise the
    # voice runtime would refuse every command in safe mode.
    assert any(info.get("voice_safe") for info in skills.values()), (
        "no voice_safe skills declared; voice mode would be unusable"
    )
