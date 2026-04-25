"""Sanity-check that PhyAgentOS_plugin.toml stays in sync with driver.py /
the package layout. Catches the typical "renamed the class but forgot to
update the manifest" class of bugs.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

try:
    import tomllib  # py3.11+
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]


PLUGIN_ROOT = Path(__file__).resolve().parent.parent


def _load_manifest() -> dict:
    with (PLUGIN_ROOT / "PhyAgentOS_plugin.toml").open("rb") as f:
        return tomllib.load(f)


def test_manifest_top_level_shape():
    m = _load_manifest()
    assert m["plugin"]["name"] == "unitree_g1_voice"
    assert m["plugin"]["version"] == "0.3.0"
    assert m["driver"]["name"] == "g1_voice"
    assert m["driver"]["module"] == "unitree_g1_voice_plugin.driver"
    assert m["driver"]["class"] == "UnitreeG1VoiceDriver"


def test_manifest_profile_path_exists():
    m = _load_manifest()
    profile_rel = m["driver"]["profile_path"]
    profile_abs = PLUGIN_ROOT / profile_rel
    assert profile_abs.exists(), f"profile_path missing on disk: {profile_abs}"
    assert profile_abs.is_file()


def test_manifest_driver_class_importable():
    m = _load_manifest()
    if str(PLUGIN_ROOT) not in sys.path:
        sys.path.insert(0, str(PLUGIN_ROOT))
    mod = importlib.import_module(m["driver"]["module"])
    cls = getattr(mod, m["driver"]["class"])
    assert callable(cls)
    # quick instantiation smoke (no network call)
    instance = cls(driver_config={"server_url": "http://localhost:1"})
    assert instance.get_profile_path().exists()


def test_manifest_requirements_files_exist():
    m = _load_manifest()
    for req in m.get("requirements", []):
        path = PLUGIN_ROOT / req["path"]
        assert path.exists(), f"requirements file declared but missing: {path}"
