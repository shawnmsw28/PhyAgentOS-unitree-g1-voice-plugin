"""Driver behavior tests: error paths, action_type validation, workspace
plumbing. Pure unit tests — no network call, no real G1.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from unitree_g1_voice_plugin.driver import UnitreeG1VoiceDriver


@pytest.fixture
def fake_client():
    c = MagicMock()
    c.health.return_value = {"status": "ok", "skills_loaded": 33}
    c.execute.return_value = {"status": "ok", "skill": "wave_hand"}
    c.speak.return_value = {"status": "ok"}
    c.stop.return_value = {"status": "ok"}
    return c


@pytest.fixture
def driver_safe(fake_client):
    return UnitreeG1VoiceDriver(
        driver_config={"server_url": "http://1.2.3.4:8090", "allow_unsafe": False},
        client=fake_client,
    )


@pytest.fixture
def driver_unsafe(fake_client):
    return UnitreeG1VoiceDriver(
        driver_config={"server_url": "http://1.2.3.4:8090", "allow_unsafe": True},
        client=fake_client,
    )


def test_unknown_action_type(driver_safe):
    out = driver_safe.execute_action("not_a_thing", {})
    assert out.startswith("ERROR: unknown action_type")


def test_voice_skill_missing_skill(driver_safe):
    out = driver_safe.execute_action("voice_skill", {})
    assert out == "ERROR: voice_skill: missing 'skill'"


def test_voice_skill_unknown_skill(driver_safe):
    out = driver_safe.execute_action("voice_skill", {"skill": "definitely_not_a_skill_xyz"})
    assert out.startswith("ERROR: voice_skill: unknown skill")


def test_voice_skill_unsafe_blocked(driver_safe):
    out = driver_safe.execute_action("voice_skill", {"skill": "damp"})
    assert "is not voice_safe" in out


def test_voice_skill_unsafe_allowed_when_unsafe_on(driver_unsafe, fake_client):
    out = driver_unsafe.execute_action("voice_skill", {"skill": "damp", "reply": "好"})
    assert out.startswith("OK: voice_skill damp:")
    fake_client.execute.assert_called_once()
    kwargs = fake_client.execute.call_args.kwargs
    assert kwargs["skill"] == "damp"
    assert kwargs["reply"] == "好"


def test_voice_speak_missing_text(driver_safe):
    out = driver_safe.execute_action("voice_speak", {})
    assert out == "ERROR: voice_speak: missing 'text'"


def test_voice_speak_calls_client(driver_safe, fake_client):
    out = driver_safe.execute_action("voice_speak", {"text": "你好"})
    assert out.startswith("OK: voice_speak:")
    fake_client.speak.assert_called_once_with("你好")


def test_voice_stop_calls_client(driver_safe, fake_client):
    out = driver_safe.execute_action("voice_stop", {})
    assert out.startswith("OK: voice_stop:")
    fake_client.stop.assert_called_once()


def test_health_check_uses_client(driver_safe, fake_client):
    assert driver_safe.health_check() is True
    fake_client.health.return_value = {"status": "down"}
    assert driver_safe.health_check() is False


def test_get_runtime_state_shape(driver_safe):
    state = driver_safe.get_runtime_state()
    assert state["server_url"] == "http://1.2.3.4:8090"
    assert state["allow_unsafe"] is False
    assert state["connected"] is True
    assert state["health"]["status"] == "ok"
    assert state["sessions"] == {}
    assert state["skills_total"] == 33


def test_load_scene_round_trip(driver_safe):
    scene: dict[str, dict[str, Any]] = {"obj_a": {"type": "chair"}}
    driver_safe.load_scene(scene)
    out = driver_safe.get_scene()
    assert out == scene
    out["mutated"] = {"x": 1}
    assert "mutated" not in driver_safe.get_scene()  # defensive copy


def test_voice_session_args_include_workspace(driver_unsafe):
    driver_unsafe.workspace = "/tmp/paos_ws_test"  # type: ignore[assignment]
    args = driver_unsafe._voice_session_args({})
    assert "--workspace" in args
    assert "/tmp/paos_ws_test" in args
    assert "--allow-unsafe" in args


def test_vlm_session_args_default_from_config(driver_safe):
    args = driver_safe._vlm_session_args({"max_steps": 4, "mode": "single"})
    assert "--mode" in args and args[args.index("--mode") + 1] == "single"
    assert "--max-steps" in args and args[args.index("--max-steps") + 1] == "4"
    assert "--cam-host" in args
    assert "--cam-port" in args
