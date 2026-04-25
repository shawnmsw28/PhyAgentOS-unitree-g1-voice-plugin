"""PhyAgentOS HAL driver package for Unitree G1 voice + vision plugin.

Exports:
    UnitreeG1VoiceDriver  : HAL driver entry point (loaded by hal_watchdog)
    G1Client              : HTTP client to g1_action_server (shared by runtimes)
    load_skills           : helper to read packaged skills.json
"""

from __future__ import annotations

__version__ = "0.3.0"

from .g1_client import G1Client
from .skills import load_skills, list_skill_names

__all__ = [
    "__version__",
    "G1Client",
    "load_skills",
    "list_skill_names",
]
