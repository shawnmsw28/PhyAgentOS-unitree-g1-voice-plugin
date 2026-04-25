"""Pytest config: make sure the plugin repo root is on sys.path so ``import
unitree_g1_voice_plugin`` works without `pip install -e .`. Mirrors what
``deploy_g1_voice_plugin.py`` ends up doing at registration time.
"""

from __future__ import annotations

import sys
from pathlib import Path

_PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))
