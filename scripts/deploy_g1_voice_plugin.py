#!/usr/bin/env python3
"""Register the Unitree G1 voice + vision plugin with a local PhyAgentOS checkout.

Follows the spirit of ``PhyAgentOS/scripts/deploy_rekep_real_plugin.py`` and
``scripts/deploy_unitree_g1_plugin.py`` (the LeRobot deployment plugin):

1. Locate the PhyAgentOS checkout (``--paos-root`` or ``$PHYAGENTOS_ROOT`` or
   an auto-detected sibling directory named ``PhyAgentOS``).
2. Read ``PhyAgentOS_plugin.toml`` from this plugin repository.
3. Sync ``unitree_g1_voice_plugin/skills/skills.json`` to
   ``g1_server/skills.json`` so the on-board action server stays consistent
   with the planner-visible skill catalog. (skills.json is the **single
   source of truth** inside the plugin package; the g1_server copy is a
   deployed mirror.)
4. Optionally ``pip install -r requirements.txt`` for the plugin (driver) deps.
   Runtime / on-board dependencies are managed separately
   (``runtime/requirements.txt`` for the agent host; ``g1_server/requirements.txt``
   for G1 side, installed via ``scp + pip`` on the robot itself).
5. Call ``hal.plugins.register_plugin`` so ``hal_watchdog`` can find the
   driver entry point.
6. Print the next watchdog command.

This script deliberately does **not** modify any file inside the upstream
PhyAgentOS checkout, and never touches the on-board G1 host (use ``scp``).
"""

from __future__ import annotations

import argparse
import filecmp
import os
import shutil
import subprocess
import sys
from pathlib import Path


PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DRIVER_NAME = "g1_voice"
PLUGIN_NAME = "unitree_g1_voice"

_SOURCE_SKILLS = PLUGIN_ROOT / "unitree_g1_voice_plugin" / "skills" / "skills.json"
_MIRROR_SKILLS = PLUGIN_ROOT / "g1_server" / "skills.json"


def _run_checked(argv: list[str], cwd: Path | None = None) -> str:
    proc = subprocess.run(
        argv,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
        raise RuntimeError(f"Command failed: {' '.join(argv)}\n{detail}")
    return proc.stdout.strip()


def _resolve_paos_root(explicit: str) -> Path | None:
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"--paos-root not found: {path}")
        return path
    env = os.environ.get("PHYAGENTOS_ROOT", "").strip()
    if env:
        path = Path(env).expanduser().resolve()
        if path.exists():
            return path
    candidates = [
        PLUGIN_ROOT.parent / "PhyAgentOS",
        PLUGIN_ROOT.parent.parent / "PhyAgentOS",
    ]
    for candidate in candidates:
        if (candidate / "hal" / "plugins.py").exists():
            return candidate.resolve()
    return None


def _ensure_paos_on_syspath(paos_root: Path) -> None:
    if str(paos_root) not in sys.path:
        sys.path.insert(0, str(paos_root))


def _load_manifest(paos_root: Path) -> dict:
    _ensure_paos_on_syspath(paos_root)
    from hal.plugins import read_plugin_manifest
    return read_plugin_manifest(PLUGIN_ROOT)


def _register(paos_root: Path, source_url: str, ref: str) -> dict:
    _ensure_paos_on_syspath(paos_root)
    from hal.plugins import register_plugin, get_registry_path
    spec = register_plugin(PLUGIN_ROOT, source_url=source_url, ref=ref)
    return {
        "driver_name": spec.driver_name,
        "plugin_name": spec.plugin_name,
        "repo_path": str(spec.repo_path),
        "module_path": spec.module_path,
        "class_name": spec.class_name,
        "profile_path": str(spec.profile_path),
        "registry_path": str(get_registry_path()),
    }


def _install_plugin_deps(python_bin: str) -> list[str]:
    installed: list[str] = []
    plugin_req = PLUGIN_ROOT / "requirements.txt"
    if plugin_req.exists():
        _run_checked(
            [python_bin, "-m", "pip", "install", "-r", str(plugin_req)],
            cwd=PLUGIN_ROOT,
        )
        installed.append(str(plugin_req.relative_to(PLUGIN_ROOT)))
    return installed


def _sync_skills_mirror(*, dry_run: bool = False) -> str:
    """Mirror the package-side ``skills.json`` into ``g1_server/`` so the
    on-board action server can be re-deployed via ``scp -r g1_server/``.

    Returns a short status string for the deploy log.
    """
    if not _SOURCE_SKILLS.exists():
        raise FileNotFoundError(f"source skills.json missing: {_SOURCE_SKILLS}")
    if _MIRROR_SKILLS.exists() and filecmp.cmp(_SOURCE_SKILLS, _MIRROR_SKILLS, shallow=False):
        return f"already in sync ({_MIRROR_SKILLS.relative_to(PLUGIN_ROOT)})"
    if dry_run:
        return f"would copy → {_MIRROR_SKILLS.relative_to(PLUGIN_ROOT)} (dry-run)"
    _MIRROR_SKILLS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(_SOURCE_SKILLS, _MIRROR_SKILLS)
    return f"copied → {_MIRROR_SKILLS.relative_to(PLUGIN_ROOT)}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paos-root",
        default="",
        help="Path to the local PhyAgentOS checkout. Defaults to "
             "$PHYAGENTOS_ROOT or a sibling named ``PhyAgentOS``. Pass "
             "``--no-register`` to skip the PhyAgentOS step entirely.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter used for pip installs (default: current).",
    )
    parser.add_argument(
        "--no-install-deps",
        action="store_true",
        help="Skip ``pip install -r requirements.txt`` for the plugin.",
    )
    parser.add_argument(
        "--no-register",
        action="store_true",
        help="Skip the hal.plugins.register_plugin step. Useful for "
             "offline tests / when you only want to refresh the "
             "g1_server/skills.json mirror.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Don't actually write files; print what would happen.",
    )
    parser.add_argument(
        "--ref",
        default="",
        help="Optional git ref recorded in the registry (informational).",
    )
    parser.add_argument(
        "--source-url",
        default=str(PLUGIN_ROOT),
        help="Source URL recorded in the registry (default: local path).",
    )
    args = parser.parse_args(argv)

    print(f"Plugin repo : {PLUGIN_ROOT}")

    print()
    print("=== 1. Sync skills.json mirror (plugin → g1_server) ===")
    sync_status = _sync_skills_mirror(dry_run=args.dry_run)
    print(f"  {sync_status}")

    installed: list[str] = []
    if not args.no_install_deps and not args.dry_run:
        print()
        print("=== 2. pip install plugin requirements ===")
        installed = _install_plugin_deps(args.python)
        if installed:
            print(f"  installed: {', '.join(installed)}")
        else:
            print("  (no requirements.txt found, skipped)")

    if args.no_register:
        print()
        print("--no-register: skipping PhyAgentOS registry step.")
        print("Next:")
        print("  ssh unitree@<g1_ip> 'mkdir -p ~/g1_voice_server'")
        print("  scp -r g1_server/* unitree@<g1_ip>:~/g1_voice_server/")
        return 0

    paos_root = _resolve_paos_root(args.paos_root.strip())
    if paos_root is None:
        print()
        print(
            "WARNING: PhyAgentOS root not found. Pass --paos-root, set "
            "$PHYAGENTOS_ROOT, or run with --no-register to skip the "
            "registry step.",
            file=sys.stderr,
        )
        return 1
    print(f"PhyAgentOS  : {paos_root}")

    manifest = _load_manifest(paos_root)
    driver_meta = manifest.get("driver") or {}
    if str(driver_meta.get("name")).strip() != DRIVER_NAME:
        print(
            f"WARNING: manifest driver.name={driver_meta.get('name')!r} "
            f"!= {DRIVER_NAME!r}",
            file=sys.stderr,
        )

    if args.dry_run:
        print()
        print("--dry-run: skipping register_plugin step.")
        return 0

    info = _register(paos_root, args.source_url, args.ref.strip())

    print()
    print("=== Plugin registered ===")
    for key, value in info.items():
        print(f"  {key:<14}: {value}")
    if installed:
        print(f"  requirements  : {', '.join(installed)}")
    else:
        print("  requirements  : skipped")

    config_path = PLUGIN_ROOT / "configs" / "g1_voice.driver.json"
    watchdog_cmd = (
        f"python {paos_root / 'hal' / 'hal_watchdog.py'} "
        f"--driver {DRIVER_NAME} "
        f"--driver-config {config_path}"
    )
    print()
    print("Next steps:")
    print(f"  1) Re-deploy g1_server (if skills.json changed):")
    print(f"     ssh unitree@<g1_ip> 'mkdir -p ~/g1_voice_server'")
    print(f"     scp -r g1_server/* unitree@<g1_ip>:~/g1_voice_server/")
    print(f"  2) Launch hal_watchdog:")
    print(f"     {watchdog_cmd}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
