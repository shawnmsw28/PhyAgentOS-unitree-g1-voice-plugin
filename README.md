<div align="center">
  <h1>PhyAgentOS Unitree G1 Voice Plugin</h1>
  <p><b>A PhyAgentOS HAL plugin that turns the Unitree G1 into a voice + vision interactive robot, with a thin HTTP driver and two on-demand interactive runtimes.</b></p>
  <p>
    <a href="./README.md">English</a> | <a href="./README_zh.md">中文</a>
  </p>
  <p>
    <img src="https://img.shields.io/badge/plugin-unitree__g1__voice-blue" alt="Plugin">
    <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python">
    <img src="https://img.shields.io/badge/license-MIT-green" alt="License">
  </p>
</div>

## What this plugin is for

This repository integrates Unitree G1 voice and vision interaction into the standard PhyAgentOS `agent` ↔ `hal_watchdog` loop.
It keeps the HAL-facing driver lightweight (just an HTTP client) while moving the heavy ASR / VLM / camera stack into a dedicated, on-demand runtime process.

What this plugin does:

- expose 33 preset whole-body skills (wave, walk, turn, dance, postures, dex3 hand poses, …) as callable HAL actions
- launch a **voice-only** session that listens for a wake word, transcribes speech with SenseVoice / faster-whisper, intent-matches with an LLM (Qwen3-30B), and dispatches one safe skill per turn
- launch a **vision + voice** session that subscribes to the G1 ZMQ JPEG stream, drives a VLM (Qwen3-VL-30B-A3B) for multi-step planning, and chains skills with grounded `reply` text
- speak through G1's on-board TTS, or fall back to local TTS on the agent host

What this plugin does **not** do:

- train, evaluate, or fine-tune any policy
- own the on-board action server's deployment (`scp -r g1_server/` once and forget about it)
- replace `unitree_sdk2py` — it consumes it indirectly via the HTTP server on the robot
- ship `teleimager` (the upstream Unitree camera streamer used in `vision` mode) — install it from Unitree's repo, see Prerequisites

## Architecture

This plugin is intentionally split into three deployment units:

```
┌────────────────────────────────────┐         ┌──────────────────────────────────┐
│  Agent host (PhyAgentOS)           │         │  G1 robot (Linux arm64)          │
│  Linux / macOS / WSL2, py ≥ 3.10   │         │  192.168.123.164                 │
│                                    │         │                                  │
│  hal_watchdog                      │         │  g1_action_server.py (Flask)     │
│    ↓ load                          │         │    POST /skill/<name>            │
│  UnitreeG1VoiceDriver  ────────────────HTTP───▶  POST /tts/speak                │
│    (thin: just `requests`)         │         │    POST /tts/stop                │
│    ↓ spawn child process           │         │    GET  /health                  │
│  ┌─ runtime/voice_only ─┐          │         │   uses unitree_sdk2py +          │
│  │  voice_bridge.py     │          │         │   on-board TTS (VoiceClient)     │
│  │  + SenseVoice ASR    │          │         │                                  │
│  │  + Qwen3-30B intent  │          │         │  teleimager-server (separate)    │
│  └──────────────────────┘          │         │   ZMQ PUB tcp://*:55555  ◀──┐    │
│  ┌─ runtime/vision_voice ┐         │         │   (RealSense head camera)   │    │
│  │  vlm_bridge.py        │ ────────────ZMQ JPEG (vision mode only) ────────┘    │
│  │  + Qwen3-VL planner   │         │         │                                  │
│  │  + multi-step memory  │         │         └──────────────────────────────────┘
│  └───────────────────────┘         │
└────────────────────────────────────┘
```

Key invariants:

- **driver** never imports ASR / VLM / OpenCV. Only `requests`. Runs anywhere PhyAgentOS runs.
- **runtime** processes are spawned by `execute_action("voice_session", ...)` / `("vlm_session", ...)`. The driver never blocks on them; sessions log to `workspace/{LESSONS,ENVIRONMENT,ACTION}.md`.
- `unitree_g1_voice_plugin/skills/skills.json` is the **single source of truth** for skill definitions. `g1_server/skills.json` is a deployed mirror — `tests/test_skills_sync.py` enforces they stay byte-identical.

## Prerequisites

Before installing this plugin, three external pieces must already be in place:

### A. Conda env + PhyAgentOS checkout (host side)

> **Don't install into your `base` conda env.** Always use a dedicated env so the heavy PhyAgentOS deps (LLM clients, MCP, telegram, slack, …) don't pollute your global Python and don't get torn up the next time you reinstall PhyAgentOS.

#### A.1 Create a clean conda env (Python ≥ 3.11)

PhyAgentOS strictly requires Python `>=3.11` (it will refuse to install on 3.10):

```bash
conda create -n g1_voice_demo python=3.11 -y
conda activate g1_voice_demo
```

You should see `Python 3.11.x` from `python --version`.

#### A.2 Clone PhyAgentOS as a sibling of this plugin

Every command in the Quick Start below assumes `cd ../PhyAgentOS` works, so put both repos under the same parent:

```bash
# from the parent directory that will hold both repos
git clone https://github.com/PhyAgentOS/PhyAgentOS.git
cd PhyAgentOS
pip install -e .
pip install watchdog                  # PhyAgentOS needs this for ACTION.md polling
cd ..
```

You should now have:

```
<your-current-dir>/
├─ PhyAgentOS/                          # cloned just now
└─ PhyAgentOS-unitree-g1-voice-plugin/  # this repo
```

If you put PhyAgentOS somewhere else, just adjust the relative paths (`../PhyAgentOS` → your absolute path) in the Quick Start commands.

### B. Unitree SDK + action server (G1 side, one-time)

The on-board Flask action server in `g1_server/` calls `unitree_sdk2py`, which is **not on PyPI**. The whole G1-side bring-up is four steps:

#### B.1 Install `unitree_sdk2_python` from Unitree's source

Skip this if `python3 -c "import unitree_sdk2py"` already works on the G1.

```bash
# on the G1 (ssh unitree@192.168.123.164)
sudo apt install python3-pip          # only needed if pip3 is missing
cd ~
git clone https://github.com/unitreerobotics/unitree_sdk2_python.git
cd unitree_sdk2_python
pip3 install -e .
```

If `pip3 install -e .` complains about `Could not locate cyclonedds. Try to set CYCLONEDDS_HOME or CMAKE_PREFIX_PATH`, follow the official `unitree_sdk2_python` README — build `cyclonedds` once, then re-run the install. Reference: <https://github.com/unitreerobotics/unitree_sdk2_python>

#### B.2 Create the destination directory on the G1

`scp -r` refuses to copy into a non-existent target with `No such file or directory`, so create it once:

```bash
ssh unitree@192.168.123.164 "mkdir -p ~/g1_voice_server"
```

#### B.3 Push `g1_server/` from the agent host

```bash
cd PhyAgentOS-unitree-g1-voice-plugin            # ← required: scp source is relative
scp -r g1_server/* unitree@192.168.123.164:~/g1_voice_server/
```

#### B.4 Install plugin-side deps and launch the action server (on the G1)

```bash
ssh unitree@192.168.123.164
cd ~/g1_voice_server
pip3 install -r requirements.txt
python3 g1_action_server.py --iface enP8p1s0 --auto-mode ai --volume 100
# Listening on 0.0.0.0:8090
```

> The action server itself does **not** need `sudo` — `unitree_sdk2_python` already binds the network interface as a regular user. Only the very first `apt install python3-pip` in B.1 needed root.

### C. Teleimager (G1 side, only for vision mode)

`vlm_session` subscribes to the G1's RealSense head-camera stream over ZMQ. The publisher is Unitree's `teleimager`, which lives in [`unitreerobotics/xr_teleoperate`](https://github.com/unitreerobotics/xr_teleoperate). Install it once on the G1 in its **own** conda env (it has heavy CV deps you do not want polluting `g1_server/`):

```bash
# on the G1
git clone https://github.com/unitreerobotics/xr_teleoperate.git ~/xr_teleoperate
cd ~/xr_teleoperate
conda env create -f teleimager/environment.yml   # or pip install per its README
conda activate teleimager
```

Then start it whenever you want to use `vlm_session`:

```bash
# on the G1, in a separate terminal
cd ~/xr_teleoperate/teleimager
conda activate teleimager
teleimager-server --rs            # RealSense head camera → tcp://*:55555 (BGR JPEG)
```

You can leave `g1_action_server` and `teleimager-server` running side by side; they don't share state. Voice-only mode does **not** need teleimager.

## Repository layout

```
PhyAgentOS-unitree-g1-voice-plugin/
├─ unitree_g1_voice_plugin/         # the HAL driver package (thin)
│  ├─ __init__.py
│  ├─ driver.py                     # UnitreeG1VoiceDriver (BaseDriver impl)
│  ├─ g1_client.py                  # HTTP client → on-board action server
│  ├─ skills/
│  │  ├─ __init__.py
│  │  └─ skills.json                # 33-skill source of truth
│  └─ profiles/
│     └─ g1_voice.md                # EMBODIED.md seed
├─ runtime/
│  ├─ requirements.txt              # ASR + camera + numpy + edge-tts …
│  ├─ voice_only/                   # voice_bridge.py + llm_intent.py + memory_store.py
│  └─ vision_voice/                 # vlm_bridge.py + vlm_intent.py + camera_stream.py + asr.py + memory_store.py + probe_camera.py
├─ g1_server/                       # deployed on the G1 host (scp once)
│  ├─ g1_action_server.py
│  ├─ skills.json                   # mirror of plugin's skills.json
│  ├─ requirements.txt
│  └─ README.md
├─ configs/
│  └─ g1_voice.driver.json          # example driver config
├─ scripts/
│  └─ deploy_g1_voice_plugin.py     # optional dev helper: register + sync skills.json mirror in one shot
├─ tests/                           # unit tests (no hardware needed)
├─ PhyAgentOS_plugin.toml           # plugin manifest consumed by hal.plugins
├─ pyproject.toml
├─ requirements.txt                 # driver-side deps (just `requests`)
└─ README.md / README_zh.md
```

## Quick start (after Prerequisites are satisfied)

> The whole flow follows the standard PhyAgentOS plugin pattern:
> `paos onboard` → install plugin → register plugin into the local PhyAgentOS HAL registry → run `hal_watchdog` + `paos agent` in two terminals.
>
> **Every command below assumes the `g1_voice_demo` env is active.** Open a new terminal? `conda activate g1_voice_demo` first.

### 1. One-time PhyAgentOS init: `paos onboard`

After `pip install -e .` of PhyAgentOS in step A, run once to create `~/.PhyAgentOS/config.json` and the workspace directory:

```bash
paos onboard
```

You should see `Created workspace at ~/.PhyAgentOS/workspace`. This is what `hal_watchdog` will poll for `ACTION.md` and what every plugin will write `ENVIRONMENT.md` / `LESSONS.md` into.

### 2. Install the driver on the agent host

```bash
git clone https://github.com/shawnmsw28/PhyAgentOS-unitree-g1-voice-plugin/tree/main PhyAgentOS-unitree-g1-voice-plugin
cd PhyAgentOS-unitree-g1-voice-plugin
pip install -e .
```

This pulls only `requests`. If you also want to run sessions from this same env, add the runtime extras:

```bash
pip install -e .[runtime]
# or, equivalently, install runtime/requirements.txt
```

> Why split: the runtime stack (`funasr`, `opencv-python`, `pyzmq`, …) is heavy and only needed when you actually call `voice_session` / `vlm_session`. A pure HAL deployment (where another agent runs sessions on a separate machine) only needs the driver line.

### 3. Configure the LLM / VLM API key

This repository does not include any API key. Create your own key at the [SiliconFlow API Keys page](https://cloud.siliconflow.com/account/ak), then export it:

```bash
export SILICONFLOW_API_KEY="your-api-key"
```

Reference platform / models:

| Use | Reference platform | Reference model |
| --- | --- | --- |
| Voice intent matching | SiliconFlow (`https://api.siliconflow.cn/v1`) | `Qwen/Qwen3-30B-A3B-Instruct-2507` |
| Vision + voice planning | SiliconFlow (`https://api.siliconflow.cn/v1`) | `Qwen/Qwen3-VL-30B-A3B-Instruct` |

You can skip this for `voice_skill` / `voice_speak` smoke tests that do not call an LLM. Starting `voice_session` / `vlm_session` requires the key.

### 4. Register the plugin into PhyAgentOS's HAL registry

PhyAgentOS discovers external HAL drivers through `~/.PhyAgentOS/plugins/registry.json`. Registering this plugin is **one Python call** to `hal.plugins.register_plugin` from inside the PhyAgentOS checkout (no `paos plugin` subcommand exists yet — this is the same API every external plugin uses, including ReKep):

```bash
cd ../PhyAgentOS
python -c "from hal.plugins import register_plugin; \
spec = register_plugin('../PhyAgentOS-unitree-g1-voice-plugin'); \
print('registered:', spec.driver_name, '→', spec.module_path + '.' + spec.class_name)"
```

Expected output:

```
registered: g1_voice → unitree_g1_voice_plugin.driver.UnitreeG1VoiceDriver
```

The registry lives at `~/.PhyAgentOS/plugins/registry.json`; you can re-run the same command after every plugin update.

> The `g1_server/skills.json` mirror is guarded by `tests/test_skills_sync.py`; you only have to re-`scp -r g1_server/* ...` to the G1 if `unitree_g1_voice_plugin/skills/skills.json` actually changed since you last pushed.

### 5. Run the closed loop in two terminals

**Terminal 1 — HAL watchdog (Track B):**

```bash
conda activate g1_voice_demo
cd ../PhyAgentOS
python hal/hal_watchdog.py \
  --driver g1_voice \
  --driver-config ../PhyAgentOS-unitree-g1-voice-plugin/configs/g1_voice.driver.json
```

Edit `configs/g1_voice.driver.json` first for your robot's IP / camera port / `allow_unsafe`.

**Terminal 2 — Brain agent (Track A):**

```bash
conda activate g1_voice_demo
paos agent
```

That's it. Type natural language at the agent prompt; the agent will append a JSON action block to `~/.PhyAgentOS/workspace/ACTION.md`, the watchdog will pick it up and dispatch it to `UnitreeG1VoiceDriver.execute_action`, and you'll see the result printed back into `ACTION.md` and the scene state appended to `ENVIRONMENT.md`.

#### Smoke test without `paos agent` (write `ACTION.md` by hand)

If you just want to confirm the pipeline works (no LLM API key needed), keep terminal 1's `hal_watchdog` running and write the following one-shot block to `~/.PhyAgentOS/workspace/ACTION.md` from any other terminal:

````markdown
```json
{
  "schema_version": "PhyAgentOS.action_queue.v1",
  "actions": [
    {
      "action_type": "voice_skill",
      "parameters": {"skill": "wave_hand", "reply": "你好"},
      "status": "pending"
    }
  ]
}
```
````

Within ~1 second you should see in terminal 1:

```
[HAL Watchdog ...] Action: 'voice_skill'  params={'skill': 'wave_hand', 'reply': '你好'}
[HAL Watchdog ...] Result: OK: voice_skill wave_hand: {"client": "loco", "codes": [["WaveHand", 0]], "method": "WaveHand", "reply": "你好", "skill": "wave_hand", "status": "ok", "tts_code": 0}
[HAL Watchdog ...] ENVIRONMENT.md updated.
[HAL Watchdog ...] ACTION.md updated.
```

…and the G1 will physically wave + speak "你好" through its on-board TTS. The same `ACTION.md` will be rewritten with `status: "completed"` and a `result` field. This is the simplest end-to-end check that the plugin → driver → HTTP → on-board action server chain is healthy.

## Action types

The driver exposes five HAL actions:

| `action_type`    | Purpose                                                              | Synchronous?            |
| ---------------- | -------------------------------------------------------------------- | ----------------------- |
| `voice_skill`    | Run **one** named skill (e.g. `wave_hand`, `walk_forward_short`)      | yes                     |
| `voice_speak`    | Speak arbitrary text through G1's on-board TTS                       | yes                     |
| `voice_stop`     | Stop any speech currently playing                                    | yes                     |
| `voice_session`  | Spawn the voice-only runtime in the background                       | non-blocking; PID return |
| `vlm_session`    | Spawn the vision+voice runtime in the background                     | non-blocking; PID return |

### Driving the driver from `ACTION.md` (the standard PhyAgentOS path)

`hal_watchdog` polls `<workspace>/ACTION.md` and dispatches every **pending** action to the driver. The wire format is fixed by `PhyAgentOS/utils/action_queue.py`:

* the JSON **must** be inside a fenced ` ```json ` block (the watchdog uses the fence as a delimiter — anything outside is ignored)
* the parameter field is named **`parameters`** (not `params`)
* each action has `action_type` + `parameters` + `status` (default `pending`); `actions` is a list

Minimal `ACTION.md` to trigger one skill (`wave_hand` with a Chinese reply):

````markdown
```json
{
  "schema_version": "PhyAgentOS.action_queue.v1",
  "actions": [
    {
      "action_type": "voice_skill",
      "parameters": {
        "skill": "wave_hand",
        "reply": "你好"
      },
      "status": "pending"
    }
  ]
}
```
````

After the watchdog dispatches it, the same file is rewritten with `status: "completed"` (or `"failed"` / `"cancelled"`) and a `result` field. **Don't keep re-writing the same JSON manually** — the recommended driver is `paos agent` from terminal 2. Manual writes are only for debugging.

`voice_safe` is enforced from `skills.json` (default = safe; only skills tagged `voice_safe: false` like `walk_forward` / `damp` are blocked). Pass `allow_unsafe=true` in the driver config to bypass.

#### Start the voice-only session

```json
{
  "action_type": "voice_session",
  "parameters": {
    "speaker": "g1",
    "asr_backend": "sensevoice"
  },
  "status": "pending"
}
```

The session writes to `<workspace>/LESSONS.md` (one append per turn) so the agent can read its own conversation history later.

#### Start the vision + voice session

```json
{
  "action_type": "vlm_session",
  "parameters": {
    "mode": "multi_step",
    "max_steps": 8
  },
  "status": "pending"
}
```

The session writes to `<workspace>/ENVIRONMENT.md` (per-round VLM observation) and `<workspace>/ACTION.md` (per-action skill log).

### FAQ — `ACTION.md` shows `failed` / `missing skill` after I write JSON

If you wrote a JSON block by hand and the watchdog log shows
`ACTION.md updated.` → `Result: ERROR: voice_skill: missing 'skill'` (or `unknown skill ...`),
and the file ends up with `status: "failed"`, the cause is almost always one of these. The idle line `Action.md has no pending actions - skipping.` is printed only when watchdog is started with `--verbose-idle`.

| Symptom in your log                                    | Likely cause                                                               | Fix                                                                                  |
| ------------------------------------------------------ | -------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| `ACTION.md contains unreadable action data - skipping` | JSON not wrapped in ` ```json ... ``` `                                    | Add the fence; whitespace outside the fence is fine but the fence itself is required |
| `Result: ERROR: voice_skill: missing 'skill'`          | You used `"params"` instead of `"parameters"` (driver receives `{}`)       | Rename `params` → `parameters` (PhyAgentOS contract)                                 |
| `Result: ERROR: voice_skill: unknown skill 'xxx'`      | The skill name is not in `skills.json` (typo, capitalisation, …)           | Check `unitree_g1_voice_plugin/skills/skills.json`; only the 33 listed names work    |
| `Result: ERROR: voice_skill: 'walk_forward_short' is not voice_safe` | Skill is explicitly tagged `voice_safe: false`                           | Set `"allow_unsafe": true` in `configs/g1_voice.driver.json` and restart watchdog    |
| `Result: ERROR: unknown action_type 'wave_hand'`       | You set `action_type` to a skill name; only 5 action_types exist in driver | Use `action_type=voice_skill` and put the skill name in `parameters.skill`           |
| `Action.md has no pending actions - skipping.` | Watchdog was started with `--verbose-idle`, so it is printing empty poll state | Remove `--verbose-idle` to keep the terminal quiet; write a new `status: "pending"` action to trigger another command |

The "Action: 'voice_skill' params={...}" line you see in the watchdog log uses the local variable name `params` inside `hal_watchdog.py`, but the JSON field on disk must still be `parameters`.

## Tests

The test suite is hardware-free and uses a mocked `G1Client`:

```bash
pip install pytest
pytest -q
```

The `tests/test_skills_sync.py` test will fail loudly if `g1_server/skills.json` drifts from `unitree_g1_voice_plugin/skills/skills.json`. To resync, just `cp unitree_g1_voice_plugin/skills/skills.json g1_server/skills.json` (or use the optional `scripts/deploy_g1_voice_plugin.py` dev helper).

## License

Released under the MIT license.
