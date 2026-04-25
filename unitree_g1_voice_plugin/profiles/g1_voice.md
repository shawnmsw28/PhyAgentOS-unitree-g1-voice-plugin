# Robot Embodiment Declaration

This profile describes the Unitree **G1** humanoid as exposed by the
PhyAgentOS plugin `unitree_g1_voice_plugin`.

The plugin presents a *voice + vision* interaction surface on top of an
**on-board Flask action server** (`g1_server/g1_action_server.py`) running on
the robot itself. The driver (`UnitreeG1VoiceDriver`, py3.11) only speaks
HTTP/JSON to that server and never imports the Unitree SDK directly.

The file intentionally describes **only static capabilities and safety
boundaries** for the G1 in this voice/vision configuration. Runtime-varying
state (connection, FSM mode, running sessions, skill execution result) is
reported via `get_runtime_state` from the driver and must not leak into this
file.

## Identity

- **Name**: Unitree G1 (voice + vision interaction)
- **Type**: Bipedal humanoid with dual 7-DoF arms and a head camera
- **Runtime Topology**: PhyAgentOS driver (py3.11) → HTTP / JSON
  → on-board Flask action server (py3.8 on Jetson, Unitree SDK)
  → G1 hardware (Loco / MotionSwitcher / ArmAction / Audio clients)

## Sensors

- **Head camera**: H.264 / RGB stream over TCP `tcp://<g1_ip>:55555`
  (consumed by `runtime/vision_voice/camera_stream.py`).
- **Microphone**: agent-host USB / built-in mic (captured by the runtime, not by G1).
  ASR runs on the agent host via SenseVoice (default) or faster-whisper.
- **G1 audio (TTS only)**: on-board AudioClient, async TTS playback.
  The driver/runtime estimates TTS duration to keep "say-then-act" sync.

## Supported Actions (coarse-grained, canonical surface)

| Action | Parameters | Description |
| --- | --- | --- |
| `voice_skill` | `skill` (required, must exist in `skills.json`), `reply` (optional TTS to play before/with the skill), `speak` (default `true`), `step_replies` (optional list, only for `macro` skills) | Execute one preset skill on the G1 via the Flask server. Subject to the `allow_unsafe` policy: when `false` only skills with `voice_safe: true` are accepted. |
| `voice_speak` | `text` (required) | Pure on-board TTS, no body motion. Useful for the planner to acknowledge / explain without moving. |
| `voice_stop` | (none) | Send `LocoClient.StopMove()` to halt locomotion immediately. Does **not** exit main control. |
| `voice_session` | `server_url`, `allow_unsafe`, `memory_root`, `asr_backend`, `wake_word`, `no_wake`, `speaker`, `mode` (all optional, fall back to driver config/runtime defaults) | Start the **voice-only** runtime as a child process. The runtime owns its own ASR + LLM-intent loop and writes per-turn logs to `workspace/LESSONS.md` if `--workspace` was injected. |
| `vlm_session` | `server_url`, `cam_host`, `cam_port`, `mode` (`single` / `multi_step`), `max_steps`, `allow_unsafe`, `memory_root`, `save_frames` (all optional) | Start the **vision + voice** runtime as a child process. The runtime owns its own ASR + camera + VLM-plan loop, writes per-round logs to `workspace/ENVIRONMENT.md` and `workspace/ACTION.md`. |

The full list of executable skill names lives in
`unitree_g1_voice_plugin/skills/skills.json` (single source of truth, mirrored
to `g1_server/skills.json` at deploy time). 33 skills today, grouped roughly
into:

- **loco_move**   : `start_main_control`, `walk_forward`, `walk_backward`,
  `walk_forward_short`, `walk_backward_short`, `turn_left`, `turn_right`,
  `turn_left_short`, `turn_right_short`, `low_stand`, `damp`, `squat`, ...
- **loco_gesture**: `wave_hand`, `clap`, `hug`, `shake_hand`, `high_five`, ...
- **arm_action**  : pre-recorded arm trajectories (kungfu / dance fragments)
- **macro**       : multi-step "performance" sequences (`dance_full`,
  `kungfu_combo`, ...) with optional `step_replies` for synchronized speech.

Skills tagged `voice_safe: false` (e.g. `damp`, `squat`, `low_stand`) are
**rejected by the driver** unless the operator explicitly enables
`allow_unsafe=true` in the driver config; this is the same gate enforced
inside the Flask server.

## Action / Body Constraints

- **Locomotion**: walking-class skills only fire when the FSM is in `ai`
  mode and `loco_initialized=true` (visible in `/health`). Reaching out via
  `voice_skill` while the robot is in `damp`/`squat` will return an
  `ERROR` from the server (FSM not usable).
- **Self-balance**: the robot must remain in main-control. Using
  `voice_skill: damp/squat/low_stand` requires a follow-up
  `voice_skill: start_main_control` before any further locomotion.
- **Single-action ownership**: only one body action can be in flight at a
  time. The driver does not queue; concurrent `voice_skill` calls during
  a session run are the runtime's responsibility.

## Safety Boundaries

- The driver **never** sends low-level joint commands. Every motion goes
  through a named skill in `skills.json`, which on the server side maps to
  a small set of vetted SDK calls (`Move`, `WalkForward`, `WaveHand`, ...).
- `voice_stop` is the canonical e-stop path; `disconnect()` additionally
  terminates any running runtime subprocess.
- Visual safety (obstacles, edge of table, person too close) is enforced
  inside the VLM prompt (see `runtime/vision_voice/vlm_intent.py`,
  `_safety_rules`) — the driver itself does not gate on vision.
- The on-board action server runs as a non-root systemd user on the Jetson;
  killing the server is sufficient to fully stop the robot.

## Workspace MD I/O (when `--workspace` is injected)

- `voice_session` runtime → appends each conversation turn to
  `workspace/LESSONS.md`.
- `vlm_session` runtime → appends per-round VLM observation/reply to
  `workspace/ENVIRONMENT.md` and per-round executed action to
  `workspace/ACTION.md`.

These writes are **additive**; the runtime never truncates the workspace
files. If no workspace is configured, the runtime falls back to the local
`vlm_memory/` and `voice_memory/` directories that ship with each runtime.
