<div align="center">
  <h1>PhyAgentOS Unitree G1 语音插件</h1>
  <p><b>把 Unitree G1 接入 PhyAgentOS 的语音 + 视觉交互 HAL 插件：薄 HTTP driver + 两个按需启动的交互 runtime。</b></p>
  <p>
    <a href="./README.md">English</a> | <a href="./README_zh.md">中文</a>
  </p>
  <p>
    <img src="https://img.shields.io/badge/plugin-unitree__g1__voice-blue" alt="Plugin">
    <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python">
    <img src="https://img.shields.io/badge/license-MIT-green" alt="License">
  </p>
</div>

## 这个插件干什么

把 Unitree G1 的语音 + 视觉交互能力接进标准 PhyAgentOS `agent` ↔ `hal_watchdog` 闭环。HAL 这一侧只是个轻量的 HTTP 客户端；ASR / VLM / 摄像头这些重栈被隔离在按需拉起的 runtime 进程里。

它**做**：

- 把 33 个预设全身技能（挥手、走路、转身、跳舞、姿态、Dex3 手势 …）暴露成可调用的 HAL action
- 拉起 **voice_only** 会话：唤醒词 → SenseVoice / faster-whisper ASR → Qwen3-30B 意图匹配 → 一轮一个 voice_safe 技能
- 拉起 **vision_voice** 会话：订阅 G1 的 ZMQ JPEG 流 → Qwen3-VL-30B-A3B 多步规划 → 带 grounded `reply` 的连续动作
- 通过 G1 板载 TTS 说话；如未配置则回落到 agent 主机本地 TTS

它**不做**：

- 任何策略训练、评估或微调
- 不负责板载动作服务器的部署（`scp -r g1_server/` 一次就完事）
- 不替代 `unitree_sdk2py`，只通过机器人上的 HTTP server 间接调用
- 不打包 `teleimager`（视觉模式用的 Unitree 上行摄像头服务），需要从 Unitree 官方 repo 装，见下文「准备工作」

## 架构

插件刻意切成三块独立部署单元：

```
┌────────────────────────────────────┐         ┌──────────────────────────────────┐
│  Agent 主机 (PhyAgentOS)            │         │  G1 机器人 (Linux arm64)          │
│  Linux / macOS / WSL2，py ≥ 3.10   │         │  192.168.123.164                 │
│                                    │         │                                  │
│  hal_watchdog                      │         │  g1_action_server.py (Flask)     │
│    ↓ load                          │         │    POST /skill/<name>            │
│  UnitreeG1VoiceDriver  ────────────────HTTP───▶  POST /tts/speak                │
│    （只引 `requests`）              │         │    POST /tts/stop                │
│    ↓ 起子进程                       │         │    GET  /health                  │
│  ┌─ runtime/voice_only ─┐          │         │  跑在 unitree_sdk2py 上 +         │
│  │  voice_bridge.py     │          │         │  板载 VoiceClient TTS             │
│  │  + SenseVoice ASR    │          │         │                                  │
│  │  + Qwen3-30B 意图    │          │         │  teleimager-server (独立进程)    │
│  └──────────────────────┘          │         │   ZMQ PUB tcp://*:55555  ◀──┐   │
│  ┌─ runtime/vision_voice ┐         │         │   (RealSense 头部相机)       │   │
│  │  vlm_bridge.py        │ ────────────ZMQ JPEG（仅视觉模式需要）─────────┘   │
│  │  + Qwen3-VL 规划器     │         │         │                                  │
│  │  + 多步任务 memory     │         │         └──────────────────────────────────┘
│  └───────────────────────┘         │
└────────────────────────────────────┘
```

关键不变量：

- **driver 不引 ASR / VLM / OpenCV**，只 `requests`，能跑 PhyAgentOS 的机器都能跑（Linux / macOS / WSL2 均可）
- **runtime 是子进程**：`execute_action("voice_session", ...)` / `("vlm_session", ...)` 拉起；driver 不阻塞，会话往 `workspace/{LESSONS,ENVIRONMENT,ACTION}.md` 自动落盘
- `unitree_g1_voice_plugin/skills/skills.json` 是技能定义的**唯一可信源**；`g1_server/skills.json` 是镜像副本，由 `tests/test_skills_sync.py` 守护两者字节一致

## 准备工作（Prerequisites）

装这个插件之前，下面三件外部依赖必须先就位：

### A. Conda 虚拟环境 + PhyAgentOS（主机端）

> **不要装到 conda `base` 里**，必须新建一个独立 env。PhyAgentOS 自带一堆重依赖（LLM 客户端、MCP、telegram、slack …），混进 base 既会污染你全局 Python，也会在你下次重装 PhyAgentOS 的时候乱掉。

#### A.1 先建个干净的 conda env（Python ≥ 3.11）

PhyAgentOS 强制要求 Python `>=3.11`（在 3.10 上会直接拒装）：

```bash
conda create -n g1_voice_demo python=3.11 -y
conda activate g1_voice_demo
```

`python --version` 应该显示 `Python 3.11.x`。

#### A.2 把 PhyAgentOS clone 到本插件 repo 同级目录

下文「快速开始」里所有 `cd ../PhyAgentOS` 都假设这个布局：

```bash
# 在准备同时容纳两个 repo 的父目录下
git clone https://github.com/PhyAgentOS/PhyAgentOS.git
cd PhyAgentOS
pip install -e .
pip install watchdog                  # PhyAgentOS 监听 ACTION.md 必装
cd ..
```

执行完后目录结构应该是：

```
<你当前所在目录>/
├─ PhyAgentOS/                          # 刚 clone 的
└─ PhyAgentOS-unitree-g1-voice-plugin/  # 本插件
```

如果 PhyAgentOS 放在别处，把后文命令里的 `../PhyAgentOS` 换成你的绝对路径即可。

### B. Unitree SDK + action server（G1 端，一次性）

`g1_server/` 里的 Flask 动作服务依赖 `unitree_sdk2py`，**不在 PyPI**。完整 G1 端 bring-up 分四步：

#### B.1 装 `unitree_sdk2_python`（从 Unitree 官方源码）

如果 `python3 -c "import unitree_sdk2py"` 已经能跑，跳过此步。否则按官方步骤：

```bash
# 在 G1 上 (ssh unitree@192.168.123.164)
sudo apt install python3-pip          # pip3 缺失时才需要
cd ~
git clone https://github.com/unitreerobotics/unitree_sdk2_python.git
cd unitree_sdk2_python
pip3 install -e .
```

如果 `pip3 install -e .` 报 `Could not locate cyclonedds. Try to set CYCLONEDDS_HOME or CMAKE_PREFIX_PATH`，按 `unitree_sdk2_python` 官方 README 先把 `cyclonedds` 编出来再重跑即可。参考：<https://github.com/unitreerobotics/unitree_sdk2_python>

#### B.2 在 G1 上建好部署目录

`scp -r` 在远端目录不存在时会报 `No such file or directory`，所以一次性建好：

```bash
ssh unitree@192.168.123.164 "mkdir -p ~/g1_voice_server"
```

#### B.3 从 agent 主机推 `g1_server/`

```bash
cd PhyAgentOS-unitree-g1-voice-plugin            # ← 必需，scp 源是相对路径
scp -r g1_server/* unitree@192.168.123.164:~/g1_voice_server/
```

#### B.4 在 G1 上装插件侧依赖、启动 action server

```bash
ssh unitree@192.168.123.164
cd ~/g1_voice_server
pip3 install -r requirements.txt
python3 g1_action_server.py --iface enP8p1s0 --auto-mode ai --volume 100
# Listening on 0.0.0.0:8090
```

> action server 本身**不需要 sudo** —— `unitree_sdk2_python` 以普通用户身份就能绑定 DDS 网卡。只有 B.1 里第一次 `apt install python3-pip` 需要 root。

### C. Teleimager（G1 端，仅视觉模式需要）

`vlm_session` 订阅 G1 头部 RealSense 相机的 ZMQ 流，发布端是 Unitree 的 `teleimager`，住在 [`unitreerobotics/xr_teleoperate`](https://github.com/unitreerobotics/xr_teleoperate)。在 G1 上单独装到自己的 conda 环境里（CV 重依赖较多，不要污染 `g1_server/`）：

```bash
# 在 G1 上
git clone https://github.com/unitreerobotics/xr_teleoperate.git ~/xr_teleoperate
cd ~/xr_teleoperate
conda env create -f teleimager/environment.yml   # 或者按它自带的 README 用 pip 装
conda activate teleimager
```

之后每次要用 `vlm_session` 都先把它跑起来：

```bash
# 在 G1 的另一个终端
cd ~/xr_teleoperate/teleimager
conda activate teleimager
teleimager-server --rs            # RealSense 头部相机 → tcp://*:55555 (BGR JPEG)
```

`g1_action_server` 和 `teleimager-server` 可以并排长跑互不影响。**voice-only 模式不需要 teleimager**。

## 目录布局

```
PhyAgentOS-unitree-g1-voice-plugin/
├─ unitree_g1_voice_plugin/         # HAL driver 包（薄）
│  ├─ __init__.py
│  ├─ driver.py                     # UnitreeG1VoiceDriver (BaseDriver 实现)
│  ├─ g1_client.py                  # HTTP 客户端 → 板载动作服务器
│  ├─ skills/
│  │  ├─ __init__.py
│  │  └─ skills.json                # 33 个技能的源
│  └─ profiles/
│     └─ g1_voice.md                # EMBODIED.md 种子
├─ runtime/
│  ├─ requirements.txt              # ASR + 摄像头 + numpy + edge-tts …
│  ├─ voice_only/                   # voice_bridge.py + llm_intent.py + memory_store.py
│  └─ vision_voice/                 # vlm_bridge.py + vlm_intent.py + camera_stream.py + asr.py + memory_store.py + probe_camera.py
├─ g1_server/                       # 部署到 G1 上（scp 一次）
│  ├─ g1_action_server.py
│  ├─ skills.json                   # plugin skills.json 的镜像
│  ├─ requirements.txt
│  └─ README.md
├─ configs/
│  └─ g1_voice.driver.json          # 示例 driver 配置
├─ scripts/
│  └─ deploy_g1_voice_plugin.py     # 可选的开发者脚本：一次性做注册 + 同步 skills.json 镜像
├─ tests/                           # 单测（不需要硬件）
├─ PhyAgentOS_plugin.toml           # 插件清单（hal.plugins 读它）
├─ pyproject.toml
├─ requirements.txt                 # driver 侧依赖（只 `requests`）
└─ README.md / README_zh.md
```

## 快速开始（前置依赖就位之后）

> 整体走 PhyAgentOS 标准插件流程：
> `paos onboard` → 装本插件 → 把插件注册进本地 PhyAgentOS HAL registry → 两个终端分别跑 `hal_watchdog` 和 `paos agent`。
>
> **下面所有命令都假设 `g1_voice_demo` env 已经激活。** 新开终端？先 `conda activate g1_voice_demo`。

### 1. 一次性 PhyAgentOS 初始化：`paos onboard`

A 步 `pip install -e .` 装好 PhyAgentOS 后，跑一次：

```bash
paos onboard
```

会创建 `~/.PhyAgentOS/config.json` 和 workspace 目录，看到 `Created workspace at ~/.PhyAgentOS/workspace` 就成。这个 workspace 就是后面 `hal_watchdog` 监听 `ACTION.md` 的地方，也是所有插件落 `ENVIRONMENT.md` / `LESSONS.md` 的地方。

### 2. 在 agent 主机装本插件

```bash
git clone https://github.com/shawnmsw28/PhyAgentOS-unitree-g1-voice-plugin/tree/main PhyAgentOS-unitree-g1-voice-plugin
cd PhyAgentOS-unitree-g1-voice-plugin
pip install -e .
```

只会装 `requests`。如果要在同一个环境里也跑会话，加上 runtime extras：

```bash
pip install -e .[runtime]
# 或者直接 pip install -r runtime/requirements.txt
```

> 为什么拆成两份：runtime 那套（`funasr` / `opencv-python` / `pyzmq` …）很重，只有真去拉起 `voice_session` / `vlm_session` 才需要。如果你的部署方式是「一台机器只跑 HAL driver，会话由另一台机器跑」，光装 driver 这一行就够。

### 3. 配置 LLM / VLM API key

本仓库不内置任何 API key。请到 [硅基流动 API Key 页面](https://cloud.siliconflow.com/account/ak) 创建并添加自己的 API key：

```bash
export SILICONFLOW_API_KEY="你的-api-key"
```

参考平台 / 参考模型：

| 用途 | 参考平台 | 参考模型 |
| --- | --- | --- |
| 语音意图识别 | SiliconFlow / 硅基流动 (`https://api.siliconflow.cn/v1`) | `Qwen/Qwen3-30B-A3B-Instruct-2507` |
| 视觉语音规划 | SiliconFlow / 硅基流动 (`https://api.siliconflow.cn/v1`) | `Qwen/Qwen3-VL-30B-A3B-Instruct` |

如果只跑 `voice_skill` / `voice_speak` 这类不调用大模型的冒烟测试，可以先不配 key；真正启动 `voice_session` / `vlm_session` 时需要配置。

### 4. 把插件注册进 PhyAgentOS 的 HAL registry

PhyAgentOS 通过 `~/.PhyAgentOS/plugins/registry.json` 发现外部 HAL driver。注册本插件就是**一行 Python**，调用 `hal.plugins.register_plugin`（PhyAgentOS 目前没有 `paos plugin` 子命令；这正是 ReKep 等所有外部插件用的同一套 API）：

```bash
cd ../PhyAgentOS
python -c "from hal.plugins import register_plugin; \
spec = register_plugin('../PhyAgentOS-unitree-g1-voice-plugin'); \
print('registered:', spec.driver_name, '→', spec.module_path + '.' + spec.class_name)"
```

正常输出：

```
registered: g1_voice → unitree_g1_voice_plugin.driver.UnitreeG1VoiceDriver
```

注册表落在 `~/.PhyAgentOS/plugins/registry.json`，每次插件代码或 `PhyAgentOS_plugin.toml` 改了之后再跑一次同样命令即可刷新。

> `g1_server/skills.json` 镜像的一致性由 `tests/test_skills_sync.py` 守护；只有当 `unitree_g1_voice_plugin/skills/skills.json` 真的变了，你才需要重 `scp -r g1_server/* ...`。

### 5. 两个终端起闭环

**终端 1 — HAL 看门狗 (Track B)：**

```bash
conda activate g1_voice_demo
cd ../PhyAgentOS
python hal/hal_watchdog.py \
  --driver g1_voice \
  --driver-config ../PhyAgentOS-unitree-g1-voice-plugin/configs/g1_voice.driver.json
```

先按你的机器人 IP / 摄像头端口 / `allow_unsafe` 改一下 `configs/g1_voice.driver.json`。

**终端 2 — 大脑 Agent (Track A)：**

```bash
conda activate g1_voice_demo
paos agent
```

这就齐了。在 agent 提示符里说自然语言，agent 会往 `~/.PhyAgentOS/workspace/ACTION.md` 追加一段 JSON action 块；watchdog 会立刻把它读出来分发给 `UnitreeG1VoiceDriver.execute_action`，结果回写到 `ACTION.md`，场景状态追加到 `ENVIRONMENT.md`。

#### 跳过 `paos agent`，直接手写 `ACTION.md` 做最小冒烟测试

想先确认整条链路通了再配 LLM API key？保持终端 1 的 `hal_watchdog` 跑着，新开一个终端把下面这段写进 `~/.PhyAgentOS/workspace/ACTION.md`：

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

约 1 秒内终端 1 会刷出：

```
[HAL Watchdog ...] Action: 'voice_skill'  params={'skill': 'wave_hand', 'reply': '你好'}
[HAL Watchdog ...] Result: OK: voice_skill wave_hand: {"client": "loco", "codes": [["WaveHand", 0]], "method": "WaveHand", "reply": "你好", "skill": "wave_hand", "status": "ok", "tts_code": 0}
[HAL Watchdog ...] ENVIRONMENT.md updated.
[HAL Watchdog ...] ACTION.md updated.
```

…同时 G1 真的会挥手 + 板载 TTS 说"你好"。同一个 `ACTION.md` 会被自动改写成 `status: "completed"` + 多出一段 `result` 字段。这是验证「插件 → driver → HTTP → 板载动作服务器」整条链路最简单的端到端检查 —— **本仓库的作者就是用同一段 JSON 在本地实测通过的**。

## 五种 action_type

| `action_type`    | 作用                                                                  | 是否同步           |
| ---------------- | --------------------------------------------------------------------- | ------------------ |
| `voice_skill`    | 单技能调用（如 `wave_hand`、`walk_forward_short`）                    | 是                 |
| `voice_speak`    | 通过 G1 板载 TTS 说一段文本                                            | 是                 |
| `voice_stop`     | 停掉当前正在播放的语音                                                | 是                 |
| `voice_session`  | 后台拉起 voice_only runtime                                           | 否；返回 PID        |
| `vlm_session`    | 后台拉起 vision_voice runtime                                         | 否；返回 PID        |

### 通过 `ACTION.md` 触发 driver（PhyAgentOS 的标准方式）

`hal_watchdog` 不停轮询 `<workspace>/ACTION.md`，把里面**第一条 `status=pending` 的 action** 派发给 driver 执行。线格式由 `PhyAgentOS/utils/action_queue.py` 固定：

* JSON **必须**包在 ` ```json ` 围栏块里（watchdog 用围栏当分隔符，外面写啥都被忽略）
* 参数字段叫 **`parameters`**，不是 `params`
* 每条 action 必须有 `action_type` + `parameters` + `status`（默认 `pending`）；`actions` 是数组

最小可触发的 `ACTION.md`（让 G1 挥手并说一句"你好"）：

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

watchdog 派发完之后会把这同一个文件改写成 `status: "completed"`（或 `"failed"` / `"cancelled"`）并加上 `result` 字段。**不要靠手写 JSON 反复触发** —— 推荐路径是终端 2 跑 `paos agent`，让大脑 agent 自动写。手写只用于排错。

`voice_safe` 字段从 `skills.json` 强制校验（默认 = 安全；只有显式标注 `voice_safe: false` 的危险动作如 `walk_forward` / `damp` 会被屏蔽）。在 driver 配置里把 `allow_unsafe=true` 才放行。

#### 启动 voice-only 会话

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

会话每轮往 `<workspace>/LESSONS.md` 追加一条记录，agent 之后可以自己读。

#### 启动 vision + voice 会话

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

会话往 `<workspace>/ENVIRONMENT.md` 追加 VLM 观察、往 `<workspace>/ACTION.md` 追加每步动作日志。

### FAQ — 我手写 JSON 进 `ACTION.md`，怎么变成 `failed` / `missing skill` / 直接 `complete + skip` 了？

watchdog 看到一条 pending 的 action 就立刻分发，driver 返回 `ERROR: ...` 字符串后，PhyAgentOS 用 `infer_terminal_status()` 把它判成 `failed`，回写 `ACTION.md`。下一轮再看一眼：没有 pending 的 action 了，watchdog 就安静 idle（如果加了 `--verbose-idle` 才会打印 `Action.md has no pending actions - skipping.`）。所以"complete"和"skip"本身**不是错**——出错信号在 `Result: ERROR: ...` 那一行，以及落回 `ACTION.md` 里 `status: "failed"` + `result` 字段。

最常见的真因：

| 你看到的日志或 `result` 字段                                  | 真正原因                                                           | 怎么修                                                                            |
| ------------------------------------------------------------ | ------------------------------------------------------------------ | --------------------------------------------------------------------------------- |
| `ACTION.md contains unreadable action data - skipping`        | JSON 没包在 ` ```json ... ``` ` 围栏里                             | 加上围栏；围栏外面随便写注释都行，但围栏本身必须有                                |
| `Result: ERROR: voice_skill: missing 'skill'`                 | 你写的是 `"params"` 而不是 `"parameters"`，driver 实际收到 `{}`     | 改成 `"parameters"`（PhyAgentOS 协议）                                            |
| `Result: ERROR: voice_skill: unknown skill 'xxx'`             | 技能名拼错 / 不在 `skills.json` 里                                  | 看 `unitree_g1_voice_plugin/skills/skills.json`，只有那 33 个 key 有效            |
| `Result: ERROR: voice_skill: 'walk_forward_short' is not voice_safe` | 该技能在 `skills.json` 里被显式标了 `voice_safe: false`         | 在 `configs/g1_voice.driver.json` 里设 `"allow_unsafe": true`，重启 watchdog       |
| `Result: ERROR: unknown action_type 'wave_hand'`              | 把技能名当成 `action_type` 写了；driver 总共只认 5 个 `action_type` | `action_type` 写 `voice_skill`，技能名放进 `parameters.skill`                     |
| `Action.md has no pending actions - skipping.`               | 启动 watchdog 时加了 `--verbose-idle`，它在打印空轮询状态           | 不是错；不想刷屏就去掉 `--verbose-idle`，要再触发就重新写一条 `status: "pending"` 的 action |

watchdog 日志里 `Action: 'voice_skill'  params={...}` 看上去像写错的 `params`，那是 `hal_watchdog.py` 里临时变量的名字，磁盘上 `ACTION.md` 的 JSON 字段必须是 `parameters` —— 别被这一行带跑偏。

## 测试

测试不依赖硬件，用 mock 过的 `G1Client`：

```bash
pip install pytest
pytest -q
```

`tests/test_skills_sync.py` 一旦发现 `g1_server/skills.json` 和 `unitree_g1_voice_plugin/skills/skills.json` 不一致就会失败。修复方式：直接 `cp unitree_g1_voice_plugin/skills/skills.json g1_server/skills.json`（或者跑可选的 `scripts/deploy_g1_voice_plugin.py`）。

## 许可证

MIT。
