# G1 Action Server

跑在 G1 机器人上的 Flask HTTP 服务，把 `skills.json` 里的高层动作描述映射到
Unitree SDK 的 `LocoClient` / `G1ArmActionClient` / `AudioClient` /
`MotionSwitcherClient`，以 JSON-over-HTTP 暴露给 agent 主机端的 driver / runtime。

> **本目录是独立部署单元**。它用 `scp` 整体上传到 G1 上，与插件主体（agent
> 主机侧的 `unitree_g1_voice_plugin/` 包 + `runtime/`）走 HTTP 解耦。
>
> **`g1_server/skills.json` 是 `unitree_g1_voice_plugin/skills/skills.json`
> 的部署副本**（不是源），不要在 G1 上手改。修改请改插件包里的源文件，
> 然后重新跑 `scripts/deploy_g1_voice_plugin.py` 同步部署。
> tests/ 里有一个一致性检查防止两份文件偏移（见 README_zh §测试）。

监听 `0.0.0.0:8090`，端点：

| Method | Path | 作用 |
|---|---|---|
| GET | `/health` | 探活 + 返回 `fsm_id` / `skills_loaded` / `allow_unsafe` 等状态 |
| GET | `/skills` | 返回 skills.json 的全部技能元信息（去掉 `_meta`） |
| POST | `/execute` | 执行一条 skill；body: `{"skill": "name", "reply": "...", "speak": true, "allow_unsafe": false, "step_replies": [...]}` |
| POST | `/speak` | 单纯播 TTS，不执行动作；body: `{"text": "..."}` |
| POST | `/stop` | 调 `LocoClient.StopMove()` 急停（不退出主控） |

> **异步 TTS 注意**：`/speak` 和 `/execute` 里的 TTS 都是异步入队的，请求一发就
> 返回，声音还在嘴里。客户端有自己的 `_speak_and_wait` 估算时长再下发动作，
> 服务端不阻塞。

---

## 1. 安装

### 1.1 先确认 `unitree_sdk2_python` 已装

`unitree_sdk2py` **不在 PyPI**，必须从 Unitree 官方源码装。先检测：

```bash
# G1 shell（arm64 Linux）
python3 -c "import unitree_sdk2py" && echo "SDK OK" || echo "SDK MISSING — install below"
```

如果显示 `SDK MISSING`，按官方步骤装一次（参考
<https://github.com/unitreerobotics/unitree_sdk2_python>）：

```bash
sudo apt install python3-pip          # pip3 缺失时才需要
cd ~
git clone https://github.com/unitreerobotics/unitree_sdk2_python.git
cd unitree_sdk2_python
pip3 install -e .
```

如果报 `Could not locate cyclonedds. Try to set CYCLONEDDS_HOME ...`，按官方
FAQ 先编译 cyclonedds（详细命令见仓库主 README 或
<https://github.com/eclipse-cyclonedds/cyclonedds>），再 `export CYCLONEDDS_HOME=...`
重新 `pip3 install -e .`。

### 1.2 装 g1_server 自己的依赖

```bash
cd ~/g1_voice_server
pip3 install -r requirements.txt
```

## 2. 启动

```bash
cd ~/g1_voice_server
python3 g1_action_server.py \
  --iface enP8p1s0 \
  --auto-mode ai \
  --allow-unsafe \
  --volume 100
```

> **不要加 sudo**。`unitree_sdk2_python` 以普通用户身份就能绑 DDS 网卡，
> 用 sudo 反而会切到 root 的 PYTHONPATH，找不到刚刚 `pip3 install -e .` 的
> `unitree_sdk2py`。

参数：

- `--iface enP8p1s0` —— Unitree SDK 初始化用的网卡名（按你 G1 实际网卡改）
- `--auto-mode ai` —— 启动后自动把 motion switcher 切到 AI 模式（locomotion 才能跑）；
  其它取值 `main_control` / `none`
- `--allow-unsafe` —— 全局放开 `voice_safe=false` 的动作（如 walk/turn）。
  生产环境建议关掉，开发调试时开
- `--volume 100` —— TTS 音量 0~100
- `--skills /path/to/skills.json` —— 自定义 skills.json 路径（默认就是同目录）

启动后从 agent 主机探活：

```bash
curl http://192.168.123.164:8090/health | python3 -m json.tool
```

应该能看到 `"status": "ok"`、`"fsm_id": 801`（AI 模式）、`"loco_initialized": true`、
`"skills_loaded": 33` 之类。

## 3. 把代码同步到 G1

首次部署时先在 G1 上把目标目录建好（`scp -r` 在远端目录不存在时会报
`No such file or directory`）：

```bash
ssh unitree@192.168.123.164 "mkdir -p ~/g1_voice_server"
```

之后从 agent 主机的**插件 repo 根**推 `g1_server/` 下的内容（注意先 `cd`，
scp 源是相对路径）：

```bash
cd PhyAgentOS-unitree-g1-voice-plugin    # 切换到本插件根目录
scp -r g1_server/* unitree@192.168.123.164:~/g1_voice_server/
```

如果你装了 rsync，更推荐用 rsync（带 `--delete` 能清掉远端的过时文件）：

```bash
cd PhyAgentOS-unitree-g1-voice-plugin
rsync -av --delete g1_server/ unitree@192.168.123.164:~/g1_voice_server/
```

只改了 `skills.json` 时也可以单文件 scp。**先在插件根目录跑一次**
`python scripts/deploy_g1_voice_plugin.py --no-register --no-install-deps`
把镜像同步好，再传：

```bash
cd PhyAgentOS-unitree-g1-voice-plugin
scp g1_server/skills.json unitree@192.168.123.164:~/g1_voice_server/skills.json
```

## 4. skills.json 速览

```jsonc
{
  "_meta": { "loco_clip_max_sec": 10.0, ... },
  "skills": {
    "wave_hand":       { "client": "arm_action", "method": "Wave",   "voice_safe": true,  ... },
    "walk_forward":    { "client": "loco",       "method": "Move",   "voice_safe": false, "move_duration_sec": 1.5 },
    "dance":           { "client": "macro",      "steps": [...],     "voice_safe": true },
    ...
  }
}
```

三种 client：

- `loco` —— 调 `LocoClient` 的方法（`Move`/`Start`/`Damp`/`HighStand` 等）
- `arm_action` —— 调 `G1ArmActionClient.ExecuteAction(action_id)`
- `macro` —— 服务端串联多个其它 skill，可带 `step_replies` 边做边说

`voice_safe=false` 的动作只有客户端带 `allow_unsafe=true` 或服务端启动时
带 `--allow-unsafe` 才能触发。

## 5. 排障

- **启动报 `FSM not usable`** —— G1 没站稳，先在板载 App 里站起来再启动 server
- **`/execute` 一直 7404** —— 多半是 motion switcher 没切对模式，看 `/health` 的
  `motion_mode_active`；可以重启 server 加 `--auto-mode ai`
- **TTS 不响** —— `--volume` 可能为 0；或 `audio_initialized: false`，看 server 启动日志

更多硬件 / 网络相关排障见仓库根目录 [`RUN.md`](../RUN.md)。
