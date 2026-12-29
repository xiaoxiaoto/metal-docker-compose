# YuE2-3B Gate · 歌词预处理、自动 ABC 规划与 48 kHz 立体声门禁 Sidecar

本目录为 [`yue2-3b`](../yue2-3b/README.md) 提供 **macOS 原生 `launchctl` Sidecar**（`com.local.yue2-3b-gate`，监听 `127.0.0.1:9015`，复用共享后端 Python，日志位于 `~/Library/Logs/yue2-3b-gate*.log`），**与主模型共享同一动态生命周期**（随主模型冷启动按需拉起、空闲卸载或 `./stop.sh yue2` 时同步停止）。

请求路径：Nginx `@yue2` → 生命周期代理 `127.0.0.1:9000` → `/v1/audio/speech` 经 `path_upstreams` 转发本 Sidecar `9015` → YuE2 主模型 `9004`（`/v1/models` 直连 `9004`，冷态保持 503 不误唤醒）。

## 核心能力

1. **歌词与风格预处理**（默认开启）：清理零宽与控制字符，将常见中文段落标记（如 `[主歌]`、`[副歌]`、`[间奏]`、`[尾奏]`）规范为 `[Verse]`、`[Chorus]`、`[Inst]`、`[Outro]`；若整段歌词缺少任何段落标记则自动前置 `[Verse]`。
2. **在线自动 ABC 规划**（默认开启）：当 `extra_params.cot` 为 `full` 或 `melody` 且客户端未提供 `extra_params.abc` 时，复用 [`../yue2-3b/yue2_planning.py`](../yue2-3b/yue2_planning.py) 经 `9004/v1/completions` 自动生成乐谱，并严格校验 `finish_reason=stop` 与真实 `ABC_END` 自然终止；未自然结束时轮换 `seed` 重规划，不把截断乐谱送入合成。
3. **48 kHz 立体声质量门禁与自愈重试**（默认对非流式 WAV 开启）：
   - 校验 WAV 可解码、48 kHz、双声道、有限值、时长 ≥ 1 秒、非静音与有效活跃帧占比、尾段长静音（≥ 10 秒曲目尾段静音 > 6 秒）、削波/4x 真峰值 dBTP、ITU-R BS.1770-4 综合响度（LUFS）、双声道反相相关性与尾段死循环重复包络；
   - 当 `max_new_tokens >= 500` 或未指定时默认校验 `X-Audio-Truncated: false`（短预算调试请求默认不因截断触发重试，可通过 `gate.check_truncated` 显式覆盖）；
   - 可选联动 `moss-transcribe-diarize` 抽检歌词覆盖率（默认关闭，仅在主机空闲内存 ≥ `YUE2_GATE_ASR_MIN_FREE_GIB` 时触发，并在低内存时自动卸载 MOSS）；
   - 未通过时在预算内轮换 `seed` 重试（默认最多重试 2 次），保留得分最高样本并在响应头返回 `X-Yue2-Frontend`、`X-Yue2-ABC`、`X-Yue2-Quality-Gate`、`X-Yue2-Quality-Attempts`、`X-Yue2-Quality-Score`（降级返回时附带 `X-Yue2-Quality-Reason`）。

## 请求级控制（可选顶层 `gate` 对象）

可在 `/v1/audio/speech` 请求 JSON 顶层附加 `gate` 对象按次覆盖（Sidecar 转发主模型前剥离该字段）：

| 字段 | 类型 | 说明 |
|---|---|---|
| `preprocess` | bool | 是否执行歌词/风格规范化 |
| `auto_abc` | bool | `cot=full/melody` 缺 `abc` 时是否自动规划 |
| `gate` | bool | 是否启用输出质量门禁 |
| `check_truncated` | bool | 是否将 `X-Audio-Truncated: true` 判为门禁失败 |
| `asr` | bool | 是否启用 MOSS ASR 歌词覆盖率检查 |
| `min_lyric_cov` | float (0..1) | ASR 歌词覆盖率最低阈值 |
| `max_retries` | int (0..5) | 合成自愈最大重试次数 |
| `abc_max_retries` | int (0..5) | 自动 ABC 规划最大重试次数 |
| `strict` | bool | 重试仍未通过时是否返回 HTTP 502（默认 false，返回最优样本） |

## 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `YUE2_GATE_UPSTREAM_URL` | `http://127.0.0.1:9004` | YuE2 主模型地址 |
| `YUE2_GATE_LIFECYCLE_URL` | `http://127.0.0.1:9000` | 生命周期管理器地址 |
| `YUE2_GATE_MODEL_DIR` | `~/.cache/modelscope/hub/models/m-a-p/YuE2-3B` | `qwen.tiktoken` 所在目录 |
| `YUE2_GATE_PREPROCESS` | `true` | 默认开启歌词预处理 |
| `YUE2_GATE_AUTO_ABC` | `true` | 默认开启自动 ABC 规划 |
| `YUE2_GATE_QUALITY_GATE` | `true` | 默认开启声学门禁 |
| `YUE2_GATE_CHECK_TRUNCATED` | `true` | 默认在长预算下检查截断头 |
| `YUE2_GATE_ASR_GATE` | `false` | 默认关闭 ASR 歌词检查 |
| `YUE2_GATE_ASR_MIN_FREE_GIB` | `12` | 触发 ASR 检查所需主机最低空闲内存（GiB） |
| `YUE2_GATE_ASR_AUTO_UNLOAD` | `auto` | ASR 检查后卸载策略（`auto`/`true`/`false`） |
| `YUE2_GATE_MAX_RETRIES` | `2` | 合成门禁最大重试次数 |
| `YUE2_GATE_ABC_MAX_RETRIES` | `2` | ABC 规划最大重试次数 |
| `YUE2_GATE_STRICT` | `false` | 是否启用严格拒绝模式 |

## 启停与检查

根目录 `./start.sh yue2`、`./start.sh dynamic`、`./start.sh all` 会自动准备本 Sidecar；也可单独启停：

```bash
./start.sh yue2gate
./stop.sh yue2gate
```

健康检查：

```bash
curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  'http://127.0.0.1:9015/health'
```

统一入口推理示例沿用 [`../yue2-3b/README.md`](../yue2-3b/README.md)；启用在线自动 ABC 时可直接传 `"extra_params":{"cot":"full"}` 而无需手写 `abc`。
