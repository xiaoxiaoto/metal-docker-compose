# MOSS-Transcribe-Diarize Gate · 音频标准化、长音频切片与转写门禁 Sidecar

本目录为 [`moss-transcribe-diarize`](../moss-transcribe-diarize/README.md) 提供 **macOS 原生 `launchctl` Sidecar**（`com.local.moss-transcribe-diarize-gate`，监听 `127.0.0.1:9018`，复用共享后端 Python，日志位于 `~/Library/Logs/moss-transcribe-diarize-gate*.log`），**与主模型共享同一动态生命周期**（随主模型冷启动按需拉起、空闲卸载或 `./stop.sh moss` 时同步停止）。

请求路径：Nginx `@moss` → 生命周期代理 `127.0.0.1:9000` → `/v1/audio/transcriptions` 经 `path_upstreams` 转发本 Sidecar `9018` → MOSS 主模型 `9005`（`/v1/models` 直连 `9005`，冷态保持 503 不误唤醒）。

## 核心能力

1. **前置音频标准化与静音谷切片**（默认开启，短音频零切片直通）：
   - 已是 16 kHz 单声道 PCM16 WAV 时零重编码直通；其他采样率/声道/格式经 `ffmpeg` 自动规整为 16 kHz 单声道 WAV；
   - 音频时长超过 `MOSS_GATE_CHUNK_THRESHOLD_S`（默认 90 秒）时，按最低能量静音谷自动切分（目标约 60 秒/段），规避 8192 上下文尾部截断，转写后自动偏移合并 `segments` 时间轴与 `text`。
2. **转写与时间轴门禁及局部自愈重试**（默认对 `json` / `diarized_json` / `verbose_json` 开启）：
   - 校验 `text` 非空（对活跃语音占比 ≥ 25% 且 ≥ 1.5 秒的音频拦截 `empty_speech`）、字符语速异常（`hallucination_rate`）、Whisper 类 n-gram 死循环复读（`repetition_loop`）；
   - `diarized_json` 额外校验 `segments` 时间戳边界（`timestamp_oob`）与单调递增（`non_monotonic_segments`）；
   - 单个切片未通过门禁时，仅对该切片适度提高 `temperature`（步进 +0.2，上限 0.5）自愈重跑，保留最优结果，并在响应头返回 `X-MOSS-Frontend`、`X-MOSS-Quality-Gate`、`X-MOSS-Quality-Attempts`、`X-MOSS-Quality-Score`、`X-MOSS-Chunks`（降级返回时附带 `X-MOSS-Quality-Reason`）。

## 请求级控制（可选表单 `gate` JSON 字段）

可在 `/v1/audio/transcriptions` 的 multipart 表单中附加 `gate` JSON 字符串按次覆盖（Sidecar 转发主模型前剥离该字段）：

| 字段 | 类型 | 说明 |
|---|---|---|
| `preprocess` | bool | 是否执行 16 kHz 单声道 WAV 规整 |
| `gate` | bool | 是否启用转写与时间轴门禁 |
| `chunk` | bool | 是否对超长音频启用静音谷切片 |
| `chunk_threshold_s` | float (≥20) | 触发切片的音频时长阈值（秒） |
| `max_retries` | int (0..4) | 单切片最大自愈重试次数 |
| `strict` | bool | 重试仍未通过时是否返回 HTTP 502（默认 false，返回最优样本） |

## 启停与检查

根目录 `./start.sh moss`、`./start.sh dynamic`、`./start.sh all` 会自动准备本 Sidecar；也可单独启停：

```bash
./start.sh mossgate
./stop.sh mossgate
```

健康检查：

```bash
curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  'http://127.0.0.1:9018/health'
```

统一入口转写与说话人分离示例沿用 [`../moss-transcribe-diarize/README.md`](../moss-transcribe-diarize/README.md)。
