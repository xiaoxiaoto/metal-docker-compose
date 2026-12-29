# SeedVR2 Gate · 前置规整与有参考画质门禁 Sidecar

本目录为 [`seedvr2`](../seedvr2/README.md) 提供 **macOS 原生 `launchctl` Sidecar**（`com.local.seedvr2-gate`，监听 `127.0.0.1:9016`，复用共享后端 Python，日志位于 `~/Library/Logs/seedvr2-gate*.log`），**与主模型共享同一动态生命周期**（随主模型冷启动按需拉起、空闲卸载或 `./stop.sh seedvr2` 时同步停止）。

请求路径：Nginx `@seedvr2` → 生命周期代理 `127.0.0.1:9000` → `/v1/images/edits` 与 `/v1/videos/sync` 经 `path_upstreams` 转发本 Sidecar `9016` → SeedVR2 主模型 `9008`（`/v1/models` 直连 `9008`，冷态保持 503 不误唤醒）。

## 核心能力

1. **前置准入与规整**（默认开启）：
   - 自动将 `prompt` 修正为 SeedVR2 要求的单空格 `' '`；
   - 校验并将 `size` 对齐至 16 的倍数，拦截超过单帧 `407,040` 像素的输入或目标尺寸；
   - 短视频入口通过 `ffprobe` / `ffmpeg` 自动检测 VFR（可变帧率）并规整为 CFR，修复完成后可选无损回封源视频音轨（`SEEDVR2_GATE_REMUX_AUDIO=true`）。
2. **有参考保真画质门禁与自愈重试**（默认开启）：
   - 以输入原图/原视频为低频参考，将输出下采样回源尺寸后计算 PSNR、亮度 SSIM、通道均值色偏（`color_drift`）与拉普拉斯锐度，并检查可解码性、尺寸匹配及纯黑/纯白/低方差塌缩；
   - 短视频额外检查黑帧/低方差帧占比、相邻帧冻结（`freeze_ratio`）与剧烈亮度闪烁（`flicker_ratio`）；
   - 未通过时在预算内轮换 `seed` 重试（默认最多重试 2 次，末次重试自动切换 `generator_device=cpu`），保留得分最高样本并在响应头返回 `X-SeedVR2-Frontend`、`X-SeedVR2-Quality-Gate`、`X-SeedVR2-Quality-Attempts`、`X-SeedVR2-Quality-Score`（视频附带 `X-SeedVR2-Audio-Remux`，降级返回时附带 `X-SeedVR2-Quality-Reason`）。

## 请求级控制（可选表单 `gate` JSON 字段）

可在 `/v1/images/edits` 或 `/v1/videos/sync` 的 multipart 表单中附加 `gate` JSON 字符串按次覆盖（Sidecar 转发主模型前剥离该字段）：

| 字段 | 类型 | 说明 |
|---|---|---|
| `preprocess` | bool | 是否执行前置规整（单空格 prompt、16 倍数对齐、VFR→CFR） |
| `gate` | bool | 是否启用有参考画质门禁 |
| `remux_audio` | bool | 视频修复后是否无损回封源音轨 |
| `max_retries` | int (0..5) | 画质门禁自愈最大重试次数 |
| `strict` | bool | 重试仍未通过时是否返回 HTTP 502（默认 false，返回最优样本） |
| `min_psnr_db` | float (≥0) | 下采样参考 PSNR 最低阈值（dB） |
| `min_ssim` | float (≥0) | 下采样参考亮度 SSIM 最低阈值 |
| `max_color_drift` | float (≥0) | 通道均值最大允许色偏（0..255） |

## 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `SEEDVR2_GATE_UPSTREAM_URL` | `http://127.0.0.1:9008` | SeedVR2 主模型地址 |
| `SEEDVR2_GATE_PREPROCESS` | `true` | 默认开启前置规整 |
| `SEEDVR2_GATE_QUALITY_GATE` | `true` | 默认开启画质门禁 |
| `SEEDVR2_GATE_REMUX_AUDIO` | `true` | 默认回封源视频音轨 |
| `SEEDVR2_GATE_MAX_RETRIES` | `2` | 最大重试次数 |
| `SEEDVR2_GATE_STRICT` | `false` | 是否启用严格拒绝模式 |
| `SEEDVR2_GATE_MIN_IMAGE_PSNR` | `16.0` | 图片参考 PSNR 阈值（dB） |
| `SEEDVR2_GATE_MIN_IMAGE_SSIM` | `0.55` | 图片参考 SSIM 阈值 |
| `SEEDVR2_GATE_MIN_VIDEO_PSNR` | `15.0` | 视频参考 PSNR 阈值（dB） |
| `SEEDVR2_GATE_MIN_VIDEO_SSIM` | `0.50` | 视频参考 SSIM 阈值 |
| `SEEDVR2_GATE_MAX_COLOR_DRIFT` | `35.0` | 最大允许 RGB 均值色偏 |
| `SEEDVR2_GATE_RETRY_BUDGET` | `900` | 重试总时间预算（秒） |
| `SEEDVR2_GATE_UPSTREAM_TIMEOUT` | `1740` | 上游单次请求超时（秒） |

## 启停与检查

根目录 `./start.sh seedvr2`、`./start.sh dynamic`、`./start.sh all` 会自动准备本 Sidecar；也可单独启停：

```bash
./start.sh seedvr2gate
./stop.sh seedvr2gate
```

健康检查：

```bash
curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  'http://127.0.0.1:9016/health'
```

统一入口图片超分与短视频修复示例沿用 [`../seedvr2/README.md`](../seedvr2/README.md)。
