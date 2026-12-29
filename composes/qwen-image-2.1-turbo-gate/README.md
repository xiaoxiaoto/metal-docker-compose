# Qwen-Image-2.1-Turbo Gate · 前置规整与图像质量门禁 Sidecar

本目录为 [`qwen-image-2.1-turbo`](../qwen-image-2.1-turbo/README.md) 提供 **macOS 原生 `launchctl` Sidecar**（`com.local.qwen-image-2.1-turbo-gate`，监听 `127.0.0.1:9017`，复用共享后端 Python，日志位于 `~/Library/Logs/qwen-image-2.1-turbo-gate*.log`），**与主模型共享同一动态生命周期**（随主模型冷启动按需拉起、空闲卸载或 `./stop.sh qwenimage` 时同步停止）。

请求路径：Nginx `@qwenimage` → 生命周期代理 `127.0.0.1:9000` → `/v1/images/generations` 与 `/v1/images/edits` 经 `path_upstreams` 转发本 Sidecar `9017` → Qwen-Image 主模型 `9007`（`/v1/models` 直连 `9007`，冷态保持 503 不误唤醒）。

## 核心能力

1. **前置规整与安全 HTTPS 重定向解析**（默认开启，零本地显存）：
   - 清理 `prompt` 不可见/控制字符；校验并将 `size` 对齐至 16 的倍数，拦截超过安全像素上限（默认 `2048×2048`）的请求；
   - `/v1/images/edits` 的 `url` 字段默认执行逐跳公网 HTTPS 校验与重定向解析（拒绝私网/回环/非 HTTPS 地址），避免上游不跟随重定向导致拉图失败；
   - 若配置了外部 OpenAI 兼容 API（`QWEN_IMAGE_GATE_API_BASE` + `QWEN_IMAGE_GATE_API_KEY`），可选执行零本地内存的提示词润色（不在 30.21 GiB 主模型驻留期间唤醒第二套本地大模型）。
2. **零显存图像质量门禁与自愈重试**（默认开启）：
   - 同时支持 `response_format=file`（原始 PNG）与 `response_format=b64_json`（解码 `data[*].b64_json`）；
   - 使用 `Pillow + numpy` 执行 L0/L1 检查：图片可解码性、尺寸匹配、非有限值、RGBA 有效可见像素占比（`empty_alpha`）、纯黑/纯白塌缩（`black_or_white_collapse`）、低方差灰雾（`low_variance_fog`）、严重模糊塌陷（`severe_blur`，拉普拉斯锐度 < `min_sharpness`）、单通道色偏塌陷（`color_channel_collapse`）、过曝削波（`overexposed_or_clipped`）与 2×2 棋盘格伪影（`checkerboard_artifact`）；
   - **L2 外部 VLM 图文对齐级联裁判（零本地显存，默认关闭）**：当 `QWEN_IMAGE_GATE_VLM_JUDGE=true`（或请求级 `gate.vlm_judge=true`）且已配置外部 API 时，仅在 L0/L1 通过后把 512px 缩略图送外部 VLM（默认 `qwen-vl-max`）校验图文对齐与视觉畸变（`vlm_misaligned`/`vlm_low_quality`/`vlm_visual_artifacts`），未通过自动轮换 `seed` 重试；
   - 未通过时在预算内轮换 `seed` 重试（默认最多重试 2 次），保留得分最高样本并在响应头返回 `X-QwenImage-Frontend`、`X-QwenImage-Quality-Gate`、`X-QwenImage-Quality-Attempts`、`X-QwenImage-Quality-Score`（降级返回时附带 `X-QwenImage-Quality-Reason`）。

## 请求级控制（可选 `gate` 参数）

可在 `/v1/images/generations` 的 JSON 顶层或 `/v1/images/edits` 的 multipart 表单 `gate` JSON 字符串中按次覆盖（Sidecar 转发主模型前剥离该字段）：

| 字段 | 类型 | 说明 |
|---|---|---|
| `preprocess` | bool | 是否执行前置规整与重定向解析 |
| `enhance` | bool | 是否调用外部 API 润色提示词（需已配置 `API_BASE`/`API_KEY`） |
| `gate` | bool | 是否启用零显存图像质量门禁 |
| `vlm_judge` | bool | 是否在 L0/L1 通过后启用 L2 外部 VLM 图文对齐裁判（需已配置外部 API） |
| `max_retries` | int (0..5) | 质量门禁自愈最大重试次数 |
| `strict` | bool | 重试仍未通过时是否返回 HTTP 502（默认 false，返回最优样本） |
| `min_std` | float (≥0) | 最小像素标准差阈值（防灰雾塌缩） |
| `min_sharpness` | float (≥0) | 最小拉普拉斯锐度阈值（防严重模糊塌陷） |
| `max_checkerboard` | float (≥0) | 最大允许 2×2 棋盘格伪影比值 |

## 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `QWEN_IMAGE_GATE_UPSTREAM_URL` | `http://127.0.0.1:9007` | Qwen-Image 主模型地址 |
| `QWEN_IMAGE_GATE_PREPROCESS` | `true` | 默认开启前置规整 |
| `QWEN_IMAGE_GATE_QUALITY_GATE` | `true` | 默认开启图像门禁 |
| `QWEN_IMAGE_GATE_RESOLVE_REDIRECTS` | `true` | `/v1/images/edits` 是否解析公网 HTTPS 重定向 |
| `QWEN_IMAGE_GATE_MAX_PIXELS` | `4194304` | 单图最大像素上限（默认 2048×2048） |
| `QWEN_IMAGE_GATE_MIN_STD` | `6.0` | 最小像素标准差阈值 |
| `QWEN_IMAGE_GATE_MIN_SHARPNESS` | `8.0` | 最小拉普拉斯锐度阈值（防严重模糊） |
| `QWEN_IMAGE_GATE_MAX_CHECKERBOARD` | `3.5` | 最大棋盘格伪影比值 |
| `QWEN_IMAGE_GATE_VLM_JUDGE` | `false` | 是否启用 L2 外部 VLM 图文对齐裁判（需已配置 `API_BASE`/`API_KEY`） |
| `QWEN_IMAGE_GATE_VLM_MODEL` | `qwen-vl-max` | L2 外部 VLM 裁判模型名 |
| `QWEN_IMAGE_GATE_VLM_MIN_ALIGNMENT` | `3` | L2 VLM 图文对齐最低通过分（`1..5`） |
| `QWEN_IMAGE_GATE_VLM_MIN_QUALITY` | `3` | L2 VLM 视觉质量最低通过分（`1..5`） |
| `QWEN_IMAGE_GATE_MAX_RETRIES` | `2` | 最大重试次数 |
| `QWEN_IMAGE_GATE_STRICT` | `false` | 是否启用严格拒绝模式 |
| `QWEN_IMAGE_GATE_API_BASE` | 空 | 可选外部 OpenAI 兼容 API 基地址 |
| `QWEN_IMAGE_GATE_API_KEY` | 空 | 可选外部 API Key |
| `QWEN_IMAGE_GATE_API_MODEL` | `qwen-plus` | 可选外部提示词润色模型名 |

## 启停与检查

根目录 `./start.sh qwenimage`、`./start.sh dynamic`、`./start.sh all` 会自动准备本 Sidecar；也可单独启停：

```bash
./start.sh qwenimagegate
./stop.sh qwenimagegate
```

健康检查：

```bash
curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  'http://127.0.0.1:9017/health'
```

统一入口文生图与图片编辑示例沿用 [`../qwen-image-2.1-turbo/README.md`](../qwen-image-2.1-turbo/README.md)。
