# PaddleOCR-VL-1.8 Gate · 图像规整、长图切条与输出防复读门禁 Sidecar

本目录为 [`paddleocr-vl-1.8`](../paddleocr-vl/README.md) 提供 **macOS 原生 `launchctl` Sidecar**（`com.local.paddleocr-vl-gate`，监听 `127.0.0.1:9019`，复用共享后端 Python，日志位于 `~/Library/Logs/paddleocr-vl-gate*.log`），**与主模型共享同一动态生命周期**（随主模型冷启动按需拉起、空闲卸载或 `./stop.sh paddleocr` 时同步停止）。

请求路径：Nginx `@paddleocr` → 生命周期代理 `127.0.0.1:9000` → `/v1/chat/completions` 经 `path_upstreams` 转发本 Sidecar `9019` → PaddleOCR-VL-1.8 主模型 `9006`（`/v1/models` 直连 `9006`，冷态保持 503 不误唤醒）。

## 核心能力

1. **前置图像规整、任务提示护栏与长图自动切条**（默认开启）：
   - 将常见自然语言任务提示规范为官方四类前缀（`OCR:`、`Table Recognition:`、`Formula Recognition:`、`Chart Recognition:`），已有官方前缀保持原样；
   - 对内嵌 `data:image/...` 图片自动执行 EXIF 方向矫正与安全像素缩放（默认上限 `2048×2048`）；
   - 当长截图满足高宽比 ≥ `2.2` 且高度 > `1600 px` 时，按水平空白谷自动切条，逐条识别后拼接文本并累加 `usage`。
2. **输出结构与防复读门禁及自愈重试**（默认对非流式请求开启；流式 SSE 零缓冲透传并标 `bypassed-stream`）：
   - 校验 `finish_reason=stop`、非空输出、行级与 n-gram 死循环复读（`repetition_loop`），以及表格 HTML 标签闭合（`unbalanced_table_tags`）与公式花括号配对（`unbalanced_formula_braces`）；
   - 未通过时先小幅提高 `repetition_penalty` 与 `temperature` 重试；若本地 `data:` 图片仍因 `finish_length` 或 `repetition_loop` 失败，自动按水平空白谷二分切图重跑拼接，响应头返回 `X-PaddleOCR-Frontend`、`X-PaddleOCR-Quality-Gate`、`X-PaddleOCR-Quality-Attempts`、`X-PaddleOCR-Quality-Score`、`X-PaddleOCR-Tiles`（降级返回时附带 `X-PaddleOCR-Quality-Reason`）。

## 请求级控制（可选顶层 `gate` 对象）

可在 `/v1/chat/completions` 请求 JSON 顶层附加 `gate` 对象按次覆盖（Sidecar 转发主模型前剥离该字段）：

| 字段 | 类型 | 说明 |
|---|---|---|
| `preprocess` | bool | 是否执行提示词规范化与本地图片 EXIF/缩放预处理 |
| `gate` | bool | 是否启用输出结构与防复读门禁 |
| `auto_tile` | bool | 是否对超长本地图片自动切条及失败二分兜底 |
| `max_retries` | int (0..4) | 单切片最大自愈重试次数 |
| `strict` | bool | 重试仍未通过时是否返回 HTTP 502（默认 false，返回最优样本） |

## 启停与检查

根目录 `./start.sh paddleocr`、`./start.sh dynamic`、`./start.sh all` 会自动准备本 Sidecar；也可单独启停：

```bash
./start.sh paddleocrgate
./stop.sh paddleocrgate
```

健康检查：

```bash
curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  'http://127.0.0.1:9019/health'
```

统一入口文档识别示例沿用 [`../paddleocr-vl/README.md`](../paddleocr-vl/README.md)。
