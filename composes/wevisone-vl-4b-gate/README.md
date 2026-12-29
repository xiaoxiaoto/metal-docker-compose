# WeVisOne-VL-4B Gate · 前置规整与像素/几何质量门禁 Sidecar

本目录为 [`wevisone-vl-4b`](../wevisone-vl-4b/README.md) 提供 **macOS 原生 `launchctl` Sidecar**（`com.local.wevisone-vl-4b-gate`，监听 `127.0.0.1:9020`，复用共享后端 Python，日志位于 `~/Library/Logs/wevisone-vl-4b-gate*.log`），**与主模型共享同一动态生命周期**（随主模型冷启动按需拉起、空闲卸载或 `./stop.sh wevisone` 时同步停止）。

请求路径：Nginx `@wevisone` → 生命周期代理 `127.0.0.1:9000` → `/v1/chat/completions` 经 `path_upstreams` 转发本 Sidecar `9020` → WeVisOne-VL-4B 主模型 `9009`（`/v1/models` 直连 `9009`，冷态保持 503 不误唤醒）。

## 核心能力

1. **前置准入与规整（默认开启）**：
   - 清理查询词中不可见控制字符；
   - 对内嵌 `data:image/...` 本地图片执行 EXIF 方向矫正与安全像素缩放（默认上限 `4,194,304` 像素，防止超限 413 拒绝）；
   - 普通无 `wevisone_task` 的流式 SSE 请求零缓冲透传并标注 `X-Quality-Gate: bypassed-stream`、`X-Quality-Provenance: unverified`。
2. **输出结构、几何与像素掩码门禁及自愈重试（默认开启）**：
   - **L0 协议与结构**：校验 `finish_reason=stop`、`message.pixel` 任务名/图像尺寸/`objects`（`0..16`）/`predictions` 数量一致，以及 `artifacts` 键集合严格匹配任务白名单；
   - **L1 几何坐标健康度**：校验框/点坐标有限且在图像边界内、`referring` 单对象约束，拦截极小退化框（`< 4 px²`）与检测/定位/计数中的全图退化框（`≥ 98%` 画面面积）；
   - **L1 像素掩码与抠图校验（`segmentation`/`matting`）**：核对 PNG 格式/尺寸/通道，拦截空掩码（`empty_mask`）、全白塌陷掩码（`full_mask_collapse`）、空 `alpha`/`cutout` 通道（`empty_alpha`/`empty_cutout_alpha`）以及多对象完全重合坍塌掩码（`duplicate_mask_collapse`）；
   - 未通过时在预算内微调 `temperature` 与 `repetition_penalty` 自愈重试（默认最多重试 2 次），保留得分最高候选；响应头返回 `X-WeVisOne-Quality-*` 与统一 `X-Quality-Gate` / `X-Quality-Provenance`（`verified-full` / `verified-degraded` / `rejected` / `unverified`）/ `X-Quality-Score` / `X-Quality-Attempts`。

## 请求级控制（可选顶层 `gate` 对象）

可在 `/v1/chat/completions` 请求 JSON 顶层附加 `gate` 对象按次覆盖（Sidecar 转发主模型前剥离该字段）：

| 字段 | 类型 | 说明 |
|---|---|---|
| `preprocess` | bool | 是否执行查询词清理与本地 `data:` 图片 EXIF/缩放规整 |
| `gate` | bool | 是否启用输出结构、几何与像素质量门禁 |
| `check_degenerate_box` | bool | 是否拦截极小/全图退化框 |
| `max_retries` | int (0..4) | 质量门禁自愈最大重试次数 |
| `strict` | bool | 重试仍未通过时是否 Fail-Closed 返回 HTTP 502（默认 false，返回最优样本并标 `verified-degraded`） |

## 启停与检查

根目录 `./start.sh wevisone`、`./start.sh dynamic`、`./start.sh all` 会自动准备本 Sidecar；也可单独启停：

```bash
./start.sh wevisonegate
./stop.sh wevisonegate
```

健康与实时指标检查：

```bash
curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  'http://127.0.0.1:9020/health'
curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  'http://127.0.0.1:9020/metrics'
```

## 统一入口调用与门禁验证示例

日常请求无需修改原有参数（沿用 [`../wevisone-vl-4b/README.md`](../wevisone-vl-4b/README.md)）；下例通过统一入口演示按次开启 `gate.strict=true` 并核对 `X-Quality-*` 响应头：

```bash
set -o pipefail
curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  'http://127.0.0.1/v1/models'

curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  --get 'http://127.0.0.1/v1/models' \
  --data-urlencode 'model=wevisone-vl-4b'

curl --fail-with-body --show-error --connect-timeout 5 --max-time 2400 \
  --dump-header /tmp/wevisone-gate-test.headers \
  'http://127.0.0.1/v1/chat/completions' \
  --header 'Content-Type: application/json' \
  --data-binary '{
    "model": "wevisone-vl-4b",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "https://raw.githubusercontent.com/Tencent/WeVisOne-VL/9a6bcd85404505df0d05cfb5d97512ccacf35dee/demo/examples/images/boys.jpg"}},
        {"type": "text", "text": "the boy on the left"}
      ]}
    ],
    "wevisone_task": "referring",
    "temperature": 0,
    "max_tokens": 2048,
    "stream": false,
    "gate": {"strict": true, "max_retries": 2}
  }' | \
  python3 -c 'import json,sys; d=json.load(sys.stdin); p=d["choices"][0]["message"].get("pixel",{}); print(json.dumps({"model":d.get("model"),"objects":p.get("objects"),"predictions":p.get("predictions")}, ensure_ascii=False, indent=2))'

grep -iE '^X-(WeVisOne-)?Quality-' /tmp/wevisone-gate-test.headers
```
