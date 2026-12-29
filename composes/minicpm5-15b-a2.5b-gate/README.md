# MiniCPM5-15B-A2.5B Gate · 思考/工具调用/结构化与防复读门禁 Sidecar

本目录为 [`minicpm5-15b-a2.5b`](../minicpm5-15b-a2.5b/README.md) 提供 **macOS 原生 `launchctl` Sidecar**（`com.local.minicpm5-15b-a2.5b-gate`，监听 `127.0.0.1:9021`，复用共享后端 Python，日志位于 `~/Library/Logs/minicpm5-15b-a2.5b-gate*.log`），**与主模型共享同一动态生命周期**（随主模型冷启动按需拉起、空闲卸载或 `./stop.sh minicpm5` 时同步停止）。

请求路径：Nginx `@minicpm5` → 生命周期代理 `127.0.0.1:9000` → `/v1/chat/completions` 与 `/v1/completions` 经 `path_upstreams` 转发本 Sidecar `9021` → MiniCPM5-15B-A2.5B 主模型 `9010`（`/v1/models` 直连 `9010`，冷态保持 503 不误唤醒）。

## 核心能力

1. **前置文本清理与流式零缓冲透传（默认开启）**：
   - 清理 `messages` / `prompt` 中的零宽与不可见控制字符；
   - 流式 SSE（`stream=true`）零缓冲透传，标注 `X-MiniCPM5-Quality-Gate: bypassed-stream`、`X-Quality-Provenance: unverified`，不影响 `lifecycle_control.py benchmark` 的 TTFT/TPOT 实测。
2. **输出完整度、思考耗尽、工具调用、JSON 契约与防复读门禁（默认开启，非流式）**：
   - **L0 完成度**：校验 `finish_reason` 为 `stop` 或 `tool_calls`，拦截截断输出（`finish_length`）；
   - **L1 思考耗尽（`reasoning_exhausted`）**：拦截 `reasoning_content` 占满预算而正文与 `tool_calls` 均为空的失败形态，重试时按 1.5× 放宽 `max_tokens`（上限 4096）并在末次重试自动关闭思考模式兜底；
   - **L1 工具调用与 JSON 契约**：核对 `tool_calls` 的函数名在请求 `tools` 白名单内且 `arguments` 为合法 JSON 对象；当请求声明 `response_format=json_object|json_schema` 时（配合后端 `xgrammar` 受限解码），复核最终输出为合法 JSON 并满足顶层 `required` 字段；
   - **L1 复读死循环与思考标签泄漏**：拦截行级 / n-gram 死循环（`repetition_loop`）与未闭合 `<think>` 标签泄漏（`unclosed_think_tag`）；
   - 未通过时在预算内自愈重试（默认最多 2 次），保留最优候选并在响应头返回 `X-MiniCPM5-Quality-*` 与统一 `X-Quality-Gate` / `X-Quality-Provenance` / `X-Quality-Score` / `X-Quality-Attempts`。

## 请求级控制（可选顶层 `gate` 对象）

可在 `/v1/chat/completions` 或 `/v1/completions` 请求 JSON 顶层附加 `gate` 对象按次覆盖（Sidecar 转发主模型前剥离该字段）：

| 字段 | 类型 | 说明 |
|---|---|---|
| `preprocess` | bool | 是否执行输入不可见字符清理 |
| `gate` | bool | 是否启用输出质量门禁 |
| `allow_length_truncation` | bool | 是否允许 `finish_reason=length` 通过门禁（默认 false） |
| `max_retries` | int (0..4) | 质量门禁自愈最大重试次数 |
| `strict` | bool | 重试仍未通过时是否 Fail-Closed 返回 HTTP 502（默认 false，返回最优样本并标 `verified-degraded`） |

## 启停与检查

根目录 `./start.sh minicpm5`、`./start.sh dynamic`、`./start.sh all` 会自动准备本 Sidecar；也可单独启停：

```bash
./start.sh minicpm5gate
./stop.sh minicpm5gate
```

健康与实时指标检查：

```bash
curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  'http://127.0.0.1:9021/health'
curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  'http://127.0.0.1:9021/metrics'
```

## 统一入口调用与门禁验证示例

日常请求无需修改原有参数（沿用 [`../minicpm5-15b-a2.5b/README.md`](../minicpm5-15b-a2.5b/README.md)）；下例通过统一入口演示结构化 JSON Schema 契约 + `gate.strict=true` 并核对 `X-Quality-*` 响应头：

```bash
set -o pipefail
curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  'http://127.0.0.1/v1/models'

curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  --get 'http://127.0.0.1/v1/models' \
  --data-urlencode 'model=minicpm5-15b-a2.5b'

curl --fail-with-body --show-error --connect-timeout 5 --max-time 1800 \
  --dump-header /tmp/minicpm5-gate-test.headers \
  'http://127.0.0.1/v1/chat/completions' \
  --header 'Content-Type: application/json' \
  --data-binary '{
    "model": "minicpm5-15b-a2.5b",
    "messages": [
      {"role": "user", "content": "提取工单要素：支付网关超时导致无法结账，优先级 P1。"}
    ],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "ticket",
        "schema": {
          "type": "object",
          "properties": {"component": {"type": "string"}, "priority": {"type": "string"}},
          "required": ["component", "priority"]
        }
      }
    },
    "temperature": 0,
    "max_tokens": 256,
    "stream": false,
    "gate": {"strict": true, "max_retries": 2}
  }' | \
  python3 -c 'import json,sys; print(json.dumps(json.load(sys.stdin), ensure_ascii=False, indent=2))'

grep -iE '^X-(MiniCPM5-)?Quality-' /tmp/minicpm5-gate-test.headers
```
