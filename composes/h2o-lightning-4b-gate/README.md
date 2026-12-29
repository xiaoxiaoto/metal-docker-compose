# H2O Lightning 4B Gate · 决策概率/BOX 定位与文本输出质量门禁 Sidecar

本目录为 [`h2o-lightning-4b`](../h2o-lightning-4b/README.md) 提供 **macOS 原生 `launchctl` Sidecar**（`com.local.h2o-lightning-4b-gate`，监听 `127.0.0.1:9022`，复用共享后端 Python，日志位于 `~/Library/Logs/h2o-lightning-4b-gate*.log`），**与主模型共享同一动态生命周期**（随主模型冷启动按需拉起、空闲卸载或 `./stop.sh h2o` 时同步停止）。

请求路径：Nginx → 生命周期代理 `127.0.0.1:9000` → `/v1/systemone`、`/v1/decisions`、`/v1/chat/completions`、`/v1/completions` 经 `path_upstreams` 转发本 Sidecar `9022` → 前两者转发 H2O shim `9002`，后两者转发 H2O vLLM `9001`（`/v1/models` 仍直连 `9001`，冷态保持 503 不误唤醒）。

## 核心能力

1. **`/v1/systemone` 与 `/v1/decisions` 决策概率与 BOX 定位门禁（默认开启）**：
   - 核对 `model=h2o-lightning-4b`、有效 `usage` 与全部问题项完整覆盖；
   - 核对 `choice`/`score` 概率分布全部有限、非负且归一化（容差 `±0.025`），`noul`/`predicate` 概率位于 `[0, 1]`，`score` 位于有效等级区间；
   - 核对 `type=box` 的相对坐标 `[0, 1]` 有序且有限、`confidence` 在 `[0, 1]` 内，拦截退化全图空框（面积 ≥ 99% 且置信度 < 0.05）与极小退化框（面积 < 0.0001）；BOX 失败自动重试。
2. **`/v1/chat/completions` 与 `/v1/completions` 文本输出门禁（默认开启，非流式）**：
   - 流式 SSE（`stream=true`）零缓冲透传并标 `X-H2O-Quality-Gate: bypassed-stream`、`X-Quality-Provenance: unverified`；
   - 非流式校验 `finish_reason=stop`、非空文本与防复读死循环（`repetition_loop`），失败时在预算内微调 `temperature` 自愈重试。
3. **统一响应头与实时遥测**：
   - 返回 `X-H2O-Quality-*` 与统一 `X-Quality-Gate` / `X-Quality-Provenance`（`verified-full` / `verified-degraded` / `rejected` / `unverified`）/ `X-Quality-Score` / `X-Quality-Attempts`。

## 请求级控制（可选顶层 `gate` 对象）

可在请求 JSON 顶层附加 `gate` 对象按次覆盖（Sidecar 转发上游前剥离该字段）：

| 字段 | 类型 | 说明 |
|---|---|---|
| `gate` | bool | 是否启用输出质量门禁 |
| `max_retries` | int (0..4) | 可重试路径（BOX / 文本补全）的最大自愈重试次数 |
| `strict` | bool | 未通过时是否 Fail-Closed 返回 HTTP 502（默认 false，返回最优样本并标 `verified-degraded`） |

## 启停与检查

根目录 `./start.sh h2o`、`./start.sh dynamic`、`./start.sh all` 会自动准备本 Sidecar；也可单独启停：

```bash
./start.sh h2ogate
./stop.sh h2ogate
```

健康与实时指标检查：

```bash
curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  'http://127.0.0.1:9022/health'
curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  'http://127.0.0.1:9022/metrics'
```

## 统一入口调用与门禁验证示例

日常请求无需修改原有参数（沿用 [`../h2o-lightning-4b/README.md`](../h2o-lightning-4b/README.md)）；下例通过统一入口演示 `/v1/systemone` 概率归一化门禁 + `gate.strict=true` 并核对 `X-Quality-*` 响应头：

```bash
set -o pipefail
curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  'http://127.0.0.1/v1/models'

curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  --get 'http://127.0.0.1/v1/models' \
  --data-urlencode 'model=h2o-lightning-4b'

curl --fail-with-body --show-error --connect-timeout 5 --max-time 1800 \
  --dump-header /tmp/h2o-gate-test.headers \
  'http://127.0.0.1/v1/systemone' \
  --header 'Content-Type: application/json' \
  --data-binary '{
    "state": "结账页面对所有客户返回 HTTP 500，没有订单成功。P1 为营收路径不可用，P3 为外观问题。",
    "attention_mode": "bidirectional",
    "effort": "fast",
    "questions": {
      "priority": {
        "type": "choice",
        "instructions": "应分配哪个优先级？",
        "criteria": {"p1": "营收路径不可用", "p3": "外观问题"}
      }
    },
    "gate": {"strict": true}
  }' | \
  python3 -c 'import json,sys; print(json.dumps(json.load(sys.stdin), ensure_ascii=False, indent=2))'

grep -iE '^X-(H2O-)?Quality-' /tmp/h2o-gate-test.headers
```
