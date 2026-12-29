# MiniCPM5-15B-A2.5B (+ DSpark) vLLM + Metal 本机部署

本目录在 Apple Silicon Mac 上通过 macOS `launchctl` 启动 `vllm serve` + `vllm-metal`（MLX 原生 Paged Attention + DSpark 投机解码），对外提供规范模型 ID **`minicpm5-15b-a2.5b`**。

## 模型来源与架构

- **主模型**：ModelScope 官方仓库 `OpenBMB/MiniCPM5-15B-A2.5B`（BF16 未量化权重，约 30.0 GB，`MiniCPM5MoEForCausalLM` / `minicpm5_moe`，15B 总参数 / 2.5B 激活参数，28 层，第 0 层稠密 MLP + 27 层 160 专家选 16 + 1 共享专家，Gated GQA）。
- **草稿模型**：ModelScope 官方仓库 `OpenBMB/MiniCPM5-15B-A2.5B-DSpark`（BF16 未量化权重，约 0.86 GB，`Qwen3DSparkModel`，5 层，单次前向最多提出 7 个草稿 token，共享主模型冻结的 `embed_tokens` 与 `lm_head`，挂载目标层 `[1, 7, 13, 19, 25]`）。
- **私有适配层**：`prepare_runtime.py` 在共享基础后端之上创建独立 overlay（`~/.local/share/local-model-backend/overlays/minicpm5-15b-a2.5b/<fingerprint>/`），注册 `minicpm5_metal` 插件（包含 `minicpm5_moe` 的 MLX 实现、`minicpm5` XML 工具调用解析器，以及共享词表头的 DSpark 适配），不修改共享后端。

## 运行配置与资源限制

- 本机端口：`127.0.0.1:9010`（由根目录统一入口 `http://127.0.0.1/v1/` 经生命周期管理器转发）。
- launchctl label：`com.local.minicpm5-15b-a2.5b-metal`
- plist 路径：`~/Library/Application Support/minicpm5-15b-a2.5b/com.local.minicpm5-15b-a2.5b-metal.plist`
- 日志路径：`~/Library/Logs/minicpm5-15b-a2.5b-metal.log`、`~/Library/Logs/minicpm5-15b-a2.5b-metal.error.log`
- 生命周期：`dynamic` 模式，空闲 300 秒自动卸载，启动等待 600 秒，请求预算 1800 秒，冷启动前要求至少 34 GiB 可用内存。
- 上下文与并发：`--dtype bfloat16 --max-model-len 16384 --max-num-seqs 2 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.90`（准备阶段可通过 `VLLM_MAX_MODEL_LEN` 在 `1024..32768`、`VLLM_MAX_NUM_SEQS` 在 `1..16` 间调整；默认开启 `VLLM_METAL_COMPILED_MLP=1`）。
- 思考与工具调用：启用 `--enable-auto-tool-choice --tool-call-parser minicpm5 --reasoning-parser qwen3`。默认开启思考模式；如需关闭思考模式，可在请求体传入 `"chat_template_kwargs": {"enable_thinking": false}`。
- 结构化输出：启用 `--structured-outputs-config '{"backend":"xgrammar","reasoning_parser":"qwen3"}'`，支持 OpenAI `response_format`（`json_schema` / `json_object`）与思考模式、DSpark 投机解码协同工作。
- 投机解码：启用 `--speculative-config '{"method":"dspark","model":"<本地 DSpark 缓存路径>","num_speculative_tokens":7}'` 与 `--additional-config '{"dspark_draft_quantization":"q4"}'`（草稿模型线性层采用 group64 affine Q4 加速、激活与 KV 保持 BF16，准备阶段可通过 `VLLM_SPECULATIVE_TOKENS` 在 `1..16` 间调整草稿长度、`VLLM_DSPARK_DRAFT_QUANTIZATION=off|q4` 切换草稿量化），不改变主模型输出分布。
- 公共优化参数（`METAL_MODEL_OPTIMIZERS` / `METAL_QUANTIZATION`）默认关闭。

## 启停

在项目根目录执行（推荐，通过统一入口与生命周期管理）：

```bash
./start.sh minicpm5          # 准备私有环境、下载/校验两个官方模型并生成 plist（保持冷状态）
./stop.sh minicpm5           # 停止/卸载 MiniCPM5-15B-A2.5B
```

如需在本目录直接显式启动或停止（不操作根目录总代理）：

```bash
./start.sh --prepare-only    # 仅准备私有环境、模型缓存与 plist
./start.sh                   # 直接加载模型到 127.0.0.1:9010
./stop.sh                    # 卸载本模型
```

## 接口调用示例

以下命令均使用统一入口 `http://127.0.0.1/v1/`。首次冷启动需额外预留模型加载时间（最多 600 秒）。

### 基础对话（默认思考模式）

```bash
set -o pipefail
curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  'http://127.0.0.1/v1/models'

curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  --get 'http://127.0.0.1/v1/models' \
  --data-urlencode 'model=minicpm5-15b-a2.5b'

curl --fail-with-body --show-error --connect-timeout 5 --max-time 1800 \
  'http://127.0.0.1/v1/chat/completions' \
  --header 'Content-Type: application/json' \
  --data-binary '{
    "model": "minicpm5-15b-a2.5b",
    "messages": [
      {"role": "user", "content": "用一句话解释 Apple Silicon 的统一内存。"}
    ],
    "temperature": 0,
    "max_tokens": 512,
    "stream": false
  }' | \
  python3 -c 'import json,sys; print(json.dumps(json.load(sys.stdin), ensure_ascii=False, indent=2))'
```

### 非思考模式与工具调用

```bash
set -o pipefail
curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  'http://127.0.0.1/v1/models'

curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  --get 'http://127.0.0.1/v1/models' \
  --data-urlencode 'model=minicpm5-15b-a2.5b'

curl --fail-with-body --show-error --connect-timeout 5 --max-time 1800 \
  'http://127.0.0.1/v1/chat/completions' \
  --header 'Content-Type: application/json' \
  --data-binary '{
    "model": "minicpm5-15b-a2.5b",
    "messages": [
      {"role": "user", "content": "请调用 get_weather 查询北京今天的摄氏温度。"}
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_weather",
          "description": "查询指定城市当前天气",
          "parameters": {
            "type": "object",
            "properties": {
              "city": {"type": "string", "description": "城市名称"},
              "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
            },
            "required": ["city"]
          }
        }
      }
    ],
    "chat_template_kwargs": {"enable_thinking": false},
    "temperature": 0,
    "max_tokens": 256,
    "stream": false
  }' | \
  python3 -c 'import json,sys; print(json.dumps(json.load(sys.stdin), ensure_ascii=False, indent=2))'
```

成功需 HTTP 200、`model=minicpm5-15b-a2.5b`、有效 `usage` 与 `choices[0].message`（开启思考模式时包含 `reasoning_content`；工具调用时包含结构化 `tool_calls`）。如需确认 DSpark 投机解码参与运行，可在推理后检查后端直连指标 `curl -fsS http://127.0.0.1:9010/metrics | grep '^vllm:spec_decode_'`（仅用于定位与验证，不替代统一入口验收）。

### 结构化输出（JSON Schema）

```bash
set -o pipefail
curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  'http://127.0.0.1/v1/models'

curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  --get 'http://127.0.0.1/v1/models' \
  --data-urlencode 'model=minicpm5-15b-a2.5b'

curl --fail-with-body --show-error --connect-timeout 5 --max-time 1800 \
  'http://127.0.0.1/v1/chat/completions' \
  --header 'Content-Type: application/json' \
  --data-binary '{
    "model": "minicpm5-15b-a2.5b",
    "messages": [
      {"role": "user", "content": "提取以下信息并返回 JSON：服务器 M4-Pro-01 当前内存 48GB，状态正常。"}
    ],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "host_status",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {
            "host": {"type": "string"},
            "memory_gb": {"type": "integer"},
            "healthy": {"type": "boolean"}
          },
          "required": ["host", "memory_gb", "healthy"],
          "additionalProperties": false
        }
      }
    },
    "chat_template_kwargs": {"enable_thinking": false},
    "temperature": 0,
    "max_tokens": 256,
    "stream": false
  }' | \
  python3 -c 'import json,sys; print(json.dumps(json.load(sys.stdin), ensure_ascii=False, indent=2))'
```

成功需 HTTP 200、`model=minicpm5-15b-a2.5b`，且 `choices[0].message.content` 为可解析的合法 JSON 对象，精确包含 `host`、`memory_gb`、`healthy` 三个字段且无额外字段。
