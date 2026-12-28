# Vidu-S3 Avatar Mini · Apple Silicon Metal

本目录提供 [GensPI/Vidu-S3](https://modelscope.cn/models/GensPI/Vidu-S3) 中 `avatar-mini` 的 Apple Silicon Metal 部署，规范模型 ID 为 `vidu-s3-avatar-mini`。通过私有 Metal overlay 适配上游固定 commit `667b55a0358e19827cb6858dcbdc2ddb3d25f6c7`（源码集中位于 [`extensions/vllm_omni/vidu_s3/`](../../extensions/vllm_omni/vidu_s3/)）。

- 默认 `METAL_QUANTIZATION=off`（推荐路径）：采用**常驻原生 MLX 引擎**（预计算 AdaLN 并丢弃 `adamod`、预反量化 `video_x` 为 FP16 走 `mx.matmul`、保留带宽受限的 `audio_a` 为无损 MLX 8-bit 仿射量化、通过 CPU FP32 AMX 按需流式计算静态 `c_*` 文本分支并缓存有界 LRU KV）与**常驻 LightVAE BF16 解码器**；请求间复用常驻 Backbone 与有界单段文本 `_prompt_cache`（32 条，跨 `duration` 复用），不重复加载 T5Gemma 或 Backbone。请求结束自动 `backbone.reset()` 并回收 MLX/MPS 临时缓存，仅保留权重与有界 LRU 缓存。
- 显式 `METAL_QUANTIZATION=dynamic`：走受控 PyTorch MPS 动态量化回退合同（见下文）。
- 根目录将本模型配置为 **dynamic，空闲 300 秒自动卸载**，冷启动保守要求至少 **28 GiB** 空闲内存。48 GiB 统一内存下建议避免与其他大型常驻模型同时活跃，以免触发 macOS swap 换页。

## 模型权重与前置准备

- 主权重来源：ModelScope [`GensPI/Vidu-S3`](https://modelscope.cn/models/GensPI/Vidu-S3)（默认 `int8` 分组 W8A8 权重：`avatar-mini/backbone/quantized/` 约 26.3 GB、`refiner/avatar/quantized/` 约 16.75 GB、`lightvae/decoder.safetensors` 约 0.28 GB、`audio_vae/` 约 0.52 GB）。默认缓存于 `~/.cache/modelscope/hub/models/GensPI/Vidu-S3`，可通过 `VIDU_S3_MODEL_DIR` 指定本地目录。
- 共享文本编码器：ModelScope [`google/t5gemma-9b-9b-prefixlm-it`](https://modelscope.cn/models/google/t5gemma-9b-9b-prefixlm-it)（免登录，仅下载 4 个 encoder 分片 `model-00001..00004-of-00009.safetensors`，约 18.5 GB，跳过 22.2 GB 无用 decoder 权重；也可通过 `VIDU_S3_TEXT_ENCODER_DIR` 指定本地目录）。
- 共享视频 VAE 与语音编码器：ModelScope `Wan-AI/Wan2.2-TI2V-5B`（仅 `Wan2.2_VAE.pth`，2.82 GB）与 `facebook/wav2vec2-base-960h`（0.38 GB；可通过 `VIDU_S3_VIDEO_VAE_PATH`、`VIDU_S3_WAV2VEC_DIR` 指定本地路径）。
- `prepare.py` 仅读取 safetensors JSON header 校验偏移与完整性，不执行缓存代码或反序列化不可信 pickle；下载前要求目标盘至少有 70 GiB 可用空间（全部采用 `--max-workers 2` 稳定拉取）。

## 启停与动态加载

在项目根目录执行：

```bash
# 首次更新代理与生命周期配置（会中断在途请求，先确认无在途请求）
./stop.sh lifecycle && ./start.sh gateway
# 准备私有 Metal overlay、校验/下载权重并生成 plist（保持冷状态）
./start.sh viduavatar
# 仅停止本模型
./stop.sh viduavatar
```

- launchctl label：`com.local.vidu-s3-avatar-mini-metal`，监听 `127.0.0.1:9011`。
- plist 路径：`~/Library/Application Support/vidu-s3-avatar-mini/com.local.vidu-s3-avatar-mini-metal.plist`。
- 日志路径：`~/Library/Logs/vidu-s3-avatar-mini-metal.log` 与 `vidu-s3-avatar-mini-metal.error.log`。
- 推理流水线（默认 `METAL_QUANTIZATION=off`）：按需执行 `T5GemmaTextEncoder`（仅未命中单段 `_prompt_cache` 时在短生命周期独立子进程中执行并退出，避免进程内存压缩页滞留；可用内存 `< 22 GiB` 时自动卸载常驻 Backbone 与 LightVAE）→ `DacAudioVAE + Wav2Vec2`（CPU）→ `LightVAE` 图像编码 → 常驻 `ViduS3AvatarMLXBackbone` + 常驻 `LightVAE BF16` 流式解码（`refiner=false` 默认跳过 Refiner；显式 `refiner=true` 仅在 `/v1/videos/sync` 上串行加载 Refiner INT8 完成 2× 精修并释放）。
- 提示词规范化与 Director Sidecar：经统一入口请求时，前置轻量 Sidecar [`vidu-s3-director`](../vidu-s3-director/README.md)（`127.0.0.1:9013`）会在唤醒本模型前自动将普通自然语言按上游 `s3-avatar-prompt-writing` / `director/recap` 契约改写为 7 段式英文 Markdown（`duration > 5s` 自动拆分为 3–5s 多段 JSON 时间轴），支持外部 OpenAI 兼容 VLM → 本机 `minicpm5-15b-a2.5b`（用完自动 `/_lifecycle/unload` 释放内存）→ 内置确定性规则三级回退，并在响应头返回 `X-Vidu-Director`；已包含 `# Multimodal Input Description` 的结构化提示词及 JSON 对象/时间轴保持原样直通。
- 性能与内存遥测：`/health` JSON 及推理响应头返回 `X-Vidu-Engine`、`X-Vidu-Resolution`、`X-Vidu-Steps`、`X-Vidu-Refiner`、`X-Vidu-TeaCache`、`X-Vidu-MLX-Active-MiB` 与 `X-Vidu-MPS-Allocated-MiB`；`/v1/videos/sync` 另返回 `X-Vidu-Chunk-Ms-Median`、`X-Vidu-RTF` 与 `X-Vidu-TTFF-Ms`。

## 接口参数

- `num_steps`：`1`、`2`、`3`（默认 `3`，与上游原生调度及 `clean_sink` 锚点一致；`teacache=true` 仅允许 `num_steps >= 3`，在 1/2 步上明确返回 400）。
- `teacache`：`true` / `false`（默认 `false`；开启后仅在 3 步调度的中间步 `pos_i == 1` 对前 6 层复用残差，绝不跳过末尾步或 `clean_sink` 的 KV 写入计算）。
- `refiner`：`true` / `false`（默认 `false`；仅 `/v1/videos/sync` 支持 `refiner=true`，`/v1/videos/stream` 拒绝 `refiner=true` 返回 400）。
- `stream_format`：仅 `/v1/videos/stream` 使用，`fmp4`（默认，`video/mp4`）或 `flv`（`video/x-flv`）。
- `resolution`：`192`、`256`、`384`、`512`（`/v1/videos/sync` 与 `/v1/videos/stream` 默认均为 `512`）。推荐专注 `384` / `512` 高画质准实时档位。
- `duration`：`1.0`–`60.0` 秒，步长 `0.5` 秒；`seed`：非负 64 位有符号整数（默认 `42`）。
- 限制：整个 multipart 请求不超过 `25 MiB`；驱动 `audio` 长度须覆盖 `duration`；当前为本机无鉴权部署。

## 公共动态量化合同 (`METAL_QUANTIZATION`)

- 遵循根目录公共 `METAL_*` 控制参数：`METAL_QUANTIZATION=off|dynamic`（默认 `off`），仅支持 `METAL_MODEL_OPTIMIZERS=dynamic_quantization` 与绝对路径 `METAL_QUANTIZATION_PROFILE`（当前用户持有、非符号链接、`0600` 权限、≤ 4 MiB、严格匹配 scope 且 `approved=True`）。
- 明确拒绝 `ane`、`streaming`、`gpu_ops` 等未实现组合；未批准的局部搜索产物不能启用。
- 生成未批准模板 / 检查组件 scope（不自动批准）：

```bash
"$HOME/.local/share/local-model-backend/current/bin/python" -I \
  extensions/vllm_omni/vidu_s3/prepare_quantization.py \
  --task avatar --role backbone \
  --checkpoint-dir "$HOME/.cache/modelscope/hub/models/GensPI/Vidu-S3/avatar-mini/backbone/quantized" \
  --gemm-backend int8 \
  --output /tmp/vidu-s3-avatar-scope.json
```

## 统一入口身份检查与真实推理 curl

请将 `/实际路径/portrait.png` 与 `/实际路径/speech.wav` 替换为真实存在的人像图片和覆盖 `duration` 时长的驱动 WAV 音频（整个 multipart 请求不超过 25 MiB）。

整段同步 MP4（`POST /v1/videos/sync`，可选 `refiner=true`）：

```bash
curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  'http://127.0.0.1/v1/models'

curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  --get 'http://127.0.0.1/v1/models' \
  --data-urlencode 'model=vidu-s3-avatar-mini'

curl --fail-with-body --show-error --connect-timeout 5 --max-time 3600 \
  'http://127.0.0.1/v1/videos/sync' \
  --form 'model=vidu-s3-avatar-mini' \
  --form 'prompt=The speaker looks at the camera and speaks naturally with subtle head movement.' \
  --form 'image=@/实际路径/portrait.png;type=image/png' \
  --form 'audio=@/实际路径/speech.wav;type=audio/wav' \
  --form 'duration=2.0' \
  --form 'resolution=512' \
  --form 'num_steps=3' \
  --form 'seed=42' \
  --dump-header /tmp/vidu-s3-avatar-mini-test.headers \
  --output /tmp/vidu-s3-avatar-mini-test.mp4 &&
open /tmp/vidu-s3-avatar-mini-test.mp4
```

Chunk 级零缓冲流式输出（`POST /v1/videos/stream`，使用 `curl --no-buffer`，`stream_format` 支持 `fmp4` 或 `flv`，要求 `refiner=false`；默认 `resolution=512`、`num_steps=3`，可选 `resolution=384` 降分辨率提速）：

```bash
curl --fail-with-body --show-error --no-buffer --connect-timeout 5 --max-time 3600 \
  'http://127.0.0.1/v1/videos/stream' \
  --form 'model=vidu-s3-avatar-mini' \
  --form 'prompt=The speaker looks at the camera and speaks naturally with subtle head movement.' \
  --form 'image=@/实际路径/portrait.png;type=image/png' \
  --form 'audio=@/实际路径/speech.wav;type=audio/wav' \
  --form 'duration=4.0' \
  --form 'resolution=512' \
  --form 'num_steps=3' \
  --form 'stream_format=fmp4' \
  --form 'seed=42' \
  --dump-header /tmp/vidu-s3-avatar-mini-stream.headers \
  --output /tmp/vidu-s3-avatar-mini-stream.mp4 &&
open /tmp/vidu-s3-avatar-mini-stream.mp4
```

成功需 HTTP 200、`Content-Type: video/mp4`（FLV 为 `video/x-flv`）、可解码的有效 H.264 视频与同步 48 kHz AAC 音轨，且响应头包含 `X-Vidu-Engine: mlx-fp16`。本机 M4 Pro 16 核 GPU 在 `384/512` 档位为准实时（无法达 `RTF ≤ 1.0`）；更高分辨率或开启 Refiner 耗时显著增加。

## 无副作用检查

```bash
./composes/vidu-s3-avatar-mini/start.sh --help
./composes/vidu-s3-avatar-mini/stop.sh --help
python3 -I composes/vidu-s3-avatar-mini/prepare.py --check-only
```
