# Vidu-S3 Director · 透明提示词增强 Sidecar

本目录提供与 [`vidu-s3-avatar-mini`](../vidu-s3-avatar-mini/README.md) 及 [`vidu-s3-editing-mini`](../vidu-s3-editing-mini/README.md) 关联的轻量 Docker Compose Sidecar（监听 `127.0.0.1:9013`，无 GPU 权重，不干扰重型 Metal 模型的动态加载与空闲卸载）。

## 工作流与三级自动增强

客户端继续直接请求统一入口 `POST http://127.0.0.1/v1/videos/sync` 或 `/v1/videos/stream`，无需主动调用额外接口。Nginx 将 `@viduavatar` / `@viduediting` 转发到生命周期代理 `127.0.0.1:9000`，由其 `path_upstreams` 将 `/v1/videos/sync` 与 `/v1/videos/stream` 路由至本 Sidecar（`127.0.0.1:9013`）；Sidecar 根据请求头 `X-Model-Lifecycle-Service` 或表单/查询/JSON 中的 `model` 字段识别目标服务，增强后转发至 `9011` / `9012`：

1. **非视频接口透传**：`GET /v1/models?model=...`、`/health` 等原样转发到 `9000`，冷态仍返回 `503`，不触发重型视频引擎冷启动。
2. **结构化直通（`passthrough`）**：若 `prompt` 已包含 `# Multimodal Input Description` 或为 JSON 对象/时间轴数组，零开销直接透传。
3. **三级自动增强（在唤醒 `9011`/`9012` 之前完成）**：
   - **L1（优先：`external-vlm`）**：配置了 `VIDU_DIRECTOR_API_BASE` 与 `VIDU_DIRECTOR_API_KEY` 时，调用外部 OpenAI 兼容 / DashScope VLM API（附带首帧人像或源视频关键帧 + 参考图），按上游 `s3-avatar-prompt-writing` / `s3-editing-prompt-writing` 与 `director/recap` 契约生成 7 段式（或 `duration > 5s` 时的多段 3–5s JSON `time_range` 时间轴）/ 6 段式英文提示词。
   - **L2（可选回退：`local-minicpm5-15b-a2.5b`）**：默认关闭（`VIDU_DIRECTOR_LOCAL_ENABLED=false`），未配置外部 API Key 时直接走毫秒级 L3 `rule-fallback` 以避免冷拉起大模型；显式启用时内化资源与健康门禁后通过生命周期管理器调用本机 `minicpm5-15b-a2.5b`（关闭思考模式提速）进行文本改写与多段规划：
     - **健康/忙碌门禁**：若本机 L2 模型处于 `error`、`starting`、`stopping`、`pinned` 或 `inflight > 0`，立即跳过 L2 走 L3，不阻塞视频请求；
     - **活跃模型内存门禁**：若目标 Vidu-S3 或任意其他重型动态模型已处于活跃状态，默认跳过 L2 保护 48 GiB 统一内存余量（`VIDU_DIRECTOR_LOCAL_SWAP=1` 可在目标 Vidu-S3 空闲时先卸载再换入）；
     - **串行与卸载冷态确认门禁**：L2 请求全局串行，完成后立即调用 `POST /_lifecycle/unload` 并轮询确认本机 L2 模型回到 `cold` 状态后再冷启动 Vidu-S3。
   - **L3（兜底：`rule-fallback`）**：当外部 API 与本机模型均不可用、超时或输出未通过 S3 契约校验时，自动退回到内置确定性 7 段/6 段 S3 Markdown 包装，不阻断视频生成。

4. **内化视频质量门禁与自动自愈重生（`/v1/videos/sync`）**：
   - 生成完成后由 Sidecar 内置 `ffprobe + ffmpeg + Pillow` 质量门禁自动核查（无 GPU、不加载模型）：
     - **容器与流**：MP4 可解码、视频流尺寸有效、时长匹配，Avatar 必须有音轨。
     - **采样帧健康**（2 fps 抽样最多 6 帧）：无纯黑/纯白/塌陷帧、无全片静止冻结。
     - **全帧广电质控**（逐帧扫描）：`blackdetect` 黑场累计 ≥ 0.5 s 拒绝（`black_segment`）；`freezedetect` 最长冻结 ≥ max(1.5 s, 时长 × 40%) 拒绝（`frozen_segment`，含持续到片尾的冻结）；Avatar 的 `silencedetect`（−50 dB）静音占比 ≥ 80% 拒绝（`silent_audio`）；Avatar 逐帧平均亮度出现 ≥ 25 级且 2 帧内回弹的尖峰视为闪烁（`temporal_flicker`）。Editing 可能保留源片剪切与闪光，不做闪烁和静音判定。
     - **Avatar 主体一致性**：首帧及所有采样帧与人像参考图的亮度差，首帧超限报 `first_frame_drift`，后续帧超限报 `subject_drift`。
   - **L2 外部 VLM 关键帧语义对齐级联裁判（零本地显存，默认关闭）**：当 `VIDU_DIRECTOR_VLM_JUDGE=true` 且已配置外部 VLM API（`VIDU_DIRECTOR_API_BASE`/`VIDU_DIRECTOR_API_KEY`）时，仅在 L0/L1 广电质控通过后抽取首/中/尾 3 张 512px 关键帧（Avatar 附带参考人像）送外部 VLM 评分（`prompt_alignment` / `subject_consistency` / `temporal_coherence` / `severe_distortion`），不达标触发自愈重试；未开启时仍只执行本地 L0/L1 质控，不检测唇形同步。
   - 门禁未通过时自动触发自愈重试（默认最多重试 2 次）：轮换 `seed`、强制关闭 `teacache` 并锁定原生安全步数（Avatar `3` 步 / Editing `2` 步）、结合失败诊断信息稳态化提示词后重新生成；通过后返回 `X-Vidu-Quality-Gate: healed` 与 `X-Vidu-Quality-Attempts`。`/v1/videos/stream` 保持零缓冲流式输出并标注 `X-Vidu-Quality-Gate: bypassed-stream`。

推理响应头会附加 `X-Vidu-Director`、`X-Vidu-Quality-Gate`、`X-Vidu-Quality-Attempts` 与 `X-Vidu-Quality-Score`。

## 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `VIDU_DIRECTOR_API_BASE` | 空 | L1 外部 OpenAI 兼容 API 基地址（如 `https://dashscope.aliyuncs.com/compatible-mode/v1`） |
| `VIDU_DIRECTOR_API_KEY` | 空 | L1 外部 API Key；留空则跳过 L1 自动降级到 L2 |
| `VIDU_DIRECTOR_MODEL` | `qwen-vl-max` | L1 外部 VLM 模型名 |
| `VIDU_DIRECTOR_VISION` | `true` | L1 是否向外部 VLM 附带首帧/关键帧/参考图 |
| `VIDU_DIRECTOR_LOCAL_ENABLED` | `false` | 是否启用 L2 本机 vLLM 回退（默认关闭，无外部 API 时直接走 L3） |
| `VIDU_DIRECTOR_LOCAL_MODEL` | `minicpm5-15b-a2.5b` | L2 本机网关模型 ID |
| `VIDU_DIRECTOR_LOCAL_AUTO_UNLOAD` | `true` | L2 改写后是否自动调用 `/_lifecycle/unload` 释放内存 |
| `VIDU_DIRECTOR_LOCAL_SWAP` | `false` | Vidu-S3 已热驻留时是否允许卸载空闲 Vidu-S3 以换入 L2 |
| `VIDU_DIRECTOR_QUALITY_GATE` | `true` | 是否在 `/v1/videos/sync` 启用内化视频质量门禁与自愈重试 |
| `VIDU_DIRECTOR_QUALITY_MAX_RETRIES` | `2` | 质量门禁未通过时的最大自愈重试次数（`0..4`） |
| `VIDU_DIRECTOR_QUALITY_STRICT` | `false` | 全部重试仍未通过时，`false` 返回得分最高候选并标 `fail-best-effort`，`true` 返回 HTTP 502 |
| `VIDU_DIRECTOR_VLM_JUDGE` | `false` | 是否启用 L2 外部 VLM 关键帧语义/主体对齐裁判（需已配置 `API_BASE`/`API_KEY`） |
| `VIDU_DIRECTOR_VLM_MIN_SCORE` | `3` | L2 外部 VLM 各维度最低通过分（`1..5`） |

## 启停与健康检查

根目录 `./start.sh gateway`、`./start.sh viduavatar`、`./start.sh viduediting`、`./start.sh dynamic` 和 `./start.sh all` 会自动拉起本 Sidecar；也可单独启停：

```bash
./start.sh vidudirector
./stop.sh vidudirector
curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  'http://127.0.0.1:9013/health'
```

## 限制

- L2 使用的 `minicpm5-15b-a2.5b` 为纯文本模型，无法直接解析图像内容；需要基于图片细节生成服饰/道具提示词时建议配置 L1 外部 VLM。
- 当前 Avatar 后端运行 I2V（首帧人像 + 驱动音频 + 单段/多段结构化时间轴），Editing 运行 TV2V/IV2V（源视频 + 最多 2 张参考图）。
- 仅绑定 `127.0.0.1:9013`，无鉴权，不暴露公网。
