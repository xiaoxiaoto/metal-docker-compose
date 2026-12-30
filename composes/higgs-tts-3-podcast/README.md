# Higgs TTS 3 Podcast · 文本预处理与输出门禁 Sidecar

本目录为 [`higgs-audio-v3-tts-4b`](../higgs-tts-3/README.md) 提供 **macOS 原生 `launchctl` Sidecar**（`com.local.higgs-tts-3-podcast`，监听 `127.0.0.1:9014`，复用共享后端 Python + 轻量依赖覆盖层，日志位于 `~/Library/Logs/higgs-tts-3-podcast*.log`），通过 Apple Silicon **CoreML（Metal GPU）** 加速 ONNX 声纹与听感评分，**与主模型共享同一动态生命周期**（随主模型冷启动按需拉起、空闲 900 秒自动卸载或 `./stop.sh higgs` 时同步关闭）。

Nginx `@higgs` → 生命周期代理 `127.0.0.1:9000` → `/v1/audio/speech` 经 `path_upstreams` 转发本 Sidecar `9014` → Higgs 主模型 `9003`（`/v1/models` 直连 `9003`；ASR 门禁经 `9000` 按需唤醒 MOSS）。

## 工作流

1. **非语音接口透传**：`GET /v1/models?model=higgs-audio-v3-tts-4b` 等原样转发，冷态仍返回 503，不唤醒 Higgs。
2. **文本预处理（唤醒 Higgs 之前完成，只改 `input`，不改 `ref_text`）**：
   - 清理 Markdown 与不可读符号（标题/列表/引用/代码/链接、`* # | { } [ ] < > _ ~ = \`）；`→` 改为逗号，`≥/≤` 改为中文；保留中文分号 `；` 与英文口语缩略（如 `It's`），换行按已有句末标点自然衔接；
   - 占位符保护栈 + 中文文本规范化 TN（同步自技能 `prosody_frontend.py`）：保护连字符技术词（如 `GPT-4o`）、字母数字技术词（如 `v3.2`/`1080p`）、中文译名与显式声调拼音不被破坏；其余 ISO 日期、年份、百分比、简单分数、数值区间、小数与整数自动规范化为中文口播数字；
   - 官方控制 Token 护栏：仅保留官方 43 个控制 Token（含句首合法 `<|emotion:*|>`），丢弃自造标签、不在句首的句级标签、紧贴英文前的行内标签，`<|sfx:*|>` 后不留空格；
   - 删除中文间非法空格，合并重复标点；默认启用碎句号平滑（`HIGGS_PODCAST_SMOOTH_PERIODS` / `podcast.smooth_periods`），将同段内连续极短句号（各自 ≤ 12 字、累计 ≤ 32 字且不跨问叹号或控制标签）平滑为逗号，消除机械收气降调的朗诵腔（多音字/领域词表同音替身与禁 `<|emotion:*|>` 属于业务策略，留在上游技能侧，不在本服务端执行）。
3. **输出门禁与自愈重试（仅非流式 `response_format=wav`）**：
   - 信号与流畅度门禁：WAV 可解码、24 kHz 单声道 PCM16、上游未截断（`X-Audio-Truncated` 不为 `true`，截断直接触发 L0 早退自愈重试）、时长 ≥ 0.3 s、RMS ≥ -45 dBFS、ITU-R BS.1770 K-weighted 积分响度 `-40` ~ `-8` LUFS、4x 过采样真峰值 ≤ `+1.0` dBTP（`true_peak_over`）、削波 ≤ 0.05%、孤立拼接/咔哒声跳变 ≤ 0.55（`click_discontinuity`）、直流偏置 ≤ 0.02 且 `< 75 Hz` 次声能量 ≤ 25%（`low_freq_rumble`）、有效频宽 95% 滚降 p90 ≥ 2400 Hz（`narrow_band`，防止发闷塌缩）、首段静音 ≤ 0.65 s、句内最长静音 ≤ 1.15 s（含 `pause` 1.35 s / `long_pause` 1.85 s）、总死静音占比 ≤ 25%（`dead_air_pct` / `excess_dead_air`）、浊音高频失真（周期性浊音帧 `p95 > 25%` 或连续 ≥ 500 ms 语音帧 >6 kHz 超过 65%，排除普通话清擦音误杀）、尾音防拖曳（`eos_drag`）、句首 1.2 s 响度跳变 ≤ 5.5 dB（`head_rms_jump`）、长句前后半段频谱包络相似度 ≥ 0.86 且 F0 漂移 ≤ 6.5 半音（`timbre_drift`/`f0_drift`）、≥ 8 音节时语速 1.6–9.0 音节/秒；含 `<|style:singing|>` / `<|style:whispering|>` / `<|prosody:speed_*|>` 时自适应放宽；
   - 音色相似度门禁（请求带 WAV `ref_audio` 时自动启用）：优先通过 `~/Library/Application Support/higgs-tts-3-podcast/models/wavlm_sv.onnx`（`onnxruntime` + `CoreMLExecutionProvider` Metal GPU，低内存自动释放）计算真神经声纹 `SIM-o` ≥ 0.91（超过 18 秒的长音频按首/中/尾 12 秒三窗取最差值，防止后半段音色漂移；未放置 ONNX 时自动降级为 24 通道对数梅尔频谱包络 `spk_sim` ≥ 0.96），同时校验浊音中位 F0 偏移 ≤ 6.0 半音（`speaker_drift`/`speaker_f0_shift`）；
   - 无参考神经听感门禁（UTMOS，默认开启）：通过 `~/Library/Application Support/higgs-tts-3-podcast/models/utmos22.onnx`（基于官方 `tarepan/SpeechMOS:v1.2.0` `utmos22_strong`，`onnxruntime` + `CoreMLExecutionProvider` Metal GPU）预测自然度 MOS 分数（1–5 分）；默认 `HIGGS_PODCAST_MIN_UTMOS=2.8`，低于阈值报 `low_utmos` 并触发自愈重试（超过 18 秒按首/中/尾三窗取最差值；`<|style:singing|>` / `<|style:whispering|>` 跳过硬门禁）；
   - 内容与断句准确度门禁（默认开启）：经生命周期代理调用 `moss-transcribe-diarize` 转写，与预处理后的可读文本对比；按 TN/ITN 归一 + 拼音音节对齐计算 CER ≤ 0.12、删除率 ≤ 0.14、插入率 ≤ 0.18（`asr_insertion`）、连续删除 < 4、额外重复 n-gram 复读检测（`asr_repetition`），并用 `jieba` 拦截词内误破断（`word_splits = 0`）与严重跨边界误断句（`mis_phrasing ≤ 1`）。默认 `HIGGS_PODCAST_ASR_AUTO_UNLOAD=auto`，在宿主机或容器可用内存低于阈值时自动卸载 MOSS 释放统一内存。ASR 不可用、报错或 WAV > 24 MiB 时跳过内容门禁（`asr=skipped-*`），不阻断交付；
   - 预热与精准切除（`HIGGS_PODCAST_WARMUP` / `podcast.warmup`，默认 `auto`）：
     - 首选低碰撞预热短语 `试音完成。<|prosody:pause|>`，并内置动态避碰候选池（`通道就绪`、`播报开始`）；发送前按字面与拼音自动避开与正文开头重叠的候选，保留句首合法控制标签在预热前缀之前；
     - 借助 MOSS `diarized_json` 的 `segments` 时间戳做双重校验（前缀段吻合预热短语、剩余段开头吻合正文开头），在 `warmup_end` 与 `next_start` 间的 20 ms 最低能量静音谷裁剪，保留 45 ms 前导安全余量并施加 8 ms 零交叉余弦淡入；
     - `auto` 仅在门禁重试时启用，`always` 首轮即启用；ASR 关闭、未明确分段或任一校验失败时自动回退常规合成，绝不把预热词泄漏给客户端。
   - 未通过时轮换 `seed`（+1009/次）、下调 `extra_params.temperature`（基准为请求值或 0.75，每次 -0.07，下限 0.55），并在重试轮对文本做保守稳态化改写（`；` 拆为 `。`、常见英文缩略如 `It's` 展开为 `It is`）再重试，默认最多 2 次；首轮之后累计超过 540 秒不再重试。全部失败时返回得分最高的候选并标 `fail-best-effort`，严格模式返回 HTTP 502。
   - 确定性后处理抛光与零漂移时间戳重算（默认开启，`HIGGS_PODCAST_POLISH` / `podcast.polish`，仅在非流式 WAV 且 `gate=true` 时生效）：选定最终输出后，施加 75 Hz 二阶 Butterworth 高通滤波去除低频闷音与直流偏置、5–8.5 kHz 温和动态去齿音（`HIGGS_PODCAST_DEESSER` / `podcast.deesser`，默认开启，驯服刺耳清擦音不压暗空气感）、对句内超过 `0.20 s` 的死静音（含 `pause` 时 0.45 s；`long_pause`/`singing` 跳过）执行防咔哒压气口（前后各留 `0.10 s` 自然呼吸 + 居中 `15 ms` 等功率余弦交叉淡化，保留停顿精确为 `0.20 s`），并通过进程内 PyAV `atempo` 滤镜施加原音高轻提速（`HIGGS_PODCAST_TEMPO` / `podcast.tempo`，范围 `0.8..1.5`，默认 `1.07`，不使用 `<|prosody:speed_fast|>` 标签；当激进倍速 `> 1.12x` 导致 UTMOS 跌破门限时自动降档回 `1.07x`），最后校验无咔哒声与 `-0.5 dBFS` 峰值保护（异常自动回退原音频并标 `X-Higgs-Audio-Polish: fallback`）。若上游返回 `X-Word-Timestamps` 或 `X-Audio-Duration-Seconds`，同步按实际输出 WAV 重算并更新（`< 10 ms` 零漂移）。
   - UTMOS 驱动的 Best-of-N 自然度择优（`HIGGS_PODCAST_BEST_OF_N` / `podcast.best_of_n`，默认 `1`，范围 `1..3`）：当 `best_of_n > 1` 且首轮虽过门禁但 `UTMOS < HIGGS_PODCAST_TARGET_UTMOS`（默认 `3.6`）时，自动换 seed 多采候选并按综合分 + UTMOS 最高择优交付。
   - 采样稳定性默认映射（`HIGGS_PODCAST_STABILITY` / `podcast.stability`，默认 `0.68`）：当请求未显式指定 `extra_params.temperature` / `top_p` 时，按线性映射注入默认采样参数（`0.68` → `temperature=0.71, top_p=0.90`），兼顾真人微起伏与输出稳定性；可选 `HIGGS_PODCAST_NEUTRAL_STYLE` / `podcast.neutral_style` 剥离 `<|emotion:*|>` 与 `<|prosody:expressive_high|>`。
4. **流式或非 WAV**：只做文本预处理，响应零缓冲透传，标 `X-Higgs-Quality-Gate: bypassed-stream-or-format`。上游非 200 原样返回，标 `skipped-upstream-error`。

响应头：`X-Higgs-Frontend`、`X-Higgs-Quality-Gate`（`pass`/`healed`/`fail-best-effort`/`disabled`/…）、`X-Higgs-Quality-Attempts`、`X-Higgs-Quality-Score`、`X-Higgs-Warmup`、`X-Higgs-Audio-Polish`（`applied;hp=75Hz;cuts=...;trimmed_s=...`/`off`），失败时另有 `X-Higgs-Quality-Reason`。

## 单请求选项

请求体可带顶层 `podcast` 对象（转发给 Higgs 前移除），只接受下列键，类型错误或未知词包返回 400：

| 键 | 类型 | 说明 |
|---|---|---|
| `preprocess` | bool | 本次是否做文本预处理 |
| `smooth_periods` | bool | 本次是否将连续极短碎句号平滑为逗号 |
| `neutral_style` | bool | 本次是否剥离 `<|emotion:*|>` 与 `<|prosody:expressive_high|>` |
| `stability` | float/null | 采样稳定性 `0.0..1.0`（默认 `0.68` → `temp=0.71, top_p=0.90`；`null` 沿用上游默认） |
| `gate` | bool | 本次是否启用输出门禁 |
| `asr` | bool | 本次是否启用 ASR 内容门禁 |
| `utmos` | bool | 本次是否启用 UTMOS 无参考神经听感门禁 |
| `polish` | bool | 本次是否启用 75 Hz 高通 + 去齿音 + 呼吸压气口抛光与时间戳重算 |
| `deesser` | bool | 本次是否启用 6–9 kHz 轻度动态去齿音（默认 `false`，保留原生空气感） |
| `tempo` | float | PyAV `atempo` 原音高精确倍速 `0.8..1.5`（默认 `1.07`；设 `1.0` 保持原速） |
| `best_of_n` | int `1..3` | UTMOS 自然度 Best-of-N 择优次数（默认 `1`；`>1` 且 UTMOS 低于目标时多采择优） |
| `max_retries` | int `0..4` | 本次最大自愈重试次数 |
| `strict` | bool | 全部失败时是否返回 502 |
| `warmup` | string | 预热与精准切除模式：`off` / `auto` / `always` |

## 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `HIGGS_PODCAST_PREPROCESS` | `true` | 是否启用文本预处理 |
| `HIGGS_PODCAST_SMOOTH_PERIODS` | `true` | 是否启用碎句号平滑（去朗诵腔） |
| `HIGGS_PODCAST_NEUTRAL_STYLE` | `false` | 是否剥离夸张情绪标签 |
| `HIGGS_PODCAST_STABILITY` | `0.68` | 采样稳定性 `0.0..1.0`（或 `off`），映射至 `temperature`/`top_p` |
| `HIGGS_PODCAST_POLISH` | `true` | 是否启用 75 Hz 高通 + 去齿音 + 呼吸压气口后处理 |
| `HIGGS_PODCAST_DEESSER` | `false` | 是否启用 6–9 kHz 轻度动态去齿音（仅在刺耳齿音明显时开启） |
| `HIGGS_PODCAST_TEMPO` | `1.07` | PyAV `atempo` 原音高倍速 `0.8..1.5`（`1.0` 为原速） |
| `HIGGS_PODCAST_BEST_OF_N` | `1` | UTMOS 自然度 Best-of-N 择优次数（`1..3`） |
| `HIGGS_PODCAST_TARGET_UTMOS` | `3.6` | 触发 `best_of_n` 继续采样的自然度目标分 |
| `HIGGS_PODCAST_QUALITY_GATE` | `true` | 是否启用输出门禁 |
| `HIGGS_PODCAST_ASR_GATE` | `true` | 是否启用 ASR 内容门禁 |
| `HIGGS_PODCAST_ASR_MODEL` | `moss-transcribe-diarize` | ASR 模型 ID |
| `HIGGS_PODCAST_ASR_TIMEOUT` | `300` | 单次 ASR 超时（秒） |
| `HIGGS_PODCAST_ASR_AUTO_UNLOAD` | `auto` | `auto`（资源充裕时热驻留，低于阈值自动卸载 MOSS）/ `true` / `false` |
| `HIGGS_PODCAST_WAVLM_ONNX` | `~/Library/Application Support/higgs-tts-3-podcast/models/wavlm_sv.onnx` | WavLM-Base-Plus-SV ONNX 路径（缺省降级梅尔包络） |
| `HIGGS_PODCAST_WAVLM_AUTO_UNLOAD` | `auto` | `auto`（资源充裕时随主模型同生命周期常驻，小资源自动释放）/ `true` / `false` |
| `HIGGS_PODCAST_UTMOS_GATE` | `true` | 是否启用 UTMOS 无参考听感门禁 |
| `HIGGS_PODCAST_UTMOS_ONNX` | `~/Library/Application Support/higgs-tts-3-podcast/models/utmos22.onnx` | UTMOS22Strong ONNX 路径（缺省跳过 UTMOS 检查） |
| `HIGGS_PODCAST_UTMOS_AUTO_UNLOAD` | `auto` | `auto` / `true` / `false`，低内存自动释放 UTMOS 会话 |
| `HIGGS_PODCAST_MIN_UTMOS` | `2.8` | UTMOS 最低放行阈值（1–5 分） |
| `HIGGS_PODCAST_ORT_PROVIDER` | `cpu` | ONNX Runtime 后端：`cpu`（默认，快且零 GPU 争抢）/ `coreml`（Metal GPU + CPU 回退） |
| `HIGGS_PODCAST_LOW_MEM_GIB` | `4` | `auto` 模式触发交替内存常驻的本机可用内存阈值（GiB） |
| `HIGGS_PODCAST_HOST_LOW_MEM_GIB` | `16` | `auto` 模式触发交替内存常驻的宿主机统一内存可用阈值（GiB，来自 `/_lifecycle/status`） |
| `HIGGS_PODCAST_QUALITY_MAX_RETRIES` | `2` | 最大自愈重试次数（`0..4`） |
| `HIGGS_PODCAST_QUALITY_STRICT` | `false` | 全部失败时 `true` 返回 502 |
| `HIGGS_PODCAST_WARMUP` | `auto` | 预热模式：`off`（关闭）/ `auto`（重试时启用）/ `always`（首轮启用） |
| `HIGGS_PODCAST_RETRY_BUDGET` | `540` | 首轮之后允许继续重试的累计秒数 |
| `HIGGS_PODCAST_UPSTREAM_TIMEOUT` | `1260` | 单次上游请求超时（秒，含冷启动） |

## 启停与健康检查

根目录 `./start.sh gateway`、`./start.sh higgs`、`./start.sh dynamic`、`./start.sh all` 会自动拉起本 Sidecar；也可单独启停。停止本 Sidecar 后 Higgs 统一入口返回 502：

```bash
./start.sh higgspodcast
./stop.sh higgspodcast
curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  'http://127.0.0.1:9014/health'
```

修改代码后执行 `./start.sh higgspodcast` 重新加载 `launchctl` 服务生效。

## 真实推理

```bash
curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  'http://127.0.0.1/v1/models'

curl --fail-with-body --show-error --connect-timeout 5 --max-time 10 \
  --get 'http://127.0.0.1/v1/models' \
  --data-urlencode 'model=higgs-audio-v3-tts-4b'

curl --fail-with-body --show-error --connect-timeout 5 --max-time 600 \
  'http://127.0.0.1/v1/audio/speech' \
  --header 'Content-Type: application/json' \
  --data-binary '{"model":"higgs-audio-v3-tts-4b","input":"## 本期要点\n画质全面升级。节奏精准拿捏。我们重新校准了权重，再用 LoRA 微调；结果更新到 v3.2，提升 12.5%。","response_format":"wav","stream":false,"seed":42,"max_new_tokens":512}' \
  --dump-header /tmp/higgs-podcast-test.headers --output /tmp/higgs-podcast-test.wav &&
afplay /tmp/higgs-podcast-test.wav
```

带单请求 `podcast` 参数覆盖示例（显式指定稳定性 `0.68`、原音高 `1.07x` 轻提速、剥离夸张情绪标签与 `0.20 s` 呼吸压气口 + `75 Hz` 高通抛光）：

```bash
curl --fail-with-body --show-error --connect-timeout 5 --max-time 600 \
  'http://127.0.0.1/v1/audio/speech' \
  --header 'Content-Type: application/json' \
  --data-binary '{"model":"higgs-audio-v3-tts-4b","input":"画质全面升级。节奏精准拿捏。结果更新到 v3.2，提升 12.5%。","response_format":"wav","stream":false,"seed":42,"max_new_tokens":512,"podcast":{"smooth_periods":true,"neutral_style":true,"stability":0.68,"polish":true,"tempo":1.07,"utmos":true}}' \
  --dump-header /tmp/higgs-podcast-custom.headers --output /tmp/higgs-podcast-custom.wav &&
afplay /tmp/higgs-podcast-custom.wav
```

成功判定：HTTP 200、`Content-Type` 为 WAV、`/tmp/higgs-podcast-test.headers` 中 `X-Higgs-Quality-Gate` 为 `pass` 或 `healed`、`X-Higgs-Audio-Polish` 为 `applied;hp=75Hz;...`，音频为 24 kHz 单声道有效语音。冷启动另需等待加载；ASR 门禁会额外唤醒 MOSS，重试时总时长可能超过 600 秒，必要时调大 `--max-time`（网关 `@higgs` 读超时 4200 秒）。

## 限制

- 已内化确定性/声学门禁（含 BS.1770 LUFS、4x 真峰值、咔哒声、有效频宽）、`WavLM-Base-Plus-SV` ONNX（`SIM-o`）、`UTMOS22Strong` ONNX（无参考听感 MOS）与 MOSS ASR 内容/复读门禁；`SQUIM`（PESQ/SI-SDR）、整期拼接母带与发布验收仍在技能侧。
- 不做大模型改写、长句断句或语义等价重写；超长意群仍需上游脚本按技能规则提前断句。Higgs 私有 wheel 内的长文本分句、小数/百分比规范化与参考音频对齐保持不变。
- ASR 门禁与 Higgs 同时驻留会占用更多统一内存，资源由生命周期代理准入；单说话人 CER 不能证明音色或韵律正确。
- 仅绑定 `127.0.0.1:9014`，无鉴权，不暴露公网。
