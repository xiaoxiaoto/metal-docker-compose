#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
prepare_only=false
case "$#" in
  0) ;;
  1)
    if [ "$1" != --prepare-only ]; then echo "用法：$0 [--prepare-only]" >&2; exit 1; fi
    prepare_only=true
    ;;
  *) echo "用法：$0 [--prepare-only]" >&2; exit 1 ;;
esac
for command in python3 modelscope launchctl curl lsof plutil; do
  command -v "$command" >/dev/null || { echo "缺少命令：$command" >&2; exit 1; }
done
if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
  echo "需要 Apple Silicon Mac；Linux 容器不能使用 Metal。" >&2
  exit 1
fi
python3 -c 'import platform,sys; sys.exit(0 if sys.version_info >= (3,9) and int(platform.mac_ver()[0].split(".")[0]) >= 15 else "需要 Python >= 3.9、macOS >= 15")'
DOMAIN="gui/$(id -u)"
SERVICE="$DOMAIN/com.local.minicpm5-15b-a2.5b-metal"
PLIST="$HOME/Library/Application Support/minicpm5-15b-a2.5b/com.local.minicpm5-15b-a2.5b-metal.plist"
if launchctl print "$SERVICE" >/dev/null 2>&1; then
  echo "MiniCPM5-15B-A2.5B 任务已注册；不重载或停止现有任务，请先检查日志，必要时 ./stop.sh。" >&2
  exit 1
fi
if lsof -nP -iTCP:9010 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "9010 端口已占用；不停止其他进程。" >&2
  exit 1
fi
workdir="$(mktemp -d)"
started=false
cleanup() {
  status=$?
  if [ "$status" -ne 0 ] && [ "$started" = true ]; then
    launchctl bootout "$SERVICE" || echo "请运行 ./stop.sh。" >&2
    echo "启动失败，日志：$HOME/Library/Logs/minicpm5-15b-a2.5b-metal*.log" >&2
  fi
  rm -rf -- "$workdir"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [ -z "${VLLM_BACKEND_PYTHON:-}" ]; then
  backend="$(python3 ../../common_env/prepare_backend.py)"
  export VLLM_BACKEND_PYTHON="$backend/bin/python"
fi
base="$VLLM_BACKEND_PYTHON"
test -x "$base" || { echo "统一后端安装不完整。" >&2; exit 1; }
"$base" prepare_runtime.py > "$workdir/runtime"
IFS= read -r runtime < "$workdir/runtime"
python="$runtime/bin/python"
cli="$runtime/bin/vllm"
test -x "$python" && test -x "$cli" || { echo "MiniCPM5 私有适配环境安装不完整。" >&2; exit 1; }
"$python" ../../common_env/check_versions.py
"$python" -c 'import torch, mlx.core as mx; assert torch.backends.mps.is_available(), "MPS 不可用"; assert mx.metal.is_available(), "MLX Metal 不可用"'
"$python" prepare.py > "$workdir/model"
{
  IFS= read -r model_name
  IFS= read -r target_dir
  IFS= read -r draft_dir
} < "$workdir/model"
"$python" - "$cli" "$target_dir" "$draft_dir" "$model_name" "$PLIST" <<'PY'
import json
import os
from pathlib import Path
import plistlib
import runpy
import sys
import tempfile

cli, target_dir, draft_dir, name, target = sys.argv[1:]
logs = Path.home() / 'Library/Logs'
logs.mkdir(parents=True, exist_ok=True)
target = Path(target)
target.parent.mkdir(parents=True, exist_ok=True)
def _bounded_int(env_name, default, minimum, maximum):
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{env_name} 必须为整数：{raw!r}") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{env_name} 必须在 [{minimum}, {maximum}] 范围内：{value}")
    return value


max_model_len = _bounded_int('VLLM_MAX_MODEL_LEN', 16384, 1024, 32768)
max_num_seqs = _bounded_int('VLLM_MAX_NUM_SEQS', 2, 1, 16)
num_speculative_tokens = _bounded_int('VLLM_SPECULATIVE_TOKENS', 7, 1, 16)
draft_quant = os.environ.get('VLLM_DSPARK_DRAFT_QUANTIZATION', 'q4').strip().lower()
if draft_quant not in ('off', 'q4'):
    raise ValueError(f"VLLM_DSPARK_DRAFT_QUANTIZATION 必须为 off 或 q4：{draft_quant!r}")

speculative_config = json.dumps(
    {
        'method': 'dspark',
        'model': draft_dir,
        'num_speculative_tokens': num_speculative_tokens,
    },
    separators=(',', ':'),
)
structured_outputs_config = json.dumps(
    {
        'backend': 'xgrammar',
        'reasoning_parser': 'qwen3',
    },
    separators=(',', ':'),
)
program_args = [
    cli, 'serve', target_dir,
    '--served-model-name', name,
    '--host', '127.0.0.1', '--port', '9010',
    '--dtype', 'bfloat16',
    '--max-model-len', str(max_model_len),
    '--max-num-seqs', str(max_num_seqs),
    '--max-num-batched-tokens', '2048',
    '--gpu-memory-utilization', '0.90',
    '--enable-auto-tool-choice',
    '--tool-call-parser', 'minicpm5',
    '--reasoning-parser', 'qwen3',
    '--structured-outputs-config', structured_outputs_config,
    '--speculative-config', speculative_config,
]
if draft_quant == 'q4':
    program_args.extend(
        ['--additional-config', json.dumps({'dspark_draft_quantization': 'q4'}, separators=(',', ':'))]
    )
config = {
    'Label': 'com.local.minicpm5-15b-a2.5b-metal',
    'ProgramArguments': program_args,
    'WorkingDirectory': str(target.parent), 'RunAtLoad': True, 'KeepAlive': False,
    'ExitTimeOut': 30, 'AbandonProcessGroup': False,
    'EnvironmentVariables': {
        'PATH': f'{Path(cli).parent}:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin',
        'PYTHONUNBUFFERED': '1', 'OMP_NUM_THREADS': '2',
        'VLLM_WORKER_MULTIPROC_METHOD': 'spawn',
        'VLLM_PLUGINS': 'metal,minicpm5_metal',
        'VLLM_METAL_COMPILED_MLP': '1',
        'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
        **runpy.run_path(str(Path.cwd().parents[1] / 'common_env' / 'prepare_optimizations.py'))[
            'optimization_environment'](),
    },
    'StandardOutPath': str(logs / 'minicpm5-15b-a2.5b-metal.log'),
    'StandardErrorPath': str(logs / 'minicpm5-15b-a2.5b-metal.error.log'),
}
with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as file:
    temporary = Path(file.name)
    plistlib.dump(config, file)
try:
    os.replace(temporary, target)
finally:
    temporary.unlink(missing_ok=True)
PY
plutil -lint "$PLIST" >/dev/null
if [ "$prepare_only" = true ]; then
  echo "MiniCPM5-15B-A2.5B 准备完成，plist 已校验：${PLIST}；未加载模型。"
  exit 0
fi
launchctl bootstrap "$DOMAIN" "$PLIST"
started=true
echo "等待 vLLM + vLLM Metal MiniCPM5-15B-A2.5B (+ DSpark) 加载（最多 10 分钟）……"
deadline=$((SECONDS + 600))
until curl --connect-timeout 1 --max-time 2 -fsS http://127.0.0.1:9010/health >/dev/null 2>&1; do
  if ! state="$(launchctl print "$SERVICE" 2>/dev/null)"; then
    echo "模型任务已卸载，请检查日志。" >&2
    exit 1
  fi
  if grep -Eq 'last exit code = -?[0-9]+' <<< "$state" && ! grep -q 'state = running' <<< "$state"; then
    echo "模型进程已退出，请检查日志。" >&2
    exit 1
  fi
  if [ "$SECONDS" -ge "$deadline" ]; then echo "模型服务未就绪。" >&2; exit 1; fi
  sleep 2
done
curl --connect-timeout 5 --max-time 10 -fsS http://127.0.0.1:9010/v1/models | "$python" -c 'import json,sys; assert any(m.get("id")==sys.argv[1] for m in json.load(sys.stdin).get("data",[])), "端口不是预期模型"' "$model_name"
echo "模型 $model_name 已启动：127.0.0.1:9010；统一接口：http://127.0.0.1/v1/chat/completions（需启动/更新根目录总代理）。"
