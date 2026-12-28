#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

prepare_only=false
case "$#" in
  0) ;;
  1)
    case "$1" in
      -h|--help)
        echo "用法：$0 [--prepare-only]"
        echo "准备或启动 Vidu-S3 Avatar Mini Metal 服务（127.0.0.1:9011，model=vidu-s3-avatar-mini）。"
        exit 0 ;;
      --prepare-only)
        prepare_only=true ;;
      *)
        echo "用法：$0 [--prepare-only]" >&2
        exit 1 ;;
    esac ;;
  *)
    echo "用法：$0 [--prepare-only]" >&2
    exit 1 ;;
esac

for command in python3 launchctl curl lsof plutil git; do
  command -v "$command" >/dev/null || { echo "缺少命令：$command" >&2; exit 1; }
done
if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
  echo "需要 Apple Silicon Mac；Linux 容器不能使用 Metal。" >&2
  exit 1
fi
python3 -c 'import platform,sys; sys.exit(0 if sys.version_info >= (3,11) and int(platform.mac_ver()[0].split(".")[0]) >= 15 else "需要 Python >= 3.11、macOS >= 15")'

DOMAIN="gui/$(id -u)"
SERVICE="$DOMAIN/com.local.vidu-s3-avatar-mini-metal"
PLIST="$HOME/Library/Application Support/vidu-s3-avatar-mini/com.local.vidu-s3-avatar-mini-metal.plist"

if launchctl print "$SERVICE" >/dev/null 2>&1; then
  echo "Vidu-S3 Avatar Mini 任务已注册；不重载或停止现有任务，请先检查日志，必要时 ./stop.sh。" >&2
  exit 1
fi
if lsof -nP -iTCP:9011 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "9011 端口已占用；不停止其他进程。" >&2
  exit 1
fi

workdir="$(mktemp -d)"
started=false
cleanup() {
  status=$?
  if [ "$status" -ne 0 ] && [ "$started" = true ]; then
    launchctl bootout "$SERVICE" || echo "请运行 ./stop.sh。" >&2
    echo "启动失败，日志：$HOME/Library/Logs/vidu-s3-avatar-mini-metal*.log" >&2
  fi
  rm -rf -- "$workdir"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [ -z "${VLLM_BACKEND_PYTHON:-}" ]; then
  backend="$(python3 -I ../../common_env/prepare_backend.py)"
  export VLLM_BACKEND_PYTHON="$backend/bin/python"
fi
base="$VLLM_BACKEND_PYTHON"
test -x "$base" || { echo "统一后端安装不完整。" >&2; exit 1; }

"$base" -I prepare_runtime.py > "$workdir/runtime"
IFS= read -r runtime < "$workdir/runtime"
python="$runtime/bin/python"
test -x "$python" || { echo "Vidu-S3 Avatar Mini 私有 Metal 环境安装不完整。" >&2; exit 1; }
"$python" -I ../../common_env/check_versions.py --omni
"$python" -I -c 'import torch; assert torch.backends.mps.is_available(), "MPS 不可用"; import vidu_s3_metal.quantization as q; q.validate_optimizer_env()'

gemm_backend="${VIDU_S3_GEMM_BACKEND:-int8}"
"$python" -I prepare.py --gemm-backend "$gemm_backend" > "$workdir/model"
{
  IFS= read -r model_name
  IFS= read -r vidu_root
  IFS= read -r text_encoder_dir
  IFS= read -r video_vae_path
  IFS= read -r wav2vec_dir
} < "$workdir/model"

"$python" -I - "$python" "$model_name" "$vidu_root" "$text_encoder_dir" "$video_vae_path" "$wav2vec_dir" "$gemm_backend" "$PLIST" <<'PY'
import os
from pathlib import Path
import plistlib
import runpy
import sys
import tempfile

python_bin, model_name, vidu_root, text_dir, vae_path, wav2vec_dir, gemm_backend, target = sys.argv[1:]
logs = Path.home() / "Library/Logs"
logs.mkdir(parents=True, exist_ok=True)
target = Path(target)
target.parent.mkdir(parents=True, exist_ok=True)

opt_env = runpy.run_path(str(Path.cwd().parents[1] / "common_env" / "prepare_optimizations.py"))["optimization_environment"]()
config = {
    "Label": "com.local.vidu-s3-avatar-mini-metal",
    "ProgramArguments": [
        python_bin, "-I", "-m", "vidu_s3_metal.server",
        "--task", "avatar",
        "--served-model-name", model_name,
        "--vidu-root", vidu_root,
        "--text-encoder-dir", text_dir,
        "--video-vae-path", vae_path,
        "--wav2vec-dir", wav2vec_dir,
        "--gemm-backend", gemm_backend,
        "--host", "127.0.0.1",
        "--port", "9011",
    ],
    "WorkingDirectory": str(target.parent),
    "RunAtLoad": True,
    "KeepAlive": False,
    "ExitTimeOut": 30,
    "AbandonProcessGroup": False,
    "EnvironmentVariables": {
        "PATH": f"{Path(python_bin).parent}:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": "2",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        **opt_env,
    },
    "StandardOutPath": str(logs / "vidu-s3-avatar-mini-metal.log"),
    "StandardErrorPath": str(logs / "vidu-s3-avatar-mini-metal.error.log"),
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
  echo "Vidu-S3 Avatar Mini 准备完成，plist 已校验：${PLIST}；未加载模型。"
  exit 0
fi

launchctl bootstrap "$DOMAIN" "$PLIST"
started=true
echo "等待 Vidu-S3 Avatar Mini Metal 服务就绪（最多 10 分钟）……"
deadline=$((SECONDS + 600))
until curl --connect-timeout 1 --max-time 2 -fsS http://127.0.0.1:9011/health >/dev/null 2>&1; do
  if ! state="$(launchctl print "$SERVICE" 2>/dev/null)"; then
    echo "模型任务已卸载，请检查日志。" >&2
    exit 1
  fi
  if grep -Eq 'last exit code = -?[0-9]+' <<< "$state" && ! grep -q 'state = running' <<< "$state"; then
    echo "模型进程已退出，请检查日志。" >&2
    exit 1
  fi
  if [ "$SECONDS" -ge "$deadline" ]; then
    echo "模型服务未就绪。" >&2
    exit 1
  fi
  sleep 2
done
curl --connect-timeout 5 --max-time 10 -fsS http://127.0.0.1:9011/v1/models | "$python" -I -c 'import json,sys; assert any(m.get("id")==sys.argv[1] for m in json.load(sys.stdin).get("data",[])), "端口不是预期模型"' "$model_name"
echo "模型 $model_name 已启动：127.0.0.1:9011；统一接口：http://127.0.0.1/v1/videos/sync（需启动/更新根目录总代理）。"
