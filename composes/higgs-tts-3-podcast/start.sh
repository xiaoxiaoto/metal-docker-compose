#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:${PATH:-/usr/bin:/bin}"
cd -- "$(dirname -- "$0")"

mode=auto
for arg in "$@"; do
  case "$arg" in
    -h|--help)
      echo "用法：$0 [--build|--no-build|--prepare-only]"
      echo "启动 Higgs TTS 3 播客文本预处理与输出门禁 Sidecar（macOS 原生 launchctl，监听 127.0.0.1:9014）。"
      echo "  --build         先停止已有服务并重建 plist 后重启"
      echo "  --no-build      若服务已健康运行则直接返回，否则启动"
      echo "  --prepare-only  仅准备依赖覆盖层与 plist，不启动服务"
      exit 0 ;;
    --build)
      mode=rebuild ;;
    --no-build)
      mode=reuse ;;
    --prepare-only)
      mode=prepare_only ;;
    *)
      echo "未知参数：${arg}；运行 $0 --help 查看用法。" >&2
      exit 1 ;;
  esac
done

for command in python3 launchctl curl lsof plutil; do
  command -v "$command" >/dev/null || { echo "缺少命令：$command" >&2; exit 1; }
done
if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
  echo "higgs-tts-3-podcast 原生 Metal/CoreML Sidecar 需要 Apple Silicon Mac。" >&2
  exit 1
fi

DOMAIN="gui/$(id -u)"
LABEL="com.local.higgs-tts-3-podcast"
SERVICE="$DOMAIN/$LABEL"
APP_DIR="$HOME/Library/Application Support/higgs-tts-3-podcast"
PLIST="$APP_DIR/$LABEL.plist"
LOGS_DIR="$HOME/Library/Logs"

if [ "$mode" = reuse ] && launchctl print "$SERVICE" >/dev/null 2>&1; then
  if curl --connect-timeout 1 --max-time 2 -fsS http://127.0.0.1:9014/health >/dev/null 2>&1; then
    echo "higgs-tts-3-podcast Sidecar 已在运行：http://127.0.0.1:9014/health。"
    exit 0
  fi
  echo "higgs-tts-3-podcast 任务已注册但不健康；请先运行 ./stop.sh 或检查日志 $LOGS_DIR/higgs-tts-3-podcast*.log。" >&2
  exit 1
fi

if [ "$mode" = rebuild ] && launchctl print "$SERVICE" >/dev/null 2>&1; then
  ./stop.sh
elif [ "$mode" != prepare_only ] && launchctl print "$SERVICE" >/dev/null 2>&1; then
  if curl --connect-timeout 1 --max-time 2 -fsS http://127.0.0.1:9014/health >/dev/null 2>&1; then
    echo "higgs-tts-3-podcast Sidecar 已在运行：http://127.0.0.1:9014/health。"
    exit 0
  fi
  echo "higgs-tts-3-podcast 任务已注册；请先运行 ./stop.sh 再启动。" >&2
  exit 1
fi

if [ "$mode" != prepare_only ] && lsof -nP -iTCP:9014 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "9014 端口已被其他进程占用；不终止该进程。" >&2
  exit 1
fi

# --no-build fast path (used by lifecycle_launch.py on demand): reuse existing prepared plist
# without triggering network version checks in common_env/prepare_backend.py.
if [ "$mode" != reuse ] || [ ! -f "$PLIST" ]; then
  if [ -z "${VLLM_BACKEND_PYTHON:-}" ]; then
    backend="$(python3 -I ../../common_env/prepare_backend.py)"
    export VLLM_BACKEND_PYTHON="$backend/bin/python"
  fi
  base_python="$VLLM_BACKEND_PYTHON"
  test -x "$base_python" || { echo "统一后端安装不完整：$base_python" >&2; exit 1; }

  prep_out="$("$base_python" prepare.py)"
  {
    IFS= read -r site_dir
    IFS= read -r models_dir
  } <<< "$prep_out"

  "$base_python" - "$base_python" "$site_dir" "$models_dir" "$PLIST" <<'PY'
import os
from pathlib import Path
import plistlib
import sys
import tempfile

python_bin, site_dir, models_dir, target = sys.argv[1:]
# Keep venv symlink intact so Python discovers pyvenv.cfg instead of resolving to base interpreter.
python_bin = os.path.abspath(python_bin)
project = Path.cwd()
logs = Path.home() / "Library" / "Logs"
logs.mkdir(parents=True, exist_ok=True)
target = Path(target)
target.parent.mkdir(parents=True, exist_ok=True)

env = {
    "PATH": f"{Path(python_bin).parent}:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
    "PYTHONUNBUFFERED": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONPATH": f"{project}:{site_dir}",
    "OMP_NUM_THREADS": "4",
    "HIGGS_PODCAST_UPSTREAM_URL": os.environ.get("HIGGS_PODCAST_UPSTREAM_URL", "http://127.0.0.1:9003"),
    "HIGGS_PODCAST_LIFECYCLE_URL": os.environ.get("HIGGS_PODCAST_LIFECYCLE_URL", "http://127.0.0.1:9000"),
    "HIGGS_PODCAST_WAVLM_ONNX": os.environ.get("HIGGS_PODCAST_WAVLM_ONNX", str(Path(models_dir) / "wavlm_sv.onnx")),
    "HIGGS_PODCAST_WAVLM_AUTO_UNLOAD": os.environ.get("HIGGS_PODCAST_WAVLM_AUTO_UNLOAD", "auto"),
    "HIGGS_PODCAST_UTMOS_GATE": os.environ.get("HIGGS_PODCAST_UTMOS_GATE", "true"),
    "HIGGS_PODCAST_UTMOS_ONNX": os.environ.get("HIGGS_PODCAST_UTMOS_ONNX", str(Path(models_dir) / "utmos22.onnx")),
    "HIGGS_PODCAST_UTMOS_AUTO_UNLOAD": os.environ.get("HIGGS_PODCAST_UTMOS_AUTO_UNLOAD", "auto"),
    "HIGGS_PODCAST_MIN_UTMOS": os.environ.get("HIGGS_PODCAST_MIN_UTMOS", "2.8"),
    "HIGGS_PODCAST_ORT_PROVIDER": os.environ.get("HIGGS_PODCAST_ORT_PROVIDER", "cpu"),
    "HIGGS_PODCAST_LOW_MEM_GIB": os.environ.get("HIGGS_PODCAST_LOW_MEM_GIB", "4"),
    "HIGGS_PODCAST_HOST_LOW_MEM_GIB": os.environ.get("HIGGS_PODCAST_HOST_LOW_MEM_GIB", "16"),
    "HIGGS_PODCAST_PREPROCESS": os.environ.get("HIGGS_PODCAST_PREPROCESS", "true"),
    "HIGGS_PODCAST_SMOOTH_PERIODS": os.environ.get("HIGGS_PODCAST_SMOOTH_PERIODS", "true"),
    "HIGGS_PODCAST_NEUTRAL_STYLE": os.environ.get("HIGGS_PODCAST_NEUTRAL_STYLE", "false"),
    "HIGGS_PODCAST_STABILITY": os.environ.get("HIGGS_PODCAST_STABILITY", "0.68"),
    "HIGGS_PODCAST_POLISH": os.environ.get("HIGGS_PODCAST_POLISH", "true"),
    "HIGGS_PODCAST_DEESSER": os.environ.get("HIGGS_PODCAST_DEESSER", "false"),
    "HIGGS_PODCAST_TEMPO": os.environ.get("HIGGS_PODCAST_TEMPO", "1.07"),
    "HIGGS_PODCAST_BEST_OF_N": os.environ.get("HIGGS_PODCAST_BEST_OF_N", "1"),
    "HIGGS_PODCAST_TARGET_UTMOS": os.environ.get("HIGGS_PODCAST_TARGET_UTMOS", "3.6"),
    "HIGGS_PODCAST_QUALITY_GATE": os.environ.get("HIGGS_PODCAST_QUALITY_GATE", "true"),
    "HIGGS_PODCAST_ASR_GATE": os.environ.get("HIGGS_PODCAST_ASR_GATE", "true"),
    "HIGGS_PODCAST_ASR_MODEL": os.environ.get("HIGGS_PODCAST_ASR_MODEL", "moss-transcribe-diarize"),
    "HIGGS_PODCAST_ASR_TIMEOUT": os.environ.get("HIGGS_PODCAST_ASR_TIMEOUT", "300"),
    "HIGGS_PODCAST_ASR_AUTO_UNLOAD": os.environ.get("HIGGS_PODCAST_ASR_AUTO_UNLOAD", "auto"),
    "HIGGS_PODCAST_QUALITY_MAX_RETRIES": os.environ.get("HIGGS_PODCAST_QUALITY_MAX_RETRIES", "2"),
    "HIGGS_PODCAST_QUALITY_STRICT": os.environ.get("HIGGS_PODCAST_QUALITY_STRICT", "false"),
    "HIGGS_PODCAST_WARMUP": os.environ.get("HIGGS_PODCAST_WARMUP", "auto"),
    "HIGGS_PODCAST_RETRY_BUDGET": os.environ.get("HIGGS_PODCAST_RETRY_BUDGET", "540"),
    "HIGGS_PODCAST_UPSTREAM_TIMEOUT": os.environ.get("HIGGS_PODCAST_UPSTREAM_TIMEOUT", "1260"),
}

config = {
    "Label": "com.local.higgs-tts-3-podcast",
    "ProgramArguments": [
        python_bin, "-m", "uvicorn", "podcast_sidecar:app",
        "--host", "127.0.0.1", "--port", "9014", "--log-level", "info",
    ],
    "WorkingDirectory": str(project),
    "RunAtLoad": True,
    "KeepAlive": False,
    "ExitTimeOut": 15,
    "AbandonProcessGroup": False,
    "EnvironmentVariables": env,
    "StandardOutPath": str(logs / "higgs-tts-3-podcast.log"),
    "StandardErrorPath": str(logs / "higgs-tts-3-podcast.error.log"),
}
with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
    tmp = Path(f.name)
    plistlib.dump(config, f)
try:
    os.replace(tmp, target)
finally:
    tmp.unlink(missing_ok=True)
PY
fi

plutil -lint "$PLIST" >/dev/null
if [ "$mode" = prepare_only ]; then
  echo "higgs-tts-3-podcast 已准备：${PLIST}；未启动服务。"
  exit 0
fi

started=false
cleanup() {
  status=$?
  if [ "$status" -ne 0 ] && [ "$started" = true ]; then
    launchctl bootout "$SERVICE" || echo "请运行 ./stop.sh 停止 Sidecar。" >&2
    echo "启动失败，日志：$LOGS_DIR/higgs-tts-3-podcast*.log" >&2
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

launchctl bootstrap "$DOMAIN" "$PLIST"
started=true

deadline=$((SECONDS + 30))
until curl --connect-timeout 1 --max-time 2 -fsS http://127.0.0.1:9014/health >/dev/null 2>&1; do
  if ! state="$(launchctl print "$SERVICE" 2>/dev/null)"; then
    echo "Sidecar 任务已卸载，请检查日志：$LOGS_DIR/higgs-tts-3-podcast*.log" >&2
    exit 1
  fi
  if grep -Eq 'last (exit code = -?[0-9]+|terminating signal =)' <<< "$state" && ! grep -q 'state = running' <<< "$state"; then
    echo "Sidecar 进程已退出，请检查日志：$LOGS_DIR/higgs-tts-3-podcast*.log" >&2
    exit 1
  fi
  if [ "$SECONDS" -ge "$deadline" ]; then
    echo "higgs-tts-3-podcast 未就绪，请检查日志：$LOGS_DIR/higgs-tts-3-podcast*.log" >&2
    exit 1
  fi
  sleep 1
done
started=false
echo "higgs-tts-3-podcast 原生 Sidecar 已就绪：http://127.0.0.1:9014/health。"
