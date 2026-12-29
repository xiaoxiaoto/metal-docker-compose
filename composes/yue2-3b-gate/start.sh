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
      echo "启动 YuE2-3B 歌词预处理、自动 ABC 规划与 48 kHz 立体声门禁 Sidecar（macOS 原生 launchctl，监听 127.0.0.1:9015）。"
      echo "  --build         先停止已有服务并重建 plist 后重启"
      echo "  --no-build      若服务已健康运行则直接返回，否则启动"
      echo "  --prepare-only  仅准备 plist，不启动服务"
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
  echo "yue2-3b-gate 原生 Sidecar 需要 Apple Silicon Mac。" >&2
  exit 1
fi

DOMAIN="gui/$(id -u)"
LABEL="com.local.yue2-3b-gate"
SERVICE="$DOMAIN/$LABEL"
APP_DIR="$HOME/Library/Application Support/yue2-3b-gate"
PLIST="$APP_DIR/$LABEL.plist"
LOGS_DIR="$HOME/Library/Logs"

if [ "$mode" = reuse ] && launchctl print "$SERVICE" >/dev/null 2>&1; then
  if curl --connect-timeout 1 --max-time 2 -fsS http://127.0.0.1:9015/health >/dev/null 2>&1; then
    echo "yue2-3b-gate Sidecar 已在运行：http://127.0.0.1:9015/health。"
    exit 0
  fi
  echo "yue2-3b-gate 任务已注册但不健康；请先运行 ./stop.sh 或检查日志 $LOGS_DIR/yue2-3b-gate*.log。" >&2
  exit 1
fi

if [ "$mode" = rebuild ] && launchctl print "$SERVICE" >/dev/null 2>&1; then
  ./stop.sh
elif [ "$mode" != prepare_only ] && launchctl print "$SERVICE" >/dev/null 2>&1; then
  if curl --connect-timeout 1 --max-time 2 -fsS http://127.0.0.1:9015/health >/dev/null 2>&1; then
    echo "yue2-3b-gate Sidecar 已在运行：http://127.0.0.1:9015/health。"
    exit 0
  fi
  echo "yue2-3b-gate 任务已注册；请先运行 ./stop.sh 再启动。" >&2
  exit 1
fi

if [ "$mode" != prepare_only ] && lsof -nP -iTCP:9015 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "9015 端口已被其他进程占用；不终止该进程。" >&2
  exit 1
fi

if [ "$mode" != reuse ] || [ ! -f "$PLIST" ]; then
  if [ -z "${VLLM_BACKEND_PYTHON:-}" ]; then
    backend="$(python3 -I ../../common_env/prepare_backend.py)"
    export VLLM_BACKEND_PYTHON="$backend/bin/python"
  fi
  base_python="$VLLM_BACKEND_PYTHON"
  test -x "$base_python" || { echo "统一后端安装不完整：$base_python" >&2; exit 1; }

  "$base_python" - "$base_python" "$PLIST" <<'PY'
import os
from pathlib import Path
import plistlib
import sys
import tempfile

python_bin, target = sys.argv[1:]
python_bin = os.path.abspath(python_bin)
project = Path.cwd()
planning_dir = (project.parent / "yue2-3b").resolve()
logs = Path.home() / "Library" / "Logs"
logs.mkdir(parents=True, exist_ok=True)
target = Path(target)
target.parent.mkdir(parents=True, exist_ok=True)
default_model_dir = Path.home() / ".cache" / "modelscope" / "hub" / "models" / "m-a-p" / "YuE2-3B"

env = {
    "PATH": f"{Path(python_bin).parent}:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
    "PYTHONUNBUFFERED": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONPATH": f"{project}:{planning_dir}",
    "OMP_NUM_THREADS": "4",
    "YUE2_GATE_UPSTREAM_URL": os.environ.get("YUE2_GATE_UPSTREAM_URL", "http://127.0.0.1:9004"),
    "YUE2_GATE_LIFECYCLE_URL": os.environ.get("YUE2_GATE_LIFECYCLE_URL", "http://127.0.0.1:9000"),
    "YUE2_GATE_MODEL_DIR": os.environ.get("YUE2_GATE_MODEL_DIR", str(default_model_dir)),
    "YUE2_GATE_PLANNING_DIR": os.environ.get("YUE2_GATE_PLANNING_DIR", str(planning_dir)),
    "YUE2_GATE_PREPROCESS": os.environ.get("YUE2_GATE_PREPROCESS", "true"),
    "YUE2_GATE_AUTO_ABC": os.environ.get("YUE2_GATE_AUTO_ABC", "true"),
    "YUE2_GATE_QUALITY_GATE": os.environ.get("YUE2_GATE_QUALITY_GATE", "true"),
    "YUE2_GATE_CHECK_TRUNCATED": os.environ.get("YUE2_GATE_CHECK_TRUNCATED", "true"),
    "YUE2_GATE_ASR_GATE": os.environ.get("YUE2_GATE_ASR_GATE", "false"),
    "YUE2_GATE_ASR_MODEL": os.environ.get("YUE2_GATE_ASR_MODEL", "moss-transcribe-diarize"),
    "YUE2_GATE_ASR_TIMEOUT": os.environ.get("YUE2_GATE_ASR_TIMEOUT", "300"),
    "YUE2_GATE_ASR_MIN_FREE_GIB": os.environ.get("YUE2_GATE_ASR_MIN_FREE_GIB", "12"),
    "YUE2_GATE_ASR_AUTO_UNLOAD": os.environ.get("YUE2_GATE_ASR_AUTO_UNLOAD", "auto"),
    "YUE2_GATE_MIN_LYRIC_COV": os.environ.get("YUE2_GATE_MIN_LYRIC_COV", "0.20"),
    "YUE2_GATE_MAX_RETRIES": os.environ.get("YUE2_GATE_MAX_RETRIES", "2"),
    "YUE2_GATE_ABC_MAX_RETRIES": os.environ.get("YUE2_GATE_ABC_MAX_RETRIES", "2"),
    "YUE2_GATE_STRICT": os.environ.get("YUE2_GATE_STRICT", "false"),
    "YUE2_GATE_RETRY_BUDGET": os.environ.get("YUE2_GATE_RETRY_BUDGET", "900"),
    "YUE2_GATE_UPSTREAM_TIMEOUT": os.environ.get("YUE2_GATE_UPSTREAM_TIMEOUT", "1740"),
    "YUE2_GATE_LOW_MEM_GIB": os.environ.get("YUE2_GATE_LOW_MEM_GIB", "4"),
    "YUE2_GATE_HOST_LOW_MEM_GIB": os.environ.get("YUE2_GATE_HOST_LOW_MEM_GIB", "16"),
}

config = {
    "Label": "com.local.yue2-3b-gate",
    "ProgramArguments": [
        python_bin, "-m", "uvicorn", "yue2_sidecar:app",
        "--host", "127.0.0.1", "--port", "9015", "--log-level", "info",
    ],
    "WorkingDirectory": str(project),
    "RunAtLoad": True,
    "KeepAlive": False,
    "ExitTimeOut": 15,
    "AbandonProcessGroup": False,
    "EnvironmentVariables": env,
    "StandardOutPath": str(logs / "yue2-3b-gate.log"),
    "StandardErrorPath": str(logs / "yue2-3b-gate.error.log"),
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
  echo "yue2-3b-gate 已准备：${PLIST}；未启动服务。"
  exit 0
fi

started=false
cleanup() {
  status=$?
  if [ "$status" -ne 0 ] && [ "$started" = true ]; then
    launchctl bootout "$SERVICE" || echo "请运行 ./stop.sh 停止 Sidecar。" >&2
    echo "启动失败，日志：$LOGS_DIR/yue2-3b-gate*.log" >&2
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

launchctl bootstrap "$DOMAIN" "$PLIST"
started=true

deadline=$((SECONDS + 30))
until curl --connect-timeout 1 --max-time 2 -fsS http://127.0.0.1:9015/health >/dev/null 2>&1; do
  if ! state="$(launchctl print "$SERVICE" 2>/dev/null)"; then
    echo "Sidecar 任务已卸载，请检查日志：$LOGS_DIR/yue2-3b-gate*.log" >&2
    exit 1
  fi
  if grep -Eq 'last (exit code = -?[0-9]+|terminating signal =)' <<< "$state" && ! grep -q 'state = running' <<< "$state"; then
    echo "Sidecar 进程已退出，请检查日志：$LOGS_DIR/yue2-3b-gate*.log" >&2
    exit 1
  fi
  if [ "$SECONDS" -ge "$deadline" ]; then
    echo "yue2-3b-gate 未就绪，请检查日志：$LOGS_DIR/yue2-3b-gate*.log" >&2
    exit 1
  fi
  sleep 1
done
started=false
echo "yue2-3b-gate 原生 Sidecar 已就绪：http://127.0.0.1:9015/health。"
