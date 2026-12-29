#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:${PATH:-/usr/bin:/bin}"
cd -- "$(dirname -- "$0")"

for arg in "$@"; do
  case "$arg" in
    -h|--help)
      echo "用法：$0 [--if-unused]"
      echo "停止 Qwen-Image-2.1-Turbo Gate 原生 launchctl Sidecar。"
      exit 0 ;;
    --if-unused)
      if launchctl print "gui/$(id -u)/com.local.qwen-image-2.1-turbo-metal" >/dev/null 2>&1; then
        echo "Qwen-Image 主模型仍在运行，保留 qwen-image-2.1-turbo-gate Sidecar。"
        exit 0
      fi ;;
    *)
      echo "未知参数：${arg}；运行 $0 --help 查看用法。" >&2
      exit 1 ;;
  esac
done

SERVICE="gui/$(id -u)/com.local.qwen-image-2.1-turbo-gate"
status=0
if launchctl print "$SERVICE" >/dev/null 2>&1; then
  if ! launchctl bootout "$SERVICE"; then
    status=1
  else
    deadline=$((SECONDS + 20))
    while launchctl print "$SERVICE" >/dev/null 2>&1; do
      if [ "$SECONDS" -ge "$deadline" ]; then
        echo "qwen-image-2.1-turbo-gate Sidecar 尚未卸载，请稍后重试。" >&2
        status=1
        break
      fi
      sleep 1
    done
  fi
fi
if [ "$status" -eq 0 ]; then
  echo "qwen-image-2.1-turbo-gate Sidecar 已停止。"
fi
exit "$status"
