#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
command -v launchctl >/dev/null || { echo "缺少命令：launchctl" >&2; exit 1; }
SERVICE="gui/$(id -u)/com.local.minicpm5-15b-a2.5b-metal"
if launchctl print "$SERVICE" >/dev/null 2>&1; then
  launchctl bootout "$SERVICE"
  deadline=$((SECONDS + 30))
  while launchctl print "$SERVICE" >/dev/null 2>&1; do
    if [ "$SECONDS" -ge "$deadline" ]; then
      echo "模型尚未卸载，请稍后重试。" >&2
      exit 1
    fi
    sleep 1
  done
fi
echo "MiniCPM5-15B-A2.5B 模型已停止（不影响总代理或其他模型）。"
