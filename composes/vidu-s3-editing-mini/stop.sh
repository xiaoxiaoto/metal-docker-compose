#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

case "$#" in
  0) ;;
  1)
    if [ "$1" = -h ] || [ "$1" = --help ]; then
      echo "用法：$0"
      echo "停止本机 Vidu-S3 Editing Mini Metal 服务（com.local.vidu-s3-editing-mini-metal）。"
      exit 0
    fi
    echo "用法：$0" >&2
    exit 1 ;;
  *)
    echo "用法：$0" >&2
    exit 1 ;;
esac

SERVICE="gui/$(id -u)/com.local.vidu-s3-editing-mini-metal"
if ! launchctl print "$SERVICE" >/dev/null 2>&1; then
  echo "Vidu-S3 Editing Mini 服务未运行。"
  exit 0
fi

launchctl bootout "$SERVICE"
deadline=$((SECONDS + 30))
while launchctl print "$SERVICE" >/dev/null 2>&1; do
  if [ "$SECONDS" -ge "$deadline" ]; then
    echo "等待 Vidu-S3 Editing Mini 退出超时。" >&2
    exit 1
  fi
  sleep 1
done
echo "Vidu-S3 Editing Mini 服务已停止。"
