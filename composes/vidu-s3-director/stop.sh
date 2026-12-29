#!/bin/bash
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:${PATH:-/usr/bin:/bin}"
cd -- "$(dirname -- "$0")"

for arg in "$@"; do
  case "$arg" in
    -h|--help)
      echo "用法：$0 [--if-unused]"
      echo "停止 Vidu-S3 Director Sidecar 容器；--if-unused 仅在 Avatar 与 Editing 主模型均未运行时停止。"
      exit 0 ;;
    --if-unused)
      uid="$(id -u)"
      if launchctl print "gui/${uid}/com.local.vidu-s3-avatar-mini-metal" >/dev/null 2>&1 || \
         launchctl print "gui/${uid}/com.local.vidu-s3-editing-mini-metal" >/dev/null 2>&1; then
        echo "仍有 Vidu 主模型在运行，保留 vidu-s3-director Sidecar。"
        exit 0
      fi ;;
    *)
      echo "未知参数：${arg}；运行 $0 --help 查看用法。" >&2
      exit 1 ;;
  esac
done

command -v docker >/dev/null || { echo "缺少命令：docker" >&2; exit 1; }
docker compose down
echo "vidu-s3-director Sidecar 已停止。"
