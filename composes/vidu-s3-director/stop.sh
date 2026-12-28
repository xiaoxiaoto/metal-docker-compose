#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

for arg in "$@"; do
  case "$arg" in
    -h|--help)
      echo "用法：$0"
      echo "停止 Vidu-S3 Director Sidecar 容器。"
      exit 0 ;;
    *)
      echo "未知参数：${arg}；运行 $0 --help 查看用法。" >&2
      exit 1 ;;
  esac
done

command -v docker >/dev/null || { echo "缺少命令：docker" >&2; exit 1; }
docker compose down
echo "vidu-s3-director Sidecar 已停止。"
