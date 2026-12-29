#!/bin/bash
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:${PATH:-/usr/bin:/bin}"
cd -- "$(dirname -- "$0")"

build_mode=auto
for arg in "$@"; do
  case "$arg" in
    -h|--help)
      echo "用法：$0 [--build|--no-build]"
      echo "启动 Vidu-S3 Director 透明提示词增强 Sidecar（Docker Compose，监听 127.0.0.1:9013）。"
      echo "默认镜像不存在时自动构建，已存在时直接拉起；--build 强制重建，--no-build 跳过重建。"
      exit 0 ;;
    --build)
      build_mode=always ;;
    --no-build)
      build_mode=never ;;
    *)
      echo "未知参数：${arg}；运行 $0 --help 查看用法。" >&2
      exit 1 ;;
  esac
done

for command in docker curl python3; do
  command -v "$command" >/dev/null || { echo "缺少命令：$command" >&2; exit 1; }
done
docker info >/dev/null
docker compose config --quiet

if [ -z "$(docker compose ps --status running --quiet vidu-s3-director)" ]; then
  python3 - <<'PY'
import socket
with socket.socket() as sock:
    try:
        sock.bind(("127.0.0.1", 9013))
    except OSError:
        raise SystemExit("9013 端口已被其他服务占用；不终止该进程。")
PY
fi

started=false
cleanup() {
  status=$?
  if [ "$status" -ne 0 ] && [ "$started" = true ]; then
    echo "启动失败，清理本次启动的 vidu-s3-director 容器。" >&2
    docker compose down || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [ "$build_mode" = always ] || { [ "$build_mode" = auto ] && ! docker image inspect local/vidu-s3-director:local >/dev/null 2>&1; }; then
  docker compose build
fi
started=true
docker compose up -d

deadline=$((SECONDS + 30))
until curl --connect-timeout 1 --max-time 2 -fsS http://127.0.0.1:9013/health >/dev/null; do
  if [ "$SECONDS" -ge "$deadline" ]; then
    echo "vidu-s3-director 未就绪，请运行 docker compose -f composes/vidu-s3-director/docker-compose.yml logs。" >&2
    exit 1
  fi
  sleep 1
done
started=false
echo "vidu-s3-director Sidecar 已就绪：http://127.0.0.1:9013/health。"
