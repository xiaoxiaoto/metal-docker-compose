#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

for arg in "$@"; do
  case "$arg" in
    -h|--help)
      echo "用法：$0"
      echo "启动 Vidu-S3 Director 透明提示词增强 Sidecar（Docker Compose，监听 127.0.0.1:9013）。"
      echo "可选环境变量：VIDU_DIRECTOR_API_BASE、VIDU_DIRECTOR_API_KEY、VIDU_DIRECTOR_MODEL、VIDU_DIRECTOR_LOCAL_MODEL（默认 minicpm5-15b-a2.5b）。"
      exit 0 ;;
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

docker compose build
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
