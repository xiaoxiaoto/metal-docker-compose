#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

raw_targets=()
for arg in "$@"; do
  case "$arg" in
    -h|--help)
      echo "用法：./stop.sh [gateway|lifecycle|dynamic|h2o|higgs|yue2|moss|paddleocr|qwenimage|seedvr2|wevisone|minicpm5|viduavatar|viduediting|vidudirector|all]...（默认 gateway；dynamic 反向停止全部 11 个动态模型；lifecycle 拒绝中断在途请求）"
      exit 0 ;;
    gateway|lifecycle|dynamic|h2o|higgs|yue2|moss|paddleocr|qwenimage|seedvr2|wevisone|minicpm5|viduavatar|viduediting|vidudirector|all)
      raw_targets+=("$arg") ;;
    *)
      echo "未知服务：${arg}；运行 ./stop.sh --help 查看目标。" >&2
      exit 1 ;;
  esac
done

if [ "${#raw_targets[@]}" -eq 0 ]; then
  raw_targets=(gateway)
fi

stop_service() {
  if [ "$1" != gateway ] && [ "$1" != vidudirector ]; then
    command -v launchctl >/dev/null || { echo "缺少命令：launchctl" >&2; return 1; }
  fi
  case "$1" in
    gateway|lifecycle|vidudirector) ;;
    *)
      if python3 -I ./runtime_mgmt/lifecycle_control.py unload "$1"; then
        return 0
      else
        result=$?
        if [ "$result" -ne 3 ]; then return "$result"; fi
      fi ;;
  esac
  case "$1" in
    gateway) docker compose down ;;
    vidudirector) ./composes/vidu-s3-director/stop.sh ;;
    lifecycle) python3 -I ./runtime_mgmt/lifecycle_control.py stop ;;
    h2o) ./composes/h2o-lightning-4b/stop.sh ;;
    higgs) ./composes/higgs-tts-3/stop.sh ;;
    yue2) ./composes/yue2-3b/stop.sh ;;
    moss) ./composes/moss-transcribe-diarize/stop.sh ;;
    paddleocr) ./composes/paddleocr-vl/stop.sh ;;
    qwenimage) ./composes/qwen-image-2.1-turbo/stop.sh ;;
    seedvr2) ./composes/seedvr2/stop.sh ;;
    wevisone) ./composes/wevisone-vl-4b/stop.sh ;;
    minicpm5) ./composes/minicpm5-15b-a2.5b/stop.sh ;;
    viduavatar) ./composes/vidu-s3-avatar-mini/stop.sh ;;
    viduediting) ./composes/vidu-s3-editing-mini/stop.sh ;;
  esac
}

services=()
add_service() {
  local needle="$1" item
  for item in "${services[@]+"${services[@]}"}"; do
    [ "$item" = "$needle" ] && return 0
  done
  services+=("$needle")
}

for target in "${raw_targets[@]}"; do
  case "$target" in
    all)
      # Close the entry point first, then unload models in reverse startup order.
      for service in gateway vidudirector lifecycle viduediting viduavatar minicpm5 wevisone seedvr2 qwenimage paddleocr moss yue2 higgs h2o; do
        add_service "$service"
      done ;;
    dynamic)
      for service in viduediting viduavatar minicpm5 wevisone seedvr2 qwenimage paddleocr moss yue2 higgs h2o; do
        add_service "$service"
      done ;;
    *) add_service "$target" ;;
  esac
done

status=0
for service in "${services[@]+"${services[@]}"}"; do
  if stop_service "$service"; then
    echo "$service 已停止。"
  else
    echo "$service 停止失败；请检查日志并重试。" >&2
    if [ "$service" = lifecycle ]; then
      echo "生命周期管理器未安全退出；不继续停止模型，避免中断在途请求。" >&2
      exit 1
    fi
    status=1
  fi
done
exit "$status"
