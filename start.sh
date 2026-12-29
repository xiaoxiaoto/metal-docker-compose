#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

rebuild=false
raw_targets=()
for arg in "$@"; do
  case "$arg" in
    -h|--help)
      echo "用法：./start.sh [--rebuild] [gateway|lifecycle|dynamic|h2o|higgs|yue2|moss|paddleocr|qwenimage|seedvr2|wevisone|minicpm5|viduavatar|viduediting|vidudirector|higgspodcast|yue2gate|seedvr2gate|qwenimagegate|mossgate|paddleocrgate|wevisonegate|minicpm5gate|h2ogate|all]..."
      echo "默认 gateway；共享后端指纹未变时默认复用已验证环境并保留已有模型私有环境；加 --rebuild 强制安全停服重建；dynamic 准备全部 11 个动态模型。模式见 runtime_mgmt/model-lifecycle.json。"
      exit 0 ;;
    --rebuild)
      rebuild=true ;;
    gateway|lifecycle|dynamic|h2o|higgs|yue2|moss|paddleocr|qwenimage|seedvr2|wevisone|minicpm5|viduavatar|viduediting|vidudirector|higgspodcast|yue2gate|seedvr2gate|qwenimagegate|mossgate|paddleocrgate|wevisonegate|minicpm5gate|h2ogate|all)
      raw_targets+=("$arg") ;;
    *)
      echo "未知参数或服务：${arg}；运行 ./start.sh --help 查看用法。" >&2
      exit 1 ;;
  esac
done

if [ "${#raw_targets[@]}" -eq 0 ]; then
  raw_targets=(gateway)
fi

targets=()
has_target() {
  local needle="$1" item
  for item in "${targets[@]+"${targets[@]}"}"; do
    [ "$item" = "$needle" ] && return 0
  done
  return 1
}
for t in "${raw_targets[@]}"; do
  if ! has_target "$t"; then
    targets+=("$t")
  fi
done

# H2O 由用户手动下载；缺少新版发布时不触发共享后端升级或启动其他服务。
if has_target h2o || has_target dynamic || has_target all; then
  python3 ./composes/h2o-lightning-4b/prepare.py --check-model >/dev/null
fi
commands=(docker curl launchctl python3)
for command in "${commands[@]}"; do
  command -v "$command" >/dev/null || { echo "缺少命令：$command" >&2; exit 1; }
done
docker info >/dev/null
docker compose config --quiet
docker compose -f ./composes/vidu-s3-director/docker-compose.yml config --quiet
python3 -I ./runtime_mgmt/lifecycle_control.py validate

# Fingerprint-matched verified runtimes are reused by default to preserve other models' overlays;
# pass --rebuild (or update pinned backend sources) to safely drain, clean, and rebuild from scratch.
backend_args=()
if [ "$rebuild" = true ]; then
  backend_args=(--rebuild)
fi
backend="$(python3 -I ./common_env/prepare_backend.py "${backend_args[@]+"${backend_args[@]}"}")"
export VLLM_BACKEND_PYTHON="$backend/bin/python"
python3 -I ./runtime_mgmt/lifecycle_control.py start
if [ "${#targets[@]}" -eq 1 ] && [ "${targets[0]}" = lifecycle ]; then
  python3 -I ./runtime_mgmt/lifecycle_control.py status
  exit 0
fi
if has_target vidudirector; then
  ./composes/vidu-s3-director/start.sh --build
elif [ "$rebuild" = true ] || has_target viduavatar || has_target viduediting || has_target dynamic || has_target all || \
    ! docker image inspect local/vidu-s3-director:local >/dev/null 2>&1; then
  docker compose -f ./composes/vidu-s3-director/docker-compose.yml build
fi
if has_target higgspodcast; then
  ./composes/higgs-tts-3-podcast/start.sh --build
elif [ "$rebuild" = true ] || has_target higgs || has_target dynamic || has_target all; then
  ./composes/higgs-tts-3-podcast/start.sh --prepare-only
fi
if has_target yue2gate; then
  ./composes/yue2-3b-gate/start.sh --build
elif [ "$rebuild" = true ] || has_target yue2 || has_target dynamic || has_target all; then
  ./composes/yue2-3b-gate/start.sh --prepare-only
fi
if has_target seedvr2gate; then
  ./composes/seedvr2-gate/start.sh --build
elif [ "$rebuild" = true ] || has_target seedvr2 || has_target dynamic || has_target all; then
  ./composes/seedvr2-gate/start.sh --prepare-only
fi
if has_target qwenimagegate; then
  ./composes/qwen-image-2.1-turbo-gate/start.sh --build
elif [ "$rebuild" = true ] || has_target qwenimage || has_target dynamic || has_target all; then
  ./composes/qwen-image-2.1-turbo-gate/start.sh --prepare-only
fi
if has_target mossgate; then
  ./composes/moss-transcribe-diarize-gate/start.sh --build
elif [ "$rebuild" = true ] || has_target moss || has_target dynamic || has_target all; then
  ./composes/moss-transcribe-diarize-gate/start.sh --prepare-only
fi
if has_target paddleocrgate; then
  ./composes/paddleocr-vl-gate/start.sh --build
elif [ "$rebuild" = true ] || has_target paddleocr || has_target dynamic || has_target all; then
  ./composes/paddleocr-vl-gate/start.sh --prepare-only
fi
if has_target wevisonegate; then
  ./composes/wevisone-vl-4b-gate/start.sh --build
elif [ "$rebuild" = true ] || has_target wevisone || has_target dynamic || has_target all; then
  ./composes/wevisone-vl-4b-gate/start.sh --prepare-only
fi
if has_target minicpm5gate; then
  ./composes/minicpm5-15b-a2.5b-gate/start.sh --build
elif [ "$rebuild" = true ] || has_target minicpm5 || has_target dynamic || has_target all; then
  ./composes/minicpm5-15b-a2.5b-gate/start.sh --prepare-only
fi
if has_target h2ogate; then
  ./composes/h2o-lightning-4b-gate/start.sh --build
elif [ "$rebuild" = true ] || has_target h2o || has_target dynamic || has_target all; then
  ./composes/h2o-lightning-4b-gate/start.sh --prepare-only
fi
only_sidecars=true
for t in "${targets[@]}"; do
  case "$t" in
    vidudirector|higgspodcast|yue2gate|seedvr2gate|qwenimagegate|mossgate|paddleocrgate|wevisonegate|minicpm5gate|h2ogate) ;;
    *) only_sidecars=false; break ;;
  esac
done
if [ "$only_sidecars" = true ]; then
  exit 0
fi
if [ "$rebuild" = true ] || has_target gateway || has_target wevisone || has_target minicpm5 || has_target viduavatar || has_target viduediting || has_target all || \
    [ -z "$(docker compose ps --status running --quiet gateway)" ] || \
    ! curl --connect-timeout 1 --max-time 2 -fsS http://127.0.0.1/health >/dev/null; then
  docker compose build
  docker compose run --rm --no-deps gateway nginx -t
  docker compose up -d
  deadline=$((SECONDS + 30))
  until curl --connect-timeout 1 --max-time 2 -fsS http://127.0.0.1/health >/dev/null; do
    if [ "$SECONDS" -ge "$deadline" ]; then
      echo "总代理未就绪，请运行 docker compose logs gateway。" >&2
      exit 1
    fi
    sleep 1
  done
fi
echo "总代理已启动：http://127.0.0.1/v1/。"

models=()
dynamic_models=()
start_model() {
  local name="$1" directory label model port plist
  case "$name" in
    h2o)
      directory=h2o-lightning-4b; label=com.local.h2o-lightning-vllm
      model=h2o-lightning-4b; port=9001 ;;
    higgs)
      directory=higgs-tts-3; label=com.local.higgs-tts-3-metal
      model=higgs-audio-v3-tts-4b; port=9003 ;;
    yue2)
      directory=yue2-3b; label=com.local.yue2-3b-metal
      model=yue2-3b; port=9004 ;;
    moss)
      directory=moss-transcribe-diarize; label=com.local.moss-transcribe-diarize-metal
      model=moss-transcribe-diarize; port=9005 ;;
    paddleocr)
      directory=paddleocr-vl; label=com.local.paddleocr-vl-metal
      model=paddleocr-vl-1.8; port=9006 ;;
    qwenimage)
      directory=qwen-image-2.1-turbo; label=com.local.qwen-image-2.1-turbo-metal
      model=qwen-image-2.1-turbo; port=9007 ;;
    seedvr2)
      directory=seedvr2; label=com.local.seedvr2-metal
      model=seedvr2; port=9008 ;;
    wevisone)
      directory=wevisone-vl-4b; label=com.local.wevisone-vl-4b-metal
      model=wevisone-vl-4b; port=9009 ;;
    minicpm5)
      directory=minicpm5-15b-a2.5b; label=com.local.minicpm5-15b-a2.5b-metal
      model=minicpm5-15b-a2.5b; port=9010 ;;
    viduavatar)
      directory=vidu-s3-avatar-mini; label=com.local.vidu-s3-avatar-mini-metal
      model=vidu-s3-avatar-mini; port=9011 ;;
    viduediting)
      directory=vidu-s3-editing-mini; label=com.local.vidu-s3-editing-mini-metal
      model=vidu-s3-editing-mini; port=9012 ;;
  esac
  local deployment="composes/$directory"
  if [ "$name" = h2o ]; then
    plist="$HOME/Library/Application Support/h2o-lightning-shim/$label.plist"
  else
    plist="$HOME/Library/Application Support/$directory/$label.plist"
  fi
  if [ "$(python3 -I ./runtime_mgmt/lifecycle_control.py mode "$model")" = dynamic ]; then
    if launchctl print "gui/$(id -u)/$label" >/dev/null 2>&1; then
      if ! curl --connect-timeout 1 --max-time 5 -fsS "http://127.0.0.1:$port/health" >/dev/null; then
        echo "$name 任务已注册但尚未就绪；请检查日志，必要时先运行 ./stop.sh $name。" >&2
        return 1
      fi
      python3 -I ./runtime_mgmt/lifecycle_control.py check-dynamic "$model"
      if [ "$name" = h2o ] || [ "$name" = minicpm5 ]; then
        python3 -I ./common_env/check_versions.py --plist "$plist"
      else
        python3 -I ./common_env/check_versions.py --omni --plist "$plist"
      fi
      dynamic_models+=("$model")
      echo "$name 已处于运行状态且与当前后端一致，跳过重准备（不中断在途请求）。"
      return
    fi
    echo "$name 准备模型私有环境和启动配置；完成后保持冷状态。"
    "./$deployment/start.sh" --prepare-only
    python3 -I ./runtime_mgmt/lifecycle_control.py check-dynamic "$model"
    dynamic_models+=("$model")
    echo "$name 已配置 dynamic；首次推理加载，模型列表查询不唤醒。"
    return
  fi
  if [ "$name" != h2o ] && launchctl print "gui/$(id -u)/$label" >/dev/null 2>&1; then
    if ! curl --connect-timeout 1 --max-time 5 -fsS "http://127.0.0.1:$port/health" >/dev/null; then
      echo "$name 任务已注册但尚未就绪；请检查日志，必要时先运行 ./$deployment/stop.sh。" >&2
      return 1
    fi
    python3 -I ./common_env/check_versions.py --omni --plist "$plist"
    echo "$name 已运行，跳过重复加载。"
  else
    echo "启动 ${name}……"
    "./$deployment/start.sh"
  fi
  if [ "$name" = h2o ]; then
    if ! curl --connect-timeout 1 --max-time 5 --retry 5 --retry-all-errors --retry-connrefused --retry-delay 1 \
        -fsS --get http://127.0.0.1:9002/v1/models --data-urlencode "model=$model" | \
        python3 -c 'import json,sys; assert any(m.get("id")==sys.argv[1] for m in json.load(sys.stdin).get("data",[])), "H2O shim 模型名称不一致"' "$model"; then
      echo "H2O vLLM 已就绪，但 shim 尚未就绪或模型名称不一致；请检查 H2O Compose。" >&2
      return 1
    fi
  fi
  models+=("$model")
  echo "$name 后端已就绪，等待最终统一入口校验。"
}

ordered_models=()
add_model() {
  local needle="$1" item
  for item in "${ordered_models[@]+"${ordered_models[@]}"}"; do
    [ "$item" = "$needle" ] && return 0
  done
  ordered_models+=("$needle")
}

for target in "${targets[@]}"; do
  case "$target" in
    all)
      echo "按 runtime_mgmt/model-lifecycle.json 依次部署目标：resident 加载，dynamic 准备私有环境与配置；任一步失败停止后续目标。"
      for service in h2o higgs yue2 moss paddleocr qwenimage seedvr2 wevisone minicpm5 viduavatar viduediting; do
        add_model "$service"
      done ;;
    dynamic)
      echo "按顺序准备全部 11 个 dynamic 模型；任一步失败停止后续目标。"
      for service in h2o higgs yue2 moss paddleocr qwenimage seedvr2 wevisone minicpm5 viduavatar viduediting; do
        add_model "$service"
      done ;;
    gateway|lifecycle|vidudirector|higgspodcast|yue2gate|seedvr2gate|qwenimagegate|mossgate|paddleocrgate|wevisonegate|minicpm5gate|h2ogate) ;;
    *) add_model "$target" ;;
  esac
done

for service in "${ordered_models[@]+"${ordered_models[@]}"}"; do
  start_model "$service"
done

if [ "${#models[@]}" -gt 0 ]; then
  if ! curl --connect-timeout 2 --max-time 10 -fsS http://127.0.0.1/v1/models | python3 -c '
import json, sys
result = json.load(sys.stdin)
if not isinstance(result, dict) or result.get("object") != "list" or not isinstance(result.get("data"), list):
    sys.exit("统一入口未返回 OpenAI 模型列表")
available = {model["id"] for model in result["data"] if model.get("object") == "model"}
missing = set(sys.argv[1:]) - available
if missing:
    sys.exit("指定模型未就绪：" + ", ".join(sorted(missing)))
' "${models[@]}"; then
    echo "最终统一入口校验失败；请检查指定模型及代理配置。" >&2
    exit 1
  fi
  echo "统一入口校验通过：${models[*]}。"
fi
if [ "${#dynamic_models[@]}" -gt 0 ]; then
  python3 -I ./runtime_mgmt/lifecycle_control.py status
  echo "动态目标已登记：${dynamic_models[*]}；未以模型列表冒充冷启动/推理验收。"
fi
