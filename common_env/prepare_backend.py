#!/usr/bin/env python3
"""Rebuild the shared backend after safely stopping its dependent local models."""

import argparse
import fcntl
import hashlib
import json
import os
import platform
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.request import getproxies

SCRIPTS = Path(__file__).resolve().parent
PROJECT = SCRIPTS.parent
versions = runpy.run_path(str(SCRIPTS / "check_versions.py"))
backend_config = versions["backend_config"]
expected_versions = versions["expected_versions"]
CACHE = Path.home() / ".local/share/local-model-backend"
SERVICES = {
    "h2o": "com.local.h2o-lightning-vllm",
    "higgs": "com.local.higgs-tts-3-metal",
    "yue2": "com.local.yue2-3b-metal",
    "moss": "com.local.moss-transcribe-diarize-metal",
    "paddleocr": "com.local.paddleocr-vl-metal",
    "qwenimage": "com.local.qwen-image-2.1-turbo-metal",
    "seedvr2": "com.local.seedvr2-metal",
    "wevisone": "com.local.wevisone-vl-4b-metal",
    "minicpm5": "com.local.minicpm5-15b-a2.5b-metal",
    "viduavatar": "com.local.vidu-s3-avatar-mini-metal",
    "viduediting": "com.local.vidu-s3-editing-mini-metal",
}


def inherit_system_proxies():
    """Pass macOS proxy settings to Git/pip/uv without overriding explicit env."""
    proxies = getproxies()
    for scheme in ("http", "https", "no"):
        key = f"{scheme}_proxy"
        if key not in os.environ and key.upper() not in os.environ and proxies.get(scheme):
            os.environ[key] = proxies[scheme]


def run(*command, **kwargs):
    subprocess.run(command, check=True, stdout=sys.stderr, **kwargs)


def remote_refs(repo, pattern):
    return subprocess.check_output(
        ["git", "ls-remote", "https://github.com/" + repo + ".git", pattern],
        text=True,
        timeout=60,
    )


def stable_version(refs):
    versions = [
        match.group(1)
        for line in refs.splitlines()
        if (match := re.search(r"\trefs/tags/v?(\d+\.\d+\.\d+)$", line))
    ]
    if not versions:
        raise ValueError("官方仓库没有可识别的稳定版本标签")
    return max(versions, key=lambda value: tuple(map(int, value.split("."))))


def official_versions():
    latest = {
        name: stable_version(remote_refs(repo, "refs/tags/*"))
        for name, repo in (("vllm", "vllm-project/vllm"), ("vllm-metal", "vllm-project/vllm-metal"))
    }
    refs = remote_refs("vllm-project/vllm-omni", "refs/heads/main").splitlines()
    if len(refs) != 1 or not re.fullmatch(r"[0-9a-f]{40}\trefs/heads/main", refs[0]):
        raise ValueError("无法确定官方 Omni 最新 main commit")
    commit = backend_config()["tool"]["uv"]["sources"]["vllm-omni"]["rev"]
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("pyproject.toml 的 Omni rev 必须为完整 commit")
    return dict(latest, omni_commit=commit, omni_latest_commit=refs[0].split()[0])


def prepare_python():
    """Prepare a uv-owned interpreter before disrupting existing services."""
    if shutil.which("uv") is None:
        raise ValueError("缺少 uv；请先安装 uv，再准备共享后端")
    request = backend_config()["project"]["requires-python"]
    run("uv", "python", "install", request, "--no-bin")
    return Path(subprocess.check_output(
        ["uv", "python", "find", request, "--managed-python", "--no-project"],
        text=True,
    ).strip()).resolve(strict=True)


def fingerprint(latest):
    # Remote release discovery is informational, not part of the installed cohort.
    identity = {"omni_commit": latest["omni_commit"]}
    digest = hashlib.sha256(json.dumps(dict(identity, expected=expected_versions()), sort_keys=True).encode())
    digest.update(Path(__file__).read_bytes())
    for name in (
        "pyproject.toml", "uv.lock", "common_env/check_versions.py",
        "common_env/check_backend.py", "common_env/prepare_native.py",
        "common_env/prepare_optimizations.py",
        "extensions/vllm_metal/patches/vllm-metal-model-optimizers.patch",
        "extensions/vllm_omni_metal/vllm-omni-metal-execution-lifecycle.patch",
    ):
        digest.update((PROJECT / name).read_bytes())
    verifier = runpy.run_path(str(SCRIPTS / "prepare_optimizations.py"))
    for name, value in verifier["extension_sources"]().items():
        digest.update(name.encode() + b"\0" + value.encode() + b"\0")
    return digest.hexdigest()[:16]


def check_build_tools():
    for command in ("git", "xcrun", "rustc", "cargo"):
        if shutil.which(command) is None:
            raise ValueError(f"源码构建缺少工具：{command}")
    run("xcrun", "--find", "metal")
    run("xcrun", "--find", "clang++")
    run("xcrun", "--find", "swiftc")
    sdk = subprocess.check_output(
        ["xcrun", "--sdk", "macosx", "--show-sdk-version"], text=True,
    ).strip()
    if tuple(map(int, sdk.split(".")[:2])) < (26, 2):
        raise ValueError(f"Metal 源码构建需要 macOS SDK 26.2+，当前 {sdk}")


def stop_models():
    # Drain the common entry point before stopping any resident/external service.
    run(sys.executable, "-I", str(PROJECT / "runtime_mgmt" / "lifecycle_control.py"), "stop")
    domain = f"gui/{os.getuid()}"
    for name in reversed(SERVICES):
        print(f"重建后端，先停止依赖模型：{name}", file=sys.stderr)
        run("bash", str(PROJECT / "stop.sh"), name)
    for label in SERVICES.values():
        state = subprocess.run(
            ["launchctl", "print", f"{domain}/{label}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if state.returncode == 0:
            raise ValueError(f"模型任务尚未退出，拒绝删除环境：{label}")


def remove_environments():
    """Delete only fingerprinted environments; never follow cache-directory symlinks."""
    if CACHE.is_symlink() or CACHE.stat().st_uid != os.getuid():
        raise ValueError(f"后端根目录路径或所有权无效：{CACHE}")
    root = CACHE.resolve()
    candidates = []
    for category in ("runtime", "overlays"):
        parent = CACHE / category
        if parent.is_symlink():
            raise ValueError(f"环境父目录不能为符号链接：{parent}")
        if not parent.exists():
            continue
        parents = [parent] if category == "runtime" else list(parent.iterdir())
        for directory in parents:
            if directory.is_symlink() or not directory.is_dir():
                raise ValueError(f"环境父目录无效：{directory}")
            for path in directory.iterdir():
                if not re.fullmatch(r"[0-9a-f]{16,64}", path.name):
                    continue
                if path.is_symlink() or not path.is_dir() or path.stat().st_uid != os.getuid():
                    raise ValueError(f"环境路径或所有权无效，拒绝删除：{path}")
                if not path.resolve().is_relative_to(root):
                    raise ValueError(f"环境路径越界，拒绝删除：{path}")
                candidates.append(path)
    current = CACHE / "current"
    if current.exists() and not current.is_symlink():
        raise ValueError(f"current 不是符号链接，拒绝删除：{current}")
    # A surviving worker must not lose its imported packages underneath it.
    processes = subprocess.check_output(["ps", "-axo", "pid=,command="], text=True)
    if any(str(CACHE / category) + "/" in processes for category in ("runtime", "overlays")):
        raise ValueError("仍有进程引用后端环境，拒绝删除；请检查残留 worker")
    current.unlink(missing_ok=True)
    for path in candidates:
        print(f"删除历史环境：{path}", file=sys.stderr)
        shutil.rmtree(path)


def validate(runtime):
    python = str(runtime / "bin/python")
    run(python, "-I", str(SCRIPTS / "check_versions.py"), "--omni")
    # 两个独立执行器的 pybind 类型不能混合注册；按实际服务边界分别验收。
    run(
        python, "-I", "-c",
        "import torch; import vllm_metal.pytorch_backend._mps_ops; "
        "print('基础 Metal MPS 原生扩展加载通过')",
    )
    run(python, "-I", str(SCRIPTS / "check_backend.py"))
    run(python, "-I", "-m", "pip", "check")


def validate_reused(runtime, key, latest, python):
    """Verify an existing current runtime before reusing it without disruption."""
    if runtime.is_symlink() or not runtime.is_dir():
        raise ValueError("共享环境路径无效")
    if runtime.stat().st_uid != os.getuid():
        raise ValueError("共享环境所有权无效")
    if not runtime.resolve().is_relative_to(CACHE.resolve()):
        raise ValueError("共享环境路径越界")
    ready = runtime / ".ready"
    if not ready.is_file() or ready.read_text().strip() != key:
        raise ValueError("缺少匹配的 .ready 标记")
    metadata_path = runtime / "backend.json"
    if not metadata_path.is_file():
        raise ValueError("缺少 backend.json 元数据")
    metadata = json.loads(metadata_path.read_text())
    if (
        metadata.get("omni_commit") != latest["omni_commit"]
        or metadata.get("expected") != expected_versions()
        or metadata.get("python") != str(python)
    ):
        raise ValueError("backend.json 与当前锁定配置不一致")
    env_python = runtime / "bin/python"
    if not env_python.is_file():
        raise ValueError("缺少共享环境 Python 解释器")
    run(
        str(env_python), "-I", "-c",
        "import sys; from pathlib import Path; "
        "assert Path(sys._base_executable).resolve() == Path(sys.argv[1]), "
        "'共享后端必须使用选定的 uv 托管 Python'",
        str(python),
    )
    run(str(env_python), "-I", str(SCRIPTS / "check_versions.py"), "--omni")
    run(str(env_python), "-I", "-m", "pip", "check")
    if fingerprint(latest) != key:
        raise ValueError("后端配置或校验/构建源码在复核期间变化")


def prepare(rebuild=False):
    if platform.system() != "Darwin" or platform.machine() != "arm64" or int(platform.mac_ver()[0].split(".")[0]) < 15:
        raise ValueError("共享后端需要原生 Apple Silicon macOS 15+")
    inherit_system_proxies()
    CACHE.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (CACHE / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        latest = official_versions()
        runpy.run_path(str(SCRIPTS / "prepare_optimizations.py"))["verify_compatible_sources"]()
        print(
            f"官方版本预检：最新 vLLM {latest['vllm']} / Metal {latest['vllm-metal']}，"
            f"Omni main {latest['omni_latest_commit']}；"
            f"使用项目锁定版本 {expected_versions()}，Omni commit {latest['omni_commit']}；"
            "上游发布信息仅供提示，不自动升级或阻止锁定版本启动；"
            "Omni/Omni Metal 使用配套开发版，不冒充稳定发布",
            file=sys.stderr,
        )
        python = prepare_python()
        run("uv", "lock", "--check", "--project", str(PROJECT), "--python", str(python))
        key = fingerprint(latest)
        runtime = CACHE / "runtime" / key
        ready = runtime / ".ready"
        current = CACHE / "current"
        if not rebuild and current.is_symlink():
            try:
                if current.resolve(strict=True) == runtime.resolve():
                    validate_reused(runtime, key, latest, python)
                    print(
                        f"复用已验证共享后端：{runtime}（指纹未变，保留运行中服务与已有模型私有环境；强制重建请加 --rebuild）",
                        file=sys.stderr,
                    )
                    return runtime
            except (ValueError, OSError, json.JSONDecodeError, subprocess.SubprocessError) as error:
                print(
                    f"现有共享后端未通过完整性复核（{error}），执行安全重建……",
                    file=sys.stderr,
                )
        check_build_tools()
        stop_models()
        remove_environments()
        runtime.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        print(f"从空目录重建兼容后端：{runtime}（不修改 Homebrew 或其他环境）", file=sys.stderr)
        run(
            "uv", "sync", "--locked", "--no-dev", "--no-editable",
            "--project", str(PROJECT), "--python", str(python),
            env=dict(os.environ, UV_PROJECT_ENVIRONMENT=str(runtime), UV_CONCURRENT_BUILDS="1",
                     UV_MANAGED_PYTHON="1", UV_NO_MANAGED_PYTHON="0"),
        )
        run(
            str(runtime / "bin/python"), "-I", "-c",
            "import sys; from pathlib import Path; "
            "assert Path(sys._base_executable).resolve() == Path(sys.argv[1]), "
            "'共享后端必须使用选定的 uv 托管 Python'",
            str(python),
        )
        run(str(runtime / "bin/python"), "-I", str(SCRIPTS / "prepare_optimizations.py"))
        run(str(runtime / "bin/python"), "-I", str(SCRIPTS / "prepare_native.py"))
        run(str(runtime / "bin/python"), "-I", "-m", "vllm_omni_metal.ops.mps_attention")
        run(str(runtime / "bin/python"), "-I", "-m", "vllm_omni_metal.ops.aot_kernels", "--diffusion", "--quantized")
        run(str(runtime / "bin/python"), "-I", "-m", "vllm_omni_metal.ane.build", "--bridge")
        validate(runtime)
        if fingerprint(latest) != key:
            raise ValueError("后端配置或校验/构建源码在准备期间变化；未激活该环境，请重试")
        (runtime / "backend.json").write_text(
            json.dumps(dict(latest, expected=expected_versions(), python=str(python)), indent=2) + "\n"
        )
        ready.write_text(key)
        temporary = CACHE / f".current-{os.getpid()}"
        try:
            temporary.symlink_to(runtime, target_is_directory=True)
            os.replace(temporary, current)
        finally:
            temporary.unlink(missing_ok=True)
        return runtime


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="强制安全停服、清理历史共享与私有环境并从空目录重建共享后端",
    )
    args = parser.parse_args()
    try:
        print(prepare(rebuild=args.rebuild))
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print(f"后端预检/升级失败，不启动模型：{error}", file=sys.stderr)
        sys.exit(1)
