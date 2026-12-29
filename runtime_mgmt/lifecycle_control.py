# SPDX-License-Identifier: Apache-2.0
"""Install the generic lifecycle proxy as a local launchctl service; never reload implicitly."""

import argparse
import hashlib
import http.client
import json
import os
import plistlib
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

LABEL = "com.local.model-lifecycle"
AUTOSTART_LABEL = "com.local.model-lifecycle-boot"
PORT = 9000
SOURCE = Path(__file__).resolve().parent
RUNTIME = Path.home() / "Library/Application Support/model-lifecycle"
AUTOSTART_PLIST = Path.home() / "Library/LaunchAgents" / f"{AUTOSTART_LABEL}.plist"
DOMAIN = f"gui/{os.getuid()}"
TARGETS = {
    "h2o": "h2o-lightning-4b",
    "higgs": "higgs-audio-v3-tts-4b",
    "yue2": "yue2-3b",
    "moss": "moss-transcribe-diarize",
    "paddleocr": "paddleocr-vl-1.8",
    "qwenimage": "qwen-image-2.1-turbo",
    "seedvr2": "seedvr2",
    "wevisone": "wevisone-vl-4b",
    "minicpm5": "minicpm5-15b-a2.5b",
    "viduavatar": "vidu-s3-avatar-mini",
    "viduediting": "vidu-s3-editing-mini",
}
SERVICE = f"{DOMAIN}/{LABEL}"


def run(*args, check=True):
    return subprocess.run(
        args, check=check, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60
    )


def status():
    connection = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3)
    try:
        connection.request("GET", "/_lifecycle/status")
        response = connection.getresponse()
        value = json.loads(response.read(1024 * 1024))
        if response.status != 200 or value.get("object") != "model_lifecycle":
            raise ValueError("9000 端口不是预期生命周期管理器")
        return value
    finally:
        connection.close()


def registered():
    return run("launchctl", "print", SERVICE, check=False).returncode == 0


def fingerprint():
    digest = hashlib.sha256()
    for name in (
        "model_lifecycle.py",
        "lifecycle_launch.py",
        "lifecycle_control.py",
        "model-lifecycle.json",
    ):
        digest.update(name.encode())
        digest.update((SOURCE / name).read_bytes())
    digest.update(sys.executable.encode())
    return digest.hexdigest()


def configuration():
    # -I entry points do not import from cwd; only this explicit trusted source directory.
    sys.path.insert(0, str(SOURCE))
    from model_lifecycle import load_config

    return load_config(SOURCE / "model-lifecycle.json")


def mode(model):
    services = configuration()["services"]
    if model == "all":
        return (
            "resident"
            if any(item["mode"] == "resident" for item in services.values())
            else "dynamic"
        )
    model = TARGETS.get(model, model)
    if model not in services:
        raise ValueError(f"未配置模型：{model}")
    return services[model]["mode"]


def check_dynamic(model):
    model = TARGETS.get(model, model)
    item = configuration()["services"][model]
    if item["mode"] != "dynamic":
        raise ValueError(f"{model} 不是 dynamic 模式")
    # This is a deployment-specific preflight, not part of the generic proxy contract.
    command = item["start_command"]
    if len(command) < 5 or command[1:3] != ["lifecycle_launch.py", "start"]:
        raise ValueError("此部署的 dynamic 启动命令必须使用 lifecycle_launch.py")
    path = Path(command[3]).expanduser()
    if not path.is_file():
        raise ValueError(f"{model} 尚未准备：先按模型 README 完成一次显式部署；缺少 {path}")
    run(sys.executable, "-I", str(SOURCE / "lifecycle_launch.py"), "check", str(path), command[4])


def start():
    services = configuration()["services"]
    identity = fingerprint()
    marker = RUNTIME / "fingerprint"
    if registered():
        if not marker.is_file() or marker.read_text().strip() != identity:
            raise ValueError(
                "生命周期配置或代码已变化；先确认无在途请求，再 ./stop.sh lifecycle，"
                "然后 ./start.sh gateway；不会隐式重启"
            )
        status()
        print("生命周期管理器已运行；保留原模式与在途请求。")
        return
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", PORT)) == 0:
            raise ValueError("9000 端口已占用；不停止其他进程")
    RUNTIME.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(RUNTIME, 0o700)
    for name in ("model_lifecycle.py", "lifecycle_launch.py", "model-lifecycle.json"):
        shutil.copyfile(SOURCE / name, RUNTIME / name)
        os.chmod(RUNTIME / name, 0o600)
    logs = Path.home() / "Library/Logs"
    logs.mkdir(parents=True, exist_ok=True)
    config = {
        "Label": LABEL,
        "ProgramArguments": [
            sys.executable,
            "-I",
            str(RUNTIME / "model_lifecycle.py"),
            "--config",
            str(RUNTIME / "model-lifecycle.json"),
            "--port",
            str(PORT),
        ],
        "WorkingDirectory": str(RUNTIME),
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": 5,
        "ExitTimeOut": len(services) * 60 + 150,
        "AbandonProcessGroup": False,
        "EnvironmentVariables": {
            "PATH": f"{Path(sys.executable).parent}:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
            "PYTHONUNBUFFERED": "1",
        },
        "StandardOutPath": str(logs / "model-lifecycle.log"),
        "StandardErrorPath": str(logs / "model-lifecycle.error.log"),
    }
    plist = RUNTIME / f"{LABEL}.plist"
    with tempfile.NamedTemporaryFile(dir=RUNTIME, delete=False) as file:
        temporary = Path(file.name)
        plistlib.dump(config, file)
    try:
        os.replace(temporary, plist)
    finally:
        temporary.unlink(missing_ok=True)
    run("launchctl", "bootstrap", DOMAIN, str(plist))
    try:
        deadline = time.monotonic() + 20
        while True:
            try:
                status()
                break
            except (OSError, ValueError, http.client.HTTPException):
                if time.monotonic() >= deadline:
                    raise ValueError(
                        "生命周期管理器未就绪；检查 ~/Library/Logs/model-lifecycle.error.log"
                    ) from None
                time.sleep(0.25)
        marker.write_text(identity + "\n")
    except BaseException:
        run("launchctl", "bootout", SERVICE, check=False)
        raise
    print(f"生命周期管理器已启动：127.0.0.1:{PORT}；未加载任何模型。")


def stop():
    if not registered():
        print("生命周期管理器未运行。")
        return
    value = status()
    connection = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3)
    try:
        # Atomic admission barrier: a status-then-signal check can miss a new request.
        connection.request("POST", "/_lifecycle/drain", body=b"")
        response = connection.getresponse()
        response.read(1024 * 1024)
        if response.status != 200:
            raise ValueError("仍有在途/加载中请求，拒绝停止；等待请求结束后重试")
    finally:
        connection.close()
    shutdown_timeout = len(value["services"]) * 60 + 150
    subprocess.run(
        ["launchctl", "bootout", SERVICE],
        check=True,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=shutdown_timeout,
    )
    deadline = time.monotonic() + shutdown_timeout
    while registered():
        if time.monotonic() >= deadline:
            raise ValueError("生命周期管理器尚未退出，请检查日志")
        time.sleep(0.25)
    print("生命周期管理器已停止；未接管的模型不受影响。")


def unload(model):
    model = TARGETS.get(model, model)
    if mode(model) != "dynamic" or not registered():
        return False
    connection = http.client.HTTPConnection("127.0.0.1", PORT, timeout=65)
    try:
        connection.request(
            "POST", "/_lifecycle/unload", body=b"", headers={"X-Model-Lifecycle-Service": model}
        )
        response = connection.getresponse()
        value = json.loads(response.read(1024 * 1024))
        if response.status != 200 or value.get("object") != "model_lifecycle":
            raise ValueError("动态模型仍有在途请求或停止失败；不绕过管理器直接停止")
        return value["handled"]
    finally:
        connection.close()


def rotate_logs():
    config = configuration()
    rotation = config.get("log_rotation")
    if not rotation:
        return {"object": "log_rotation", "rotated": [], "checked": 0, "total_bytes_before": 0, "total_bytes_after": 0}
    sys.path.insert(0, str(SOURCE))
    from model_lifecycle import rotate_log_file

    rotated = []
    before = 0
    after = 0
    for item in rotation["files"]:
        path = Path(os.path.abspath(Path(item).expanduser()))
        if path.is_file() and not path.is_symlink():
            before += path.stat().st_size
        if rotate_log_file(item, rotation["max_bytes"], rotation["backups"]):
            rotated.append(item)
        if path.is_file() and not path.is_symlink():
            after += path.stat().st_size
    return {
        "object": "log_rotation",
        "rotated": rotated,
        "checked": len(rotation["files"]),
        "max_bytes": rotation["max_bytes"],
        "backups": rotation["backups"],
        "total_bytes_before": before,
        "total_bytes_after": after,
    }


def _probe_gateway():
    connection = http.client.HTTPConnection("127.0.0.1", 80, timeout=3)
    try:
        connection.request("GET", "/health")
        response = connection.getresponse()
        body = response.read(64 * 1024)
        payload = json.loads(body) if response.status == 200 else None
        ok = response.status == 200 and isinstance(payload, dict) and payload.get("status") == "ok"
        return {"ok": ok, "status_code": response.status}
    except (OSError, ValueError, http.client.HTTPException) as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        connection.close()


def _vm_stat_metrics():
    if sys.platform != "darwin":
        return {}
    proc = subprocess.run(
        ["/usr/bin/vm_stat"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
        env={**os.environ, "LC_ALL": "C", "LANG": "C"},
    )
    if proc.returncode != 0:
        return {}
    page_match = re.search(r"page size of (\d+) bytes", proc.stdout)
    page_size = int(page_match.group(1)) if page_match else 16384
    counts = {}
    for line in proc.stdout.splitlines():
        if ":" not in line:
            continue
        key, raw = line.split(":", 1)
        val = raw.strip().rstrip(".")
        if val.isdigit():
            counts[key.strip()] = int(val)
    metrics = {}
    for src, dst in (
        ("Pages active", "memory_active_gib"),
        ("Pages wired down", "memory_wired_gib"),
        ("Pages occupied by compressor", "memory_compressed_gib"),
    ):
        if src in counts:
            metrics[dst] = round(counts[src] * page_size / 1024**3, 2)
    for src, dst in (("Swapouts", "vm_swapouts"), ("Pageouts", "vm_pageouts")):
        if src in counts:
            metrics[dst] = counts[src]
    return metrics


def _running_model_processes():
    if sys.platform != "darwin":
        return []
    listed = run("launchctl", "list", check=False)
    if listed.returncode != 0:
        return []
    pid_to_label = {}
    for line in listed.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and parts[0].isdigit() and parts[2].startswith("com.local."):
            pid_to_label[int(parts[0])] = parts[2]
    if not pid_to_label:
        return []
    ps = subprocess.run(
        ["/bin/ps", "-o", "pid=,rss=,etime=", "-p", ",".join(str(p) for p in sorted(pid_to_label))],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if ps.returncode != 0:
        return []
    workers = []
    for line in ps.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0].isdigit() and parts[1].isdigit():
            pid = int(parts[0])
            rss_kib = int(parts[1])
            workers.append(
                {
                    "label": pid_to_label.get(pid, "unknown"),
                    "pid": pid,
                    "rss_mib": round(rss_kib / 1024.0, 2),
                    "uptime": parts[2],
                }
            )
    workers.sort(key=lambda item: item["label"])
    return workers


def _system_resources():
    result = {}
    try:
        disk = shutil.disk_usage(Path.home() / "Library/Application Support")
        result["disk_free_gib"] = round(disk.free / 1024**3, 2)
    except OSError as exc:
        result["disk_error"] = str(exc)
    if sys.platform == "darwin":
        try:
            mem = run("/usr/sbin/sysctl", "-n", "hw.memsize")
            total = int(mem.stdout.strip())
            result["memory_total_gib"] = round(total / 1024**3, 2)
            pressure = subprocess.run(
                ["/usr/bin/memory_pressure", "-Q"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
                env={**os.environ, "LC_ALL": "C", "LANG": "C"},
            )
            match = re.search(r"System-wide memory free percentage:\s*(\d+)%", pressure.stdout)
            if pressure.returncode == 0 and match:
                pct = int(match.group(1))
                result["memory_free_pct"] = pct
                result["memory_available_estimate_gib"] = round((total * pct / 100) / 1024**3, 2)
            result.update(_vm_stat_metrics())
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            result["memory_error"] = str(exc)
    return result


def doctor():
    config = configuration()
    issues = []
    gateway = _probe_gateway()
    if not gateway.get("ok"):
        issues.append("总代理 http://127.0.0.1/health 不可用")

    lifecycle_info = {
        "registered": registered(),
        "fingerprint_current": False,
        "pinned_services": [],
        "error_services": {},
    }
    marker = RUNTIME / "fingerprint"
    current_fp = fingerprint()
    if marker.is_file():
        lifecycle_info["fingerprint_current"] = marker.read_text().strip() == current_fp
    if lifecycle_info["registered"]:
        try:
            state = status()
            lifecycle_info["reachable"] = True
            for name, svc in state.get("services", {}).items():
                if svc.get("pinned"):
                    lifecycle_info["pinned_services"].append(name)
                if svc.get("last_error"):
                    lifecycle_info["error_services"][name] = svc["last_error"]
            if lifecycle_info["pinned_services"]:
                issues.append(f"存在 pinned 服务需要人工确认：{lifecycle_info['pinned_services']}")
            if not lifecycle_info["fingerprint_current"]:
                issues.append("生命周期源码或配置已更新，当前运行实例待排空后重载")
        except (OSError, ValueError, http.client.HTTPException) as exc:
            lifecycle_info["reachable"] = False
            lifecycle_info["error"] = str(exc)
            issues.append("生命周期管理器已注册但端口 9000 不可达")
    else:
        lifecycle_info["reachable"] = False
        issues.append("生命周期管理器未运行")

    dynamic_plists = {}
    for name, item in config["services"].items():
        if item["mode"] != "dynamic":
            continue
        try:
            check_dynamic(name)
            dynamic_plists[name] = "ok"
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            dynamic_plists[name] = str(exc)
            issues.append(f"动态模型 {name} plist 检查失败")

    rotation = config.get("log_rotation") or {}
    max_bytes = rotation.get("max_bytes", 20 * 1024 * 1024)
    log_total = 0
    oversized = []
    for item in rotation.get("files", []):
        path = Path(os.path.abspath(Path(item).expanduser()))
        if path.is_file() and not path.is_symlink():
            size = path.stat().st_size
            log_total += size
            if size >= max_bytes:
                oversized.append({"file": item, "size_mib": round(size / 1024**2, 2)})
    if oversized:
        issues.append(f"存在超过轮转阈值的日志文件（{len(oversized)} 个），可运行 rotate-logs")

    resources = _system_resources()
    workers = _running_model_processes()
    if resources.get("disk_free_gib", 999) < 2.0:
        issues.append("Application Support 所在磁盘剩余空间不足 2 GiB")
    if resources.get("memory_free_pct", 100) < 15:
        issues.append(
            f"系统可用内存比例偏低（{resources['memory_free_pct']}%），注意统一内存压力与带宽争抢"
        )
    if (
        resources.get("memory_total_gib", 0) > 0
        and resources.get("memory_compressed_gib", 0)
        > resources["memory_total_gib"] * 0.25
    ):
        issues.append(
            f"系统压缩内存占比超过 25%（{resources['memory_compressed_gib']} GiB），存在内存压力/碎片风险"
        )

    return {
        "object": "model_lifecycle_doctor",
        "ok": not issues,
        "issues": issues,
        "gateway": gateway,
        "lifecycle": lifecycle_info,
        "dynamic_plists": dynamic_plists,
        "workers": workers,
        "system": resources,
        "logs": {
            "total_mib": round(log_total / 1024**2, 2),
            "max_file_mib": round(max_bytes / 1024**2, 2),
            "oversized": oversized,
        },
        "autostart_installed": AUTOSTART_PLIST.is_file() and not AUTOSTART_PLIST.is_symlink(),
    }


def roofline():
    """Run a bounded, read-only Metal Roofline & allocator telemetry probe."""
    backend_python = Path.home() / ".local/share/local-model-backend/current/bin/python"
    if not backend_python.is_file():
        raise ValueError(f"共享后端解释器不存在：{backend_python}")
    probe_code = r"""
import json, time
import mlx.core as mx
import torch

K, N, GROUP_SIZE = 4096, 4096, 64
report = {
    "object": "metal_roofline_telemetry",
    "mlx_metal_available": bool(mx.metal.is_available()),
    "mps_available": bool(torch.backends.mps.is_available()),
}
if hasattr(mx.metal, "device_info"):
    info = mx.metal.device_info()
    report["metal_device"] = {
        k: (int(v) if isinstance(v, int) else str(v))
        for k, v in info.items()
        if k in ("device_name", "architecture", "memory_size", "max_recommended_working_set_size")
    }

def bench_mlx(M, iters=12, warmup=3):
    x = mx.random.normal((M, K)).astype(mx.float16)
    w = mx.random.normal((N, K)).astype(mx.float16)
    w8, s8, b8 = mx.quantize(w, group_size=GROUP_SIZE, bits=8, mode="affine")
    w4, s4, b4 = mx.quantize(w, group_size=GROUP_SIZE, bits=4, mode="affine")
    mx.eval(x, w, w8, s8, b8, w4, s4, b4)
    flops = 2.0 * M * K * N
    cases = [
        ("fp16", lambda: x @ w.T, x.nbytes + w.nbytes + M * N * 2),
        ("w8_g64", lambda: mx.quantized_matmul(x, w8, s8, b8, transpose=True, group_size=GROUP_SIZE, bits=8, mode="affine"),
         x.nbytes + w8.nbytes + s8.nbytes + b8.nbytes + M * N * 2),
        ("w4_g64", lambda: mx.quantized_matmul(x, w4, s4, b4, transpose=True, group_size=GROUP_SIZE, bits=4, mode="affine"),
         x.nbytes + w4.nbytes + s4.nbytes + b4.nbytes + M * N * 2),
    ]
    out = {}
    with mx.stream(mx.gpu):
        for name, fn, total_bytes in cases:
            for _ in range(warmup):
                mx.eval(fn())
            t0 = time.perf_counter()
            for _ in range(iters):
                mx.eval(fn())
            dt = (time.perf_counter() - t0) / iters
            out[name] = {
                "latency_ms": round(dt * 1000.0, 3),
                "effective_bw_gbps": round((total_bytes / dt) / 1e9, 2),
                "achieved_tflops": round((flops / dt) / 1e12, 3),
                "arithmetic_intensity_flops_per_byte": round(flops / total_bytes, 2),
            }
    fp16_ms = out["fp16"]["latency_ms"]
    for name in ("w8_g64", "w4_g64"):
        out[name]["speedup_vs_fp16"] = round(fp16_ms / out[name]["latency_ms"], 2) if out[name]["latency_ms"] > 0 else 0.0
    del x, w, w8, s8, b8, w4, s4, b4
    mx.clear_cache()
    return out

if report["mlx_metal_available"]:
    decode_m1 = bench_mlx(1, iters=20, warmup=5)
    report["mlx_decode_m1_4096x4096"] = decode_m1
    report["mlx_prefill_m512_4096x4096"] = bench_mlx(512, iters=8, warmup=2)
    base_fp16_ms = decode_m1["fp16"]["latency_ms"]
    batch_scaling = {}
    for batch_m in (1, 4, 8, 16):
        sample = decode_m1 if batch_m == 1 else bench_mlx(batch_m, iters=12, warmup=3)
        entry = {}
        for precision in ("fp16", "w8_g64", "w4_g64"):
            ms = sample[precision]["latency_ms"]
            base_same = decode_m1[precision]["latency_ms"]
            entry[precision] = {
                "latency_ms": ms,
                "arithmetic_intensity_flops_per_byte": sample[precision][
                    "arithmetic_intensity_flops_per_byte"
                ],
                "latency_ratio_vs_m1": round(ms / base_same, 2) if base_same > 0 else 0.0,
                "throughput_speedup_vs_fp16_m1": (
                    round((batch_m * base_fp16_ms) / ms, 2) if ms > 0 else 0.0
                ),
            }
        batch_scaling[f"m{batch_m}"] = entry
    report["mlx_batch_scaling_4096x4096"] = batch_scaling
    report["mlx_allocator_after_clear"] = {
        "active_mib": round(mx.get_active_memory() / 1024**2, 2),
        "peak_mib": round(mx.get_peak_memory() / 1024**2, 2),
        "cache_mib": round(mx.get_cache_memory() / 1024**2, 2),
    }

if report["mps_available"]:
    a = torch.randn((512, 2048), dtype=torch.float16, device="mps")
    b = torch.randn((2048, 2048), dtype=torch.float16, device="mps")
    c = a @ b
    torch.mps.synchronize()
    before_cur = torch.mps.current_allocated_memory()
    before_drv = torch.mps.driver_allocated_memory()
    del a, b, c
    torch.mps.empty_cache()
    after_cur = torch.mps.current_allocated_memory()
    after_drv = torch.mps.driver_allocated_memory()
    report["mps_allocator_probe"] = {
        "peak_allocated_mib": round(before_cur / 1024**2, 2),
        "driver_before_empty_mib": round(before_drv / 1024**2, 2),
        "allocated_after_empty_mib": round(after_cur / 1024**2, 2),
        "driver_after_empty_mib": round(after_drv / 1024**2, 2),
    }

print(json.dumps(report, ensure_ascii=False))
"""
    proc = subprocess.run(
        [str(backend_python), "-I", "-c", probe_code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        raise ValueError(f"Metal Roofline 探针执行失败：{proc.stderr.strip() or proc.stdout.strip()}")
    data = json.loads(proc.stdout)
    data["system"] = _system_resources()
    data["workers"] = _running_model_processes()
    return data


_MODEL_ACCELERATION_CATALOG = {
    "h2o-lightning-4b": {
        "supported_optimizers": ["dynamic_quantization", "gpu_ops", "ane", "streaming"],
        "calibrator": None,
        "notes": "双向注意力要求禁用 prefix cache 与 chunked prefill；默认 max_num_seqs=4",
    },
    "higgs-audio-v3-tts-4b": {
        "supported_optimizers": ["dynamic_quantization"],
        "calibrator": "extensions/vllm_omni/higgs_tts_3/prepare_quantization.py",
        "notes": "双阶段 Omni TTS；已启用 speech_cache 与 async_chunk",
    },
    "yue2-3b": {
        "supported_optimizers": ["dynamic_quantization"],
        "calibrator": "extensions/vllm_omni/yue2_3b/prepare_dynamic_quantization.py",
        "notes": "双阶段 Omni 音乐生成；仅支持经完整质量门禁批准的 dynamic_quantization",
    },
    "moss-transcribe-diarize": {
        "supported_optimizers": ["dynamic_quantization", "gpu_ops", "ane", "streaming"],
        "calibrator": None,
        "notes": "one-shot STTModelRunner；固定 256 MiB MLX buffer cache 与请求后回收",
    },
    "paddleocr-vl-1.8": {
        "supported_optimizers": ["dynamic_quantization", "gpu_ops", "ane", "streaming"],
        "calibrator": None,
        "notes": "单阶段 VL OCR；基础 Metal provider 合同",
    },
    "qwen-image-2.1-turbo": {
        "supported_optimizers": ["dynamic_quantization", "gpu_ops"],
        "calibrator": "extensions/vllm_omni/qwen_image_2_1_turbo/prepare_quantization.py",
        "notes": "8 步 Turbo 扩散模型；支持 dynamic_quantization 与共享 MPS split scratch (gpu_ops)",
    },
    "seedvr2": {
        "supported_optimizers": ["dynamic_quantization"],
        "calibrator": "extensions/vllm_omni/seedvr2/prepare_quantization.py",
        "notes": "7B FP16 视频超分；支持联合校准 dynamic_quantization",
    },
    "wevisone-vl-4b": {
        "supported_optimizers": [],
        "calibrator": None,
        "notes": "像素分割/抠图插件要求无优化 BF16 主模型，明确拒绝量化与其他 provider",
    },
    "minicpm5-15b-a2.5b": {
        "supported_optimizers": [],
        "calibrator": None,
        "notes": "MoE (15B/A2.5B) + DSpark 投机解码（默认 dspark_draft_quantization=q4 无损加速草稿、max_num_seqs=4）；启用 speculative_config 时公共 dynamic_quantization 明确拒绝组合",
    },
    "vidu-s3-avatar-mini": {
        "supported_optimizers": ["dynamic_quantization"],
        "calibrator": "extensions/vllm_omni/vidu_s3/prepare_quantization.py",
        "notes": "Vidu-S3 Avatar Mini 单 MPS 分阶段加载卸载（T5Gemma -> Audio/Video Encode -> Backbone INT8 -> Refiner INT8 + LightVAE）；支持公共 dynamic_quantization 合同",
    },
    "vidu-s3-editing-mini": {
        "supported_optimizers": ["dynamic_quantization"],
        "calibrator": "extensions/vllm_omni/vidu_s3/prepare_quantization.py",
        "notes": "Vidu-S3 Editing Mini 单 MPS 分阶段加载卸载（T5Gemma -> Video Encode -> Backbone INT8 -> Refiner INT8 + LightVAE）；支持公共 dynamic_quantization 合同",
    },
}


def acceleration_audit():
    """Read-only inventory of lifecycle, batching, caching, and optimizer readiness."""
    config = configuration()
    project_root = SOURCE.parent
    report_services = {}
    for name, item in config["services"].items():
        catalog = _MODEL_ACCELERATION_CATALOG.get(
            name, {"supported_optimizers": [], "calibrator": None, "notes": ""}
        )
        calibrator = catalog["calibrator"]
        calibrator_exists = bool(calibrator and (project_root / calibrator).is_file())
        plist_path = None
        if len(item["start_command"]) >= 4 and item["start_command"][1] == "lifecycle_launch.py":
            plist_path = Path(item["start_command"][3]).expanduser()
        plist_info = {"prepared": False, "path": str(plist_path) if plist_path else None}
        if plist_path and plist_path.is_file() and not plist_path.is_symlink():
            try:
                loaded = plistlib.loads(plist_path.read_bytes())
                argv = loaded.get("ProgramArguments") or []
                env = loaded.get("EnvironmentVariables") or {}

                def _flag_value(flag):
                    try:
                        idx = argv.index(flag)
                    except ValueError:
                        return None
                    return argv[idx + 1] if idx + 1 < len(argv) else None

                additional_raw = _flag_value("--additional-config")
                additional_cfg = {}
                if additional_raw:
                    try:
                        parsed_add = json.loads(additional_raw)
                        if isinstance(parsed_add, dict):
                            additional_cfg = parsed_add
                    except ValueError:
                        pass

                plist_info.update(
                    {
                        "prepared": True,
                        "max_num_seqs": _flag_value("--max-num-seqs"),
                        "prefix_caching_disabled": "--no-enable-prefix-caching" in argv,
                        "speculative_decoding": bool(_flag_value("--speculative-config")),
                        "dspark_draft_quantization": additional_cfg.get(
                            "dspark_draft_quantization"
                        ),
                        "metal_model_optimizers": env.get("METAL_MODEL_OPTIMIZERS", ""),
                        "metal_quantization": env.get("METAL_QUANTIZATION", "off"),
                        "metal_quantization_profile": bool(env.get("METAL_QUANTIZATION_PROFILE")),
                    }
                )
            except (OSError, ValueError, plistlib.InvalidFileException) as exc:
                plist_info["error"] = str(exc)
        report_services[name] = {
            "mode": item["mode"],
            "idle_timeout": item["idle_timeout"],
            "startup_timeout": item["startup_timeout"],
            "supported_optimizers": catalog["supported_optimizers"],
            "calibrator": calibrator if calibrator_exists else None,
            "plist": plist_info,
            "notes": catalog["notes"],
        }
    return {
        "object": "metal_acceleration_audit",
        "system": _system_resources(),
        "services": report_services,
    }


def _stream_chat_once(model_id, max_tokens, timeout_seconds):
    """Send one streaming chat completion through the unified loopback gateway."""
    payload = json.dumps(
        {
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": "请简明列出提升 Apple Silicon 本地推理速度的 3 个关键物理瓶颈。",
                }
            ],
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        ensure_ascii=False,
    ).encode("utf-8")
    t0 = time.perf_counter()
    first_token_t = None
    chunks = 0
    usage = None
    connection = http.client.HTTPConnection("127.0.0.1", 80, timeout=timeout_seconds)
    try:
        connection.request(
            "POST",
            "/v1/chat/completions",
            body=payload,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        response = connection.getresponse()
        if response.status != 200:
            detail = response.read(4096).decode("utf-8", errors="replace").strip()
            raise ValueError(f"HTTP {response.status}: {detail}")
        while True:
            raw = response.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                event = json.loads(data_str)
            except ValueError:
                continue
            if isinstance(event.get("usage"), dict):
                usage = event["usage"]
            choices = event.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    if first_token_t is None:
                        first_token_t = time.perf_counter()
                    chunks += 1
    finally:
        connection.close()
    t_end = time.perf_counter()
    completion_tokens = (
        int(usage["completion_tokens"])
        if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int)
        else chunks
    )
    e2e_s = max(t_end - t0, 1e-6)
    ttft_s = (first_token_t - t0) if first_token_t is not None else e2e_s
    decode_s = max(t_end - (first_token_t or t0), 1e-6)
    decode_tokens = max(completion_tokens - 1, 0)
    return {
        "e2e_ms": round(e2e_s * 1000.0, 1),
        "ttft_ms": round(ttft_s * 1000.0, 1),
        "completion_tokens": completion_tokens,
        "tpot_ms": round((decode_s / decode_tokens) * 1000.0, 2) if decode_tokens > 0 else None,
        "decode_tok_s": round(decode_tokens / decode_s, 2) if decode_tokens > 0 else 0.0,
        "usage": usage,
    }


def benchmark(model_id, concurrency=1, max_tokens=128):
    """Run a bounded unified-gateway streaming benchmark (TTFT, TPOT, Goodput)."""
    config = configuration()
    if model_id not in config["services"]:
        raise ValueError(f"未知模型 ID：{model_id}")
    if not 1 <= concurrency <= 8:
        raise ValueError("concurrency 必须在 1..8 范围内")
    if not 8 <= max_tokens <= 1024:
        raise ValueError("max_tokens 必须在 8..1024 范围内")
    item = config["services"][model_id]
    timeout_seconds = int(item["startup_timeout"] + item["request_timeout"])
    t_wall0 = time.perf_counter()
    results = [None] * concurrency
    errors = []

    def _worker(idx):
        try:
            results[idx] = _stream_chat_once(model_id, max_tokens, timeout_seconds)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"worker[{idx}]: {exc}")

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall_s = max(time.perf_counter() - t_wall0, 1e-6)
    if errors:
        raise ValueError("基准测试失败：" + "; ".join(errors))
    total_tokens = sum(r["completion_tokens"] for r in results)
    ttfts = sorted(r["ttft_ms"] for r in results)
    e2es = sorted(r["e2e_ms"] for r in results)
    tpots = [r["tpot_ms"] for r in results if r["tpot_ms"] is not None]
    return {
        "object": "metal_e2e_benchmark",
        "model": model_id,
        "gateway": "http://127.0.0.1/v1/chat/completions",
        "concurrency": concurrency,
        "max_tokens": max_tokens,
        "wall_ms": round(wall_s * 1000.0, 1),
        "total_completion_tokens": total_tokens,
        "aggregate_goodput_tok_s": round(total_tokens / wall_s, 2),
        "aggregate_req_s": round(concurrency / wall_s, 3),
        "ttft_p50_ms": ttfts[len(ttfts) // 2],
        "ttft_max_ms": ttfts[-1],
        "e2e_max_ms": e2es[-1],
        "mean_tpot_ms": round(sum(tpots) / len(tpots), 2) if tpots else None,
        "requests": results,
    }


def _probe_json(port, path, timeout=1.5):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        body = response.read(256 * 1024)
        if response.status != 200:
            return None
        return json.loads(body)
    except Exception:  # noqa: BLE001
        return None
    finally:
        connection.close()


def gate_audit():
    """Read-only audit of quality gate coverage, Sidecar readiness, and live telemetry across all models."""
    config = configuration()
    services = config["services"]
    rows = {}
    gated_count = 0
    running_gates = 0
    for model_id, item in services.items():
        cmd = item.get("start_command") or []
        sidecar_dir = None
        for idx, token in enumerate(cmd):
            if token == "--sidecar-dir" and idx + 1 < len(cmd):
                sidecar_dir = Path(cmd[idx + 1])
                break
        path_upstreams = item.get("path_upstreams") or {}
        gate_ports = sorted(
            {
                int(url.rsplit(":", 1)[1])
                for url in path_upstreams.values()
                if isinstance(url, str) and ":" in url
            }
        )
        sidecar_name = sidecar_dir.name if sidecar_dir else None
        plist_path = (
            Path.home() / "Library/Application Support" / sidecar_name / f"com.local.{sidecar_name}.plist"
            if sidecar_name and sidecar_name != "vidu-s3-director"
            else None
        )
        has_gate = bool(sidecar_dir and path_upstreams)
        if has_gate:
            gated_count += 1
        health_payload = None
        metrics_payload = None
        active_port = gate_ports[0] if gate_ports else None
        if active_port is not None:
            health_payload = _probe_json(active_port, "/health")
            if health_payload is not None:
                running_gates += 1
                metrics_payload = _probe_json(active_port, "/metrics")
        rows[model_id] = {
            "gated": has_gate,
            "sidecar": sidecar_name,
            "sidecar_dir_exists": bool(sidecar_dir and sidecar_dir.is_dir()),
            "plist_prepared": bool(plist_path and plist_path.is_file()) if plist_path else None,
            "intercepted_paths": sorted(path_upstreams.keys()),
            "gate_port": active_port,
            "running": health_payload is not None,
            "default_strict": (
                health_payload.get("default_strict", health_payload.get("strict", False))
                if isinstance(health_payload, dict)
                else False
            ),
            "health": health_payload,
            "metrics": metrics_payload,
        }
    total = len(services)
    return {
        "object": "quality_gate_audit",
        "total_models": total,
        "gated_models": gated_count,
        "coverage_pct": round((gated_count / total) * 100.0, 1) if total else 0.0,
        "running_gates": running_gates,
        "models": rows,
    }


def install_autostart():
    agents_dir = AUTOSTART_PLIST.parent
    agents_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    if AUTOSTART_PLIST.is_symlink():
        raise ValueError(f"拒绝覆盖符号链接：{AUTOSTART_PLIST}")
    logs = Path.home() / "Library/Logs"
    logs.mkdir(parents=True, exist_ok=True)
    config = {
        "Label": AUTOSTART_LABEL,
        "ProgramArguments": [
            sys.executable,
            "-I",
            str(SOURCE / "lifecycle_control.py"),
            "start",
        ],
        "WorkingDirectory": str(SOURCE.parent),
        "RunAtLoad": True,
        "KeepAlive": False,
        "EnvironmentVariables": {
            "PATH": f"{Path(sys.executable).parent}:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
            "PYTHONUNBUFFERED": "1",
        },
        "StandardOutPath": str(logs / "model-lifecycle.log"),
        "StandardErrorPath": str(logs / "model-lifecycle.error.log"),
    }
    with tempfile.NamedTemporaryFile(dir=agents_dir, delete=False) as file:
        temporary = Path(file.name)
        plistlib.dump(config, file)
    try:
        os.chmod(temporary, 0o600)
        os.replace(temporary, AUTOSTART_PLIST)
    finally:
        temporary.unlink(missing_ok=True)
    run("plutil", "-lint", str(AUTOSTART_PLIST))
    print(f"已安装登录自启代理：{AUTOSTART_PLIST}")


def uninstall_autostart():
    if AUTOSTART_PLIST.is_symlink():
        raise ValueError(f"拒绝删除符号链接：{AUTOSTART_PLIST}")
    if not AUTOSTART_PLIST.exists():
        print("登录自启代理未安装。")
        return
    run("launchctl", "bootout", f"{DOMAIN}/{AUTOSTART_LABEL}", check=False)
    AUTOSTART_PLIST.unlink()
    print(f"已移除登录自启代理：{AUTOSTART_PLIST}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "start",
            "stop",
            "status",
            "validate",
            "mode",
            "check-dynamic",
            "unload",
            "rotate-logs",
            "doctor",
            "roofline",
            "acceleration-audit",
            "gate-audit",
            "benchmark",
            "install-autostart",
            "uninstall-autostart",
        ),
    )
    parser.add_argument("model", nargs="?")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()
    try:
        if args.action == "validate":
            configuration()
            print("生命周期配置有效。")
        elif args.action == "mode":
            if not args.model:
                raise ValueError("mode 需要模型 ID")
            print(mode(args.model))
        elif args.action == "check-dynamic":
            if not args.model:
                raise ValueError("check-dynamic 需要模型 ID")
            check_dynamic(args.model)
        elif args.action == "unload":
            if not args.model:
                raise ValueError("unload 需要模型 ID")
            if not unload(args.model):
                return 3  # Unmanaged service: preserve the original explicit stop script.
        elif args.action == "status":
            print(json.dumps(status(), ensure_ascii=False, indent=2))
        elif args.action == "rotate-logs":
            print(json.dumps(rotate_logs(), ensure_ascii=False, indent=2))
        elif args.action == "doctor":
            report = doctor()
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["ok"] else 1
        elif args.action == "roofline":
            print(json.dumps(roofline(), ensure_ascii=False, indent=2))
        elif args.action == "acceleration-audit":
            print(json.dumps(acceleration_audit(), ensure_ascii=False, indent=2))
        elif args.action == "gate-audit":
            print(json.dumps(gate_audit(), ensure_ascii=False, indent=2))
        elif args.action == "benchmark":
            if not args.model:
                raise ValueError("benchmark 需要模型 ID（例如 minicpm5-15b-a2.5b 或 h2o-lightning-4b）")
            print(
                json.dumps(
                    benchmark(
                        args.model,
                        concurrency=args.concurrency,
                        max_tokens=args.max_tokens,
                    ),
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            if sys.platform != "darwin":
                raise ValueError("此部署控制器需要 macOS launchctl；通用代理可直接运行")
            {
                "start": start,
                "stop": stop,
                "install-autostart": install_autostart,
                "uninstall-autostart": uninstall_autostart,
            }[args.action]()
    except (OSError, ValueError, subprocess.SubprocessError, http.client.HTTPException) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
