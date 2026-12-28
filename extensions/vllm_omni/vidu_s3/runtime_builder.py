# SPDX-License-Identifier: Apache-2.0
"""Build and verify the private Metal overlay runtime for Vidu-S3 Mini deployments."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.request import getproxies

sys.dont_write_bytecode = True

PROJECT = Path(__file__).resolve().parents[3]
EXTENSION_DIR = Path(__file__).resolve().parent
PATCH_FILE = EXTENSION_DIR / "vidu-s3-metal.patch"
OVERLAYS_ROOT = Path.home() / ".local/share/local-model-backend/overlays"

UPSTREAM_REPO = "https://github.com/shengshu-ai/Vidu-S3.git"
UPSTREAM_COMMIT = "667b55a0358e19827cb6858dcbdc2ddb3d25f6c7"


def _inherit_proxies() -> None:
    proxies = getproxies()
    for scheme in ("http", "https", "no"):
        key = f"{scheme}_proxy"
        if key not in os.environ and key.upper() not in os.environ and proxies.get(scheme):
            os.environ[key] = proxies[scheme]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _venv_python(path: Path) -> Path:
    """Preserve venv bin/python symlink while canonicalizing its containing directory."""
    p = Path(path).expanduser()
    resolved = p.parent.resolve(strict=True) / p.name
    if not resolved.exists():
        raise FileNotFoundError(f"Python executable not found: {resolved}")
    return resolved


def _base_site_packages(base_python: Path) -> Path:
    out = subprocess.check_output(
        [str(base_python), "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        text=True,
    ).strip()
    return Path(out).resolve(strict=True)


def compute_fingerprint(base_python: Path) -> tuple[str, dict[str, str]]:
    base_python = _venv_python(base_python)
    base_root = base_python.parents[1]
    backend_meta = base_root / "backend.json"
    meta_hash = _sha256(backend_meta) if backend_meta.is_file() else str(base_python)
    files = {
        "__init__.py": _sha256(EXTENSION_DIR / "__init__.py"),
        "metal_ops.py": _sha256(EXTENSION_DIR / "metal_ops.py"),
        "mlx_engine.py": _sha256(EXTENSION_DIR / "mlx_engine.py"),
        "quantization.py": _sha256(EXTENSION_DIR / "quantization.py"),
        "server.py": _sha256(EXTENSION_DIR / "server.py"),
        "runtime_builder.py": _sha256(EXTENSION_DIR / "runtime_builder.py"),
        "vidu-s3-metal.patch": _sha256(PATCH_FILE),
        "upstream_commit": UPSTREAM_COMMIT,
        "base_backend": meta_hash,
    }
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return digest, files


def _verify_ready(overlay_dir: Path, expected_files: dict[str, str], base_python: Path, *, verbose: bool = False) -> bool:
    ready_file = overlay_dir / ".ready"
    manifest_file = overlay_dir / "vidu-s3-overlay.json"
    python_bin = overlay_dir / "bin/python"
    if not (ready_file.is_file() and manifest_file.is_file() and python_bin.is_file()):
        return False
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if manifest.get("files") != expected_files:
            return False
        if manifest.get("base_python") != str(_venv_python(base_python)):
            return False
        subprocess.run(
            [
                str(python_bin),
                "-I",
                "-c",
                (
                    "import torch, mlx.core as mx, fastapi, uvicorn, av, soundfile, transformers, safetensors, psutil; "
                    "import vidu_s3_metal.metal_ops, vidu_s3_metal.mlx_engine, vidu_s3_metal.quantization, vidu_s3_metal.server; "
                    "import engine.transformer.models.dense_backbone; "
                    "import engine.transformer.models.dense_refiner; "
                    "import engine.text_encoder.t5gemma; "
                    "import engine.video_vae.wvae.wvae_processor; "
                    "assert torch.backends.mps.is_available(), 'MPS unavailable'; "
                    "assert mx.default_device() == mx.gpu, 'MLX GPU unavailable'"
                ),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=sys.stderr if verbose else subprocess.DEVNULL,
        )
        return True
    except Exception as exc:
        if verbose:
            print(f"[vidu-s3 overlay verify error] {exc}", file=sys.stderr)
        return False


def _clone_upstream_engine(dest: Path) -> None:
    _inherit_proxies()
    subprocess.run(
        [
            "git",
            "clone",
            "--filter=blob:none",
            "--no-checkout",
            UPSTREAM_REPO,
            str(dest),
        ],
        check=True,
        stdout=sys.stderr,
    )
    subprocess.run(
        ["git", "-C", str(dest), "fetch", "--depth", "1", "origin", UPSTREAM_COMMIT],
        check=True,
        stdout=sys.stderr,
    )
    subprocess.run(
        ["git", "-C", str(dest), "sparse-checkout", "set", "engine", "configs"],
        check=True,
        stdout=sys.stderr,
    )
    subprocess.run(
        ["git", "-C", str(dest), "checkout", "--detach", UPSTREAM_COMMIT],
        check=True,
        stdout=sys.stderr,
    )
    head = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
    if head != UPSTREAM_COMMIT:
        raise RuntimeError(f"Upstream commit mismatch: expected {UPSTREAM_COMMIT}, got {head}")
    subprocess.run(["git", "-C", str(dest), "apply", "--check", str(PATCH_FILE)], check=True, stdout=sys.stderr)
    subprocess.run(["git", "-C", str(dest), "apply", str(PATCH_FILE)], check=True, stdout=sys.stderr)


def prepare_overlay(overlay_name: str, base_python: Path) -> Path:
    """Ensure a verified private overlay exists for `overlay_name` and return its root path."""
    base_python = _venv_python(base_python)
    fp, files = compute_fingerprint(base_python)
    model_overlays = OVERLAYS_ROOT / overlay_name
    target = model_overlays / fp
    if _verify_ready(target, files, base_python):
        return target

    model_overlays.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".staging-{fp}-", dir=str(model_overlays)))
    try:
        subprocess.run(
            [str(base_python), "-I", "-m", "venv", "--without-pip", "--symlinks", str(stage_dir)],
            check=True,
            stdout=sys.stderr,
        )
        overlay_python = stage_dir / "bin/python"
        overlay_site = Path(
            subprocess.check_output(
                [str(overlay_python), "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
                text=True,
            ).strip()
        )
        base_site = _base_site_packages(base_python)
        (overlay_site / "_shared_backend_base.pth").write_text(f"{base_site}\n", encoding="utf-8")

        # Install vidu_s3_metal package into overlay site-packages.
        pkg_dir = overlay_site / "vidu_s3_metal"
        pkg_dir.mkdir(parents=True, exist_ok=True)
        for name in ("__init__.py", "metal_ops.py", "mlx_engine.py", "quantization.py", "server.py"):
            shutil.copy2(EXTENSION_DIR / name, pkg_dir / name)

        # Fetch fixed upstream commit and apply verified Metal patch.
        with tempfile.TemporaryDirectory(prefix="vidu-s3-src-") as tmp:
            src_dir = Path(tmp) / "Vidu-S3"
            _clone_upstream_engine(src_dir)
            shutil.copytree(src_dir / "engine", overlay_site / "engine")
            shutil.copytree(src_dir / "configs", stage_dir / "configs")

        manifest = {
            "overlay_name": overlay_name,
            "fingerprint": fp,
            "upstream_repo": UPSTREAM_REPO,
            "upstream_commit": UPSTREAM_COMMIT,
            "base_python": str(base_python),
            "files": files,
        }
        (stage_dir / "vidu-s3-overlay.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (stage_dir / ".ready").write_text(f"{fp}\n", encoding="utf-8")

        if not _verify_ready(stage_dir, files, base_python, verbose=True):
            raise RuntimeError(f"Vidu-S3 Metal overlay verification failed for {overlay_name}")

        if target.exists():
            shutil.rmtree(target)
        os.replace(stage_dir, target)
        return target
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in ("vidu-s3-avatar-mini", "vidu-s3-editing-mini"):
        print("Usage: runtime_builder.py <vidu-s3-avatar-mini|vidu-s3-editing-mini>", file=sys.stderr)
        return 2
    base = os.environ.get("VLLM_BACKEND_PYTHON") or sys.executable
    overlay = prepare_overlay(sys.argv[1], Path(base))
    print(overlay)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
