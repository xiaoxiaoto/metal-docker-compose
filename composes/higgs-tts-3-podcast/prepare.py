#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prepare native macOS runtime overlay and verify ONNX models for higgs-tts-3-podcast."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

APP_DIR = Path.home() / "Library" / "Application Support" / "higgs-tts-3-podcast"
SITE_DIR = APP_DIR / "site-packages"
MODELS_DIR = APP_DIR / "models"
OVERLAY_PACKAGES = ("pypinyin==0.53.0", "jieba==0.42.1")


def ensure_overlay(python_bin: str) -> Path:
    SITE_DIR.mkdir(parents=True, exist_ok=True)
    need_install = not ((SITE_DIR / "pypinyin").is_dir() and (SITE_DIR / "jieba").is_dir())
    if need_install:
        uv = shutil.which("uv")
        if uv:
            cmd = [uv, "pip", "install", "--python", python_bin, "--target", str(SITE_DIR), *OVERLAY_PACKAGES]
        else:
            cmd = [python_bin, "-m", "pip", "install", "--no-deps", "--target", str(SITE_DIR), *OVERLAY_PACKAGES]
        subprocess.run(cmd, check=True)
    return SITE_DIR


def main() -> int:
    python_bin = os.environ.get("VLLM_BACKEND_PYTHON") or sys.executable
    if not Path(python_bin).is_file():
        raise SystemExit(f"后端 Python 不存在：{python_bin}")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    site_dir = ensure_overlay(python_bin)
    print(site_dir)
    print(MODELS_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
