#!/usr/bin/env python3
"""Prepare and validate Vidu-S3 Editing Mini weights for Apple Silicon Metal."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from extensions.vllm_omni.vidu_s3.weights_prepare import cli_main

if __name__ == "__main__":
    raise SystemExit(cli_main("editing", "vidu-s3-editing-mini"))
