#!/usr/bin/env python3
"""Build and verify the private Metal overlay runtime for Vidu-S3 Editing Mini."""

import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from extensions.vllm_omni.vidu_s3.runtime_builder import prepare_overlay

if __name__ == "__main__":
    base = Path(os.environ.get("VLLM_BACKEND_PYTHON") or sys.executable)
    print(prepare_overlay("vidu-s3-editing-mini", base))
