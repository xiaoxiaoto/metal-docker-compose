#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline dynamic quantization scope & candidate inspection CLI for Vidu-S3 Mini.

Strictly follows the project DynamicEngine contract:
  - Never auto-approves search outputs (`approved` remains False until full-task
    video/audio quality & memory verification passes).
  - Writes reports with owned 0600 permissions to an explicit output directory.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

from vidu_s3_metal.quantization import ADAPTER_VERSION, component_scope


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect Vidu-S3 Mini dynamic quantization scope")
    parser.add_argument("--task", choices=("avatar", "editing"), required=True)
    parser.add_argument("--role", choices=("backbone", "refiner"), default="backbone")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--gemm-backend", choices=("int8", "bf16"), default="int8")
    parser.add_argument("--output", type=Path, required=True, help="Absolute output JSON path for unapproved candidate")
    args = parser.parse_args()

    if not args.output.is_absolute():
        parser.error("--output must be an absolute path")
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"Refusing to overwrite existing path: {args.output}")

    scope = component_scope(
        task=args.task,
        role=args.role,
        checkpoint_dir=args.checkpoint_dir,
        gemm_backend=args.gemm_backend,
    )
    payload = {
        "schema_version": 2,
        "scope": scope,
        "selected": [],
        "modules": {},
        "calibration": {
            "adapter": ADAPTER_VERSION,
            "engine": "DynamicEngine",
            "status": "unapproved",
            "approved": False,
            "note": "Requires full-task video/audio quality, determinism, and peak memory verification before approval.",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(args.output), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
    except Exception:
        args.output.unlink(missing_ok=True)
        raise
    print(f"Wrote unapproved candidate template ({scope}) to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
