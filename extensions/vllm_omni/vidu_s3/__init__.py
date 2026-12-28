# SPDX-License-Identifier: Apache-2.0
"""Vidu-S3 Mini (Avatar & Editing) Apple Silicon Metal adapter package."""

UPSTREAM_REPO = "https://github.com/shengshu-ai/Vidu-S3.git"
UPSTREAM_COMMIT = "667b55a0358e19827cb6858dcbdc2ddb3d25f6c7"
MODELSCOPE_REPO = "GensPI/Vidu-S3"
ADAPTER_VERSION = "vidu-s3-metal-v1"

TASKS = ("avatar", "editing")
MODEL_IDS = {
    "avatar": "vidu-s3-avatar-mini",
    "editing": "vidu-s3-editing-mini",
}
