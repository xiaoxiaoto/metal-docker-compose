# SPDX-License-Identifier: Apache-2.0
"""Source revisions reviewed for the private integration APIs used here."""

COMPATIBLE_SOURCES = {
    "vllm-metal": {
        "git": "https://github.com/vllm-project/vllm-metal.git",
        "rev": "d1447c4a539b86166ae85293d269fbdfada47753",
    },
    "vllm-omni-metal": {
        "git": "https://github.com/xiaoxiaoto/vllm-omni-metal.git",
        "rev": "7a99c646c572ab0fb799e72ae9c41ccd75854590",
    },
}


def validate_sources(sources):
    """Reject source changes until integration compatibility is reviewed."""
    for name, expected in COMPATIBLE_SOURCES.items():
        if sources.get(name) != expected:
            raise ValueError(f"unreviewed source for {name}: expected {expected!r}")
