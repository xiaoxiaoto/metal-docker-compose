#!/usr/bin/env python3
"""准备官方 MiniCPM5-15B-A2.5B 与配套 DSpark 草稿模型的 ModelScope 缓存；不加载模型或执行缓存代码。"""

import json
from pathlib import Path
import struct
import subprocess
import sys

TARGET_REPOSITORY = "OpenBMB/MiniCPM5-15B-A2.5B"
DRAFT_REPOSITORY = "OpenBMB/MiniCPM5-15B-A2.5B-DSpark"
MODEL_NAME = TARGET_REPOSITORY.rsplit("/", 1)[-1].lower()


def local_file(directory, name):
    if not isinstance(name, str):
        raise ValueError("模型文件名必须是字符串")
    path = (directory / name).resolve()
    if not path.is_relative_to(directory) or not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"模型文件缺失或路径无效：{name}")
    return path


def validate_weights(path):
    # 检查 safetensors 数据边界，避免把半下载权重当成完整缓存；不反序列化张量。
    with path.open("rb") as file:
        size = path.stat().st_size
        prefix = file.read(8)
        if len(prefix) != 8:
            raise ValueError(f"权重头不完整：{path.name}")
        length, = struct.unpack("<Q", prefix)
        if not 2 <= length <= min(64 * 1024 * 1024, size - 8):
            raise ValueError(f"权重头长度无效：{path.name}")
        header = json.loads(file.read(length))
    if not isinstance(header, dict):
        raise ValueError("权重头必须是对象")
    tensors = [value for key, value in header.items() if key != "__metadata__"]
    if not tensors:
        raise ValueError("权重不含张量")
    end = 0
    for tensor in sorted(tensors, key=lambda value: value["data_offsets"]):
        start, stop = tensor["data_offsets"]
        if type(start) is not int or type(stop) is not int or start != end or stop < start:
            raise ValueError("权重数据偏移无效")
        end = stop
    if end != size - 8 - length:
        raise ValueError(f"权重数据不完整：{path.name}")


def validate_target_model(directory):
    directory = Path(directory).resolve()
    config = json.loads(local_file(directory, "config.json").read_text())
    if (
        not isinstance(config, dict)
        or config.get("model_type") != "minicpm5_moe"
        or config.get("architectures") != ["MiniCPM5MoEForCausalLM"]
    ):
        raise ValueError("主模型不是 MiniCPM5-15B-A2.5B (MiniCPM5MoEForCausalLM) 架构")
    if any(config.get(key) is not None for key in ("quantization", "quantization_config")):
        raise ValueError("本部署只使用官方 BF16 未量化主模型权重")
    expected = {
        "hidden_size": 2048,
        "vocab_size": 130560,
        "num_hidden_layers": 28,
        "n_routed_experts": 160,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"主模型 {key} 与预期不符：{config.get(key)!r} != {value!r}")
    for name in ("tokenizer_config.json", "generation_config.json"):
        if not isinstance(json.loads(local_file(directory, name).read_text()), dict):
            raise ValueError(f"{name} 必须是对象")
    for name in ("tokenizer.json", "chat_template.jinja"):
        local_file(directory, name)
    index_data = json.loads(local_file(directory, "model.safetensors.index.json").read_text())
    if not isinstance(index_data, dict) or not isinstance(index_data.get("weight_map"), dict):
        raise ValueError("主模型权重索引必须包含 weight_map 对象")
    weights = sorted(set(index_data["weight_map"].values()))
    if not weights:
        raise ValueError("主模型没有 safetensors 权重")
    for name in weights:
        validate_weights(local_file(directory, name))


def validate_draft_model(directory):
    directory = Path(directory).resolve()
    config = json.loads(local_file(directory, "config.json").read_text())
    if (
        not isinstance(config, dict)
        or config.get("model_type") != "qwen3"
        or config.get("architectures") != ["Qwen3DSparkModel"]
    ):
        raise ValueError("草稿模型不是 MiniCPM5-15B-A2.5B-DSpark (Qwen3DSparkModel) 架构")
    if any(config.get(key) is not None for key in ("quantization", "quantization_config")):
        raise ValueError("本部署只使用官方 BF16 未量化 DSpark 草稿权重")
    expected = {
        "hidden_size": 2048,
        "vocab_size": 130560,
        "num_target_layers": 28,
        "block_size": 7,
        "markov_head_type": "vanilla",
        "target_layer_ids": [1, 7, 13, 19, 25],
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"草稿模型 {key} 与预期不符：{config.get(key)!r} != {value!r}")
    if (directory / "model.safetensors.index.json").exists():
        raise ValueError("DSpark 草稿模型必须为单文件 safetensors 权重")
    validate_weights(local_file(directory, "model.safetensors"))


def ensure_repo(cache, repository, validator, description):
    directory = cache / repository
    if not directory.resolve().is_relative_to(cache.resolve()):
        raise ValueError("缓存目标不能通过符号链接指向缓存目录外")
    try:
        validator(directory)
        print(f"使用完整官方缓存（{description}）：{directory}", file=sys.stderr)
    except (ValueError, KeyError, TypeError, OSError):
        print(f"下载/补全官方模型 {repository}（{description}）：{directory}", file=sys.stderr)
        subprocess.run(
            [
                "modelscope",
                "download",
                "--model",
                repository,
                "--revision",
                "master",
                "--local_dir",
                str(directory),
            ],
            check=True,
            stdout=sys.stderr,
        )
        validator(directory)
    return directory.resolve()


def prepare(cache):
    target_dir = ensure_repo(
        cache, TARGET_REPOSITORY, validate_target_model, "主模型 BF16，约 30.0 GB"
    )
    draft_dir = ensure_repo(
        cache, DRAFT_REPOSITORY, validate_draft_model, "DSpark 草稿模型 BF16，约 0.86 GB"
    )
    return MODEL_NAME, target_dir, draft_dir


if __name__ == "__main__":
    try:
        if len(sys.argv) != 1:
            raise ValueError("用法：prepare.py")
        for value in prepare(Path.home() / ".cache/modelscope/hub/models"):
            print(value)
    except (ValueError, KeyError, TypeError, OSError, subprocess.CalledProcessError) as error:
        print(f"模型准备失败：{error}", file=sys.stderr)
        sys.exit(1)
