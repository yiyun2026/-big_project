"""复现实验所需的少量公共函数。所有计算固定在 CPU 上。"""

import hashlib
import json
import os
import random
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
IGNORE = -100


def canonical(value):
    """用稳定的 JSON 表示计算摘要，避免缩进或键顺序影响身份。"""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    """返回一个结构化对象的 SHA-256。"""
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def file_sha(path):
    """分块计算文件摘要，不把大型 checkpoint 一次读入内存。"""
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    """读取 UTF-8 JSON。"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    """写入可供同学检查的 JSON；原子替换避免半个文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def setup(seed=42, threads=4):
    """固定随机种子、float32 和最多四个 CPU 线程，不启用 GPU。"""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(max(1, min(4, threads, os.cpu_count() or 1)))
    # 每个进程只设置一次 interop；单元测试会反复调用本函数。
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True)


def load_config(path):
    """核验教学配置，阻止无意使用过大的模型或无效注意力维度。"""
    config = read_json(path)
    required = {"name", "layers", "d_model", "heads", "ffn_dim", "context",
                "batch_size", "threads", "learning_rate", "weight_decay"}
    if set(config) != required:
        raise ValueError(f"配置字段应恰好为 {sorted(required)}")
    for key in ("layers", "d_model", "heads", "ffn_dim", "context", "batch_size", "threads"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} 必须是正整数")
    if config["d_model"] % config["heads"] or config["threads"] > 4:
        raise ValueError("d_model 必须能被 heads 整除，threads 不得超过 4")
    if config["layers"] > 4 or config["d_model"] > 128 or config["context"] > 128:
        raise ValueError("本实验限制 layers<=4、d_model<=128、context<=128")
    if set(config["learning_rate"]) != {"pretrain", "sft", "dpo"}:
        raise ValueError("learning_rate 必须分别定义三个阶段")
    if any(not 0 < v <= 0.01 for v in config["learning_rate"].values()):
        raise ValueError("learning_rate 必须在 (0, 0.01] 内")
    if not 0 <= config["weight_decay"] <= 1:
        raise ValueError("weight_decay 必须在 [0, 1] 内")
    return config
