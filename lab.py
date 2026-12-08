#!/usr/bin/env python3
"""统一教学 CLI。请先 doctor、prepare，再按 README 顺序执行三阶段。"""

import argparse
import json
import math
import platform
import sys
from pathlib import Path

import torch

from tinyllm.common import ROOT, load_config, setup, write_json
from tinyllm.data import inspect_data, load_data, prepare
from tinyllm.engine import benchmark, evaluate, load_checkpoint, train
from tinyllm.model import TinyLM
from tinyllm.tasks import generate


def parser():
    """定义稳定 CLI；--data-dir 可放在各子命令之后，便于隔离测试。"""
    result = argparse.ArgumentParser(description="CPU 微型 LLM：预训练 → SFT → DPO → 评估")
    commands = result.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--data-dir", default=str(ROOT / "data"), help="prepare 数据目录，默认项目下 data/")
    commands.add_parser("doctor", parents=[shared], help="检查 Python、依赖、CPU 约束")
    command = commands.add_parser("prepare", parents=[shared], help="生成固定划分与词表")
    command.add_argument("--seed", type=int, default=42)
    commands.add_parser("inspect-data", parents=[shared], help="核验案例、词表、SHA-256")
    for name in ("inspect-model", "benchmark"):
        command = commands.add_parser(name, parents=[shared])
        command.add_argument("--config", default=str(ROOT / "configs/cpu.json"))
        if name == "benchmark":
            command.add_argument("--warmup", type=int, default=10)
            command.add_argument("--steps", type=int, default=50)
            command.add_argument("--seed", type=int, default=42)
    command = commands.add_parser("train", parents=[shared])
    command.add_argument("--stage", choices=["pretrain", "sft", "dpo"], required=True)
    command.add_argument("--config", default=str(ROOT / "configs/cpu.json"))
    command.add_argument("--init", help="SFT/DPO 的前一阶段 checkpoint")
    command.add_argument("--steps", type=int, required=True)
    command.add_argument("--out", required=True, help="必须是尚不存在的新目录")
    command.add_argument("--max-seconds", type=float, default=3600)
    command.add_argument("--beta", type=float, default=0.1)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--eval-every", type=int, default=100)
    command.add_argument("--eval-samples", type=int, default=16, help="每次验证使用的 val 原始材料行数")
    for name in ("evaluate", "compare"):
        command = commands.add_parser(name, parents=[shared])
        if name == "evaluate":
            command.add_argument("--checkpoint", required=True)
        else:
            command.add_argument("--checkpoints", nargs="+", required=True)
        command.add_argument("--split", choices=["val", "test"], default="val")
        command.add_argument("--max-samples", type=int, default=32)
        command.add_argument("--out", required=True)
    command = commands.add_parser("generate", parents=[shared])
    command.add_argument("--checkpoint", required=True)
    command.add_argument("--prompt", required=True)
    command.add_argument("--max-new-tokens", type=int, default=48)
    command.add_argument("--temperature", type=float, default=0.8)
    command.add_argument("--top-k", type=int, default=20)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--out", required=True)
    command = commands.add_parser("plot", help="各阶段 loss 分别绘图")
    command.add_argument("--logs", nargs="+", required=True)
    command.add_argument("--out", required=True)
    return result


def doctor():
    """报告当前解释器、依赖与 CPU 运行设置。"""
    import matplotlib
    setup()
    return {"python": platform.python_version(), "python_recommended": "3.12",
            "python_3_12": sys.version_info[:2] == (3, 12), "platform": platform.platform(),
            "torch": torch.__version__, "torch_required": "2.11.0",
            "torch_version_matches": torch.__version__.split("+")[0] == "2.11.0",
            "matplotlib": matplotlib.__version__, "matplotlib_required": "3.9.2",
            "matplotlib_version_matches": matplotlib.__version__ == "3.9.2",
            "device": "cpu", "dtype": str(torch.get_default_dtype()),
            "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
            "num_workers": 0, "cuda_available_but_unused": torch.cuda.is_available(),
            "note": "运行 benchmark 测量本机速度，再选择 cpu 或 small 配置。"}


def plot(logs, output):
    """每个输入日志独立 panel，避免把三个不同含义的 loss 合并解释。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(len(logs), 1, figsize=(8, 3 * len(logs)), squeeze=False)
    for axis, path in zip(axes[:, 0], logs):
        records = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
        if not records or len({row["stage"] for row in records}) != 1:
            raise ValueError("每个日志必须包含同一阶段的非空记录")
        stage = records[0]["stage"]
        for key, label in (("train_loss", "train"), ("validation_loss", "validation")):
            rows = [row for row in records if key in row]
            if rows:
                axis.plot([row["step"] for row in rows], [row[key] for row in rows], label=label)
        axis.set_title(f"{stage} | {Path(path).parent.name}")
        axis.set_xlabel("optimizer step")
        axis.set_ylabel("DPO pair loss" if stage == "dpo" else "token cross entropy")
        axis.legend()
        axis.grid(alpha=0.25)
    figure.tight_layout()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output)
    plt.close(figure)
    return {"out": str(output.resolve()), "panels": len(logs), "stage_losses_are_distinct": True}


def dispatch(args):
    """调用子命令，JSON 报告结构同时用于屏幕和文件。"""
    if args.command == "doctor":
        return doctor()
    if args.command == "prepare":
        return prepare(args.data_dir, args.seed)
    if args.command == "inspect-data":
        return inspect_data(args.data_dir)
    if args.command == "inspect-model":
        config = load_config(args.config)
        _, tokenizer = load_data(args.data_dir)
        setup(42, config["threads"])
        model = TinyLM(config, len(tokenizer.tokens))
        return {"config": config, "vocab_size": len(tokenizer.tokens), "parameters": model.parameter_count(),
                "embedding_head_tied": model.head.weight is model.embedding.weight,
                "parameter_bytes_float32": 4 * model.parameter_count(),
                "device": "cpu", "dtype": "float32", "threads": torch.get_num_threads(), "num_workers": 0}
    if args.command == "benchmark":
        return benchmark(load_config(args.config), args.data_dir, args.warmup, args.steps, args.seed)
    if args.command == "train":
        if not math.isfinite(args.max_seconds):
            raise ValueError("max-seconds 必须为有限正数")
        return train(args, load_config(args.config))
    if args.command in ("evaluate", "compare"):
        if args.command == "evaluate":
            report = evaluate(args.checkpoint, args.data_dir, args.split, args.max_samples)
        else:
            report = {"split": args.split, "max_samples": args.max_samples,
                      "results": [evaluate(path, args.data_dir, args.split, args.max_samples)
                                  for path in args.checkpoints]}
        write_json(args.out, report)
        # 完整逐条生成证据在文件；屏幕只打印汇总，便于终端阅读。
        if args.command == "compare":
            return {**report, "results": [{k: v for k, v in row.items() if k != "generation_samples"}
                                           for row in report["results"]]}
        return {k: v for k, v in report.items() if k != "generation_samples"}
    if args.command == "generate":
        if not math.isfinite(args.temperature):
            raise ValueError("temperature 必须为有限非负数")
        # 生成可离线使用 checkpoint 自带词表，不必保留原始数据目录。
        model, tokenizer, state = load_checkpoint(args.checkpoint)
        report = {"checkpoint": str(Path(args.checkpoint).resolve()), "stage": state["stage"],
                  "prompt": args.prompt, **generate(model, tokenizer, args.prompt, args.max_new_tokens,
                                                      args.temperature, args.top_k, args.seed)}
        write_json(args.out, report)
        return report
    return plot(args.logs, args.out)


def main(argv=None):
    """错误给出明确说明并返回非零状态；不会自动覆写已有 run。"""
    args = parser().parse_args(argv)
    try:
        result = dispatch(args)
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        print(f"错误：{error}", file=sys.stderr)
        if isinstance(error, FileNotFoundError):
            print("先执行 python lab.py prepare --seed 42，或检查 --data-dir/--checkpoint/--init。", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    if args.command == "train" and result["stop_reason"] == "nonfinite_loss_or_gradient":
        print("错误：损失或梯度非有限值，训练失败；已保留 checkpoint 和 summary.json，请检查后使用新 run 目录。",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
