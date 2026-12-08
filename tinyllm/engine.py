"""有限 CPU 训练、阶段接续和独立评估。没有 GPU 或后台数据进程。"""

import copy
import json
import math
import os
import random
import time
from pathlib import Path

import torch

from .common import digest, file_sha, setup, write_json
from .data import Tokenizer, load_data, read_rows
from .model import TinyLM
from .tasks import ce_totals, collate, dpo_loss, generate, response_logps, score_answer, stage_examples

CHECKPOINT_SCHEMA = 1


def save_checkpoint(path, model, tokenizer, manifest, stage, step, seed, source=None, beta=0.1):
    """保存权重与完整实验身份；本 CLI 不提供 optimizer 恢复训练。"""
    state = {"schema": CHECKPOINT_SCHEMA, "model": model.state_dict(), "config": model.config,
             "config_sha256": digest(model.config), "tokenizer": tokenizer.state(),
             "tokenizer_sha256": digest(tokenizer.state()), "manifest": manifest,
             "dataset_sha256": manifest["dataset_sha256"], "stage": stage, "step": step,
             "seed": seed, "source_checkpoint": source, "beta": beta if stage == "dpo" else None,
             "device": "cpu", "dtype": "float32"}
    path = Path(path)
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_checkpoint(path, manifest=None, config=None):
    """只读 tensor/基础类型，核验配置、词表和数据身份后加载 CPU 模型。"""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("schema") != CHECKPOINT_SCHEMA or state.get("stage") not in ("pretrain", "sft", "dpo"):
        raise ValueError("不支持的 checkpoint 格式或阶段")
    if digest(state["config"]) != state["config_sha256"]:
        raise ValueError("checkpoint 配置摘要不匹配")
    if digest(state["tokenizer"]) != state["tokenizer_sha256"]:
        raise ValueError("checkpoint tokenizer 摘要不匹配")
    stored_manifest = state["manifest"]
    identity = {key: value for key, value in stored_manifest.items() if key != "dataset_sha256"}
    if digest(identity) != state["dataset_sha256"] or stored_manifest["dataset_sha256"] != state["dataset_sha256"]:
        raise ValueError("checkpoint 数据清单摘要不匹配")
    if stored_manifest["tokenizer_sha256"] != state["tokenizer_sha256"]:
        raise ValueError("checkpoint 词表与清单不匹配")
    if config is not None and config != state["config"]:
        raise ValueError("来源 checkpoint 与当前 config 不同；大小对照须各自从 pretrain 开始")
    if manifest is not None and manifest != stored_manifest:
        raise ValueError("来源 checkpoint 与当前 dataset/tokenizer 不同，请检查 --data-dir")
    if state["tokenizer"]["kind"] != "character-v1":
        raise ValueError("不支持的 tokenizer 版本")
    tokenizer = Tokenizer(state["tokenizer"]["tokens"])
    setup(state["seed"], state["config"]["threads"])
    model = TinyLM(state["config"], len(tokenizer.tokens))
    if any(value.is_floating_point() and value.dtype != torch.float32 for value in state["model"].values()):
        raise ValueError("checkpoint 权重必须是 float32")
    if not torch.equal(state["model"]["embedding.weight"], state["model"]["head.weight"]):
        raise ValueError("checkpoint embedding/head 不再绑定")
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return model, tokenizer, state


def batches(examples, batch_size):
    """按原顺序遍历评估样本，最后一个小 batch 不丢弃。"""
    for start in range(0, len(examples), batch_size):
        yield examples[start:start + batch_size]


def objective(model, reference, stage, examples, tokenizer, beta):
    """统一训练入口；返回标量损失和本步参与优化的 token 数。"""
    if stage == "dpo":
        chosen = collate([pair[0] for pair in examples], tokenizer)
        rejected = collate([pair[1] for pair in examples], tokenizer)
        loss, _, _ = dpo_loss(model, reference, chosen, rejected, beta)
        targets = int((chosen[1] != -100).sum() + (rejected[1] != -100).sum())
        inputs = chosen[0].numel() + rejected[0].numel()
        return loss, targets, inputs
    batch = collate(examples, tokenizer)
    total, count = ce_totals(model, batch)
    return total / count, int(count), batch[0].numel()


@torch.inference_mode()
def validation_loss(model, reference, stage, examples, tokenizer, beta):
    """训练只调用 val；CE 按有效 token 加权，DPO 按偏好对加权。"""
    model.eval()
    total, count = 0.0, 0
    for batch in batches(examples, model.config["batch_size"]):
        loss, tokens, _ = objective(model, reference, stage, batch, tokenizer, beta)
        weight = len(batch) if stage == "dpo" else tokens
        total += float(loss) * weight
        count += weight
    return total / count


def train(args, config):
    """训练一个阶段，并在时间上限、正常完成或 Ctrl+C 后保存完整证据。"""
    if args.steps < 1 or args.max_seconds <= 0 or args.eval_every < 1 or args.eval_samples < 1:
        raise ValueError("steps/max-seconds/eval-every/eval-samples 必须为正")
    if not math.isfinite(args.beta) or args.beta <= 0:
        raise ValueError("beta 必须为有限正数")
    manifest, tokenizer = load_data(args.data_dir)
    setup(args.seed, config["threads"])
    source, reference = None, None
    if args.stage == "pretrain":
        if args.init:
            raise ValueError("pretrain 从随机初始化开始，不接受 --init")
        model = TinyLM(config, len(tokenizer.tokens))
    else:
        if not args.init:
            raise ValueError(f"{args.stage} 必须提供 --init")
        model, loaded_tokenizer, state = load_checkpoint(args.init, manifest, config)
        expected = {"sft": "pretrain", "dpo": "sft"}[args.stage]
        if state["stage"] != expected:
            raise ValueError(f"{args.stage} 必须从 {expected} checkpoint 初始化")
        if loaded_tokenizer.state() != tokenizer.state():
            raise ValueError("来源词表与数据词表不一致")
        source = {"path": str(Path(args.init).resolve()), "sha256": file_sha(args.init),
                  "stage": state["stage"], "step": state["step"]}
        # load_checkpoint 固定来源种子；训练随机性仍由当前 CLI 的 seed 决定。
        setup(args.seed, config["threads"])
        if args.stage == "dpo":
            reference = copy.deepcopy(model).eval()
            reference.requires_grad_(False)
    examples = stage_examples(read_rows(args.data_dir, args.stage, "train"), args.stage,
                              tokenizer, config["context"])
    val_examples = stage_examples(read_rows(args.data_dir, args.stage, "val")[:args.eval_samples],
                                  args.stage, tokenizer, config["context"])
    output = Path(args.out)
    if output.exists():
        raise ValueError(f"run 目录已存在：{output}。请使用新的 --out，例如 runs/{args.stage}-02")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config)
    write_json(output / "tokenizer.json", tokenizer.state())
    write_json(output / "manifest.json", manifest)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"][args.stage],
                                  weight_decay=config["weight_decay"])
    rng = random.Random(args.seed)
    start = time.perf_counter()
    best_loss = validation_loss(model, reference, args.stage, val_examples, tokenizer, args.beta)
    initial_loss = best_loss
    best_step, step, total_targets, total_inputs = 0, 0, 0, 0
    stop_reason = "steps_completed"

    def save(name):
        """把当前模型及其来源写入本 run 的 checkpoint。"""
        save_checkpoint(output / name, model, tokenizer, manifest, args.stage, step,
                        args.seed, source, args.beta)

    save("initial.pt")
    save("best.pt")
    logs = output / "metrics.jsonl"
    with logs.open("w", encoding="utf-8", buffering=1) as stream:
        def log(record):
            """每条记录即刻刷新，以便中途停止仍能检查进度。"""
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

        log({"stage": args.stage, "step": 0, "validation_loss": initial_loss,
             "elapsed_seconds": time.perf_counter() - start, "target_tokens_total": 0,
             "input_tokens_total": 0})
        last_validated = 0
        final_loss = initial_loss
        try:
            while step < args.steps:
                if time.perf_counter() - start >= args.max_seconds:
                    stop_reason = "max_seconds"
                    break
                sampled = [examples[rng.randrange(len(examples))] for _ in range(config["batch_size"])]
                model.train()
                optimizer.zero_grad(set_to_none=True)
                loss, targets, inputs = objective(model, reference, args.stage, sampled, tokenizer, args.beta)
                if not torch.isfinite(loss):
                    raise FloatingPointError("训练损失非有限值，停止优化")
                loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                if not math.isfinite(grad_norm):
                    raise FloatingPointError("梯度非有限值，停止优化")
                optimizer.step()
                step += 1
                total_targets += targets
                total_inputs += inputs
                record = {"stage": args.stage, "step": step, "train_loss": float(loss.detach()),
                          "gradient_norm_before_clip": grad_norm, "batch_target_tokens": targets,
                          "target_tokens_total": total_targets, "input_tokens_total": total_inputs,
                          "elapsed_seconds": time.perf_counter() - start}
                if step % args.eval_every == 0 or step == args.steps:
                    value = validation_loss(model, reference, args.stage, val_examples, tokenizer, args.beta)
                    record["validation_loss"] = value
                    final_loss = value
                    last_validated = step
                    if value < best_loss:
                        best_loss, best_step = value, step
                        save("best.pt")
                    print(f"{args.stage} step={step} train={record['train_loss']:.4f} val={value:.4f}", flush=True)
                log(record)
        except KeyboardInterrupt:
            stop_reason = "keyboard_interrupt"
        except FloatingPointError:
            stop_reason = "nonfinite_loss_or_gradient"
        # 上限是软截止：不启动新步，但完成当前步、最后验证和原子保存。
        if last_validated != step:
            final_loss = validation_loss(model, reference, args.stage, val_examples, tokenizer, args.beta)
        if final_loss < best_loss:
            best_loss, best_step = final_loss, step
            save("best.pt")
        if last_validated != step:
            log({"stage": args.stage, "step": step, "validation_loss": final_loss,
                 "elapsed_seconds": time.perf_counter() - start, "target_tokens_total": total_targets,
                 "input_tokens_total": total_inputs, "event": "final_validation"})
    save("last.pt")
    summary = {"stage": args.stage, "requested_steps": args.steps, "actual_steps": step,
               "completed_requested_steps": step == args.steps,
               "status": "failed" if stop_reason == "nonfinite_loss_or_gradient" else
                   ("completed" if step == args.steps else "stopped_early"),
               "stop_reason": stop_reason, "max_seconds": args.max_seconds,
               "elapsed_seconds": time.perf_counter() - start, "seed": args.seed,
               "parameters": model.parameter_count(), "config": config,
               "config_sha256": digest(config), "dataset_sha256": manifest["dataset_sha256"],
               "tokenizer_sha256": digest(tokenizer.state()), "source_checkpoint": source,
               "initial_validation_loss": initial_loss, "final_validation_loss": final_loss,
               "best_validation_loss": best_loss, "best_step": best_step,
               "selection_split": "val", "selection_samples": args.eval_samples,
               "selection_metric": "dpo_pair_loss" if args.stage == "dpo" else "token_cross_entropy",
               "target_tokens_total": total_targets, "input_tokens_total": total_inputs,
               "reference_frozen": reference is not None,
               "reference_max_abs_change": 0.0 if reference is not None else None,
               "reference_parameters_have_grad": any(p.grad is not None for p in reference.parameters())
                   if reference is not None else None,
               "beta": args.beta if args.stage == "dpo" else None,
               "device": "cpu", "dtype": "float32", "threads": torch.get_num_threads(), "num_workers": 0,
               "files": ["initial.pt", "best.pt", "last.pt", "metrics.jsonl", "summary.json",
                         "config.json", "tokenizer.json", "manifest.json"]}
    # reference 不在 optimizer 中，仍逐 tensor 与初始化 checkpoint 比较做证据。
    if reference is not None:
        initial_state = torch.load(args.init, map_location="cpu", weights_only=True)["model"]
        summary["reference_max_abs_change"] = max(float((value - initial_state[key]).abs().max())
            for key, value in reference.state_dict().items())
    write_json(output / "summary.json", summary)
    return summary


@torch.inference_mode()
def ce_evaluation(model, examples, tokenizer):
    """报告 token 加权 CE，包含 EOS，不报告 teacher-forcing accuracy。"""
    total, count = 0.0, 0
    for batch in batches(examples, model.config["batch_size"]):
        loss, tokens = ce_totals(model, collate(batch, tokenizer))
        total += float(loss)
        count += int(tokens)
    return {"mean_token_nll": total / count, "nll_sum": total, "target_tokens": count}


@torch.inference_mode()
def evaluate(checkpoint, directory, split="val", max_samples=32):
    """独立报告文本、回答、自由生成和偏好；test 只用于显式最终比较。"""
    if max_samples < 1 or split not in ("val", "test"):
        raise ValueError("评估仅允许 val/test，max-samples 必须为正")
    manifest, _ = load_data(directory)
    model, tokenizer, state = load_checkpoint(checkpoint, manifest)
    context = model.config["context"]
    text_rows = read_rows(directory, "pretrain", split)[:max_samples]
    answer_rows = read_rows(directory, "sft", split)[:max_samples]
    preference_rows = read_rows(directory, "dpo", split)[:max_samples]
    text_metric = ce_evaluation(model, stage_examples(text_rows, "pretrain", tokenizer, context), tokenizer)
    text_metric["perplexity"] = math.exp(text_metric["mean_token_nll"])
    text_metric["samples"] = len(text_rows)
    answer_metric = ce_evaluation(model, stage_examples(answer_rows, "sft", tokenizer, context), tokenizer)
    answer_metric["samples"] = len(answer_rows)
    examples, gaps = stage_examples(preference_rows, "dpo", tokenizer, context), []
    for batch in batches(examples, model.config["batch_size"]):
        chosen = response_logps(model, collate([pair[0] for pair in batch], tokenizer))
        rejected = response_logps(model, collate([pair[1] for pair in batch], tokenizer))
        gaps.extend((chosen - rejected).tolist())
    free_outputs = []
    for row in answer_rows:
        generated = generate(model, tokenizer, row["prompt"], max_new_tokens=48, temperature=0,
                             top_k=0, seed=42)
        free_outputs.append({"case_id": row["case_id"], "prompt": row["prompt"],
                             "expected": row["response"], **generated, **score_answer(generated["text"], row)})
    count = len(free_outputs)
    generation_metric = {key + "_rate": sum(row[key] for row in free_outputs) / count
                         for key in ("rule_correct", "format_correct", "rule_and_format_correct")}
    generation_metric.update({"samples": count, "decoding": "greedy", "max_new_tokens": 48,
                              "eos_stop_rate": sum(row["stopped_on_eos"] for row in free_outputs) / count})
    return {"checkpoint": str(Path(checkpoint).resolve()), "checkpoint_sha256": file_sha(checkpoint),
            "stage": state["stage"], "training_step": state["step"], "split": split,
            "max_samples": max_samples, "parameters": model.parameter_count(),
            "dataset_sha256": manifest["dataset_sha256"], "tokenizer_sha256": state["tokenizer_sha256"],
            "text": text_metric, "instruction_answer": answer_metric,
            "generation": generation_metric,
            "preference": {"chosen_gt_rejected_rate": sum(gap > 0 for gap in gaps) / len(gaps),
                           "mean_logp_gap": sum(gaps) / len(gaps), "samples": len(gaps),
                           "logp_reduction": "response_plus_eos_sum", "tie_is_win": False},
            "generation_samples": free_outputs,
            "limitations": ["有限规则与共享模板；按案例留出不等于跨领域泛化",
                            "文本 perplexity 是该合成短文分布的字符级指标，不代表通用中文能力",
                            "回答 NLL 使用真实答案条件概率，不能代替自由生成能力",
                            "关键词规则检查不能判断完整语义，格式通过也不代表正确",
                            "偏好胜率仅比较固定回答，不能代替自由生成质量或人类偏好"]}


def benchmark(config, directory, warmup, steps, seed=42):
    """测预训练 forward/backward/optimizer；不把结果冒充整阶段耗时。"""
    if warmup < 0 or steps < 1:
        raise ValueError("warmup 不得为负，steps 必须为正")
    _, tokenizer = load_data(directory)
    setup(seed, config["threads"])
    model = TinyLM(config, len(tokenizer.tokens))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"]["pretrain"])
    # 满长合成 token batch 使不同大小模型具有同一每步 token 预算。
    ids = torch.randint(4, len(tokenizer.tokens), (config["batch_size"], config["context"] + 1))
    batch = (ids[:, :-1], ids[:, 1:])
    start = None
    for index in range(warmup + steps):
        if index == warmup:
            start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        total, count = ce_totals(model, batch)
        (total / count).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    elapsed = time.perf_counter() - start
    seconds_per_step = elapsed / steps
    return {"config": config, "parameters": model.parameter_count(), "warmup": warmup,
            "steps": steps, "seconds": elapsed, "seconds_per_step": seconds_per_step,
            "tokens_per_step": batch[0].numel(), "tokens_per_second": steps * batch[0].numel() / elapsed,
            "pretrain_2000_steps_compute_seconds_estimate": 2000 * seconds_per_step,
            "device": "cpu", "dtype": "float32", "threads": torch.get_num_threads(), "num_workers": 0,
            "scope": "full-context pretrain compute only; excludes evaluation/save; DPO also runs frozen reference"}
