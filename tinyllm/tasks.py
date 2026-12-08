"""shift、掩码、DPO 和自回归生成；这些是本实验的关键教学代码。"""

import torch
from torch.nn import functional as F

from .common import IGNORE


def text_examples(rows, tokenizer, context):
    """预训练逐篇分块，相邻块重叠一个 token，覆盖所有下一字目标。"""
    examples = []
    for row in rows:
        ids = [tokenizer.bos] + tokenizer.encode(row["text"]) + [tokenizer.eos]
        for start in range(0, len(ids) - 1, context):
            part = ids[start:start + context + 1]
            examples.append((part[:-1], part[1:]))
    return examples


def answer_example(prompt, response, tokenizer, context):
    """shift 后只监督回答和 EOS；prompt 与 padding 不参与 loss。"""
    prefix = [tokenizer.bos] + tokenizer.encode(prompt)
    ids = prefix + tokenizer.encode(response) + [tokenizer.eos]
    if len(ids) - 1 > context:
        raise ValueError(f"问答需要 {len(ids)-1} 个输入位置，超过 context={context}；不截断答案")
    labels = ids[1:]
    # labels[j] 对应原序列 ids[j+1]。首个回答位于 len(prefix)。
    labels[:len(prefix) - 1] = [IGNORE] * (len(prefix) - 1)
    return ids[:-1], labels


def stage_examples(rows, stage, tokenizer, context):
    """把材料转换成可由同一模型处理的输入与标签。"""
    if stage == "pretrain":
        return text_examples(rows, tokenizer, context)
    if stage == "sft":
        return [answer_example(row["prompt"], row["response"], tokenizer, context) for row in rows]
    return [(answer_example(row["prompt"], row["chosen"], tokenizer, context),
             answer_example(row["prompt"], row["rejected"], tokenizer, context)) for row in rows]


def collate(examples, tokenizer):
    """右侧补齐；num_workers=0 的等价做法是直接在主进程组 batch。"""
    length = max(len(example[0]) for example in examples)
    inputs = torch.full((len(examples), length), tokenizer.pad, dtype=torch.long, device="cpu")
    labels = torch.full_like(inputs, IGNORE)
    for index, (ids, targets) in enumerate(examples):
        inputs[index, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        labels[index, :len(targets)] = torch.tensor(targets, dtype=torch.long)
    return inputs, labels


def ce_totals(model, batch):
    """返回交叉熵总和及有效目标数，供跨 batch 的 token 加权评估。"""
    inputs, labels = batch
    logits = model(inputs)
    loss_sum = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=IGNORE,
                               reduction="sum")
    return loss_sum, (labels != IGNORE).sum()


def response_logps(model, batch):
    """只对回答（含 EOS）的 log probability 求序列 SUM，不除以长度。"""
    inputs, labels = batch
    mask = labels != IGNORE
    safe_labels = labels.masked_fill(~mask, 0)
    token_logps = model(inputs).log_softmax(-1).gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    return (token_logps * mask).sum(-1)


def dpo_loss(policy, reference, chosen_batch, rejected_batch, beta=0.1):
    """原始 sigmoid DPO：-log sigmoid(beta * (policy gap - reference gap))。"""
    chosen = response_logps(policy, chosen_batch)
    rejected = response_logps(policy, rejected_batch)
    with torch.no_grad():
        reference_gap = response_logps(reference, chosen_batch) - response_logps(reference, rejected_batch)
    policy_gap = chosen - rejected
    losses = -F.logsigmoid(beta * (policy_gap - reference_gap))
    return losses.mean(), policy_gap.detach(), reference_gap.detach()


@torch.inference_mode()
def generate(model, tokenizer, prompt, max_new_tokens=48, temperature=0.8, top_k=20, seed=42):
    """逐 token 采样；输出完全来自模型，没有规则替换或规则兜底。"""
    if max_new_tokens < 1 or temperature < 0 or top_k < 0:
        raise ValueError("max-new-tokens 必须为正；temperature/top-k 不得为负")
    ids = [tokenizer.bos] + tokenizer.encode(prompt)
    if len(ids) > model.config["context"]:
        raise ValueError("prompt 已超过 context，请缩短 prompt")
    model.eval()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    output = []
    stopped = False
    for _ in range(max_new_tokens):
        window = ids[-model.config["context"]:]
        logits = model(torch.tensor([window], dtype=torch.long))[0, -1].clone()
        # 控制符不能作为普通文字生成；EOS 是唯一合法的终止符。
        logits[[tokenizer.pad, tokenizer.bos, tokenizer.unk]] = -torch.inf
        if temperature == 0:
            token = int(logits.argmax())
        else:
            logits /= temperature
            if top_k:
                values, indices = logits.topk(min(top_k, len(tokenizer.tokens)))
                filtered = torch.full_like(logits, -torch.inf)
                filtered[indices] = values
                logits = filtered
            token = int(torch.multinomial(logits.softmax(-1), 1, generator=generator))
        ids.append(token)
        if token == tokenizer.eos:
            stopped = True
            break
        output.append(token)
    return {"text": tokenizer.decode(output), "generated_tokens": len(output) + int(stopped),
            "stopped_on_eos": stopped, "prompt_unknown_tokens": tokenizer.encode(prompt).count(tokenizer.unk),
            "temperature": temperature, "top_k": top_k, "seed": seed,
            "max_new_tokens": max_new_tokens}


def score_answer(text, row):
    """用有限关键词检查规则和格式；这只是合成任务代理指标。"""
    rule_ok = all(term in text for term in row["required"]) and not any(
        term in text for term in row["forbidden"])
    format_ok = text.startswith("建议：") and text.endswith("。") and "\n" not in text and "；" in text
    return {"rule_correct": rule_ok, "format_correct": format_ok,
            "rule_and_format_correct": rule_ok and format_ok}
