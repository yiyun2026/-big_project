"""检查容易讲错的实验语义，全部临时产物放在系统临时目录。"""

import copy
import io
import math
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

import torch

from lab import main, parser
from tinyllm.common import IGNORE, ROOT, load_config, read_json, setup
from tinyllm.data import Tokenizer, inspect_data, load_data, prepare, read_rows
from tinyllm.engine import evaluate, load_checkpoint, objective, save_checkpoint, train
from tinyllm.model import TinyLM
from tinyllm.tasks import answer_example, ce_totals, collate, dpo_loss, generate, response_logps, stage_examples


class LabTests(unittest.TestCase):
    """在独立微型环境验证数学语义、数据边界及完整文件契约。"""

    @classmethod
    def setUpClass(cls):
        """只生成一次固定数据；模型与 run 在各测试内独立建立。"""
        cls.temporary = tempfile.TemporaryDirectory(prefix="tiny-llm-tests-")
        cls.workspace = Path(cls.temporary.name)
        cls.data = cls.workspace / "data"
        cls.manifest = prepare(cls.data, 42)
        _, cls.tokenizer = load_data(cls.data)
        cls.config = load_config(ROOT / "configs/smoke.json")

    @classmethod
    def tearDownClass(cls):
        """清理测试自己创建的临时目录。"""
        cls.temporary.cleanup()

    def setUp(self):
        """每个测试从同一种子开始，限制为两个 CPU 线程。"""
        setup(42, 2)
        self.model = TinyLM(self.config, len(self.tokenizer.tokens))

    def make_args(self, stage, out, init=None, steps=3, max_seconds=30):
        """通过实际 CLI parser 生成参数，不维护第二套参数默认值。"""
        argv = ["train", "--stage", stage, "--config", str(ROOT / "configs/smoke.json"),
                "--data-dir", str(self.data), "--out", str(out), "--steps", str(steps),
                "--max-seconds", str(max_seconds), "--eval-every", "2", "--eval-samples", "2"]
        if init:
            argv += ["--init", str(init)]
        return parser().parse_args(argv)

    def test_causal_mask_future_does_not_change_past(self):
        """改写未来 token 后，过去位置 logits 必须完全不变。"""
        first = torch.randint(4, len(self.tokenizer.tokens), (2, 12))
        second = first.clone()
        second[:, 6:] = (second[:, 6:] + 1) % len(self.tokenizer.tokens)
        with torch.no_grad():
            a, b = self.model(first), self.model(second)
        torch.testing.assert_close(a[:, :6], b[:, :6], rtol=0, atol=0)
        self.assertFalse(torch.equal(a[:, 6:], b[:, 6:]))

    def test_sft_shift_prompt_and_padding_mask(self):
        """首个回答预测发生在 prompt 的最后一字；EOS 仍被监督。"""
        row = read_rows(self.data, "sft", "train")[0]
        example = answer_example(row["prompt"], row["response"], self.tokenizer, 64)
        prefix_length = len(self.tokenizer.encode(row["prompt"])) + 1
        x, y = example
        self.assertEqual(y[:prefix_length - 1], [IGNORE] * (prefix_length - 1))
        self.assertEqual(y[prefix_length - 1], self.tokenizer.encode(row["response"])[0])
        self.assertEqual(x[prefix_length - 1], self.tokenizer.encode(row["prompt"])[-1])
        self.assertEqual(y[-1], self.tokenizer.eos)
        self.assertEqual(sum(token != IGNORE for token in y), len(row["response"]) + 1)
        shorter = answer_example(row["prompt"], "建议。", self.tokenizer, 64)
        inputs, targets = collate([example, shorter], self.tokenizer)
        self.assertTrue((targets[1, len(shorter[0]):] == IGNORE).all())
        self.assertTrue((inputs[1, len(shorter[0]):] == self.tokenizer.pad).all())

    def test_response_logp_is_sum_and_excludes_prompt(self):
        """序列 log probability 等于回答 CE 总和的相反数，绝非平均。"""
        row = read_rows(self.data, "sft", "train")[0]
        batch = collate([answer_example(row["prompt"], row["response"], self.tokenizer, 64)], self.tokenizer)
        total, count = ce_totals(self.model, batch)
        logp = response_logps(self.model, batch)
        torch.testing.assert_close(logp[0], -total)
        self.assertGreater(int(count), 1)
        self.assertNotAlmostEqual(float(logp[0].detach()), float((-total / count).detach()))

    def test_dpo_ln2_and_frozen_reference(self):
        """同源 policy/reference 初始为 ln2；梯度只流到 policy。"""
        reference = copy.deepcopy(self.model).eval().requires_grad_(False)
        before = {key: value.clone() for key, value in reference.state_dict().items()}
        pairs = stage_examples(read_rows(self.data, "dpo", "train")[:3], "dpo", self.tokenizer, 64)
        chosen = collate([pair[0] for pair in pairs], self.tokenizer)
        rejected = collate([pair[1] for pair in pairs], self.tokenizer)
        loss, gap, ref_gap = dpo_loss(self.model, reference, chosen, rejected, 0.1)
        self.assertAlmostEqual(float(loss.detach()), math.log(2), places=6)
        torch.testing.assert_close(gap, ref_gap, rtol=0, atol=0)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.001)
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            current, _, _ = dpo_loss(self.model, reference, chosen, rejected, 0.1)
            current.backward()
            optimizer.step()
        for key, value in reference.state_dict().items():
            self.assertTrue(torch.equal(before[key], value))
        self.assertTrue(all(parameter.grad is None for parameter in reference.parameters()))
        self.assertFalse(torch.equal(self.model.embedding.weight, reference.embedding.weight))

    def test_groups_vocabulary_encoding_and_equal_lengths(self):
        """三阶段共用分组，词表恰好来自 train，所有材料都可编码。"""
        report = inspect_data(self.data)
        self.assertEqual(report["cross_split_case_overlap"], 0)
        self.assertEqual(report["cross_split_pretrain_text_overlap"],
                         {"train_val": 0, "train_test": 0, "val_test": 0})
        self.assertEqual(report["unknown_tokens"], 0)
        self.assertEqual(report["example_prompt_split"], "train")
        self.assertEqual(report["preference_length_difference_min"], 0)
        self.assertEqual(report["preference_length_difference_max"], 0)
        self.assertEqual({split: len(ids) for split, ids in self.manifest["case_ids"].items()},
                         {"train": 576, "val": 72, "test": 72})
        materials = {stage: read_rows(self.data, stage, "train") for stage in ("pretrain", "sft", "dpo")}
        self.assertEqual(Tokenizer.build(materials).state(), self.tokenizer.state())
        prompt = report["example_prompt"]
        all_rows = [row for split in ("train", "val", "test") for row in read_rows(self.data, "sft", split)]
        self.assertIn(prompt, [row["prompt"] for row in all_rows])

    def test_pretrain_full_text_has_no_cross_split_duplicates(self):
        """每条短文保留完整组合，case 分组之外再检查全文交集。"""
        texts = {}
        for split in ("train", "val", "test"):
            rows = read_rows(self.data, "pretrain", split)
            texts[split] = {row["text"] for row in rows}
            self.assertEqual(len(texts[split]), len(rows))
            for row in rows:
                combination = f"{row['city']}{row['time']}{row['weather']}，去{row['scene']}。"
                self.assertIn(combination, row["text"])
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            self.assertEqual(texts[a] & texts[b], set())

    def test_prepare_determinism_and_no_overwrite(self):
        """相同 seed 的清单字节稳定，不允许在原目录换数据。"""
        second = self.workspace / "same-data"
        self.assertEqual(prepare(second, 42), self.manifest)
        self.assertEqual(prepare(self.data, 42), self.manifest)
        with self.assertRaises(ValueError):
            prepare(self.data, 43)

    def test_checkpoint_roundtrip_and_identity_guards(self):
        """保存/加载 logits 一致，错误配置或数据不能接续。"""
        path = self.workspace / "roundtrip.pt"
        save_checkpoint(path, self.model, self.tokenizer, self.manifest, "pretrain", 0, 42)
        restored, tokenizer, _ = load_checkpoint(path, self.manifest, self.config)
        ids = torch.tensor([[self.tokenizer.bos, 10, 20]], dtype=torch.long)
        with torch.no_grad():
            torch.testing.assert_close(self.model(ids), restored(ids), rtol=0, atol=0)
        self.assertIs(restored.head.weight, restored.embedding.weight)
        self.assertEqual(tokenizer.state(), self.tokenizer.state())
        other_config = {**self.config, "name": "other"}
        with self.assertRaisesRegex(ValueError, "config"):
            load_checkpoint(path, self.manifest, other_config)
        other_manifest = prepare(self.workspace / "other-data", 43)
        with self.assertRaisesRegex(ValueError, "dataset/tokenizer"):
            load_checkpoint(path, other_manifest, self.config)

    def test_train_three_stages_evaluate_generate(self):
        """短三阶段产物齐全，评估和生成有限，并核验 frozen reference。"""
        initial = None
        for stage in ("pretrain", "sft", "dpo"):
            out = self.workspace / f"integration-{stage}"
            with redirect_stdout(io.StringIO()):
                summary = train(self.make_args(stage, out, initial), self.config)
            self.assertEqual(summary["actual_steps"], 3)
            self.assertEqual(summary["selection_split"], "val")
            self.assertTrue(all((out / name).is_file() for name in summary["files"]))
            self.assertTrue(math.isfinite(summary["final_validation_loss"]))
            if stage == "dpo":
                self.assertAlmostEqual(summary["initial_validation_loss"], math.log(2), places=6)
                self.assertEqual(summary["reference_max_abs_change"], 0)
                self.assertFalse(summary["reference_parameters_have_grad"])
            report = evaluate(out / "best.pt", self.data, "val", 2)
            self.assertTrue(math.isfinite(report["text"]["perplexity"]))
            self.assertEqual(len(report["generation_samples"]), 2)
            model, tokenizer, _ = load_checkpoint(out / "best.pt")
            prompt = inspect_data(self.data)["example_prompt"]
            a = generate(model, tokenizer, prompt, 8, 0.8, 20, 42)
            b = generate(model, tokenizer, prompt, 8, 0.8, 20, 42)
            self.assertEqual(a, b)
            self.assertLessEqual(a["generated_tokens"], 8)
            initial = out / "best.pt"
        with self.assertRaisesRegex(ValueError, "目录已存在"):
            train(self.make_args("pretrain", self.workspace / "integration-pretrain"), self.config)

    def test_time_limit_saves_zero_step_run(self):
        """极短时间预算不开始新步，但仍保存 initial/best/last 和 summary。"""
        out = self.workspace / "time-limit"
        summary = train(self.make_args("pretrain", out, max_seconds=0.000001), self.config)
        self.assertEqual(summary["actual_steps"], 0)
        self.assertEqual(summary["stop_reason"], "max_seconds")
        self.assertEqual(summary["status"], "stopped_early")
        self.assertFalse(summary["completed_requested_steps"])
        self.assertTrue(all((out / name).exists() for name in summary["files"]))
        self.assertEqual(read_json(out / "summary.json")["actual_steps"], 0)

    def test_nonfinite_training_saves_evidence_and_cli_fails(self):
        """注入训练 NaN，验证保存失败证据后 CLI 仍返回非零。"""
        out = self.workspace / "nonfinite"
        argv = ["train", "--stage", "pretrain", "--config", str(ROOT / "configs/smoke.json"),
                "--data-dir", str(self.data), "--out", str(out), "--steps", "3", "--eval-samples", "2"]

        def inject_nan(model, reference, stage, examples, tokenizer, beta):
            """保留验证真实计算，只让训练步损失无效。"""
            if model.training:
                return torch.tensor(float("nan"), requires_grad=True), 1, 1
            return objective(model, reference, stage, examples, tokenizer, beta)

        with patch("tinyllm.engine.objective", side_effect=inject_nan), redirect_stdout(io.StringIO()), \
                redirect_stderr(io.StringIO()):
            code = main(argv)
        self.assertNotEqual(code, 0)
        summary = read_json(out / "summary.json")
        self.assertEqual(summary["stop_reason"], "nonfinite_loss_or_gradient")
        self.assertEqual(summary["status"], "failed")
        self.assertTrue(all((out / name).exists() for name in summary["files"]))

    def test_wrong_stage_and_oversize_answer_rejected(self):
        """DPO 不得直接接 pretrain，问答不静默截断。"""
        path = self.workspace / "wrong-stage.pt"
        save_checkpoint(path, self.model, self.tokenizer, self.manifest, "pretrain", 0, 42)
        with self.assertRaisesRegex(ValueError, "sft checkpoint"):
            train(self.make_args("dpo", self.workspace / "wrong-stage", path), self.config)
        self.assertFalse((self.workspace / "wrong-stage").exists())
        with self.assertRaisesRegex(ValueError, "不截断答案"):
            answer_example("问：" * 40, "建议。", self.tokenizer, 64)

    def test_tampered_dataset_detected(self):
        """材料字节改变后，清单摘要必须阻止误接实验。"""
        data = self.workspace / "tampered"
        prepare(data, 42)
        with (data / "sft-train.jsonl").open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaisesRegex(ValueError, "数据摘要不匹配"):
            load_data(data)

    def test_cli_subprocess_doctor_and_inspect(self):
        """确认真实入口可在项目目录之外运行，并检查精确参数数量。"""
        for arguments in (["doctor"], ["inspect-model", "--config", str(ROOT / "configs/cpu.json"),
                                       "--data-dir", str(self.data)]):
            completed = subprocess.run([sys.executable, str(ROOT / "lab.py"), *arguments],
                                       cwd=self.workspace, text=True, capture_output=True, check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = __import__("json").loads(completed.stdout)
            self.assertEqual(report["device"], "cpu")
            self.assertLessEqual(report["threads"], 4)
            if "parameters" in report:
                self.assertTrue(800000 <= report["parameters"] <= 1000000)


if __name__ == "__main__":
    unittest.main()
