# 证据索引

**提交仓库**：https://github.com/yiyun2026/-big_project

本文件把报告里的每条结论对应到具体文件，便于从结论反查原始证据。
所有路径均相对于仓库根目录，即 `lab.py` 所在的那一层。

---

## 一、身份与阶段验收

| 结论 | 证据文件 | 核对要点 |
| --- | --- | --- |
| 学号与实验编号登记正确 | `outputs/student_identity.json` | `student_id=2410311308`，`experiment_id=99`，`identity_code` |
| 环境阶段带身份截图 | `evidence/S01-env.png` | 同屏含 STUDENT_ID / EXPERIMENT_ID=99 / IDENTITY_CODE / CAPTURED_AT，以及 PYTHON、TORCH、DEVICE |
| 最终阶段带身份截图 | `evidence/evidenceS22-final.png` | 同屏含四个身份字段与 `OUTPUT=建议：携带雨伞，注意防滑；到达图书馆后遵守秩序。` |
| 重载后输出与训练时完全一致 | `evidence/验证重载一致.png` | 脚本断言 `first['text'] == second['text']`，输出 `RELOAD_MATCH_OK` |

---

## 二、环境与资源

| 结论 | 证据文件 | 核对要点 |
| --- | --- | --- |
| 使用项目内独立虚拟环境 | `evidence/doctor.txt` | 解释器路径指向 `aid-tiny-llm-2410311308\.venv\Scripts\python.exe` |
| Python 3.12.10 + PyTorch 2.11.0 CPU | `evidence/S01-env.png`、`evidence/doctor.txt` | `TORCH=2.11.0+cpu`，`DEVICE=cpu`，`CUDA=False` |
| 依赖版本快照 | `evidence/environment.txt` | `pip freeze` 完整清单 |
| 本机是 16 核 CPU、16 GB 内存 | `evidence/S03-doctor.png` | 实际使用 4 线程，`num_workers=0` |
| 测试全部通过 | `evidence/tests.txt`、`evidence/S02-tests.png` | `Ran 14 tests ... OK` |
| 训练速度 | `evidence/benchmark-cpu.txt` | 每步 0.0578 s，17713 token/s，2000 步纯计算估计约 115.6 s |

---

## 三、数据准备与治理

| 结论 | 证据文件 | 核对要点 |
| --- | --- | --- |
| 数据由本机生成，未下载外部语料 | `evidence/prepare.txt`、`evidence/S04-prepare.png` | `prepare --seed 42` 输出，生成器版本与 seed |
| 训练/验证/测试按 case_id 划分 | `data/manifest.json` | `split_unit` 为 case，`case_ids` 三组互斥 |
| 各划分样本数 | `data/manifest.json` | train 1152/576/576，val 144/72/72，test 144/72/72（依次为 pretrain/sft/dpo） |
| 跨划分无案例重叠 | `evidence/data-inspection.txt`、`evidence/S05-inspect-data.png` | `cross_split_case_overlap=0` |
| 跨划分完整短文无重复 | `evidence/S05-inspect-data.png` | `cross_split_pretrain_text_overlap` 三项均为 0 |
| 无未知字符 | `evidence/S05-inspect-data.png` | `unknown_tokens=0` |
| 偏好对长度差为零 | `evidence/S05-inspect-data.png` | `preference_length_difference_min/max` 均为 0 |
| 词表规模与来源 | `data/manifest.json`、`data/tokenizer.json` | `vocab_size=276`，`vocab_source` 仅取自 train 材料 |
| 数据指纹 | `data/manifest.json` | `dataset_sha256`、`tokenizer_sha256`、各文件 SHA-256 |
| 偏好对内容合理 | `evidence/S15a-dpo-pairs.png` | 前 5 组 PROMPT / CHOSEN / REJECTED 逐条可读 |

---

## 四、从零预训练（20 分项）

| 结论 | 证据文件 | 核对要点 |
| --- | --- | --- |
| 模型参数规模 | `evidence/S07-model.png` | 845,056 参数，4 层 / d_model 128 / 4 heads / FFN 512 |
| 从随机初始化开始，未加载任何预训练权重 | `runs/pretrain/summary.json` | `source_checkpoint=None` |
| 实际跑满 2000 步 | `runs/pretrain/summary.json` | `actual_steps=2000`，`stop_reason=steps_completed` |
| 损失真实下降 | `evidence/S10-pretrain-summary+S11-pretrain-loss.png` | 终端逐步输出 step 100 至 2000 的 train/val 损失 |
| 初始与最佳验证损失 | `runs/pretrain/summary.json` | `initial=5.6465`，`best=0.1716`，`best_step` |
| 三个检查点齐全 | `runs/pretrain/` | `initial.pt`、`best.pt`、`last.pt`、`metrics.jsonl`、`summary.json` |
| 逐 token 训练记录 | `runs/pretrain/metrics.jsonl` | 每行一个 JSON，含 step、train、val 损失与 token 计数 |
| 训练耗时 | `runs/pretrain/summary.json` | `elapsed_seconds≈50.4`，与 benchmark 估计同数量级 |
| 训练后能续写 | `evidence/S12-pretrain-gen.png`、`reports/pretrain-completion.json` | prompt 为「杭州今天」，输出原文未做任何替换 |
| 预训练阶段尚不能回答问题 | `reports/base-instruction.json`、`evidence/先让基础模型回答同一问题.png` | 同一问答 prompt 下输出缺少「建议：」前缀 |
| 损失曲线 | `reports/loss.svg`、`evidence/S18-loss-curve.png` | 三面板独立绘制，pretrain 面板从 5.6 降到 0.17 |

---

## 五、SFT（13 分项）

| 结论 | 证据文件 | 核对要点 |
| --- | --- | --- |
| 从预训练检查点继承 | `runs/sft/summary.json` | `source_checkpoint.path=...\runs\pretrain\best.pt`，`stage=pretrain`，`step=2000`，附 SHA-256 |
| 来源权重可追溯 | `runs/sft/summary.json` | `source_checkpoint.sha256` 与 `runs/pretrain/best.pt` 实算值一致 |
| 只对回答与 EOS 计算损失 | `runs/sft/summary.json` | `target_tokens_total=156115` 明显小于 `input_tokens_total=306976` |
| 遮罩实现正确 | `tinyllm/tasks.py` 的 `answer_example` | `labels[:len(prefix)-1] = IGNORE`，保留首个回答 token |
| 完整训练 800 步 | `runs/sft/summary.json` | `actual_steps=800`，`stop_reason=steps_completed` |
| 验证损失大幅下降 | `runs/sft/summary.json` | `initial_validation_loss=0.4949` → `best=0.0001` |
| 三个检查点与日志齐全 | `runs/sft/` | `initial.pt`、`best.pt`、`last.pt`、`metrics.jsonl`、`summary.json` |
| SFT 后回答规范 | `reports/sft-instruction.json`、`evidence/S14-sft-gen.png` | 输出「建议：携带雨伞，注意防滑；到达图书馆后遵守秩序。」 |
| 摘要关键字段 | `evidence/S13-sft-summary.png` | 终端中 `stage=sft`、`source_checkpoint`、`actual_steps` |
| 训练耗时 | `runs/sft/summary.json` | `elapsed_seconds≈19.5` |

---

## 六、DPO（13 分项）

| 结论 | 证据文件 | 核对要点 |
| --- | --- | --- |
| 使用 chosen/rejected 偏好对 | `data/dpo-train.jsonl`、`evidence/S15a-dpo-pairs.png` | 每行含 prompt / chosen / rejected |
| policy 从 SFT 继承 | `runs/dpo/summary.json` | `source_checkpoint.path=...\runs\sft\best.pt`，`stage=sft`，`step=800` |
| reference 从同一 SFT 权重建立并冻结 | `tinyllm/engine.py` 第 128–129 行 | `copy.deepcopy(model).eval()` 后 `requires_grad_(False)`，且不入 optimizer |
| 冻结有数值证据 | `runs/dpo/summary.json` | `reference_frozen=True`，`reference_max_abs_change=0.0`，`reference_parameters_have_grad=False` |
| 初始损失等于 ln 2 | `runs/dpo/summary.json`、`evidence/S16-dpo-initial-loss.png` | `initial_validation_loss=0.6931471824645996` |
| 真实 DPO 目标参与更新 | `tinyllm/tasks.py` 的 `dpo_loss` | `-log sigmoid(beta * (policy_gap - reference_gap))`，回答概率为序列 SUM |
| beta 配置 | `runs/dpo/summary.json` | `beta=0.1` |
| 完整训练 200 步 | `runs/dpo/summary.json` | `actual_steps=200`，`stop_reason=steps_completed` |
| 损失下降 | `runs/dpo/summary.json` | `initial=0.6931` → `best=0.0007` |
| 检查点与日志齐全 | `runs/dpo/` | `initial.pt`、`best.pt`、`last.pt`、`metrics.jsonl`、`summary.json` |
| 训练耗时 | `runs/dpo/summary.json` | `elapsed_seconds≈9.7` |

---

## 七、推理与阶段对照（18 分项）

| 结论 | 证据文件 | 核对要点 |
| --- | --- | --- |
| 三阶段在同一 test 切片上比较 | `reports/stages.json`、`evidence/S17-stages.png` | `split=test`，`max_samples=32`，同一解码设置 |
| 预训练指标 | `reports/stages.json` | `text.nll=0.1724`，`perplexity=1.1882`，`rule_correct=0.40625` |
| SFT 指标 | `reports/stages.json` | `text.nll=0.4654`，`perplexity=1.5926`，`rule_correct=1.0` |
| DPO 指标 | `reports/stages.json` | `text.nll=1.9038`，`perplexity=6.7113`，`rule_correct=1.0` |
| 指令回答 NLL | `reports/stages.json` | 三阶段 `instruction_answer.mean_token_nll` |
| 偏好胜率 | `reports/stages.json` | `preference.chosen_gt_rejected_rate` 与 `mean_logp_gap` |
| 固定测试集未参与调参 | 本项目所有 `train` 命令 | 训练与选优只用 val（`selection_split=val`），test 仅在 D08 后使用 |
| 逐例生成记录 | `reports/stages.json` 的 `generation_samples` | 每条含 case_id、prompt、expected、模型原文与规则/格式判定 |
| 失败案例 | `evidence/S19-failures.png` | pretrain 32/32 失败，sft 与 dpo 均 0/32 |
| 诊断输入 | `reports/diagnostic-1.json`、`-2.json`、`-3.json`、`evidence/S20-diagnostics.png` | 三条改写问法的实际输出与 `prompt_unknown_tokens` |
| DPO 后语言建模回退 | `reports/stages.json`、`evidence/S17-stages.png` | 困惑度 1.5926 → 6.7113 |
| 损失曲线三面板 | `reports/loss.svg` | pretrain 短文 CE、SFT 回答 CE、DPO 偏好 pair loss 分开绘制 |

---

## 八、规模对照

| 结论 | 证据文件 | 核对要点 |
| --- | --- | --- |
| 两档配置参数差约 6.7 倍 | `evidence/S21-scale.png` | small 125,952；cpu 845,056 |
| 两档实际步数一致 | `evidence/S21-scale.png` | 均为 `actual_steps=200`，`stop_reason=steps_completed` |
| 同 token 预算下的对比 | `evidence/S21-scale.png` | context 128、batch 8 相同，故每步有效 token 相同 |
| 大档验证损失更低 | `reports/size-comparison.json`、`evidence/S21-scale.png` | small nll=2.4533，cpu nll=0.7105（val，16 样本） |
| 两档耗时 | `evidence/S21-scale.png` | small 1.76 s，cpu 5.39 s |
| 仅两点不足以拟合规模规律 | 本表本身 | 两个配置只能报告「本数据与预算下的差异」 |

---

## 九、AI 辅助与人工核验

| 结论 | 证据文件 | 核对要点 |
| --- | --- | --- |
| 三次 AI 辅助均有记录 | `evidence/ai-review.md` | 遮罩审查、参考模型冻结审查、结论审查 |
| 每次辅助都有可运行验证 | `evidence/ai-review.md` | 遮罩看 token 比值、冻结看 max_abs_change、结论看诊断输出 |
| 未让 AI 修改训练代码 | `evidence/ai-review.md` 边界说明 | 仅阅读与解释 |

---

## 十、复现与提交完整性

| 结论 | 证据文件 | 核对要点 |
| --- | --- | --- |
| 源码齐全 | `lab.py`、`tinyllm/`、`tests/` | 模型、数据、训练、推理、评估、绘图与测试 |
| 配置齐全 | `configs/cpu.json`、`small.json`、`smoke.json` | 三档配置 |
| 本次主线配置 | `evidence/training-config.txt` | `configs/cpu.json` |
| 随机种子 | 各 `runs/*/summary.json` | `seed=42` |
| 三阶段权重与日志 | `runs/pretrain/`、`runs/sft/`、`runs/dpo/` | 每个目录 9 个文件 |
| 汇总图表 | `reports/stages.json`、`reports/loss.svg` | 评估结果与损失曲线 |
| 依赖清单 | `requirements-cpu.txt`、`requirements.txt`、`evidence/environment.txt` | torch 走 CPU 索引，matplotlib 走 PyPI |
| 截图清单 | `evidence/S01` 至 `S21` 及补充图 | 共 26 张 |
| 未包含虚拟环境与缓存 | 提交包 | 已排除 `.venv/`、`__pycache__/`、`installers/`、`wheelhouse/` |
| 无密钥与隐私数据 | 全项目 | 未使用任何 API Key，数据为本机合成 |

---

## 十一、一处需要特别说明的指标口径

SFT 的 `initial_validation_loss` 为 0.4949，而预训练结束时的短文 CE 为 0.1716，后者数值更小。
这并不是「SFT 让模型变差」，两者衡量的对象不同：

- 预训练的 0.1716 是**短文全部目标字符**的交叉熵
- SFT 的 0.4949 是**回答 token（含 EOS）**的交叉熵，prompt 不计入

两套数字的分母与目标位置都不相同，不能直接排名。同理，DPO 的 `dpo_pair_loss` 是偏好对的
损失，与上述两种交叉熵都不是同一含义。报告第 7 节专门就此作了区分。

对应证据：`runs/pretrain/summary.json`、`runs/sft/summary.json`、`runs/dpo/summary.json`
中的 `selection_metric` 字段分别为 `token_cross_entropy`、`token_cross_entropy`、`dpo_pair_loss`。
