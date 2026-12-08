# AI 辅助与人工核验记录

本文件按手册 D10.3 节模板记录三次 AI 辅助过程。每次均说明我要求 AI 做什么、AI 的建议、
我自己采纳或拒绝了什么、用什么命令验证、以及仍然不确定的地方。所有验证命令均使用本项目
`.venv\Scripts\python.exe`，未改动系统 Python、PATH 或其他项目环境。

---

## 记录一：SFT 响应遮罩代码审查

**日期与实验阶段**：2026-12-06，D05 SFT 阶段，正式训练前。

**使用的工具与模型**：ZCode 编程助手（DeepSeek 模型）。

**问题或提示词摘要**：请审查 `tinyllm/tasks.py` 中 `answer_example` 函数的标签错位逻辑，
逐行说明 labels 数组的每个位置对应原序列的哪个字符，并指出第一个回答 token 应由哪个位置的
输入预测。同时确认 prompt 与 padding 是否会被计入 SFT 损失。

**允许修改的文件**：只允许阅读 `tinyllm/tasks.py`、`tinyllm/common.py`、`tinyllm/engine.py`，
不允许修改任何文件。

**AI 的建议摘要**：
AI 指出该函数的关键是三步。第一步 `prefix = [bos] + encode(prompt)`，
`ids = prefix + encode(response) + [eos]`，拼接后整条序列长度比 labels 多一个。
第二步 `labels = ids[1:]`，即 labels[j] 对应原序列的 ids[j+1]，也就是「用第 j 个位置的输入
预测第 j+1 个位置的字符」。第三步 `labels[:len(prefix)-1] = IGNORE`，把前缀部分全部置为忽略值。

AI 特别强调遮罩长度的写法：首个回答 token 在 ids 中的下标是 `len(prefix)`，
它对应的 label 下标是 `len(prefix)-1`。因此遮罩必须写到 `len(prefix)-1`（不含）为止，
保留从 `len(prefix)-1` 开始的位置。如果写成 `labels[:len(prefix)]`，就会把首个回答 token
一起屏蔽，模型将永远学不到回答的第一个字。

**本人采纳、修改或拒绝的内容及理由**：
全部采纳，未修改。我原本以为遮罩应该写 `[:len(prefix)]`，AI 的解释让我意识到这会少监督一个
位置。我按 AI 指出的逻辑手工核验了一遍：假设 prompt 编码后长度为 5（含 bos 后 prefix 长度 6），
则回答首字在 ids[6]，对应 labels[5]，遮罩写到 4。与代码的 `len(prefix)-1 = 5` 一致，确认正确。

对于 padding 部分，AI 说明 `collate` 函数把 labels 初始化为全 IGNORE，只按实际长度填入，
因此补齐位置天然不参与损失，无需额外处理。我核对了 `collate` 的实现，确认属实。

**验证命令与实际结果**：

```powershell
& '.\.venv\Scripts\python.exe' -c "import subprocess, sys; sys.exit(subprocess.call([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], stderr=subprocess.STDOUT))"
```

结果：`Ran 14 tests ... OK`，其中包含 SFT shift、回答、EOS、padding 相关的检查项。

本机实际训练后，`runs/sft/summary.json` 给出：

```
target_tokens_total = 156115
input_tokens_total  = 306976
```

有效目标 token 数约为输入位置数的一半，与我手算的「prompt 部分被遮罩掉、只保留回答与 EOS」
的比例吻合。这是遮罩生效的数值证据，不只是代码阅读的结论。

**仍然不确定的问题**：遮罩按 token 位置生效，但本实验是字符级编码，一个汉字对应一个 token，
因此「token 数」与「字数」等价。若换成 BPE 子词编码，同一句回答的 token 数会变化，
此时 `target_tokens_total` 与字数的关系不再直接可比。这一点在本实验规模下不影响结论，
但推广到真实分词器时需要注意。

---

## 记录二：DPO 参考模型冻结机制审查

**日期与实验阶段**：2026-12-06，D06 DPO 阶段，正式训练前。

**使用的工具与模型**：ZCode 编程助手（DeepSeek 模型）。

**问题或提示词摘要**：请审查 `tinyllm/engine.py` 与 `tinyllm/tasks.py` 中的 DPO 实现，
回答四个问题。第一，policy 与 reference 分别从哪里初始化。第二，reference 通过哪些机制
被冻结。第三，初始时 DPO 损失应当是多少，为什么。第四，`dpo_loss` 中对回答概率用的是
求和还是求平均，与原始 DPO 论文是否一致。

**允许修改的文件**：只允许阅读 `tinyllm/engine.py`、`tinyllm/tasks.py`，不允许修改文件。

**AI 的建议摘要**：
AI 说明 policy 与 reference 都从同一个 SFT 检查点建立。`engine.py` 第 128 行
`reference = copy.deepcopy(model).eval()` 在加载 SFT 权重之后立刻深拷贝，第 129 行
`reference.requires_grad_(False)` 关闭全部参数的梯度。由于 reference 从未被加入 optimizer
的参数列表，即使不关梯度也不会被更新，两道措施叠加。

关于初始损失，AI 指出标准 sigmoid DPO 的损失是
`-log sigmoid(beta * (policy_gap - reference_gap))`。当 policy 与 reference 完全相同时，
两个 gap 相等，差值恒为 0，于是 `-log sigmoid(0) = -log(0.5) = ln 2 ≈ 0.6931`。
这是目标函数的数学基线，与模型质量无关，不能说成「正确答案率 69.3%」。

关于求和方式，AI 确认 `response_logps` 采用的是「只对回答与 EOS 的 log 概率求和、
不除以长度」的形式，与原始 DPO 论文的序列对数概率定义一致。

**本人采纳、修改或拒绝的内容及理由**：
采纳，未修改。我特别核对了「求和而非平均」这一点，因为如果对长度取平均，偏好对中
长短不同的回答就会被隐性加权。本实验的偏好对在生成本身已保证字符长度逐对相等，
我运行检查命令确认 `preference_length_difference_min` 与 `preference_length_difference_max`
都是 0，因此长度差异这个混淆因素在本数据上被排除。

**验证命令与实际结果**：

```powershell
& '.\.venv\Scripts\python.exe' lab.py train --stage dpo --config configs/cpu.json --init runs/sft/best.pt --steps 200 --beta 0.1 --out runs/dpo --max-seconds 1800
```

结果：终端首行输出 `dpo step=0 train=0.6931 val=0.6931`，与 ln 2 的理论值吻合到小数点后四位。
`runs/dpo/summary.json` 中进一步给出三项冻结证据：

```
initial_validation_loss         = 0.6931471824645996
reference_frozen                = True
reference_max_abs_change        = 0.0
reference_parameters_have_grad  = False
source_checkpoint               = runs\sft\best.pt  (stage=sft, step=800)
```

`reference_max_abs_change` 为 0.0 表示训练 200 步之后，reference 的每一个张量
与训练开始时逐元素比较，最大绝对差值仍为零。这是「reference 确实没被更新」的直接证据，
比只看 `requires_grad` 更硬。

**仍然不确定的问题**：本实验实现的是原始 sigmoid DPO，没有实现 IPO、KTO 等其他偏好优化
变体，也没有在线奖励模型。因此它可以说明「偏好对能通过相对概率差更新 policy」，
但不能说明其他偏好优化方法在本数据上的表现，也不能说明它等价于 RLHF 或在线强化学习。

---

## 记录三：对实验结论的审查

**日期与实验阶段**：2026-12-06，D08 评估阶段，test 对比完成之后。

**使用的工具与模型**：ZCode 编程助手（DeepSeek 模型）。

**问题或提示词摘要**：我的三阶段 test 对比结果如下，请审查我的解读是否成立。
预训练文本困惑度 1.19，SFT 升到 1.59，DPO 升到 6.71；但规则正确率从预训练的 0.406
升到 SFT 和 DPO 的 1.0。我打算在报告里写「SFT 学会了格式，DPO 损害了语言建模能力」。
请指出这个说法哪里过强、哪里需要补证据。

**允许修改的文件**：不允许修改任何文件，只做解读审查。

**AI 的建议摘要**：
AI 认为方向正确，但有三处表述过强或需要限定。

第一，「DPO 损害了语言建模能力」应当限定为「在本实验合成语料上、以字符级交叉熵衡量时
出现回退」。因为 DPO 的优化目标只约束 chosen 相对 rejected 的概率差，并不约束对其他文本的
建模，回退是预期的副作用，但用「损害能力」这种笼统说法会超出证据范围。

第二，规则正确率从 0.406 升到 1.0 这个跃升需要警惕评估口径。本实验的规则判定是「输出含
两条必要关键词且不含两条禁止关键词」，是一个非常窄的字符串匹配。1.0 只能说明模型学会了
这个模板，不能说明它理解了天气与建议的因果关系。我手上的诊断实验正好支持这个判断。

第三，SFT 之后文本困惑度从 1.19 升到 1.59，这个也要解释，不能只讲 DPO 的回退。原因是
SFT 只对回答部分计算损失，模型的参数被拉向「问答格式」，对连续短文的建模自然会变差。
这是训练目标切换的正常结果。

AI 还提醒：不能把三个阶段的 loss 数值放在一起排名，因为它们的分母、目标与量纲不同。
预训练是短文全部目标字符的交叉熵，SFT 是回答 token 的交叉熵，DPO 是偏好对的损失。

**本人采纳、修改或拒绝的内容及理由**：
三条全部采纳。我原先确实打算写「DPO 损害语言能力」，按建议改为限定表述。
第三条尤其提醒了我：我原来只盯着 DPO 的回退，忽略了 SFT 阶段困惑度已经上升，
这是同等重要、且更容易解释的现象。

对于 AI 提出「规则正确率 1.0 不能说明理解」，我用自己已有的诊断结果做了独立核验：

- 问「杭州今天下雨，我要去图书馆，请给出出行建议」，输出「建议：携带雨伞，注意防滑；到达图书馆后遵守秩序。」
- 问「昆明今天下雨，去图书馆。有什么建议」，输出完全相同的句子，且 `prompt_unknown_tokens = 1`
- 问「杭州今天下雨，先去图书馆再去操场。有什么建议」，只把目的地替换为操场，其余照旧

「昆」字不在 276 词的词表内，模型无法理解这个城市，却仍然套用同一句模板。这直接印证了
AI 的判断：规则正确率衡量的是模板契合度，不是语义理解。因此我在报告中把这一节写成
「模型学到了模板，未学到规则的条件依赖」。

**验证命令与实际结果**：

```powershell
& '.\.venv\Scripts\python.exe' lab.py compare --checkpoints runs/pretrain/best.pt runs/sft/best.pt runs/dpo/best.pt --split test --max-samples 32 --out reports/stages.json
```

结果（节选）：

```
split = test   max_samples = 32
pretrain  text.nll = 0.1724  perplexity = 1.1882  rule_correct = 0.40625
sft       text.nll = 0.4654  perplexity = 1.5926  rule_correct = 1.0
dpo       text.nll = 1.9038  perplexity = 6.7113  rule_correct = 1.0
```

诊断输出保存在 `reports/diagnostic-1.json`、`diagnostic-2.json`、`diagnostic-3.json`。

**仍然不确定的问题**：test 切片只有 32 条，规则正确率从 0.406 到 1.0 的跃升幅度很可能被
小样本放大。我没有做多种子重复，因此无法给出这个跃升的置信区间。这一点在报告的限制一节
如实写明，没有把单一运行的数值当成稳定结论。

---

## 关于 AI 辅助边界的说明

三次辅助均只做阅读、解释与审查，未让 AI 修改任何训练代码、数据划分或测试文件。
所有训练、评估、诊断命令都是我在本机按手册执行并保留原始输出。

AI 的建议我一律要求能落到可运行的验证上：遮罩看 `target_tokens` 与 `input_tokens` 的比值，
冻结看 `reference_max_abs_change`，结论看诊断实验的实际输出。凡是无法验证的说法，
我没有写进报告。

本记录不含任何密钥、账号令牌或个人隐私内容。
