# tiny-llm-lab：用 CPU 走完一个微型语言模型实验

同学们会先让模型学习“下一字”，再学习按问题给出回答，最后用成对回答表达偏好。这三个阶段共用一个随机初始化的 decoder-only Transformer 和一个字符词表。项目不下载数据或预训练权重，不需要 GPU，不调用在线模型；允许使用 AI 辅助阅读和修改，但请亲自核验标签、掩码、数据划分和实验证据。

建议用两周、20–40 小时完成实验。先用 smoke 检查三阶段流程，再测量本机速度、完成正式训练与小规模对照，并结合[理论讲义](../理论讲义.md)解释结果。操作顺序见[实验手册](../../实验手册.md)，报告与证据要求见[评分标准](../../实验报告提交及评分标准.md)。

## 1. 安装与环境检查

使用 **Windows 11 x64 + Windows PowerShell 5.1 + Python 3.12 + 项目内 `.venv` + PyTorch 2.11.0 CPU**，面向四核 CPU 和 16 GB 内存。先按[实验手册 D01](../../实验手册.md)复制项目并检查是否已有 Python 3.12；没有时，将官方 Python 3.12.10 Windows 运行包解压到项目 `.runtime`，再创建项目内 `.venv`。基础运行时、依赖与结果均保存在个人项目内，不注册默认解释器、不修改 PATH，也不影响其他项目。

工作目录默认 `$env:USERPROFILE\aid-tiny-llm-学号`；学号沿用课程规则 `^[0-9A-Za-z_-]{4,32}$`，支持 4~32 位数字、英文字母、下划线和连字符。课程身份工具 `student_identity.py` 随本项目使用，本作业 `EXPERIMENT_ID=99`；环境和最终阶段身份截图要求见评分文档。身份标记不能替代训练证据。

以下速查用于**已按手册创建 `.venv`、进入有 `lab.py` 的个人项目根目录**之后。在普通 Windows PowerShell 5.1 粘贴整块；`. { ... }` 保留当前会话变量并在错误时停止本块，无需执行 `.ps1`。所有 Python 命令显式调用项目解释器，无需激活环境或修改 PATH、执行策略。新窗口先按[实验手册 D10](../../实验手册.md)进入原项目并恢复当前会话设置。

```powershell
. {
$ErrorActionPreference = 'Stop'
# UTF-8 设置只影响当前窗口及其子进程。
$env:PYTHONNOUSERSITE = '1'
Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
foreach ($AID_PipVariable in @('PIP_TARGET','PIP_PREFIX','PIP_USER','PIP_ROOT','PIP_INDEX_URL','PIP_EXTRA_INDEX_URL','PIP_NO_INDEX')) {
  Remove-Item ('Env:' + $AID_PipVariable) -ErrorAction SilentlyContinue
}
$env:PIP_CONFIG_FILE = 'NUL'
$env:PIP_REQUIRE_VIRTUALENV = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
$OutputEncoding = New-Object System.Text.UTF8Encoding($false)
[Console]::OutputEncoding = $OutputEncoding
& '.\.venv\Scripts\python.exe' -c "import sys, site; print(sys.executable); print('ENABLE_USER_SITE:', site.ENABLE_USER_SITE); assert sys.version_info[:2] == (3, 12); assert sys.prefix != sys.base_prefix; assert site.ENABLE_USER_SITE is False"
if ($LASTEXITCODE -ne 0) { throw 'Python 版本或用户级包隔离检查失败。' }
& '.\.venv\Scripts\python.exe' -m pip install -r requirements-cpu.txt --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { throw 'CPU torch 安装失败。' }
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.txt --index-url https://pypi.org/simple
if ($LASTEXITCODE -ne 0) { throw '其他依赖安装失败。' }
& '.\.venv\Scripts\python.exe' -m pip check
if ($LASTEXITCODE -ne 0) { throw '依赖检查失败。' }
& '.\.venv\Scripts\python.exe' lab.py doctor
if ($LASTEXITCODE -ne 0) { throw 'doctor 失败。' }
}
```

默认创建的 `.venv` 隔离用户级与系统级第三方包，不使用 `--system-site-packages`。上面的检查确认当前解释器位于虚拟环境、Python 为 3.12 且用户级包读取已关闭；失败时返回手册 D01 核对解释器和环境创建步骤。安装包时始终使用项目解释器的 `-m pip`，不使用 `--user`，也不卸载或更新原有环境的包。

两份 requirements 必须分别安装：`torch==2.11.0` 使用[官方 CPU index](https://pytorch.org/get-started/previous-versions/#v2110)；`matplotlib==3.9.2` 使用通常的包索引。请勿把 CPU index 传给 matplotlib。项目环境已有匹配依赖时不必重复安装。每次 Python 调用后检查原生退出码；`$ErrorActionPreference` 不能代替检查。日志的 UTF-8 保存方法与测试 stderr 包装见手册 D01。

`doctor` 输出实际 Python、torch、matplotlib、平台以及版本是否匹配。所有模型与 tensor 固定 CPU/float32，计算线程不超过 4，interop 线程为 1。代码直接在主进程组 batch，不启动 DataLoader worker，等价于 `num_workers=0`。即使机器有 GPU，也不会启用它。训练速度用下节的 `benchmark` 在本机测量。

## 2. 先准备数据，再看模型

```powershell
. {
& '.\.venv\Scripts\python.exe' lab.py prepare --seed 42
if ($LASTEXITCODE -ne 0) { throw 'Python 运行失败，请先处理错误再继续。' }
& '.\.venv\Scripts\python.exe' lab.py inspect-data
if ($LASTEXITCODE -ne 0) { throw 'Python 运行失败，请先处理错误再继续。' }
& '.\.venv\Scripts\python.exe' lab.py inspect-model --config configs/cpu.json
if ($LASTEXITCODE -ne 0) { throw 'Python 运行失败，请先处理错误再继续。' }
& '.\.venv\Scripts\python.exe' lab.py benchmark --config configs/cpu.json --warmup 10 --steps 50
if ($LASTEXITCODE -ne 0) { throw 'Python 运行失败，请先处理错误再继续。' }
}
```

`prepare` 生成原创中文校园天气/出行材料，完全在本地执行。同一 seed、代码版本与材料序列化产生相同文件字节和摘要。已有相同数据可再次检查；已有不同或被改坏的数据会报错，请改用新目录，例如 `& '.\.venv\Scripts\python.exe' lab.py prepare --seed 42 --data-dir data-v2`，并在后续命令使用相同的 `--data-dir data-v2`。不需要删除原实验。

案例是 8 个城市 × 3 个时间 × 6 个天气 × 5 个目的地，共 720 个组合。先打乱 case_id，再按 80/10/10 划分，最后分别生成三种材料：

| 划分 | case_id 数 | pretrain 短文数 | SFT 问答数 | DPO 偏好对数 |
|---|---:|---:|---:|---:|
| train | 576 | 1152 | 576 | 576 |
| val | 72 | 144 | 72 | 72 |
| test | 72 | 144 | 72 | 72 |

每条预训练短文都含完整 city/time/weather/scene 组合。`inspect-data` 核验三阶段的 case_id 集合一致、不同 split 无案例交集、预训练完整文本的三组跨 split 交集均为 0、所有材料无未知字、偏好对的长度差为 0。不要仅凭 case_id 不重叠就判断没有全文重复。

字符词表仅使用 **三类 train 材料中的 text/prompt/response/chosen/rejected**，不从 val/test 补字。包含 PAD/BOS/EOS/UNK 四个固定控制符，三阶段共用一个 tokenizer；这不是通用中文分词器。词表含 train rejected 中的字符，只意味着模型能表示这些字，不表示预训练或 SFT 会学习 rejected 作为正确答案。外部 prompt 中未知字会被编码为 UNK，报告会计数。

`manifest.json` 保存生成器版本、seed、完整分组、数量、每个材料文件与 tokenizer 文件的 SHA-256、词表摘要和数据集摘要。数据集摘要使用稳定 JSON 内容计算，不包含时间戳。每次训练和独立评估都重新读取材料文件字节计算 SHA-256，再与 checkpoint 内保存的清单核对；不是只信任旧 manifest。完整性核验会读取 test 文件字节做摘要，但训练 batch、训练中验证和 best 选择都不使用 test 内容计算损失。

默认数据生成文件：

```text
data/
  manifest.json
  tokenizer.json
  pretrain-train.jsonl   pretrain-val.jsonl   pretrain-test.jsonl
  sft-train.jsonl        sft-val.jsonl        sft-test.jsonl
  dpo-train.jsonl        dpo-val.jsonl        dpo-test.jsonl
```

### 固定、有效的提问

下面的换行是一个真实 LF 字符，不能把反斜杠和字母 n 当成两个普通字符传给模型：

```text
问：杭州今天下雨，去图书馆。有什么建议？
答：
```

seed 42 时它属于 train，`case-0005` 的目标回答为：

```text
建议：携带雨伞，注意防滑；到达图书馆后遵守秩序。
```

这是检查能否学习训练任务的展示 prompt，不是留出泛化证据。留出自由生成请查看 `evaluate/compare` 的逐条生成记录。换 seed 后该案例可能属于其他 split，`inspect-data` 会报告实际位置。

### 三种配置

| 配置 | 层数 | d_model | heads | FFN | context | batch | seed 42 实际参数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `configs/cpu.json` | 4 | 128 | 4 | 512 | 128 | 8 | 845,056 |
| `configs/small.json` | 2 | 64 | 4 | 256 | 128 | 8 | 125,952 |
| `configs/smoke.json` | 1 | 32 | 4 | 128 | 64 | 4 | 23,648 |

seed 42 的词表为 276。输入 embedding 与输出 head 绑定为同一个 Parameter；参数按唯一对象计数。采用可学习位置嵌入、Pre-LN 残差、GELU 和因果自注意力，省略 dropout，便于同学定位数学关系。`inspect-model` 的实际打印值才是其他数据版本的依据。

`benchmark` 测满 context 的预训练 forward/backward/optimizer，报告秒/步、token/秒与 2000 步纯计算估计。不包括验证和保存，也不能直接当作 SFT/DPO 时间：本项目短文及问答长度不同，DPO 还要运行冻结 reference。

## 3. 训练三个阶段

先完成第 6 节的短流程，确认测试通过且三个阶段均保存了检查点与日志，再使用标准预算：

```powershell
. {
& '.\.venv\Scripts\python.exe' lab.py train --stage pretrain --config configs/cpu.json --steps 2000 --out runs/pretrain --max-seconds 3600
if ($LASTEXITCODE -ne 0) { throw 'Python 运行失败，请先处理错误再继续。' }
& '.\.venv\Scripts\python.exe' lab.py train --stage sft --config configs/cpu.json --init runs/pretrain/best.pt --steps 800 --out runs/sft --max-seconds 1800
if ($LASTEXITCODE -ne 0) { throw 'Python 运行失败，请先处理错误再继续。' }
& '.\.venv\Scripts\python.exe' lab.py train --stage dpo --config configs/cpu.json --init runs/sft/best.pt --steps 200 --beta 0.1 --out runs/dpo --max-seconds 1800
if ($LASTEXITCODE -ne 0) { throw 'Python 运行失败，请先处理错误再继续。' }
}
```

每步从 train 有放回抽取一个 batch。默认 seed 42；默认每 100 步与最后一步，用 val 的前 16 条该阶段原始材料计算验证损失，按验证损失选 `best.pt`，从不按 test 选。`best.pt` 也可能是初始模型，若后续 val 没有改善。可使用 `--eval-every`、`--eval-samples` 调整验证预算；比较实验应保持相同验证设置。

预训练只对 train 短文的下一字优化。每篇加 BOS/EOS，按 context 分块，相邻块重叠一个 token，以覆盖所有下一字目标。SFT 从 pretrain 初始化；输入为 BOS + prompt + response + EOS，经过下一字 shift 后，**只有 response 与 EOS 的目标位置参与 CE**，prompt/padding 为 `-100`，不会静默截断超长答案。

DPO 从 SFT 初始化 policy 和完全相同的 reference。reference 使用 eval 模式、`requires_grad=False`、`no_grad`，不进入 optimizer；本项目没有参考概率缓存。对 chosen/rejected 回答（含 EOS）分别计算序列 **SUM log probability**，优化：

```text
L = mean(-log sigmoid(beta * [(logp_policy(chosen)-logp_policy(rejected))
                             -(logp_reference(chosen)-logp_reference(rejected))]))
```

默认 beta 为 0.1。同源初始化使初始 loss 约为 ln(2)=0.693147。这里执行原始 sigmoid DPO，不是再次 SFT，也没有在线奖励模型、环境交互或真实 RLHF/GRPO。chosen/rejected 只改变同一天气的两条核心建议，其余结构相同，字符长度逐对相等，减少显眼的长度混淆；这仍不能消除所有词频、措辞或模板偏差。

### 每个 run 的文件与停止语义

```text
runs/pretrain/              # sft 与 dpo 同样结构
  initial.pt               # 本阶段 step 0；DPO 与 SFT 来源权重相同
  best.pt                  # 当前阶段 val 最小损失
  last.pt                  # 实际停止时模型
  metrics.jsonl
  summary.json
  config.json
  tokenizer.json
  manifest.json
```

checkpoint 包含权重、配置及摘要、tokenizer 及摘要、完整 manifest、stage/step/seed、来源 checkpoint 的绝对路径与 SHA-256，以及 DPO beta。source 路径用于追溯，搬移 checkpoint 不要求原路径仍存在；模型本身不包含优化器恢复状态，本 CLI 不提供 resume。

接续阶段严格检查来源 stage、完整 config、数据文件内容和 tokenizer。不同大小模型不能互接；small 对照也必须独立走完整三阶段。已有 `--out` 即使为空也报错，请用 `runs/pretrain-02` 等新目录保留前一轮证据。

`--max-seconds` 为软截止：计时从阶段训练/验证开始，截止后不启动新步，完成已开始的步、最终验证和保存，因此保存完成时间可能超过上限。Ctrl+C 在训练循环中同样会保存。`summary.json` 记录 requested/actual steps、stop_reason、status、completed_requested_steps、初始/末尾/最佳 val loss 和 best_step。正常早停返回 0 只表示成功保存，不表示完成计划步数；应检查 `status: stopped_early`。损失或梯度非有限时保存 `status: failed` 并返回非零，不能把这轮当成完成。

`metrics.jsonl` 的 CE 按有效目标 token 计算，DPO 按偏好对计算。记录 `batch_target_tokens`、累计 `target_tokens_total` 与 `input_tokens_total`：前者是优化用目标数，后者包含 padding 的实际输入位置数；DPO 两边都计入，reference 的额外前向计算不重复计入语料 token 预算。不要把这两个 token 计数混作同一指标。

标准模型与 small 的 context/batch 相同。相同数据、seed、步骤与阶段设置会抽取相同序列，具有相同实际目标 token 预算。若时间限制导致两者实际步数不同，应据 summary/logs 对齐实际 token 预算后再比较；相同墙钟时间属于另一种实验。smoke 的 context/batch 较小，仅用于检查流程，不作为大小对照。

## 4. 评估、自由生成与图表

```powershell
. {
& '.\.venv\Scripts\python.exe' lab.py evaluate --checkpoint runs/pretrain/best.pt --split val --max-samples 32 --out reports/pretrain-val.json
if ($LASTEXITCODE -ne 0) { throw 'Python 运行失败，请先处理错误再继续。' }
& '.\.venv\Scripts\python.exe' lab.py compare --checkpoints runs/pretrain/best.pt runs/sft/best.pt runs/dpo/best.pt --split test --max-samples 32 --out reports/stages.json
if ($LASTEXITCODE -ne 0) { throw 'Python 运行失败，请先处理错误再继续。' }
& '.\.venv\Scripts\python.exe' lab.py plot --logs runs/pretrain/metrics.jsonl runs/sft/metrics.jsonl runs/dpo/metrics.jsonl --out reports/loss.svg
if ($LASTEXITCODE -ne 0) { throw 'Python 运行失败，请先处理错误再继续。' }
}
```

请先用 val 诊断，冻结实验选择后只做最终 test 对比；不要反复查看 test 后调参。`max-samples` 是每种材料最多读取多少条原始行，pretrain 的分块可能产生更多输入段。取文件内固定前 N 行，不是随机抽样，不是全部留出集。

| JSON 指标 | 实际计算 | 能支持的结论与限制 |
|---|---|---|
| `text.mean_token_nll` / `text.perplexity` | 短文全目标字符的 token 加权 CE / exp(CE) | 当前合成文本分布的语言拟合；不是广泛中文能力，也不宜与别的 tokenizer 的 PPL 直接比较 |
| `instruction_answer.mean_token_nll` | 真实回答与 EOS 的 token 加权 NLL | teacher forcing 下的答案概率；不能代替自主回答能力 |
| `generation.rule_correct_rate` | 真正自回归输出含两条必要关键词且不含两条禁止关键词 | 有限规则的代理指标，不能完整判语义或检查额外错误 |
| `generation.format_correct_rate` | 自主输出以“建议：”开头，以“。”结尾，含“；”，无换行 | 只看格式，不能证明建议正确 |
| `generation.rule_and_format_correct_rate` | 同时满足前两项 | 便于看到生成质量与格式差异 |
| `preference.chosen_gt_rejected_rate` / `mean_logp_gap` | 回答含 EOS 的 SUM logp 比较与平均 gap，平局不算胜 | 固定候选对的相对概率；不代表模型自由生成一定正确 |

完整报告保留 `generation_samples` 的 case_id/prompt/expected/模型原始 text/关键词与格式判断。评估统一用 greedy、最多 48 个新 token，遇 EOS 停止，不用 teacher-forcing token accuracy 冒充生成能力。

单独采样示范使用 temperature 0.8、top-k 20。PowerShell 双引号字符串中的 `` `n `` 表示真实 LF 换行；它与普通字符 `\n` 不同：

```powershell
. {
$AID_PROMPT = "问：杭州今天下雨，去图书馆。有什么建议？`n答："
& '.\.venv\Scripts\python.exe' lab.py generate --checkpoint runs/sft/best.pt --prompt $AID_PROMPT --max-new-tokens 48 --temperature 0.8 --top-k 20 --seed 42 --out reports/sample.json
if ($LASTEXITCODE -ne 0) { throw 'Python 运行失败，请先处理错误再继续。' }
}
```

`generate` 可以只凭 checkpoint 内嵌词表运行，无需原数据目录。模型逐 token 自回归，超过 context 时保留最近的窗口；输出不经过规则替换。采样禁止 PAD/BOS/UNK，允许 EOS；temperature 0 表示 greedy，top-k 0 表示不做 top-k 截断。即使规则已知，未训练好的模型仍可能重复、混杂或过早终止，请如实保留结果。

`plot` 为每个日志单独画 panel：pretrain 是短文 CE，SFT 是回答 CE，DPO 是偏好 pair loss。三个 loss 的数值不能当成同一含义或用下降幅度直接排名。JSON 报告与图表可能覆写同名目标；建议为每次比较取新报告名。

## 5. CLI 契约速查

除 `plot` 外，各子命令都接受命令后的 `--data-dir`，默认是项目下的 `data/`，与终端当前目录无关；其他相对文件路径相对终端目录。

| 子命令 | 参数与默认值 | 输出 |
|---|---|---|
| `doctor` | 无必需参数 | 当前环境 JSON，不生成文件 |
| `prepare` | `--seed 42` | 数据文件、词表、清单；stdout 为 manifest |
| `inspect-data` | 无必需参数 | 分组、全文重复、编码、长度与 canonical prompt 检查 JSON |
| `inspect-model` | `--config configs/cpu.json` | 实际参数、词表、配置与 CPU 约束 JSON |
| `benchmark` | config、`--warmup 10 --steps 50 --seed 42` | 本机预训练计时 JSON |
| `train` | stage/steps/out 必需；config 默认 cpu；sft/dpo init 必需；`--max-seconds 3600 --beta 0.1 --seed 42 --eval-every 100 --eval-samples 16` | 一个新 run，进度行与 summary JSON |
| `evaluate` | checkpoint/out 必需；`--split val --max-samples 32` | 完整报告文件；stdout 省略逐条生成记录 |
| `generate` | checkpoint/prompt/out 必需；`--max-new-tokens 48 --temperature 0.8 --top-k 20 --seed 42` | 原始生成 JSON |
| `compare` | checkpoints（一个或多个）/out 必需；`--split val --max-samples 32` | `results` 数组，每个元素与 evaluate 报告一致 |
| `plot` | logs（一个或多个）/out 必需 | 独立 panel 的图表，建议 SVG |

错误参数、缺少文件、摘要/阶段/配置不匹配返回非零且不给来源 run 写入任何改动。不要将终端进度行当成唯一证据；以 JSON 文件和 checkpoint 为准。

## 6. 先运行可复制的短流程

以下命令使用不同目录名，若已有同名 run，请自行换新名称。`prepare` 先执行一次。

```powershell
. {
& '.\.venv\Scripts\python.exe' -c "import subprocess, sys; sys.exit(subprocess.call([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], stderr=subprocess.STDOUT))"
if ($LASTEXITCODE -ne 0) { throw 'Python 运行失败，请先处理错误再继续。' }
& '.\.venv\Scripts\python.exe' lab.py train --stage pretrain --config configs/smoke.json --steps 5 --out runs/smoke-pretrain --max-seconds 120
if ($LASTEXITCODE -ne 0) { throw 'Python 运行失败，请先处理错误再继续。' }
& '.\.venv\Scripts\python.exe' lab.py train --stage sft --config configs/smoke.json --init runs/smoke-pretrain/best.pt --steps 5 --out runs/smoke-sft --max-seconds 120
if ($LASTEXITCODE -ne 0) { throw 'Python 运行失败，请先处理错误再继续。' }
& '.\.venv\Scripts\python.exe' lab.py train --stage dpo --config configs/smoke.json --init runs/smoke-sft/best.pt --steps 5 --beta 0.1 --out runs/smoke-dpo --max-seconds 120
if ($LASTEXITCODE -ne 0) { throw 'Python 运行失败，请先处理错误再继续。' }
& '.\.venv\Scripts\python.exe' lab.py compare --checkpoints runs/smoke-pretrain/best.pt runs/smoke-sft/best.pt runs/smoke-dpo/best.pt --split val --max-samples 8 --out reports/smoke-val.json
if ($LASTEXITCODE -ne 0) { throw 'Python 运行失败，请先处理错误再继续。' }
& '.\.venv\Scripts\python.exe' lab.py plot --logs runs/smoke-pretrain/metrics.jsonl runs/smoke-sft/metrics.jsonl runs/smoke-dpo/metrics.jsonl --out reports/smoke-loss.svg
if ($LASTEXITCODE -ne 0) { throw 'Python 运行失败，请先处理错误再继续。' }
}
```

测试使用系统临时目录，不在仓库内写入训练产物。覆盖因果掩码、SFT shift/回答/EOS/padding、response SUM logp、DPO 初始 ln2 与冻结 reference、train-only 词表、跨阶段案例分组与跨 split 完整短文交集、文件篡改、保存加载、阶段/配置/数据误接、短三阶段训练评估采样、时间早停保存，以及非有限损失时 CLI 失败。

## 7. 读代码与解释实验

建议先读 `tinyllm/data.py`，确认每个 case 如何进入三个材料集；接着读 `tasks.py` 的 answer_example 和 dpo_loss，在纸上画一次 shift。最后读 `model.py` 的因果注意力和 `engine.py` 的训练、选优与 checkpoint 身份校验。`lab.py` 只负责 CLI 和报告入口。

本任务的规则由材料生成器给出；模型只学习它们的字符分布。train/val/test 完整案例与短文分开，**但所有 split 共享天气规则、回答措辞、背景句和组合生成模板**。因此留出成绩主要反映组合复用与模板学习，不能据此声称具备现实天气理解、可靠安全建议或通用大模型能力。通用文本 CE 在这里指“全短文目标”的度量方式，其文本域仍然是合成校园语料。

报告应把 pretrain、SFT、DPO 的不同目的与证据联系起来：SFT 是否降低答案 NLL，DPO 是否提高候选概率 gap，语言 CE 是否发生回退，真实自由生成是否同步改善。出现差异是值得解释的结果，不应改写输出、挑选单条样例或反复调 test。标准与 small 对照保持实际 token 预算相同，记录计算时间和所用硬件，再讨论参数规模的影响。

请连同源码、配置、依赖文件、README 和测试保存实验材料。`data/`、`runs/`、`reports/` 已被 Git 忽略，提交前按[评分标准](../../实验报告提交及评分标准.md)另行整理数据、权重、日志与评估证据。
