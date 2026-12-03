# Small GPT · Training Windows and KV Caches

**一个从基础 PyTorch 张量运算构建的 4.34M 参数语言模型，用于研究训练窗口的存储成本与自回归解码的缓存开销。**

[模型权重](data/models/member-B/) · [模型架构](docs/architecture.md) · [训练与评测报告](docs/experiments/training_extension/REPORT.md) · [数据与来源](data/README.md) · [交互演示代码](ui/app.py)

Small GPT 是三人数据结构课程项目。我们在 TinyStories 上预训练一个小型 GPT，再用栈和队列操作序列进行专项微调。除了考察模型能否预测最终状态，我们还比较两组实现：训练时提前复制所有重叠窗口或按需切片，推理时逐步拼接历史 K/V 或预分配缓冲区并按位置写入。两组实验分别记录空间和耗时，并先检查不同实现是否产生相同的样本或输出。

## 快速开始

以下命令从包含英文演示界面的 `member_C` 分支启动 V1。环境以 Windows PowerShell、Python 3.12 和 CPU 版 PyTorch 为例。

```powershell
git clone --branch member_C https://github.com/xingyi-yao/Data_Structure_Project.git small_gpt
cd small_gpt
python -m venv .venv
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install -r requirements.txt "gradio==5.49.1"
.\.venv\Scripts\python -m src.training.install_demo_weights
.\.venv\Scripts\python -m ui.app
```

打开终端打印的本地地址。安装器校验两份随仓库发布的权重的 SHA256，再将它们放到 UI 使用的目录。两个检查点都内嵌训练时的 BPE 词表。

- **Story studio**：输入英文故事开头，查看微调模型的续写。阅读区按句末截取展示文本，展开 **Full model output** 可以核对原始输出。
- **Cache comparison**：用默认留出题点击 **Compare three modes**，查看三种模式的真实输出、32 个 Greedy token 是否逐项相同，以及本次请求的耗时。
- **Fine-Tuning Comparison**：用同一提示词对照预训练和微调模型。**Text Generation** 可调整采样参数，**Performance Benchmark** 可重复测量无缓存和动态缓存的生成速度。

## 主要结果

### 1. 模型能否学会栈和队列的操作顺序？

测试集包含 25 道栈题和 25 道队列题。两份权重使用相同题目和 Greedy 解码。评分器读取生成文本开头的第一个完整列表，按元素及顺序与标准答案比较。

| V1 权重 | 栈 | 队列 | 合计 |
| --- | ---: | ---: | ---: |
| 预训练 | 0/25 | 0/25 | 0/50 |
| 专项微调 | 24/25 | 25/25 | **49/50（98%）** |

每道题的提示、原始输出和判分均可查阅。模型有时会在正确列表后继续生成多余文字。故事续写还会出现人物混淆、重复和因果衔接不足；补充评测保留了原文及按句末截取的展示版本。[逐题预测](docs/experiments/training_extension/task_comparison_test.json) · [故事样例与局限](docs/experiments/story_v1_expanded/REPORT.md)

### 2. 重叠的训练窗口要不要提前存？

在固定的 64 篇训练故事上，两种实现使用相同的采样位置，窗口长度为 512，batch size 为 16。下表的空间指常驻 token 张量，取样时间为单线程 CPU 上读取一个 batch 的中位数。

| 窗口组织方式 | 常驻存储 | 读取一个 batch |
| --- | ---: | ---: |
| 预先复制所有输入和标签窗口 | 168.375 MiB | **67.1 μs** |
| 每篇保存一份 token，按起点取窗口 | **0.412 MiB** | 563.0 μs |

按需取样省去了大量重复存储，代价是每批都要组装输入和标签。[实验方法、原始数据与图表](docs/experiments/window_storage/REPORT.md)

### 3. 减少 K/V 复制能节省多少解码时间？

已有历史长度为 *t* 时，动态缓存追加一个 token 需要将 *t + 1* 个位置的 K/V 写入新张量；预分配缓存只写入新位置。两种实现都需要计算新查询与历史键的注意力。窗口滑动后，绝对位置重新编号，缓存随窗口重建。

| 新生成 token 数 | 无缓存 | 动态拼接 | 预分配 |
| ---: | ---: | ---: | ---: |
| 16（窗口内） | 1,369 ms | **134 ms** | 143 ms |
| 66（跨窗口） | 4,158 ms | **2,130 ms** | 2,163 ms |

以上是 V1 微调模型的本机结果：CPU 单线程、FP32、batch size 1，固定 480-token 输入，上下文长度 512。每组预热 2 次、计时 7 次，报告整次生成的中位数。首次重建出现在第 34 次生成迭代。三种模式在全部 7 个测试长度上生成了相同的 token。预分配减少了窗口内的复制量，但这两个点上动态拼接略快。[三模式生成入口](src/inference/generate_prealloc.py) · [缓存结构与设计](docs/kv_cache_prealloc.md)

## 模型与复现

V1 使用 **4 个 Transformer 块、4 个注意力头、256 维隐状态、2,048 个 BPE token 和 512 个上下文位置**，共 4,339,200 个参数。注意力、因果掩码和前馈网络均在仓库内实现。V2 的后续探索保留在实验记录中，当前演示使用 V1。

| 复现内容 | 入口 |
| --- | --- |
| 数据划分、训练配置与模型选择 | [数据说明](data/README.md) · [训练文档](docs/training.md) · [V1 训练报告](docs/experiments/training_extension/REPORT.md) |
| 手写注意力与 PyTorch SDPA 对拍、因果性验证 | [验证脚本](scripts/verify_attention.py) · [误差记录](docs/evidence/attention_verification.json) |
| 三模式 Greedy 一致性、窗口重建与请求隔离 | [预分配缓存测试](tests/test_kv_cache_prealloc.py) |
| 随机初始化小模型的逐步 K/V 复制量 | [诊断脚本](scripts/benchmark_kv_modes.py) · [逐步记录](docs/evidence/kv_cache_benchmark.json) |

在上述环境中，可以重新评分两份发布权重，并运行缓存边界检查：

```powershell
.\.venv\Scripts\python -m src.training.evaluate_tasks --pretrain checkpoints/pretrain_best.pt --finetune checkpoints/finetune_best.pt --split test --device cpu
.\.venv\Scripts\python scripts/verify_attention.py
.\.venv\Scripts\python -m unittest tests.test_kv_cache_prealloc -v
```

## 项目分工

| 成员 | 主要贡献 |
| --- | --- |
| A | GPT 架构、手写因果注意力、预分配 K/V 缓存及数值验证 |
| B | 数据准备与窗口组织、预训练、专项微调、模型发布及任务评测 |
| C | 分词与生成、缓存对照测试、性能评估及英文交互演示 |

[成员 B 展示交接](docs/handoff/给成员B_展示收尾交接.md) · [成员 C 模型与测评交接](docs/handoff/给成员C_V1接入与测评交接.md)

# 以下是仓库结构（暂定）
```
small-gpt/
│
├── README.md                       # 项目总说明，三人共同维护
├── requirements.txt               # Python 依赖
├── config.py                       # 全局模型/训练配置
├── .gitignore
│
├── data/                           # 【B 主负责】数据
│   ├── raw/
│   │   ├── pretrain.txt
│   │   └── finetune.txt
│   │
│   └── processed/
│       ├── train.txt
│       └── val.txt
│
├── src/
│   │
│   ├── tokenizer/                  # 【C】
│   │   ├── __init__.py
│   │   ├── char_tokenizer.py       # 第一版 Character Tokenizer
│   │   └── bpe_tokenizer.py        # 可选：自己实现 BPE
│   │
│   ├── model/                      # 【A】
│   │   ├── __init__.py
│   │   ├── attention.py            # Self-Attention / Multi-Head Attention
│   │   ├── feedforward.py          # FFN
│   │   ├── block.py                # Transformer Block
│   │   └── gpt.py                  # 完整 GPT-style Model
│   │
│   ├── training/                   # 【B】
│   │   ├── __init__.py
│   │   ├── dataset.py              # Dataset / get_batch
│   │   ├── train.py                # Pre-training
│   │   ├── finetune.py             # Fine-Tuning
│   │   ├── evaluate.py             # train / val loss
│   │   └── checkpoint.py           # checkpoint 保存和恢复
│   │
│   ├── inference/                  # 【C】
│   │   ├── __init__.py
│   │   ├── generate.py             # 自回归文本生成
│   │   ├── sampling.py             # greedy / temperature / top-k
│   │   └── kv_cache.py             # KV Cache 相关逻辑
│   │
│   ├── optimization/               # 【C 主负责，A 配合】
│   │   ├── __init__.py
│   │   ├── benchmark.py
│   │   ├── kv_cache_benchmark.py
│   │   └── attention_benchmark.py
│   │
│   └── utils/                      # 【共同】
│       ├── __init__.py
│       ├── device.py
│       ├── seed.py
│       └── logger.py
│
├── ui/                             # ⭐【C 新增负责】
│   ├── app.py                      # UI 主程序
│   ├── model_service.py            # UI 与模型之间的接口
│   ├── config.py                   # UI 默认参数
│   │
│   ├── pages/                      # 如果以后做多页面
│   │   ├── generation.py           # 文本生成页面
│   │   ├── finetune_demo.py        # Fine-Tuning 前后对比
│   │   └── benchmark.py            # 性能测试展示
│   │
│   └── assets/
│       └── README.md
│
├── tests/                          # 【C 主负责测试】
│   ├── test_attention.py
│   ├── test_tokenizer.py
│   ├── test_model.py
│   ├── test_dataset.py
│   ├── test_generation.py
│   └── test_kv_cache.py
│
├── checkpoints/                    # 【B 生成】
│   ├── pretrain_best.pt
│   ├── pretrain_last.pt
│   └── finetune_best.pt
│
├── outputs/
│   ├── training/                   # 【B】
│   │   ├── loss_curve.png
│   │   └── training_log.txt
│   │
│   ├── generation/                 # 【C】
│   │   └── generation_samples.txt
│   │
│   ├── finetune/                   # 【B】
│   │   └── before_after.txt
│   │
│   └── benchmark/                  # 【C】
│       ├── benchmark_results.txt
│       └── benchmark_curve.png
│
├── scripts/                        # 方便最终答辩直接运行
│   ├── train.sh
│   ├── finetune.sh
│   ├── generate.sh
│   └── run_ui.sh
│
└── docs/
    ├── architecture.md             # 【A】
    ├── training.md                 # 【B】
    ├── inference.md                # 【C】
    └── ui.md                       # 【C】
```


## B补充实验与验收证据（2026年12月）

以下为B分支新增证据；保留上方最新main说明，数据与模型口径以各实验报告中的固定版本为准。

- [B当前待办](docs/member_B_todo.md)
- [B交接与展示收尾](docs/handoff/给成员B_展示收尾交接.md)
- [哈希去重与FIFO选型](docs/experiments/structure_benchmarks/REPORT.md)
- [边界验证总表](docs/experiments/boundary_coverage/REPORT.md)
- [C新版与V1隔离核查](docs/experiments/c_v1_compatibility/REPORT.md)
- [正式V1三模式缓存实测](docs/experiments/v1_three_mode_cache/REPORT.md)
- [FP32数值断言修复与整合回归](docs/experiments/numeric_assertion_fix/REPORT.md)
- [BPE参考/增量构建严格性能对照](docs/experiments/bpe_strict_benchmark/REPORT.md)
