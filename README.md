# Small GPT · Training Windows and KV Caches

**一个从基础 PyTorch 张量运算构建的 4.34M 参数语言模型，用于研究训练窗口的存储成本与自回归解码的缓存开销。**

[模型权重](data/models/member-B/) · [模型架构](docs/architecture.md) · [训练与评测报告](docs/experiments/training_extension/REPORT.md) · [数据与来源](data/README.md) · [交互演示代码](ui/app.py)

Small GPT 是三人数据结构课程项目。我们在 TinyStories 上预训练一个小型 GPT，再用栈和队列操作序列进行专项微调。除了考察模型能否预测最终状态，我们还比较两组实现：训练时提前复制所有重叠窗口或按需切片，推理时逐步拼接历史 K/V 或预分配缓冲区并按位置写入。两组实验分别记录空间和耗时，并先检查不同实现是否产生相同的样本或输出。

## 研究结果速览

| 问题 | 核心观测 | 证据 |
| --- | --- | --- |
| 专项微调能否改善栈与队列求解？ | 同一批 50 道留出题，正确数从 0 提升至 49。 | [逐题输出与判分](docs/experiments/training_extension/task_comparison_test.json) |
| 按需取窗口节省多少存储？ | 固定 64 篇故事，常驻 token 张量从 168.375 MiB 降至 0.412 MiB，取批耗时增加。 | [空间与取样时间](docs/experiments/window_storage/REPORT.md) |
| 跨过上下文边界后，KV 缓存还省多少时间？ | 在本机单线程 CPU 实验中，从生成 32 个 token 延长到 66 个，动态缓存加速比从 15.28× 降至 1.84×。 | [配对复测与逐步跟踪](docs/experiments/kv_cache_followup/README.md) |

## 快速开始

以下命令从包含英文演示界面的 `main` 分支启动 V1。环境以 Windows PowerShell、Python 3.12 和 CPU 版 PyTorch 为例。

```powershell
git clone --branch main https://github.com/xingyi-yao/Data_Structure_Project.git small_gpt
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

固定 480-token 提示词和 512-token 窗口，比较三种实现的整段生成时间。下表是补充实验的中位数，每个条件测量 12 次。加速比为同一长度下无缓存耗时除以动态缓存耗时。

| 新生成 token 数 | 无缓存 | 动态拼接 | 预分配 | 动态加速比 |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 1,458 ms | 95 ms | 95 ms | 15.28× |
| 42 | 1,936 ms | 530 ms | 516 ms | 3.65× |
| 66 | 3,059 ms | 1,665 ms | 1,645 ms | 1.84× |

![两种提示长度下，三种缓存策略在窗口边界附近的逐步前向耗时](docs/experiments/kv_cache_followup/results/03_boundary.png)

**窗口何时成为瓶颈？** 提示词从 480 增至 496 个 token，首次缓存重建从第 34 步提前到第 18 步。在两个边界上，动态缓存的前向输入都从 1 个 token 变成 512 个，单步耗时都增加约 45 ms。缩短窗口内的复制时间，对随后反复计算整窗的帮助有限。

**原图的异常能否复现？** 原测量中，无缓存生成 66 个 token 比生成 42 个更快。补测将两个长度相邻配对，并平衡先后顺序，12 对中均为 66 个更慢。432 次整段生成和 42 次逐步跟踪的 token 都与各自的无缓存参考一致。[原图、实验设计、原始数据与复现命令](docs/experiments/kv_cache_followup/README.md)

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

## 仓库结构

| 目录 | 内容 |
| --- | --- |
| [data](data/) · [configs](configs/) | 数据、模型权重和实验配置 |
| [src/model](src/model/) · [src/tokenizer](src/tokenizer/) | Transformer 与分词器 |
| [src/training](src/training/) | 预训练、专项微调、评测与基准实验 |
| [src/inference](src/inference/) · [src/optimization](src/optimization/) | 生成、采样与缓存策略 |
| [ui](ui/) · [scripts](scripts/) · [tests](tests/) | 交互演示、运行脚本与测试 |
| [docs/experiments](docs/experiments/) | 研究报告、原始数据与图表 |

## B 补充实验与验收证据

- [B当前待办](docs/member_B_todo.md)
- [B交接与展示收尾](docs/handoff/给成员B_展示收尾交接.md)
- [哈希去重与FIFO选型](docs/experiments/structure_benchmarks/REPORT.md)
- [边界验证总表](docs/experiments/boundary_coverage/REPORT.md)
- [C新版与V1隔离核查](docs/experiments/c_v1_compatibility/REPORT.md)
- [正式V1三模式缓存实测](docs/experiments/v1_three_mode_cache/REPORT.md)
- [FP32数值断言修复与整合回归](docs/experiments/numeric_assertion_fix/REPORT.md)
- [BPE参考/增量构建严格性能对照](docs/experiments/bpe_strict_benchmark/REPORT.md)
