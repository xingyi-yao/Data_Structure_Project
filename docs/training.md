# B 模块：当前训练与交付使用说明

## 范围

本轮完成旧成果归档、训练代码整合及数据准备。正式长训练、最终连贯性评分、50题最终准确率及性能实测尚未执行，不应在PPT填写数值。训练候选配置是试跑起点，不是效果或耗时保证。

`src/model/`、`src/tokenizer/`、`src/inference/`、`src/optimization/`、`src/utils/`、`ui/`、公共 `config.py` 与 `scripts/` 均保持所选main提交的原内容。main原有 `train.py` 小文本入口保留；本轮正式入口为 `pretrain.py` 和 `finetune.py`。不要用旧脚本名称推断它会读取新配置。

## 运行环境

在自己的Python虚拟环境中安装项目依赖。建议使用已有CUDA环境进行正式训练；本次本地联调使用独立的工作区虚拟环境、CPU PyTorch 2.5.1。其余实装版本和核查结果见执行记录与验证JSON。

## 预训练

```powershell
python -m src.training.pretrain --config configs/pretrain_stories.json
```

当前下一轮候选：字符级、1024上下文、128维、4层、4头、batch16、5000步，采用B训练入口的small_normal初始化。两次1000步试跑已完成，但仍未达到连贯生成标准，因此此配置不代表正式效果已经验收或参数已经最终冻结。JSON为扁平配置，命令行显式参数覆盖JSON，同名未知字段报错。配置内相对路径以仓库根目录为基准。

数据为JSONL，训练／验证分别读取，不再次按字符切分。模型从零初始化，仅使用A的模型实现，不加载外部预训练模型。保留B旧流程的AdamW、warmup、cosine decay和梯度裁剪。验证损失按有效token数加权，评估不消耗训练随机流。

保存预训练 `best/last`；在总步数10%、50%、100%时保存 `early/middle/end` 快照和相同验证Prompt的续写。最佳权重按验证Loss选择，不能把结束阶段权重自动称作最佳权重。曲线、history、run_config、日志和阶段样例保存在 `outputs/stories_pretrain/`。

## 微调及故事能力保留

```powershell
python -m src.training.finetune --config configs/finetune_stack_queue.json
```

加载 `checkpoints/stories/pretrain_best.pt`，保留结构和完整词表，建立新的微调优化器，并记录父权重SHA256。任务样本仅在答案和末尾换行计算Loss。故事重放是可调的能力保留措施，配置默认每batch约25%；故事样本使用完整下一token损失。混合训练先对每个样本的有效token取平均，再对样本取平均，避免长故事淹没短答案的监督信号；验证仍按有效token加权。不能仅凭采用重放就声称故事能力已经保留。

每次验证记录任务Loss及故事Loss。微调前故事验证CE作为基线，默认允许绝对增加0.2以内的候选参与best选择；在符合条件的候选中取任务验证Loss最低者。0.2是可调工程保护阈值，不是论文或作业规定；没有合格候选则只保留last并报错，不冒充best。最终仍须比较两份模型的未见故事续写和操作正确率。

## 恢复训练

```powershell
python -m src.training.pretrain --config configs/pretrain_stories.json --resume checkpoints/stories/pretrain_last.pt
python -m src.training.finetune --config configs/finetune_stack_queue.json --resume checkpoints/stack_queue/finetune_last.pt
```

同阶段恢复使用last，检查阶段、数据哈希及学习率调度等关键配置，并恢复优化器和PyTorch随机状态。`max_steps`是原定总步数；不允许更改它后声称是相同调度的精确恢复。阶段快照用于展示，不推荐作为恢复入口。

## 微调前后任务评测

开发期间默认使用val，不接触最终50题：

```powershell
python -m src.training.evaluate_tasks --pretrain checkpoints/stories/pretrain_best.pt --finetune checkpoints/stack_queue/finetune_best.pt
```

方案冻结后才运行最终test：

```powershell
python -m src.training.evaluate_tasks --pretrain checkpoints/stories/pretrain_best.pt --finetune checkpoints/stack_queue/finetune_best.pt --split test --output outputs/final/task_comparison.json
```

同题Greedy解码，最多32个新字符，读取开头第一个合法状态列表；非法格式计错。保留完整原输出，不人工修正。不使用模拟器替模型回答，模拟器只提供标签与判分标准。

## 故事前后对比及交接C

```powershell
python -m src.training.compare_generation --checkpoint checkpoints/stories/pretrain_best.pt --prompts data/prepared/stories/acceptance_prompts.json --output-dir outputs/final/pretrain_stories
python -m src.training.compare_generation --checkpoint checkpoints/stack_queue/finetune_best.pt --prompts data/prepared/stories/acceptance_prompts.json --output-dir outputs/final/finetune_stories
```

默认seed42、temperature0.8、top_k20、新增160字符，两份模型相同设置。开发时把prompts改为development版本。C按完整句子、角色/事件延续、明显重复三个可重叠维度评分，微调模型也必须参与故事验收。第5页展示初期与预训练最佳模型；中期完整保留在交付包。第6页展示50题前后对照并补故事能力保留结果。第9页同一微调权重演示两种任务，缓存对比时固定权重。

检查点内含UI所需的 `model_state_dict/config/tokenizer/training_step/validation_loss`，另含优化器、历史、训练配置、数据签名、阶段、父权重、词表哈希、随机状态。直接交给C的ModelService加载，无需修改C代码。旧B权重仅作历史归档，不自动转换。

## C现有UI的默认文件位置

已核对 `ui/config.py`：界面默认寻找 `checkpoints/pretrain_best.pt` 和 `checkpoints/finetune_best.pt`，不会自动扫描本轮隔离实验子目录。若正式训练后直接使用原UI，可在开跑前选择以下路径覆盖方式，不用修改C代码：

```powershell
python -m src.training.pretrain --config configs/pretrain_stories.json --checkpoint-dir checkpoints
python -m src.training.finetune --config configs/finetune_stack_queue.json --checkpoint checkpoints/pretrain_best.pt --checkpoint-dir checkpoints
```

如果继续使用配置中的隔离子目录，则正式交付时将两份best复制到上述UI默认位置，复制前核对目标文件，保留已有模型，不直接覆盖。词表已内嵌，无需另外替换共享tokenizer.json。本轮没有正式权重，因此未执行发布复制；已完成的是两阶段短权重通过原ModelService的加载与生成核查，未声称完成浏览器中的正式演示。

## CUDA环境与强制GPU核查

本机显卡为RTX 5070 Laptop GPU，驱动573.22，约8GB显存。原验证环境使用CPU版PyTorch，因此原CUDA用例曾跳过；这不代表本机没有NVIDIA显卡。针对该Blackwell显卡，补验采用官方PyTorch 2.7.1+cu128构建。驱动保持不变，无需另装完整CUDA Toolkit来运行此预编译包。

在新克隆中建立GPU环境的通用方法：

```powershell
python -m venv .venv-cuda
.venv-cuda\Scripts\python.exe -m pip install -r configs/requirements-cuda.txt
.venv-cuda\Scripts\python.exe -m pytest tests/test_generation.py::TestGeneration::test_cuda -q
.venv-cuda\Scripts\python.exe -m pytest -q -rs
.venv-cuda\Scripts\python.exe -m src.training.smoke_check --device cuda
.venv-cuda\Scripts\python.exe -m src.training.cuda_preflight
```

本次实际GPU解释器位于仓库旁的 `../venv-cuda/Scripts/python.exe`，CPU解释器仍保留在 `../venv/Scripts/python.exe`。GPU环境独立安装PyTorch和对应SymPy，通用依赖只读复用CPU环境，不修改旧环境或系统Python。

`smoke_check --device cuda` 在CUDA不可用时直接失败，不将跳过当通过；检查真实模型的前向、反向、保存、加载、中断恢复、微调与缓存输出一致性。恢复对照启用确定性算法与CUBLAS_WORKSPACE_CONFIG，结果见 `docs/evidence/b_cuda_smoke_check.json`。

首次 `cuda_preflight` 使用当时的512上下文、128维、4层、4头、batch16，分别运行10步预训练和微调，历史结果在 `docs/evidence/b_cuda_preflight.json`。脚本读取当前候选配置；现在重跑将使用1024，建议以 `--output` 指定新文件保留历史记录。它只验证容量和闭环，计时包含数据和绘图，不作为C的缓存性能结果。正式训练需选择GPU环境并传入 `--device cuda`。

## 1000步开发试跑与初始化对照

长度审阅后新增1024上下文的两次试跑，不改A/C模型源码。原初始化验证loss最低2.2698，小方差初始化为2.2081，但两者真实续写仍有大量拼写碎片，低温/Greedy也未解决，因此不进入最终故事评分或任务微调。完整记录在 `docs/experiments/pretrain_pilot/REPORT.md`。

```powershell
python -m src.training.pretrain_pilot --config configs/pretrain_pilot_1024.json
python -m src.training.pretrain_pilot --config configs/pretrain_pilot_1024_small_init.json
```

`--initialization module_defaults`保持原模块构造结果；`small_normal`仅在从零训练时将Linear/Embedding权重设为std=0.02的正态分布、Linear偏置置零。LayerNorm与模型结构不变。额外初始化使用独立随机状态，不改变后续抽样；已有检查点加载/续训/微调时绝不重新初始化，并检查恢复阶段的初始化配置。

1000步只有16000次带放回抽样。随机流与检查点对拍确认，实际见到10609篇不同训练故事，并非遍历全部18000篇。后续应验证更长预算是否改善词句，而不是只调整采样参数掩盖问题。两次试跑权重保存在本地独立checkpoint子目录；未上传Git，未当作正式模型。

若最终采用1024，A/C应从最终检查点读取配置和参数量，跨窗口性能场景的提示加输出需超过1024；本轮没有替她们改脚本。原窗口存储图仍明确对应W=512，不能把该图的数值当成W=1024的实测。

## 后续较长训练与候选设置

上述1000步结果属于早期试跑。后续128维模型在原数据上追加5000步，累计6000步，验证loss为1.2394；全部10个开发提示的长续写仍有明显语法、拼写和指代问题，因此未交作正式故事模型。原始记录见 `docs/experiments/pretrain_pilot/stories_extension_5000/` 与 `docs/experiments/training_extension/extension_development.md`。

```powershell
python -m src.training.review_story_endings
python -m src.training.pretrain_pilot --config configs/pretrain_extension_5000.json
python -m src.training.review_continuations --checkpoint checkpoints/stories_extension_5000/pretrain_best.pt --output docs/experiments/training_extension/extension_development.json
python -m src.training.run_experiment --config configs/pretrain_capacity256_5000.json
```

新候选从零训练，宽度256、4层4头、1024上限；同时采用17,906篇派生训练数据、学习率0.001与BF16。它是工程候选，不是只改容量的单因素对照，不能把差异归因给某一项。实际完成与生成审阅结果见本轮实验目录，不以配置存在代表运行已完成。

`--warm-start`只加载预训练权重，开启新的优化器、步数与学习率计划，并在检查点保留父权重来源；`--resume`才是按原配置恢复优化器及随机流，两者互斥。已有同名产物仍会被保护，复现实验需新目录或严格恢复，不能覆盖原结果。

`--precision bf16`要求支持BF16的CUDA设备，只在训练前向中启用自动混合精度；参数保存为FP32，评估与记录生成仍为FP32。默认`fp32`保持原行为。`--training-context-length`可用较短的实际训练窗口，不能超过模型上限；操作题过长仍会报错，不静默截断。后续任务微调可用256窗口，模型检查点仍记录1024上限。

开发任务评测入口 `evaluate_task_development` 固定抽取验证集64题，种子20261201，栈/队列各32；模型冻结后才使用 `evaluate_tasks --split test` 的最终50题。同一模拟器只核查标准答案，预测必须来自真实模型。

最终权重完成后，可用 `export_model` 导出精简加载文件，再用 `install_demo_weights` 放到现有UI默认的两个checkpoint路径。安装前核对来源哈希，已有不同文件先备份；不修改UI、模型、Tokenizer或推理源代码。当前是否已有正式交付，以本轮实际结果和交付清单为准。

## BPE与扩充语料候选

字符候选未达故事展示标准后，复用现有BPE编码/加载格式，新词表单独保存在 `data/prepared/tokenizer_bpe2048.json`。它只从审阅训练故事学习，原字符词表不覆盖；已有C服务支持内嵌BPE词表，无需修改A/C源文件。BPE基础候选为512上下文、256维、4层4头、4,339,200参数。BPE loss是每词片段交叉熵，不能直接与字符loss比较。

```powershell
python -m src.training.prepare_bpe_candidate
python -m src.training.prepare_bpe_candidate --incremental
python -m src.training.run_experiment --config configs/pretrain_bpe2048_5000.json
python -m src.training.review_continuations --checkpoint checkpoints/stories_bpe2048_5000/pretrain_best.pt --output docs/experiments/training_extension/bpe2048_development.json --tokens 192
```

两种词表准备方法得到完全相同的完整词表；增量方法只在B准备层维护受影响词段与最大堆，编码器仍用原实现。数据集构建时还缓存重复词段的编码，缓存不跨词表复用，不改变文档边界或token ID。

扩充版本在原17,906篇审阅训练记录上增加79,528篇，最终训练97,434篇、验证1,000、测试1,000。原验证、测试和BPE词表保持不变；新增故事排除所有原始划分的全文指纹，避免回流。`train_expanded_100k.jsonl.gz`直接供训练读取，完整文件和版本哈希见expanded_data_manifest.json；来源缓存不入Git，固定来源metadata入库。

```powershell
python -m src.training.prepare_expanded_stories --download
python -m src.training.run_experiment --config configs/pretrain_bpe_expanded_10000.json
# 中断后恢复同一轮训练，不能修改总步数或其他恢复约束：
python -m src.training.run_experiment --config configs/pretrain_bpe_expanded_10000.json --no-warm-start --resume checkpoints/stories_bpe_expanded_10000/pretrain_last.pt
```

重新下载只用于重建来源；克隆后已有压缩训练文件即可离线训练。原始小版本和失败输出继续保留。BPE长续写使用192个新token，种子42、temperature0.7、top-k20；三阶段160-token记录另存。最终验收提示仍留到模型冻结后，当前是否已经进入微调，以最新执行记录和实际产物为准。
