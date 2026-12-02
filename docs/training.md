# B模块：正式训练与交付使用说明

2026年12月1日选定路线已实际完成：BPE2048、4层4头256维GPT、最大512-token上下文、累计15000步故事预训练、10000步任务与故事混合微调。最终模型4,339,200参数，正式操作测试49/50；故事基本成句，但连贯性尚未完全达标。见[正式报告](experiments/training_extension/REPORT.md)与[演示交接](member_B_handoff.md)。早期候选及失败记录在独立目录，不用旧状态推断当前结果。

## 环境和范围

本机Python3.12.10、PyTorch2.7.1+cu128、RTX5070 Laptop，BF16训练、FP32权重与推理。CPU虚拟环境用于早期联调；真实CUDA测试不是“跳过后当作通过”。CUDA配置要求设备与PyTorch支持BF16。

src/model、src/tokenizer、src/inference、src/optimization、src/utils、ui、scripts及公共config.py保持main原内容。原train.py示例保留，B代码位于src/training。

## 实际路线与命令

从仓库根执行。扁平JSON内相对路径以仓库根为基准，显式命令参数覆盖同名配置，未知字段报错：

```powershell
python -m src.training.run_experiment --config configs/pretrain_stories.json
python -m src.training.run_experiment --config configs/pretrain_stories_expanded.json
python -m src.training.run_experiment --finetune --config configs/finetune_stack_queue.json
```

第一步随机初始化，17,906篇审阅数据训练5000步，batch16、学习率0.001→0.0001。第二步载入基础best，97,434篇扩充数据、新优化器及10000步调度，学习率0.0003→0.00003。第三步从扩充预训练best开始，同一结构和词表，微调10000步、batch32、学习率0.0001→0.00001；每批16道操作题和16个故事片段，实际训练窗口256，模型上限仍512。

small_normal只在从零训练时初始化，不重新初始化载入权重。全部使用A的GPT从零训练，没有外部预训练语言模型。B的BPE准备和编码缓存调用C原Tokenizer，不修改其源码；词表只学习训练数据，扩充时冻结。

两轮预训练不是一条连续优化器调度。历史配置pretrain_bpe2048_5000.json、pretrain_bpe_expanded_10000.json、finetune_joint_10000.json继续保留，正式入口配置同步实际值。GPU包装入口固定种子和确定性设置，保留配置、日志、曲线与来源哈希。

## 数据、损失与检查点

JSONL按篇读取，gzip可直接使用；训练/验证分别读取，不按字符截断后重新划分。每篇保留token数组，先抽文档再抽合法起点，短篇填充、标签-100屏蔽，故事x/y错开一个token。任务整体编码，仅答案及终止换行监督，超过训练窗口直接报错，不静默丢早期操作。

AdamW、warmup、cosine decay和梯度裁剪由B训练器实现。混合目标先按文档有效token平均、再按文档平均，避免长故事压过答案；验证按有效token聚合。评估和样例生成不消耗训练随机流。

微调每次记录任务验证CE和固定故事验证CE。故事基准1.1687，允许增加0.15，在满足条件的候选中选择任务CE最低best；这不是故事评分，仍须审阅原文。无合格候选则报错，不以last冒充best。

完整best/last及10%/50%/100%阶段断点保存在配置指定checkpoints目录；日志、history、配置及阶段样例保存到outputs与docs实验目录。公开精简权重在data/models/member-B，移除优化器/RNG后逐项核对模型参数完全相同。完整断点保留原机器，新克隆拿到精简权重可推理或新建训练轮次，不能精确resume原训练。

## 恢复与新轮次

--warm-start只载入参数后重建优化器、调度和随机流，不能称精确恢复。扩充配置自带warm_start，resume必须清除它：

```powershell
python -m src.training.run_experiment --config configs/pretrain_stories_expanded.json --no-warm-start --resume checkpoints/stories_bpe_expanded_10000/pretrain_last.pt
```

精确resume需要完整断点，原max_steps、调度、数据、词表和精度签名必须一致。不能把max_steps从1000改成5000后声称精确恢复原调度。配置检查失败应查明原因，而不是绕过签名。

## 验收与交接

最终验收前固定模型、数据、词表、10个无训练开头重合提示及解码协议。最终50题不用于选模型；测试已执行，不再用于调参。20篇故事及100条任务前后预测均保留，无逐题改参数。安装、C服务调用和复核命令见交接说明。

最终BPE窗口实验见experiments/window_storage_bpe，旧字符实验保持历史原貌。CPU窗口空间节省不能当成GPU加速。故事改善需新版本与新独立留出；C独立复评、另一环境复现和辅助材料见[待办](member_B_todo.md)。
