# B侧V2复现命令

以下是仓库根目录命令，使用已有CUDA项目环境的python。它们不会打开用户手动PowerShell窗口，也不表示当前全部阶段已经完成。已有断点/输出时程序拒绝覆盖，请使用新工作副本或明确的新目录。阶段状态见STATUS.md，当前正式可用模型仍为V1，实验候选不能提前冒充正式升级。

## 已发布数据的核查

已提交准备后的数据与人工审阅JSON，不需要再次联网下载。人工判定不是由脚本自动算出的；下面仅按已公开判定重建并逐字节核对：

```powershell
python -m src.training.verify_story_v2
python -m src.training.apply_story_review --input data/prepared/story_v2/train_curriculum.jsonl.gz --annotations docs/experiments/story_v2/training_story_review.json --output data/prepared/story_v2/train_curriculum_reviewed.jsonl.gz --verify-existing
python -m src.training.apply_story_review --input data/prepared/story_v2/train_gpt4_complete.jsonl.gz --annotations docs/experiments/story_v2/gpt4_review.json --output data/prepared/story_v2/train_gpt4_reviewed.jsonl.gz --reject-decision exclude_from_gpt4_refinement --verify-existing
python -m src.training.verify_gpt4_data
```

GPT4只是一份候选，官方来源和许可见data/sources/tinystories/NOTICE-GPT4.md。prepare_gpt4_stories --download用于全新目录从固定官方版本重建原候选，不应覆盖已经固定的文件。旧模型、词表、验证/测试均保持不变。

## 已执行的4层强化和容量实验

```powershell
python -m src.training.run_experiment --config configs/pretrain_story_v2_refine_2000.json
python -m src.training.expand_depth --source data/models/member-B/pretrain_model.pt --output checkpoints/story_v2_depth8_initialization/pretrain_identity.pt --report docs/experiments/story_v2/depth_expansion.json
python -m src.training.run_experiment --config configs/pretrain_story_v2_depth8_8000.json
python -m src.training.review_continuations --checkpoint checkpoints/stories_v2_depth8_8000/pretrain_best.pt --prompts data/prepared/story_v2/development_prompts.json --tokens 192 --output outputs/recheck/depth8_development.json
```

4层强化未显示明确语义收益，不能只看损失。容量初始化在旧残差Block后插入初始加零的新Block，先对拍再训练；它不是外部预训练模型，也不是随机从头训练8层。新Block新增输出投影的实际权重已确认在800步后离开零值。

## 候选后续阶段（执行前须看开发证据）

```powershell
python -m src.training.run_experiment --config configs/pretrain_story_v2_gpt4_6000.json
python -m src.training.run_experiment --finetune --config configs/finetune_story_v2_6000.json
```

这些配置是否最终采用、父权重和故事重放来源如何选择，以具体已执行run_config和来源哈希为准；不要因为文件存在就认为已经训练或效果成功。最终留出需先固定模型与协议再运行，不能用来决定是否继续训练。

## 句末展示

```powershell
python -m src.training.story_generation --checkpoint data/models/member-B/finetune_model.pt --prompt "Once there was a mom and a boy." --output outputs/demo/story_display_001.json
```

当前例子使用V1权重。C接入说明见C_HANDOFF.md。一次实际生成最多256-token，展示到合适句末，保留未经改写的完整原文与实际耗时；句末不是故事语义结束。后续若发布V2权重，再把checkpoint路径替换成明确的V2版本，不能静默混用。
