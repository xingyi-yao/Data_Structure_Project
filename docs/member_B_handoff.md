# 成员B给A/C的交接说明

最新实施更新：按用户要求，数值判据在B修复且整合回归110项/114个subtests通过；严格BPE拟合性能对照10场景已完成。见[修复与BPE交接](handoff/数值修复与BPE实测交接.md)。下文“精度仍待处理”是之前的阶段状态；需将B修复合入main/C后才同步，不重复修改。

12月3日更新：C分支2ede454已完成Story studio句末接入和三模式演示，本机隔离HTTP核查成功，已由他人合入main至0fb483e。C的50组raw_192独立评分已归档；不再重复安排这两项开发。正式V1三模式benchmark已由B补齐，见[性能实测交接](handoff/给C_正式V1缓存实测交接.md)。当前仍需处理1项严格浮点断言失败、确认性能引用及完成视觉/录屏，见[新版核查反馈](handoff/给C_新版核查反馈_2026-12-03.md)。下文“UI未接入”描述的是原main基线，不应覆盖本条最新分支状态。

本次只更新member-B的训练、数据、权重和文档。A/C源代码、main和其他成员分支不修改。最终微调模型同时用于英语续写、栈和队列最终状态补全；预训练模型只是微调前对照。

2026年12月2日版本决定：本次展示采用下述V1，不换V2。新增50组故事及原10组句末复核见`experiments/story_v1_expanded/`，属于补充复核，不替换原冻结验收。需要避免界面显示半句话时，使用[B侧句末包装及C接入说明](experiments/story_v2/C_HANDOFF.md)；其实现适用V1，C界面尚未接入，不能仅安装权重就宣称已修复截断。该包装不保证情节结束。

## 最省事的演示方法

在已安装项目依赖、可运行现有UI的环境中，取得member-B最新文件，在仓库根执行：

```powershell
python -m src.training.install_demo_weights
python -m ui.app
```

权重来源为`data/models/member-B/pretrain_model.pt`、`finetune_model.pt`，安装到`checkpoints/pretrain_best.pt`、`finetune_best.pt`。现有不同权重先备份到`checkpoints/member-B-backup/`，没有覆盖源码。仓库里checkpoints和outputs是本机产物目录，不依赖它们已上传。

C现有`ui.config.MODEL_SPECS`已设外部tokenizer为None，会从检查点恢复BPE词表。**不要拿旧96字符tokenizer.json加载这两份权重。**也不要按C旧文档里的示意模型尺寸解释最终实验。

## 接口与配置

两模型均为GPT、4层4头、256维、词表2048、4,339,200参数、最大上下文512个BPE token。B使用A现有forward和C现有Tokenizer/生成/服务接口，无需A/C为这次交付改代码。检查点包含model_state_dict、config、tokenizer、training_step、validation_loss等现有服务必需字段。

权重与SHA256：

| 文件 | SHA256 |
|---|---|
| pretrain_model.pt | ab68a20ff5f4b4aac3c522b6e8d56bb0b79c8a26ec25dc54ba0f7db8fdcc3420 |
| finetune_model.pt | b004ac286a2ed704a2de6b0ba74c990147141de7d96f2471b24bd5a24a788125 |

原始来源断点与逐张量一致检查见各自manifest。公开权重不含优化器和RNG；精确resume需原机器完整断点，不能把导出文件说成可精确恢复训练。

故事演示参数：sample、temperature0.7、top-k20、seed42、max_new_tokens192、KV缓存开启。操作题：Greedy、max_new_tokens32、缓存关闭。C界面若未暴露所有参数，可在现有服务层调用：

```python
from ui.model_service import ModelService
service = ModelService(device='cuda')  # 无CUDA可用cpu，但测试证据来自CUDA
service.load_model('checkpoints/finetune_best.pt')
story = service.generate('Once there was a mom and a boy.',
    max_new_tokens=192, temperature=.7, top_k=20,
    use_kv_cache=True, strategy='sample', seed=42)
task = service.generate('Stack:\npush a\npush b\npop\nFinal state: ',
    max_new_tokens=32, strategy='greedy', seed=42)
print(story['new_text'])
print(task['new_text'])
```

这里是调用示例，不是额外挑出的测试成绩。现有生成器按预算生成，可能在答案列表后继续输出；正式评分取开头完整列表再比较顺序。不要调用标签模拟器代替模型预测。

## 训练复现与评测命令

以下是实际选中路线，均从仓库根运行。GPU复现需支持当前BF16配置的CUDA环境；原执行环境PyTorch2.7.1+cu128，RTX5070 Laptop。全量准备语料已上传gzip，正式训练不必重新下载数据；许可和来源保留。

```powershell
python -m src.training.run_experiment --config configs/pretrain_stories.json
python -m src.training.run_experiment --config configs/pretrain_stories_expanded.json
python -m src.training.run_experiment --finetune --config configs/finetune_stack_queue.json
```

第一轮5000步，第二轮从基础best开始新的10000步优化轮次，最后微调10000步；不把新的优化轮次称为精确resume。历史候选配置与实验目录继续保留。若直接从发布预训练权重启动新微调，可对第三条增加`--checkpoint data/models/member-B/pretrain_model.pt`，但新运行须另设输出和断点目录以保留证据。

复核测试时使用新输出路径，保留已冻结记录：

```powershell
python -m src.training.evaluate_tasks --pretrain data/models/member-B/pretrain_model.pt --finetune data/models/member-B/finetune_model.pt --split test --device cuda --output outputs/recheck/task_comparison.json
python -m src.training.review_continuations --checkpoint data/models/member-B/finetune_model.pt --prompts data/prepared/stories/acceptance_prompts_unseen.json --split test --device cuda --tokens 192 --temperature .7 --top-k 20 --output outputs/recheck/story_finetune.json
```

这些命令用于复核同一冻结版本，不用于继续挑模型或调参。单个GPU上的生成输出可能受软硬件数值差异影响，应记录环境，不承诺跨平台逐字符一致。

## 答辩怎么说、还需协作什么

B第5页：讲清一篇故事如何变整数token、为何不复制全部相邻片段，使用最终BPE实验84.1倍空间比和按需取样更慢的实际取舍。第6页：训练曲线＋同题三阶段＋全部最终故事原文入口，明确已基本成句而情节连贯性仍不足。第7页：同一50题0/50→49/50、栈24/25、队列25/25，展示唯一错误，不能拿验证64/64写最终100%。

- A核对展示中的模型结构、参数量、forward与训练/生成数据流讲法；本机已成功接入其现有实现，不是等待A改接口。
- C在自己的环境复现加载并独立审阅10组故事，分别记录完整句、人物/事件、重复；本机已核对其服务和缓存一致性，不能代替另一成员的独立复核。
- C后续性能实验必须记录实际BPE长度与512上下文边界；本次缓存一致检查没有得出加速比，不沿用旧示意尺寸的数据。
- 组长决定整体答辩如何陈述故事局限、是否另设下一轮质量提升预算；不要把本版本讲成稳定高质量长故事系统。

完整证据：[正式报告](experiments/training_extension/REPORT.md)、[执行记录](member_B_execution_log.md)、[待办](member_B_todo.md)。
