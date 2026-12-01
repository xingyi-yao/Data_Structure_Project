# 故事数据审阅与1000步GPU试跑报告

本报告对应早期1000步试跑，保留当时的真实失败结论。后续已继续调整表示、语料与训练，并进入混合微调；最新状态见 [成员B执行记录](../../member_B_execution_log.md)。

## 一句话结论

**两次1000步试跑均实际完成，训练流程有效、GPU资源够用，但续写还不能用于展示。没有把loss下降写成故事能力已经达标。**

## 这次具体做了什么

1. 审阅训练集的长度、字符和固定八篇故事，未使用最终测试集挑配置。
2. 根据长度把试跑上下文从原候选512调为1024，只调整B配置。
3. 在RTX 5070上分别从零训练1000步：原模块初始化与小方差正态初始化。
4. 做固定两段文字拟合、位置嵌入干预和解码检查，保留所有原始结果。

## 数据结论

18,000篇训练故事中位长度778字符。512能完整覆盖4.24%，1024能覆盖81.4%。词表外字符、规范化全文重复、结束标记残留均为0。119篇结尾可疑，抽查存在停在半句话的条目；详见 DATA_REVIEW.md。没有在训练过程中删除、补写或重分语料。

## 同预算试跑结果

| 初始化 | 步数 | 第100步验证loss | 最佳验证loss | 最佳步数 | 峰值分配显存GiB |
|---|---:|---:|---:|---:|---:|
| 模块默认 | 1000 | 2.6787 | 2.2698 | 1000 | 3.21 |
| 小方差正态std=0.02 | 1000 | 2.6235 | 2.2081 | 1000 | 3.21 |

两次均为字符词表96、1024上下文、128维、4层、4头、batch16，参数948,992。数据、验证窗口、提示、解码参数和学习率计划一致；初始化额外随机数已隔离，CPU抽样流与两份检查点对拍一致。只改变整体初始化策略，不可归因到某一层；这是单种子的探索，不是多种子统计结论。

小方差策略同时调整Linear/Embedding权重分布及Linear偏置，不修改A/C源文件或模型结构。已有权重加载、恢复和微调时不重新初始化。

验证loss为固定种子抽取20个batch、按有效token加权的估计，不是遍历全部验证集。墙钟时间包含读数据、评估、采样和绘图，不能用于证明初始化改变了计算速度。

## 模型实际写出了什么

以下固定使用开发提示列表第一项，原样显示，不修正模型拼写。其余十个开发提示的各阶段输出全部保存在对应试跑目录。

### 模块默认

提示：Once upon a time there was a little girl named Emma.

```text
 gra bundoke wr wad a d be wand haysan nidd Hirorthind ane he, id he ad. totout fo Theay ald wier ine t angs I hillwiely bom d s wanond he ands awome he athache
```

### 小方差正态

提示：Once upon a time there was a little girl named Emma.

```text
 Ona ly, Squlory. d ay lbinga d haysm. Heda sirorthe s ane he, wache to t. He t fo ngay ay she ey ine te aplouge llidely tom d sco monde thanos t ommind to ache
```

这些输出仍有大量非正常拼写和缺乏连贯情节的问题。Greedy/较低温度的额外检查仍出现重复或碎片，见 decoding_probe.json；不能通过更换解码方式就声称问题已解决。此观察不是C的最终独立评分，不填写最终X/N。

## 诊断说明

从第一个试跑权重出发，对训练集固定两段128字符文本继续拟合200步，loss由2.1229降到0.0065。诊断权重未保存，原检查点哈希不变。这证明固定样本可被学会，不等同于未见故事泛化通过。

将位置嵌入临时置零后，80个固定验证窗口的loss由2.2612变为2.3222，没有改善。因此没有据此删除位置编码或判定A实现错误。

随机流重放与检查点完全吻合：1000步×16段=16,000次抽样，实际涉及10,609篇不同训练故事，占18,000篇的58.94%，有效预测目标12,615,618个。抽样允许重复，不能把1000步称为所有故事都看过一遍。覆盖不足是继续验证训练预算的理由，不是已证明的唯一根因。

目前未见训练loss远低于验证loss的明显分离；更像训练预算、容量或优化设置仍有限制，但尚未确认单一根因。119篇结尾问题不能解释全部生成失败。

## 下一步

先验证更长训练预算是否能学会完整词句，同时处理可疑结尾清单；保留按需数据组织和1024候选上下文。暂不进入任务微调，也不把本轮权重当成正式展示模型。若延长训练仍没有成句，再进行模型容量等单因素对照，不盲目同时改多个条件。

configs/pretrain_stories.json保留为下一轮候选，不能理解为已经完成正式效果验收；本轮完整1000步配置在 configs/pretrain_pilot_1024*.json。若改变总步数或数据，使用独立目录/实验，不把更改调度称为原1000步的精确续训。

## 文件与复现

- data_review.json、DATA_REVIEW.md、TRAINING_SAMPLES.md：统计及真实样本审阅。
- 两个试跑子目录：原始日志、history、配置、early/middle/end/best续写和loss曲线。
- diagnosis.json、sampling_replay.json、decoding_probe.json：诊断与随机流证据。
- pilot_summary.json中的本地路径和SHA256定位试跑权重；权重未上传Git，不冒充正式模型。

```powershell
python -m src.training.review_story_data
python -m src.training.pretrain_pilot --config configs/pretrain_pilot_1024.json
python -m src.training.pretrain_pilot --config configs/pretrain_pilot_1024_small_init.json
python -m src.training.diagnose_pilot
python -m src.training.replay_pilot_sampling
python -m src.training.probe_pilot_decoding
python -m src.training.report_pretrain_pilot
```

使用CUDA环境。已有同名产物时请指定新output/checkpoint目录或按原配置恢复，不覆盖旧实验。生成与数据质量结论均保留局限，未读取最终50题或最终10个验收提示。
