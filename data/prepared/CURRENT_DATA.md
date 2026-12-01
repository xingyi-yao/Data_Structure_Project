# 当前正式BPE版本的数据统计

本页为实际训练与交付的数据版本说明。预训练、微调和最终评测已完成，故事质量仍有限，详见../../docs/experiments/training_extension/REPORT.md；数据统计本身不代表效果合格。初始字符版本继续保存在STATISTICS.md。

最终故事验收采用 `stories/acceptance_prompts_unseen.json`：在原1,000篇测试故事中按固定顺序选择10个与任何训练文档开头无规范化词前缀重合的提示。原acceptance_prompts.json保留为历史版本，不能再将其中全部开头称为未见开头。最终操作题仍为原50题。

| 数据 | 集合 | 文档/题目数 | 字符数 | BPE token数 |
|---|---|---:|---:|---:|
| stories | train | 97,434 | 83,519,431 | 38,044,841 |
| stories | val | 1,000 | 864,938 | 394,693 |
| stories | test | 1,000 | 871,095 | 397,982 |
| stack_queue | train | 5,000 | 419,705 | 260,140 |
| stack_queue | val | 500 | 42,566 | 26,440 |
| stack_queue | test | 50 | 3,955 | 2,414 |

词表为2,048个词片段，仅从原17,906篇审阅训练故事学习，扩充时没有重训词表。字符数和token数不相同；token ID和合并规则随权重保存。

故事训练采用train_expanded_100k.jsonl.gz；原验证1,000、测试1,000不变。新增故事排除所有原始划分的规范化全文指纹，跨集合全文重复为0，未声称完成语义近重复检测。

操作题仍为原5,000/500/50题，按完整抽象操作分组，最终测试栈/队列各25题。标准答案与模型预测分开。此统计程序仅统计测试文件长度和哈希，没有生成测试预测，也未用于学习词表。

扩充故事版本：`6c257a2be2a2c3dc131d651d657e43f21d8658c132f676c3842dd3882794c3a1`。逐文件哈希及完整统计见docs/experiments/training_extension/data_statistics.json，来源、许可与处理见data/sources/tinystories/NOTICE.md。
