# TinyStories GPT4候选来源说明

原作者Ronen Eldan、Yuanzhi Li；官方数据集roneneldan/TinyStories，版本f54c09fd23315a6f9c86f9dc80f725de7d8f9c64，文件TinyStoriesV2-GPT4-train.txt。这里的源文件V2名称与本项目第二轮实验编号不是同一概念。

官方数据卡：https://huggingface.co/datasets/roneneldan/TinyStories/blob/main/README.md 。作者说明该版本只包含GPT4生成故事，原版本还包含质量较低的GPT3.5生成故事。选用候选的理由是改善训练文本质量，不保证本项目模型必然因此改善。

原数据卡许可CDLA-Sharing-1.0，原文副本见本目录LICENSE-CDLA-Sharing-1.0.txt。派生文本继续按同许可共享，不改变其他代码许可。没有使用作者预训练模型权重。

按固定源文件顺序读取前缀，保留前30,000篇符合原ASCII规范化、300至2400字符及全文去重条件的来源故事，随后排除原验证/测试规范化全文重复、旧与新开发/验收开头重合、已人工标记的问题、结构重复及结尾不完整记录，只选128至513个冻结BPE token的完整故事。来源前缀不是全库随机样本，也不构成全量语义认证。

原始下载缓存stories_gpt4_30k.jsonl不入库；同名metadata记录真实源文件、URL、字节数与哈希。派生训练候选train_gpt4_complete.jsonl.gz及gpt4_data_manifest.json记录数量、排除原因、哈希与与旧训练数据的交集。保持原词表和所有留出文件不变。准备候选不等于最终采用，是否训练及效果需查看具体实验记录。
