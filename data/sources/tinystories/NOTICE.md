# TinyStories 来源与变更说明

- 原作者：Ronen Eldan、Yuanzhi Li。
- 来源：https://huggingface.co/datasets/roneneldan/TinyStories
- 固定版本：`f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`。
- 原文件：`TinyStories-train.txt`。未使用官方 validation 文件。
- 论文：https://arxiv.org/abs/2305.07759
- 原数据卡标注许可证：CDLA-Sharing-1.0。完整许可见同目录 `LICENSE-CDLA-Sharing-1.0.txt`，文本副本来自 SPDX license-list-data。

本项目没有使用作者模型权重，仅使用合成文本作为自行实现模型的训练材料。准备后的 TinyStories 文本及其派生划分继续按 CDLA-Sharing-1.0 提供，本说明不将其他项目代码改为该许可。

本轮变更：按官方训练文件顺序读取前缀，选择前20,000篇满足条件的完整故事；统一弯引号、破折号、组合重音和空白；仅接受可由固定ASCII字符表表示、长度300至2400字符的故事；对规范化完整文本去重；按种子42划分本地 train/val/test。不是从全库均匀随机抽样，也不与作者官方评测数字直接比较。

清理后文件保留 `source_index` 和文本哈希，可追溯至官方文件的位置。来源、前缀字节数、哈希、排除数量见 `stories.metadata.json`。未宣称完成语义近重复检测。

下载缓存 `stories.jsonl` 不入库，避免与三份已提交集合重复占用空间。克隆后运行准备程序会先从现有集合离线重建缓存并校验；显式 `--download` 才强制从固定官方版本重新获取。
