# 当前数据与历史数据

本轮展示采用“英文短故事预训练 → 栈／队列操作补全微调”，并检查微调后故事能力保留。已准备数据不代表已完成正式训练。

## 新数据

- `prepared/stories/`：TinyStories完整故事，18,000篇训练、1,000篇验证、1,000篇测试。
- `prepared/stack_queue/`：5,000条训练、500条验证、50条测试，栈与队列各占一半。
- `prepared/STATISTICS.md`：可直接用于答辩第4页的数据统计摘要。
- `prepared/statistics.json`：完整长度、token数、集合哈希、重复检查和数据版本。
- `prepared/tokenizer.json`：使用C已有字符Tokenizer格式的96字符固定ASCII词表；不从验证／测试文本学习。
- `prepared/stories/development_prompts.json`：10个验证集开头，用于开发期间三阶段观察。
- `prepared/stories/acceptance_prompts.json`：10个测试集开头，交C做最终故事验收；不用于训练或检查点选择。

JSONL一行是一篇完整故事或一道完整操作题。故事先按规范化全文去重再划分，训练器只在单篇内部抽窗口。短文档用空格填充输入，以 `-100` 屏蔽填充标签；没有修改C的Tokenizer，也未添加它不支持的UNK/EOS接口。固定词表覆盖检查已纳入准备程序；不支持的字符在准备时明确拒绝，不临时扩词表。

## 操作题规则

栈从底到顶、队列从队首到队尾书写。`push/enqueue` 在右端加入元素；`pop` 删除右端；`dequeue` 删除左端。第一版只生成合法操作，元素取 `a` 到 `f`，每题3到10步，至少有一次移除。允许重复元素，空状态写作 `[]`。

标准答案由Python列表模拟产生。按完整抽象操作序列建立分组哈希，同一序列的栈版和队列版也进入同一集合；当前每种形式仅有一个固定英文模板，若增加改写，必须跟随原哈希进入同一集合。未声称测试了任意长度、任意语言描述或任意符号的泛化。

测试集中每种结构25题：空结果5题、单元素结果10题、多元素结果10题。所有测试题最长135字符；正式上下文512足以容纳完整输入及32字符输出预算。训练器拒绝截断任务操作。

## 旧材料

旧B的莎士比亚数据、配置、文档和代码在 `archive/member-B-2026-10/`，有逐文件校验清单。主分支原有 `raw/` 和 `processed/train.txt、val.txt` 保持原样，作为旧入口和小文本联调示例；新配置不会读取这些示例。这样不破坏其他成员可能使用的旧路径。

## 重建

```powershell
python -m src.training.prepare_data
```

已有准备文件时可以离线重建；来源缓存缺失但准备文件存在时从集合恢复。强制重新下载：

```powershell
python -m src.training.prepare_data --download --stories 20000 --seed 42
```

TinyStories来源、原许可和清洗说明见 `sources/tinystories/NOTICE.md`。统计中的token数使用本轮字符Tokenizer口径，一个字符对应一个token；不等于英文词数。完整故事哈希跨集合重复为0，不表示语义相似故事完全不存在。
