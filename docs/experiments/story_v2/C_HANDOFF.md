# V2句末展示入口与C接入约定

新增代码仅在B的src/training/story_generation.py。C的generate、ModelService、UI和性能入口均未修改。2026年12月2日用户已明确本次展示采用V1；8层候选实验已结束，未显示稳定故事改善，保留记录但不替换V1。本文件中的句末包装同样适用于V1，并非只能用于V2。

## B侧直接运行

仓库根目录，使用安装了PyTorch的项目Python环境：

```powershell
python -m src.training.story_generation --checkpoint data/models/member-B/finetune_model.pt --prompt "Once there was a mom and a boy." --output outputs/demo/story_display_001.json
```

命令在终端打印展示续写，同时保存JSON与Markdown。重复运行请使用新输出文件名；不覆盖旧实验。CPU环境可增加--device cpu。原始文本、展示文本及停止原因均有记录，不只保存截短后的好看部分。

## C已有服务的接入方式

```python
from src.training.story_generation import generate_story

# service为C已经载入同一权重的ModelService。
with service._lock:  # 若在现有并发UI接入，应持有其模型切换锁
    result = generate_story(service.model, service.tokenizer, prompt,
        base_tokens=192, hard_tokens=256,
        temperature=.7, top_k=20, seed=42)
print(result['displayed_text'])
```

这只是交接示例，本轮没有直接编辑C源码。需要接入C界面时由C安排。操作题仍使用service.generate的Greedy32-token协议，与故事共享同一个最终微调权重；不能为了故事效果静默切换到另一模型。

## 必须保留的含义

- 包装一次实际生成256个新token，随后选择展示终点；不是生成到句末就提前停止计算。generation_seconds与tokens_per_second计入全部实际生成量。
- 优先选择基础192-token文本之后第一个闭合句末，没有则回退到最后检测到的完整句。若始终未找到句末，返回原文并标记hard_budget_no_detected_sentence_boundary，不伪造成功。
- 句号、问号、感叹号及双引号检查是英文启发式，不证明语法或情节已经完结。natural_story_end_detected始终为false，本轮没有引入EOS。
- displayed_text必须是raw_continuation未改写的前缀。10个旧开发样例实际核对：前192-token文本与V1旧记录逐字相同，展示也为原始前缀，见display_integrity.json。
- 提示加硬预算超过模型上下文时直接报错，避免追加时把开头滑出窗口。当前512-token上限不是512个英文单词。
- C正式性能Benchmark继续用原入口与统一协议；不要把截短展示文本的速度与原生成性能混比。

如需真正学习何时结束故事，应在未来版本统一训练结束标记与生成协议，另行验证；不是本轮启发式的效果。故事连贯性是否改善以固定开发/最终全部原文为准。
