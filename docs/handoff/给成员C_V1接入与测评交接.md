# 给成员C：V1权重、故事测评与Demo接入

12月3日进度更新：你的2ede454新版Story studio已接入下述包装，本机实际HTTP核查成功；50组raw_192独立评分已接收归档，不必重新实现或重评同一批。当前已由他人合入main至0fb483e，另有严格零误差断言、正式V1三模式benchmark和视觉录屏待收尾。请优先看[本次反馈](给C_新版核查反馈_2026-12-03.md)。以下保留最初交接协议和main基线说明。

更新：2026年12月2日。正式使用V1，不换V2、不再新增优化。B成果本次合入main；请以包含本文的main版本为基础。C分支本身没有被代改，已有个人工作请先保存，不要用强制重置覆盖。

## 先取得代码，再安装现成权重

工作区干净且正在main时，在仓库根运行：

```powershell
git fetch origin
git pull --ff-only origin main
python -m src.training.install_demo_weights
python -m ui.app
```

上面的pull仅用于main。若正在自己的工作分支，请先保存本地修改，再把origin/main合并进自己的分支；不要直接丢弃个人改动。也可在独立目录克隆main进行复现。依赖基础文件为requirements.txt；使用已有PyTorch环境时先确认torch.cuda.is_available()。B实测环境为Windows、Python3.12、PyTorch2.7.1+cu128、RTX5070 Laptop。configs/requirements-cuda.txt记录B的CUDA环境，但不单独包含完整UI依赖。CPU可加载，性能数字需重新测量。

安装器会先核对两份权重哈希，再复制到UI默认位置；不同旧文件先备份到checkpoints/member-B-backup，不修改源码。完整语料和现成权重已经在仓库，不需要为展示重新训练或下载TinyStories。

|用途|发布来源|安装后位置|
|---|---|---|
|预训练对照|data/models/member-B/pretrain_model.pt|checkpoints/pretrain_best.pt|
|正式故事和操作题|data/models/member-B/finetune_model.pt|checkpoints/finetune_best.pt|

预训练SHA256：ab68a20ff5f4b4aac3c522b6e8d56bb0b79c8a26ec25dc54ba0f7db8fdcc3420。

微调SHA256：b004ac286a2ed704a2de6b0ba74c990147141de7d96f2471b24bd5a24a788125。

结构：4层4头、256维、词表2048、上下文512个BPE token、4,339,200参数。两权重内嵌同一BPE词表，ui.config的tokenizer=None可直接恢复；不要用旧96字符词表。故事和操作题用同一微调权重，不为故事暗中换预训练模型。

## 必须区分三种调用

### 故事展示：接入B现成包装

目前C源码没有被修改，原UI仍按token预算直接生成。只安装权重不会自动避免半句截断。B的稳定调用入口如下，不需要把正则处理复制到UI里：

```python
from src.training.story_generation import generate_story

# service为已load_model的现有ModelService；沿用其模型切换锁。
with service._lock:
    story = generate_story(
        service.model, service.tokenizer, prompt,
        base_tokens=192, hard_tokens=256,
        temperature=0.7, top_k=20, seed=42,
    )

# 分别展示开头和续写；如UI需要一段完整文本，可拼接prompt与displayed_text。
displayed = story['displayed_text']
raw = story['raw_continuation']
```

仅在故事模式使用；操作题与缓存benchmark继续走原入口。该包装目前固定sample及KV开启；不要让UI显示其他策略/缓存开关，却实际仍调用这个固定协议。可将故事演示明确标为固定预设，现有性能页面保持独立。

结果字段：displayed_text为界面续写；raw_continuation、generated_token_ids为完整原文证据；actual_generated_tokens为实际生成量；generation_seconds为完整耗时；stop_reason和sentence_boundary_detected说明句末处理；natural_story_end_detected=false。如需沿用C原响应格式，应在接入处映射字段，保存完整原记录，不把原响应结构无意破坏。

展示规则是实际生成完整256-token后，优先取192-token之后第一个检测到的闭合句末；无则回退到最后句末。没有句末时如实标记，禁止补写结局。提示token数加256必须不超过512，长输入明确提示用户缩短，不静默丢掉故事开头。当前规则是启发式，非EOS，也不保证故事自然结束或语法正确。

### 操作题：原Greedy协议不变

```python
task = service.generate(
    'Stack:\npush a\npush b\npop\nFinal state: ',
    max_new_tokens=32, strategy='greedy',
    use_kv_cache=False, seed=42,
)
```

正式50题存data/prepared/stack_queue/test.jsonl。原成绩预训练0/50、微调49/50，其中栈24/25、队列25/25；完整输出和唯一错例见docs/experiments/training_extension/task_comparison_test.json。评分取输出开头第一个完整列表再比顺序，不宣称整个生成格式完美；不调用标签模拟器假装模型预测。

### 性能：保留原benchmark入口

同一权重、设备、精度、实际BPE提示长度、生成长度、种子与缓存条件，预热/同步/重复计时。故事包装实际算256-token，不能拿展示后更短文本当作生成量，也不能从句末核查得出缓存加速比。512是token上限，跨窗口缓存重建需单独标明。B未替C完成最终缓存性能实验。

## 故事测评材料与协议

所有补充材料位于docs/experiments/story_v1_expanded：

|文件|用途|
|---|---|
|results.json|新增50组及原10组复核，共60组；含raw_192、raw_continuation、displayed_text、tokenID与耗时|
|全部续写与截断对照.md|逐组阅读三种文本，未删除差例|
|C独立评分表.md|新增50组评分空表，由C填写；当前没有独立评分结果|
|助手逐篇观察.md|B执行助手对全部50组的观察，不是C独立结论|
|selection.json、REPORT.md|生成前固定提示、排除规则、模型/提示哈希及限制|

新增50个开头来自原测试1000篇，排除训练全文/开头重合、已记录及预留开头，不按输出效果选题。它们属于发布后补充复核，不替换旧冻结最终验收。原10组两阶段对照仍在training_extension/story_test_pretrain.json与story_test_finetune.json；追加50组只生成了最终微调版，不能编造对应的预训练前后比较。

固定评价对象：若写与旧协议一致的故事指标，评raw_192；若评实际句末展示，另评displayed_text，分开报告。逐项记录角色/主题是否延续、人物事件是否一致、有无明显重复、核心事件是否收束；可用是/否/不确定并附简要依据。不将拟人本身判错，不把句号等于故事完成，不把多个维度加成一个故事准确率。PPT选例需标“展示样例”，完整结果保留。

已知句末统计：新增50组192-token末尾4/50符合规则，句末展示50/50；原10组分别0/10和10/10。原10组前192-token与旧记录10/10逐字相同。这里只证明句中截断改善，故事仍有角色、因果和重复问题。没有再次挑温度或种子。

## C需要交回什么

1. 自己环境的加载与生成确认，记录Python/PyTorch、CPU/GPU及两权重哈希；不必重新完整训练。
2. 50组独立评分表与各维度计数，注明评价raw_192还是displayed_text。旧10组前后评分如使用，应独立成表。
3. 实际UI故事接入确认，保存展示文本和原文；操作题及benchmark没有误走句末包装。
4. 公平的缓存性能原始数据、曲线和条件说明；和A核对其最新预分配版本是否已合入并通过对拍，未完成不能预填收益。
5. 固定V1的故事/操作题/缓存演示录屏和备用结果，与B统一PPT第6、9、10页口径。

B已在本机使用C原ModelService完成加载与生成检查；这不代表C另一环境或实际UI接入已完成。交接仅交付文件，没有代替C填写评分、修改源码或联系他人。
