# 成员 B：旧成果归档、代码整合与数据准备执行记录

执行日期：2026年12月1日（北京时间）。

本记录用于说明本轮做了什么、在哪里操作、结果是什么。任务依据为用户明确授权：完成旧成果归档、代码整合和数据准备，并推送到 `member-B`；不得修改 A、C 的代码及远端 `main`。本轮不包含正式长训练、最终效果验收或制作PPT。

## 一、操作位置与起点

本地仓库位于：

```text
C:\Users\coco_\Documents\Codex\2026-11-30\https-github-com-xingyi-yao-data\work\repo
```

仓库远端为 `https://github.com/xingyi-yao/Data_Structure_Project.git`。开始时本地 main 工作区干净，没有用户未提交修改。

通过 GitHub 官方 API 只读核对远端分支，确认本地已有对象与远端一致：

| 分支 | 本轮起始提交 |
|---|---|
| main | `746d20e744907b08ae4823ebdd74cfbd4c29c96b` |
| member-B | `86aa6b83a9cb377b01dfcd97cf1a395ff1b67570` |
| member-A | `c0a8a8059de850e083075fdadb153125395545b5` |
| member_C | `e826be22e48037153f51c494cbb73a512e5650c0` |

普通 Git HTTPS 拉取多次出现连接重置，未成功取得新的数据；API核对表明没有遗漏新的远端提交，因而继续使用上述已存在的对象，不把“拉取失败”写成“拉取成功”。

## 二、分支整合方式

在本地从所选 main 提交建立 `member-B` 工作分支，再用 `git merge -s ours --no-commit origin/member-B` 将旧B历史接入待提交的合并关系。这里的 `ours` 只用于建立两条历史的共同后继，不代表自动保留或丢弃全部B成果。

随后手动提取旧B成果做完整归档，并在B负责的训练目录中整合需要复用的功能。这样保留旧B的提交祖先关系，远端B更新可以采用非强制方式；没有重置、删除或改写旧B提交，也没有向main执行合并。

整合时以main现有模型、Tokenizer、生成和UI为兼容基准。对 `src/model/`、`src/tokenizer/`、`src/inference/`、`src/optimization/`、`src/utils/`、`ui/`、`scripts/` 及公共 `config.py` 做了差异核对，39个受保护文件与所选main版本一致。没有引入A分支的新缓存代码，也没有修改A、C远端分支。

## 三、旧成果归档

从旧B原提交逐字节读取21个文件，保存到 `archive/member-B-2026-10/`，共10,900,858字节。归档包括：

1. 莎士比亚戏剧与十四行诗原始数据。
2. 预训练和微调各自的train、val、test划分。
3. 旧预训练／微调配置、保存的字符词表。
4. 原数据集、训练、检查点、微调和评估实现及数据集测试。
5. 原README、数据说明和训练文档。

`manifest.json` 记录原路径、归档路径、大小和SHA256。已逐一重新计算并核对，21个文件均一致。归档文件原文不修改，历史指标不移作新任务结果。

仓库没有跟踪旧`.pt`权重及旧训练输出；Downloads顶层检查也未发现`.pt`。没有扫描或删除用户其他目录，不声称其他设备上没有这些文件。

main原有 `data/raw/` 小文本、问答和旧processed示例路径保持不变，避免影响其他成员已有入口。新训练配置明确读取 `data/prepared/`，不会误用旧样例。

## 四、B训练代码整合结果

| 文件 | 实际处理 | 结果 |
|---|---|---|
| `src/training/dataset.py` | 保留main接口，新增DocumentDataset和ReplayDataset | 窗口不跨文档；短样本屏蔽填充标签；任务不截断操作；可混合故事样本 |
| `src/training/checkpoint.py` | 兼容原保存／加载签名，新增阶段、父权重、词表哈希等元信息 | 生成的检查点可由C原ModelService直接加载 |
| `src/training/evaluate.py` | 按有效标签token数加权 | 故事、答案掩码和短文档不会因填充数量不同而错误平均 |
| `src/training/trainer.py` | 新增两阶段复用训练器，迁入B旧流程的调度功能 | AdamW、warmup、cosine decay、裁剪、验证、恢复、曲线和阶段样例形成闭环 |
| `src/training/pretrain.py` | 新增本轮故事预训练入口 | 显式使用新JSON配置与已划分文档 |
| `src/training/finetune.py` | 接入新训练器 | 从预训练权重开始，新建优化器，记录父权重SHA256 |
| `src/training/evaluate_tasks.py` | 新增操作题前后评测 | 默认val，显式test才使用最终50题；预测来自模型，模拟器只提供标准答案 |
| `src/training/compare_generation.py` | 新增故事输出导出 | 调用C现有生成接口，按相同设置输出故事续写 |
| `src/training/smoke_check.py` | 新增可复现短流程核查入口 | 验证恢复、微调、加载、生成和阶段样例，不训练正式模型 |
| `configs/` | 新建两份实际可读取的扁平JSON配置 | 命令行覆盖配置；未知字段报错；路径以仓库根目录解析 |

原 `src/training/train.py` 保持main版本，仍可用于小文本联调；本轮预训练应运行 `python -m src.training.pretrain --config configs/pretrain_stories.json`。新微调入口和原旧参数不完全相同，实际命令见 `docs/training.md`。

为了符合用户明确提出的故事能力保留目标，微调实现了可调故事重放，并记录微调前后故事验证Loss。混合batch先对每篇有效token取平均，再对样本平均，使默认25%故事样本不会因文本更长而压过短任务答案。默认候选保护条件为故事CE不高于基线加0.2；这只是工程筛选条件，不是作业标准，更不能替代最终续写验收。没有合格候选时不生成冒充合格的best。输出目录已有同阶段产物时，要求恢复训练或换新目录，防止覆盖历史实验。

## 五、TinyStories数据准备

来源为官方 `roneneldan/TinyStories` 数据仓库，固定版本 `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` 的 `TinyStories-train.txt`。仅获取文本，不加载作者模型，不调用Transformers搭建模型。

本轮顺序读取官方训练文件前缀，共检查20,232篇完整故事，保留20,000篇。排除231篇长度不合要求和1篇无法由固定ASCII词表表示的故事。读取的前缀为18,874,368字节，相关哈希已记录；没有下载约1.9GB的全文件，也没有使用官方validation集。这是前缀中的合格样本，不是全库均匀随机抽样。

处理顺序是：按故事结束标记恢复完整篇 → 规范化引号、重音与空白 → 筛选300至2400字符 → 按规范化完整文本去重 → 固定种子42按篇划分 → 训练时在单篇内取token窗口。

| 集合 | 独立故事数 | 字符／字符token数 |
|---|---:|---:|
| Train | 18,000 | 15,621,663 |
| Val | 1,000 | 864,938 |
| Test | 1,000 | 871,095 |

三对集合之间规范化完整故事重复数均为0。这里的检查忽略大小写、标点和空白差别，但不是语义级近重复检测，不声称所有相似情节都已排除。

新词表为预先固定的96个ASCII字符，沿用C已有的字符Tokenizer格式。它不通过验证或测试文本建表，不修改Token ID，不增加C尚未支持的UNK/EOS。整个准备集合已通过字符覆盖检查。字符数等于本轮token数，不等于英文词数。

在验证集准备10个 `development_prompts.json`，用于开发期间阶段观察；在测试集另留10个 `acceptance_prompts.json` 给C最终验收。本轮没有用它们运行正式最终效果评估。

数据保存在 `data/prepared/stories/`。完整来源、前缀哈希、清洗变更及CDLA-Sharing-1.0完整许可保存在 `data/sources/tinystories/`。下载缓存被忽略，避免重复存储；准备后的三份集合完整入库。

## 六、栈／队列数据准备

用标准库程序生成2,775组互异的抽象操作序列，每组派生一个栈题和一个队列题。先按抽象操作序列划分集合，再生成两种题面，因此同一操作序列的栈版、队列版或未来改写不会跨集合。

| 集合 | 栈题 | 队列题 | 总题数 | 字符／字符token数 |
|---|---:|---:|---:|---:|
| Train | 2,500 | 2,500 | 5,000 | 419,705 |
| Val | 250 | 250 | 500 | 42,566 |
| Test | 25 | 25 | 50 | 3,955 |

每题3至10步，元素为a至f，至少一次移除，只生成合法操作。允许重复元素。栈按底到顶、队列按队首到队尾表示；空状态为 `[]`。每类测试题包括空结果5题、单元素10题、多元素10题。

逐题核对了全部5,550题的标签与模拟结果，跨集合抽象序列重复数为0。最终50题尚未用于模型效果测试，未填写准确率。正式512字符上下文足以容纳现有题目和32字符输出预算；训练和评测入口都拒绝静默截断操作。

数据保存在 `data/prepared/stack_queue/`，所有统计、长度和SHA256见 `data/prepared/statistics.json`，摘要表见 `STATISTICS.md`。

## 七、验证过程与结果

验证使用仓库外的专用虚拟环境 `work/venv`，没有修改系统Python包。PyTorch下载曾因连接提前结束而哈希不符，未绕过校验；改为校验Content-Range的分段获取，最终安装包SHA256与官方值一致，使用CPU PyTorch 2.5.1。

1. 归档验证：21个文件SHA256全部一致。
2. 数据隔离验证：两类数据的跨集合重复检查全部为0；5,550题标签核对通过。
3. 离线重建验证：在独立临时目录只复制已准备集合和来源元信息，离线重建缓存及所有划分；生成文件逐字节一致。
4. 现有及新增测试：`python -m pytest tests -q -rs`，55项通过、1项跳过，另34个subtests通过。跳过项需要CUDA，本机CPU环境不执行。
5. 短训练：8篇故事训练小样本、4篇验证小样本，运行6步，验证训练、日志、曲线和检查点路径。
6. 中断恢复：模拟第2步检查点之后中断，再恢复至第6步；与连续6步训练的参数最大差为0，历史记录一致。
7. 微调联调：从上述短预训练权重继续6步，每batch为3道任务加1篇故事；父权重哈希和同词表检查通过，故事验证Loss被记录。
8. C接口联调：未修改C代码，用其原ModelService分别加载短预训练和短微调检查点，并进行缓存Greedy生成，均成功生成指定4个token。
9. 评测联调：仅对4道验证小样本运行评测器；没有使用最终50题。
10. 阶段样例：early、middle、end文件均成功输出，采样配置一致。

联调中发现并修正了核查脚本对布尔mask做减法的问题，并在Windows清理临时目录前关闭本次日志文件句柄。修正均位于B新增核查脚本，没有改动A/C实现。第一次审计直接比较Python字典与JSON时受到整数键序列化影响，已改为统一JSON表示并通过逐文件字节核对；没有修改数据来迎合核查。

验证证据见 `docs/evidence/b_smoke_check.json` 和 `b_preparation_audit.json`。短训练输出只用于证明工程可运行，临时权重不作为正式模型交付；本记录中的Loss不是正式效果。没有在PPT填入未经正式评测的数字。

## 八、如何核查与继续

先看 `archive/member-B-2026-10/manifest.json` 核对旧成果，再看 `data/prepared/STATISTICS.md` 核对数据，最后按 `docs/training.md` 运行本轮入口。当前两份配置是正式试跑候选，仍应结合实际设备决定训练预算。

本轮准备完成后的下一阶段才是：正式预训练、三阶段真实续写、任务微调、故事能力保留评测、50题最终前后对照，以及C的性能与现场演示。A/C接口已经本地联调，仍应由她们在各自环境复核；本次不替她们改代码或填性能结果。

## 九、提交与远端核查

本地归档、整合、数据准备和验证完成后，提交范围只包含B训练目录、B新增测试、数据、配置、归档、文档及下载缓存忽略规则。提交保留main和旧B两个父提交，使旧贡献历史仍可追溯。

首批成果已发布至远端 `member-B`，提交号为 `eaaa964af3f430f052ea86bd86c88ec665fc20cf`。普通 `git push` 因连接重置失败，随后使用本机既有Git凭证通过GitHub官方Git Data API发布；逐一核对blob哈希、远端tree与本地tree一致后，以 `force=false` 更新且只更新 `refs/heads/member-B`。没有在日志或仓库中保存令牌。

发布过程中第一次创建tree因Windows中文路径解码问题被API拒绝，当时分支尚未更新；修正UTF-8解码后，完整目录树哈希匹配并成功发布。API上传的Git对象与普通Git推送结果相同，提交保留两个原父提交。首批回执见 `docs/evidence/b_publication.json`。

发布后再次读取远端分支，main、member-A、member_C均仍为本记录第一节的原提交。随后将混合损失权重核查、最新短流程证据、归档测试排除规则及本记录作为补充提交更新同一个member-B，最终版本以该分支HEAD为准。

补充代码与核查记录已成功发布，提交为 `04e76583c45e8052296e8cd788d80cef8d360149`。最后复核C原UI发现它默认读取根checkpoints中的两份best，而候选配置采用隔离子目录；已在 `docs/training.md` 补充命令行路径覆盖与交付方式，不修改C的UI配置。本轮没有正式权重可供复制，正式训练后才执行该交接。此说明与本记录的文档更新继续推送同一member-B分支。

为避免Windows或其他平台克隆时自动转换换行而破坏校验，本轮只针对B归档与准备数据追加 `.gitattributes` 规则；新数据固定UTF-8/LF。归档历史文件本来存在的尾随空白保持原样，非归档改动通过 `git diff --check`。`archive/conftest.py` 仅阻止pytest执行历史版本测试，原归档测试文件没有改写。


## 十、2026年12月1日追加：CUDA补验已完成

用户要求补齐此前跳过的GPU验证。本轮先用nvidia-smi确认本机确有NVIDIA GeForce RTX 5070 Laptop GPU、驱动573.22、约8GB显存。此前跳过的原因是验证环境安装了PyTorch 2.5.1+cpu，不能据此推断硬件没有GPU。本轮不修改驱动、A/C代码或main。

在工作区建立 `work/venv-cuda`，独立安装官方PyTorch 2.7.1+cu128及SymPy 1.13.3，通用依赖只读复用原CPU环境。已重新检查原CPU环境仍为2.5.1+cpu，没有更新系统Python或用户已有Conda环境。GPU实际加载的torch模块来自venv-cuda目录。

针对RTX 50系列选择官方支持Blackwell的CUDA 12.8构建。安装包为3,273,024,349字节，普通代理传输存在提前断开；改用分段校验及官方CDN直连断点续传，最终完整SHA256为 `2bb8c05d48ba815b316879a18195d53a6472a03e297d971e916753f8e1053d30`，与官方索引一致后才安装。仅清理了确认位于工作区的可重建cuda_parts下载缓存，未清理旧成果。系统代理设置保持原样。

实际GPU结果如下：

| 检查 | 操作与位置 | 结果 |
|---|---|---|
| CUDA硬件执行 | CUDA环境中创建GPU矩阵并相乘，执行同步后检查数值 | 通过，实际设备为RTX 5070，计算能力12.0，运行时CUDA12.8 |
| 原先跳过的测试 | `tests/test_generation.py::TestGeneration::test_cuda`，原测试文件未修改 | 1项通过 |
| 全套测试 | CUDA环境运行 `python -m pytest -q -rs` | 56项通过、34个subtests通过、0跳过 |
| 真实模型闭环 | `python -m src.training.smoke_check --device cuda` | GPU前向、反向、保存、加载、6步预训练和6步微调通过 |
| GPU中断恢复 | 第2步后模拟中断，再恢复至第6步；开启确定性算法及CUBLAS工作区配置 | 参数最大差0，训练历史一致 |
| C原加载和生成接口 | 分别加载两阶段短权重，在GPU比较缓存／普通Greedy输出 | 均可加载，输出一致；C代码未修改 |
| 正式候选配置容量 | `python -m src.training.cuda_preflight` | 512上下文、128维、4层、4头、batch16，10步预训练与10步微调通过 |

候选模型参数量883,456，PyTorch峰值分配显存992,390,144字节，约946.4MiB。此口径不包含驱动等全部GPU占用，不能当成nvidia-smi总显存，也不是C的性能优化结果。短运行计时包含数据准备与绘图，不据此声称缓存加速。

预检权重和原始日志位于本仓库 `outputs/cuda-preflight-20261201-105030/`，按既有规则不上传权重。它们仅证明配置可在GPU运行，不能作为正式预训练或最终微调成果；未使用最终50题，也未填写正式故事连贯性、任务准确率或缓存性能数字。

证据文件为 `docs/evidence/b_cuda_targeted_test.txt`、`b_cuda_tests.txt`、`b_cuda_smoke_check.json`、`b_cuda_preflight.json` 和 `b_cuda_validation_summary.json`。新增B预检入口和可复现GPU依赖清单 `configs/requirements-cuda.txt`，实际命令补充在 `docs/training.md`；.gitignore仅追加GPU虚拟环境忽略规则。

截至此次补验，原“55通过、1项CUDA跳过”仅为历史CPU环境结果；当前CUDA环境的全套结果已经是“56通过、无跳过”。本轮GPU记录和B核查入口继续发布到member-B，A/C源文件与所选main版本的差异仍为0。正式长训练仍属于下一阶段。
