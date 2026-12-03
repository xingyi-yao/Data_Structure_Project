# C新版与正式V1的隔离兼容核查

后续实施更新：用户已要求处理该数值测试，B整合最新main并采用FP32数值容差＋严格argmax一致判据后，专项11项、完整110项/114个subtests通过；见[修复回归](../numeric_assertion_fix/REPORT.md)。下面95通过1失败和107通过1失败保留为修复前证据。生产实现未改，main/C在整合B修复后才会生效。

日期：2026年12月3日。核查C提交2ede4549b3c66b636300b1f2f546b22040ac68e1，B基线7ef0848。核查开始时main为bd99a24；发布前发现他人已将C新版合入main至0fb483e，API核对其双亲为bd99a24和2ede454，文件树与被核查的C版本相同。以下实测适用于该文件树，但没有重复冒充在新main上执行。本轮仅在B写核查文档，没有修改A/C源码、断言、PPT、权重或生成参数，没有自行合并/覆盖main。

## 结论

C的Story studio已接入B的句末包装，实际HTTP调用能够加载V1并返回与原记录一致的输出。三种缓存模式的指定实权重场景逐token一致。此前“故事界面尚未接入”的旧待办应更新为：代码已由他人合入最新main，本机实际接口核查完成，视觉验收、C自己设备确认与最终录屏另行完成。

目前不能写“C新版全部测试通过”：C原分支测试有1项严格浮点相等断言失败。三模式演示页的单次计时也不是正式性能benchmark，仍需C补齐真实V1的公平曲线。

## 隔离方式与环境

在work/c_review_2ede建立detached worktree，保留2ede454，不改变任何分支。第一次读取环境发现训练venv没有Gradio，于是新建work/venv-c-review，引用原Torch依赖搜索路径，只向新环境安装Gradio5.49.1及依赖，未向原训练环境安装包。静默依赖准备无进度时中止，改为有限超时、带日志安装；补齐新环境提示的networkx/setuptools后启动成功。review_environment.txt记录实际环境。

C原代码的全测试和实权重对拍使用原venv-cuda：PyTorch2.7.1+cu128、RTX5070 Laptop。实际HTTP界面使用隔离Gradio5.49.1和同一Torch。模型通过C分支既有install_demo_weights安装到该隔离checkout的ignored checkpoints，只写本地运行产物。结束时临时服务已关闭，git status确认C跟踪文件仍干净。

## 已验证的功能

|核查|方法|结果|
|---|---|---|
|两份V1权重兼容|原ModelService在C代码上分别加载预训练和微调发布权重|加载成功，SHA256与冻结值一致|
|普通三模式输出|两模型分别以同一prompt追加8个Greedy token|none/dynamic/prealloc完全一致|
|接近窗口与跨窗口|两模型分别510-token提示追加8-token、512-token提示追加3-token|共4组逐token一致；加普通场景合计6组|
|故事包装直接调用|微调版固定Max loved football.，192/256预算、温度0.7、top-k20、seed42|全部256-token、前192-token与displayed_text均与冻结补充记录一致|
|实际Story studio接口|启动C原create_app，通过本地HTTP队列调用continue_story|返回两个阅读面板，保存原文与展示，256-token及展示再次与旧记录一致|
|实际缓存比较接口|对原测试集第一道操作题HTTP调用compare_cache|三模式均32-token且完全一致；首列表答案均正确，不当作新增总体准确率|
|无效故事输入|通过HTTP传空白开头及超出预算的开头|分别返回Enter a story opening与缩短到256-token的明确提示|
|保护数据与代码|核查C checkout的git状态和发布模型哈希|跟踪文件干净，正式权重未变|

实际UI记录见实际UI接口核查.json，三模式与故事对拍见V1实权重三模式与故事对拍.json。这里的“实际UI接口”是本地服务和HTTP调用，没有浏览器截图、手工点击或视觉验收，不冒充录屏完成。

## 尚有一项测试失败，必须保留

|测试范围|实际结果|
|---|---|
|B现有分支（此前边界轮次）|97项、114个subtests通过，无跳过|
|C原2ede454分支|95项通过、1项失败、94个subtests通过，11.24秒|
|C原代码加B新增12项测试，运行时隔离组合|107项通过、1项失败、114个subtests通过，10.79秒|

组合核查没有创建合并提交或改C文件：子进程以C checkout优先解析src模块，仅为C中尚不存在的B benchmark模块补充B训练模块搜索路径，再执行C原tests加B的boundary/structure新增文件。其作用是验证B新测试与C新实现可否共同工作，不代表已经合并。

两次失败均为tests/test_kv_cache_prealloc.py的TestPrefillAndDecode.test_1_prefill_logits_identical，原测试要求预分配prefill与无缓存logits最大绝对差严格为0。本机观察为4.76837158203125e-7；动态缓存与无缓存为0。没有把失败改为跳过或改动断言。原始失败输出分别保存在C分支完整测试.txt与C代码加B新增测试_隔离组合.txt。

该量级可与FP32数值差异相符，但本轮没有锁定唯一原因，也不凭小误差宣布所有实现都正确。指定V1六组Greedy结果均一致，微调权重另一次prefill对拍三路差值为0。建议A/C确认此测试需要“位级相同”还是“合理数值容差＋Greedy逐token严格一致”的双重判据；确认后由其本人处理并回归。本轮不代改A的测试。

## 三模式演示计时与正式benchmark要分开

后续补充进度：B已在同一2ede454运行时、正式V1微调权重上补齐9场景公平三模式实测及原始数据，见[正式V1三模式性能报告](../v1_three_mode_cache/REPORT.md)。以下保留最初核查时对单次演示及旧小模型实验的口径说明；性能证据缺口已补，C仍需确认引用、设备和录屏。

C的ui/pages/studio.py中compare_cache按none、dynamic、prealloc固定顺序，各测一次32-token；没有完整预热、多次重复和交替顺序。界面可演示输出一致和这一次的耗时，不能据此挑一个速度比放到PPT作为最终性能结论。

现有Performance Benchmark页仍为无缓存/动态缓存两模式。仓库A的scripts/benchmark_kv_modes.py及docs/evidence/kv_cache_benchmark.json采用小随机模型：词表30、上下文128、64维、2层；其计时3轮取最快，不能直接转用于正式V1的4层、256维、词表2048和512-token上下文。复制量原理与小模型验证可以引用，必须标明对应结构与场景。

正式V1的不同长度、窗口内及跨窗口的预热/同步/重复计时、原始轮次、中位耗时与缓存占用已由B后续完成。单次HTTP运行数值仍只作原始留证，正式加速或取舍结论应引用新报告，不从演示单次计时计算。

## 协作状态更新

- C已提供50组raw_192独立评分：主题延续43、人物事件一致5、明显重复34、核心事件收束17（各项“是”的数量，维度独立）。原件按原文字归档在story_v1_expanded，评分不是展示版的语义分数。
- 句末工作台与三模式演示代码已经存在，本机HTTP功能核查完成；不再将其写成完全未接入。
- 未完成：严格精度测试判据确认及回归、性能曲线口径确认、视觉/实际设备最终验收和录屏；B的补充benchmark、边界及三模式性能记录仍需与最新main整合。正式V1三模式曲线已后续补齐。C新版已由他人合入main，不再重复安排该合并。本轮没有修改任何分支上的A/C源码。
- 本轮不修改任何PPT。后续仅完善B本人负责内容，A/C页面由其本人处理。

## 复核入口

在包含C该提交的独立目录、已准备依赖及权重后运行python -m pytest tests -q可复现C分支回归；python -m src.training.install_demo_weights与python -m ui.app是其原有入口。验证脚本原执行副本位于本工作区work/review_c_v1.py和work/review_c_ui.py，scope.json记录其哈希；脚本按当前工作区布局定位隔离checkout及旧记录，不承诺复制到任意目录即可运行。

本报告不把功能核查升级为新的模型最终验收，不重复计算故事独立评分，不修改49/50成绩。main与A/C分支只读，核查结果仅随B文档发布。
