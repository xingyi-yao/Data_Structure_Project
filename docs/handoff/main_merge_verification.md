# 本次main合并核查

时间：2026年12月2日。用户明确授权合并main并提供B/C交接，未授权代写C测评或修改A/C源码。

- 合并前远端main：746d20e744907b08ae4823ebdd74cfbd4c29c96b。
- 已发布B成果：961cd5d249bf99e1f759c754713262576ba3d4ad。
- 补充交接文件的B提交：58d8358713bec70196ad815faeb662b338463686。
- 正式双亲合并提交：278903114c89318e21d6babbabe8f25558b74a36，双亲为原main和上述B提交，无冲突。
- 合并后仅补充执行日志与本次核查证据；正式远端发布提交以Git历史及本地outputs合并回执为准。

在实际main工作区运行：

```text
../venv-cuda/Scripts/python.exe -m pytest tests -q
85 passed, 94 subtests passed in 42.12s
```

无跳过。使用真实CUDA环境，未新增训练或调参。另以C现有ModelService分别加载两份V1权重，在CUDA缓存模式各生成8个Greedy token，入口正常；这只是合并后加载核查，不是新故事验收或速度测量，不能将相同短输出误解为两份权重完全相同。两份权重SHA256与冻结值一致，见main_merge_smoke.json。

对合并前main逐文件核对src/model、src/tokenizer、src/inference、src/optimization、src/utils、ui、scripts和config.py，无差异。合并保留历史实验文件，不启用V2。README新增当前V1和两份交接入口；C界面句末接入、独立评分、实际录屏和B最终PPT仍为待办。

发布采用普通非强制推送，若远端main在发布期间变化应先重新整合，不覆盖他人提交。远端确认后本地交接目录另存main/member-B/A/C实际分支头和本次提交、干净工作区等回执。
