# 预分配prefill数值断言修复

本轮按用户明确要求实施。先以GitHub API读取最新main1c59371和C2a2cd59，逐个校验导入Git对象，再将main整合进B分支。仅README有冲突，完整保留最新main正文，再附B证据入口；没有回退或覆盖A/C实现。

## 修复的是什么

原tests/test_kv_cache_prealloc.py的prefill测试要求三路FP32 logits最大误差严格为0。本机此前出现4.76837158203125e-7，导致1项失败，指定场景Greedy token仍一致。

这次修复的是**测试判据**，不是更改模型计算、清零误差或提高故事能力：

- 动态/预分配对无缓存logits改为torch.testing.assert_close，atol=1e-6、rtol=1e-5。
- 额外逐位置检查argmax必须完全相等，不能让数值容差容许预测token变化。
- 保留原有逐步decode误差测试、完整三模式Greedy一致性、跨窗口与请求重置检查。
- 没有放宽生成一致性要求，没有跳过失败或改权重；生产模型、缓存和Tokenizer实现与最新main相同。

FP32舍入不要求所有执行路径位级一致。所选阈值覆盖已观察到的小误差，严格argmax与原完整生成对拍共同约束行为；这不是对所有模型或精度的统一容差保证。

## 回归结果

- 预分配专项：11 passed，5.04秒。
- 整合B与最新版A/C后完整项目：110 passed、114 subtests passed，13.51秒，无跳过。
- 完整原始输出保存在tests.txt。与此前“B99全通过、隔离组合1失败”是不同版本，不能混用。

修复仅在member-B交付；远端main和C分支的原断言要在整合该提交后才会改变，不能把B修复说成已更新所有分支。PPT没有修改。
