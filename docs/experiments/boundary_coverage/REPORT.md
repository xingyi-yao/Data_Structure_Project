# B模块边界测试覆盖与正确性证据总表

更新：2026年12月3日。本轮只补充测试和证据，不修改训练/生成实现，不改PPT、A/C代码、正式数据或权重。下表是需求与测试证据对应关系，不是覆盖率工具报告，不声称达到100%分支覆盖。测试通过也不等于模型故事语义合格。

## 核查方式

人工阅读测试与生产实现，按输入、标签、操作语义、存储、检查点和展示边界分类；仅对缺少直接证据的边界新增9个测试方法。已有A/C测试只引用，没有编辑。test_inventory.json保存全部测试方法与代码行号，tests.txt和junit.xml保存本次实际执行结果。

|类别|边界及预期|对应可执行测试|
|---|---|---|
|规范化去重与划分隔离|大小写/标点变体归组，首现顺序不变，集合间无全文指纹重合|[test_story_normalized_duplicates_grouped_before_split](../../../tests/test_b_data_preparation.py#L12)；[test_first_occurrence_and_normalized_duplicates](../../../tests/test_b_structure_benchmarks.py#L8)|
|操作序列划分|相同抽象序列不跨训练/验证/测试，测试栈/队列均衡|[test_tasks_reproducible_and_test_balanced](../../../tests/test_b_data_preparation.py#L20)|
|栈与队列语义|相同操作LIFO/FIFO结果不同，空结果、重复值与连续移除|[test_stack_queue_have_different_semantics](../../../tests/test_b_data_preparation.py#L7)；[test_production_stack_queue_empty_duplicate_and_consecutive_removes](../../../tests/test_b_boundary_coverage.py#L13)|
|非法操作及下溢|空容器移除、清空后继续移除、未知操作抛错|[test_production_simulator_rejects_underflow_and_unknown_operation](../../../tests/test_b_boundary_coverage.py#L26)|
|FIFO对拍与规模|显式移除轨迹、空状态和固定随机轨迹对拍|[test_fifo_keeps_order_duplicates_and_empty_state](../../../tests/test_b_structure_benchmarks.py#L15)；[test_fixed_random_traces_match_production_and_removed_order](../../../tests/test_b_structure_benchmarks.py#L27)|
|文档隔离与填充|样本不跨篇，短篇余下标签为-100|[test_no_document_crossing_and_padding_masked](../../../tests/test_b_training_pipeline.py#L22)；[test_known_first_last_and_short_document](../../../tests/test_b_window_storage.py#L10)|
|答案右移与prompt屏蔽|答案首字符仍参与预测；prompt及填充不计损失|[test_answer_shift_and_prompt_mask](../../../tests/test_b_training_pipeline.py#L30)；[test_task_answer_mask_matches_production](../../../tests/test_b_window_storage.py#L21)|
|上下文临界值|W+1 token提供W个输入/右移目标，任务再多1 token拒绝|[test_exact_context_boundary](../../../tests/test_b_window_storage.py#L33)；[test_task_exact_window_plus_target_and_overflow](../../../tests/test_b_boundary_coverage.py#L32)|
|空文档及空答案|拒绝空/单token文档、不匹配prompt和没有答案的任务|[test_document_rejects_empty_short_or_misaligned_prompt](../../../tests/test_b_boundary_coverage.py#L43)；[test_empty_task_answer_rejected_before_batching](../../../tests/test_b_boundary_coverage.py#L51)|
|窗口索引与内存保护|非法起点、空batch、不合法形状/长度拒绝，分配前检查容量|[test_invalid_requests_rejected](../../../tests/test_b_window_storage.py#L56)；[test_memory_guard_precedes_allocation](../../../tests/test_b_window_storage.py#L51)|
|复制与视图边界|修改源文档不改变物化窗口；batch不反向污染存储|[test_materialized_is_copy_not_view](../../../tests/test_b_window_storage.py#L42)；[test_batch_outputs_do_not_alias_stores](../../../tests/test_b_window_storage.py#L72)；[test_shared_storage_counted_once](../../../tests/test_b_window_storage.py#L68)|
|BPE与文档编码|增量词表规则及编码对拍，不跨文档合并，gzip读回一致|[test_matches_reference_rules_and_encodings](../../../tests/test_b_bpe_preparation.py#L14)；[test_cached_document_encoding_matches_reference_without_crossing_boundaries](../../../tests/test_b_bpe_preparation.py#L36)；[test_gzip_jsonl_retains_identical_records](../../../tests/test_b_bpe_preparation.py#L44)|
|开头独立性|忽略标点/大小写，嵌套前缀命中；中间句不冒充开头|[test_prefix_matching_handles_normalization_and_nested_prompts](../../../tests/test_b_story_prompt_integrity.py#L6)；[test_matching_does_not_use_middle_sentences_as_openings](../../../tests/test_b_story_prompt_integrity.py#L11)|
|混合训练目标|文档等权，不让长故事压过短任务；梯度有限|[test_replay_objective_does_not_overweight_long_story](../../../tests/test_b_training_pipeline.py#L11)|
|初始化与随机流|可复现且不改变训练取样顺序|[test_initialization_does_not_change_training_batch_order](../../../tests/test_b_initialization.py#L41)|
|检查点与恢复|优化器恢复、C服务加载；warm-start不改源权重且重置新轮次|[test_checkpoint_loads_in_ui_and_resumes_optimizer](../../../tests/test_training.py#L15)；[test_warm_start_preserves_source_and_resets_experiment_step](../../../tests/test_b_training_extension.py#L54)；[test_resume_can_clear_warm_start_from_config](../../../tests/test_b_training_extension.py#L16)|
|真实CUDA精度路径|BF16实际更新、梯度有限、FP32保存加载一致|[test_bf16_update_and_fp32_checkpoint_remain_compatible](../../../tests/test_b_training_extension.py#L26)|
|答案解析|重复元素保留；拒绝残缺/非法字符/前置说明；首列表后续文字按既有协议允许|[test_malformed_answers_do_not_count](../../../tests/test_b_training_pipeline.py#L42)；[test_answer_parser_keeps_duplicates_and_rejects_incomplete_lists](../../../tests/test_b_boundary_coverage.py#L56)|
|句末展示|追加/回退、未闭合双引号、称谓缩写、无标点如实标记|[test_extend_to_first_complete_sentence](../../../tests/test_b_story_generation.py#L6)；[test_fallback_keeps_last_complete_sentence_and_raw_unchanged](../../../tests/test_b_story_generation.py#L12)；[test_unfinished_quote_is_not_a_complete_dialogue](../../../tests/test_b_story_generation.py#L19)；[test_abbreviation_and_no_punctuation](../../../tests/test_b_story_generation.py#L23)|
|故事生成上下文保护|提示256+预算256恰好512可进入生成，多1 token提前拒绝；无句末不伪造结束|[test_story_context_exact_limit_and_overflow_guard](../../../tests/test_b_boundary_coverage.py#L63)；[test_story_invalid_prompt_and_budget_fail_before_generation](../../../tests/test_b_boundary_coverage.py#L80)|
|操作题生成上下文保护|题目加生成预算超窗口时，在调用生成器前拒绝，不丢早期操作|[test_task_prompt_plus_generation_budget_guard_precedes_generation](../../../tests/test_b_boundary_coverage.py#L91)|

## 正式数据包含哪些边界

使用deque作为形式化状态机重新读取并核对所有5550条已保存标签；栈从尾移除、队列从头移除，逐条比较完整状态。规范化指纹/序列隔离已有测试另行验证，不能用标签核查代替。

|集合|类型|题数|最终空状态|加入过重复值|含连续移除|操作长度|
|---|---|---:|---:|---:|---:|---|
|train|stack|2500|221|1965|904|3–10|
|train|queue|2500|221|1965|904|3–10|
|val|stack|250|17|198|93|3–10|
|val|queue|250|17|198|93|3–10|
|test|stack|25|5|19|13|3–10|
|test|queue|25|5|19|13|3–10|

各统计维度可以重叠。非法操作、空输入及超长输入由合成单元测试覆盖，不属于现有合法模型题的准确率分母。模型正式测试仍为原50题49/50，不能把5550条程序标签核对改称模型答对5550题。

## 单元测试、实际测评与压力实验分开解释

- 新增生成边界测试使用受控模型/Tokenizer和mock，只证明保护分支在生成前执行，不是假装真实权重完成512-token故事测试。
- 正式V1加载、缓存与词表证据另见training_extension/c_service_verification.json、handoff/main_merge_smoke.json；故事实测见story_v1_expanded。
- 去重12场景和FIFO11场景的正确性/性能见structure_benchmarks/results.json，不从单元测试耗时推算系统速度。
- C的独立故事评分与本表的程序正确性是不同证据；故事仍有角色和因果不足，界面接入及录屏也不由本表认证。
- 生产simulate当前未对未知kind字符串提供专门校验；既有入口只传stack/queue，本表不声称覆盖任意外部任务类型。未修改该行为。

## 如何用于后续答辩材料

本轮不编辑任何PPT。后续只完善B自己的材料：正文可取“去重结果一致、标签右移/屏蔽、操作边界”三行，完整表放附录；引用A/C缓存或注意力证据时由其本人确认，不修改其页面。用显式预期和对拍说明正确性，不只展示测试总数。

## 复现

```powershell
python -m pytest tests -q --junitxml=outputs/boundary_recheck/junit.xml
python -m src.training.audit_boundary_coverage --output outputs/boundary_recheck
```

审计工具重新读取标签、计算文件哈希并整理现有测试清单；不生成模型预测、不训练、不改写数据。自动测试总数以该次tests.txt/JUnit为准，代码清单数量不能替代执行结果。
