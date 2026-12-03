"""B测试证据整理：只核对数据标签和已有测试清单，不训练、不改标签。"""
import argparse
import ast
from collections import Counter, deque
import hashlib
import json
from pathlib import Path
from config import PROJECT_ROOT
from .prepare_data import read_jsonl, write_json


def run(target):
    counts, hashes = {}, {}
    for split in ('train','val','test'):
        path=PROJECT_ROOT/f'data/prepared/stack_queue/{split}.jsonl'
        hashes[path.relative_to(PROJECT_ROOT).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
        rows=read_jsonl(path)
        result={}
        for kind in ('stack','queue'):
            selected=[r for r in rows if r['kind']==kind]
            stats=Counter()
            lengths=[]
            for row in selected:
                state=deque();added=[];last=None;consecutive=False
                for op,value in row['operations']:
                    if op=='add':
                        state.append(value);added.append(value)
                    elif op=='remove':
                        assert state
                        if kind=='stack': state.pop()
                        else: state.popleft()
                        consecutive |= last=='remove'
                    else: raise AssertionError(op)
                    last=op
                assert row['answer']=='['+', '.join(state)+']'
                lengths.append(len(row['operations']))
                stats['records']+=1;stats['final_empty']+=not state
                stats['duplicate_added_values']+=len(set(added))<len(added)
                stats['consecutive_removes']+=consecutive
            stats['min_steps']=min(lengths);stats['max_steps']=max(lengths)
            result[kind]=dict(stats)
        counts[split]=result
    for path in [PROJECT_ROOT/f'data/models/member-B/{stage}_model.pt' for stage in ('pretrain','finetune')]+[
        PROJECT_ROOT/'data/prepared/tokenizer_bpe2048.json',PROJECT_ROOT/'data/prepared/stories/train_expanded_100k.jsonl.gz']:
        hashes[path.relative_to(PROJECT_ROOT).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
    reference=json.loads((PROJECT_ROOT/'docs/experiments/structure_benchmarks/results.json').read_text(encoding='utf-8'))['source_hashes']
    assert all(hashes[k]==v for k,v in reference.items())
    inventory=[]
    for path in sorted((PROJECT_ROOT/'tests').glob('test*.py')):
        tree=ast.parse(path.read_text(encoding='utf-8'))
        for cls in tree.body:
            if isinstance(cls,ast.ClassDef):
                for node in cls.body:
                    if isinstance(node,ast.FunctionDef) and node.name.startswith('test'):
                        inventory.append(dict(nodeid=path.relative_to(PROJECT_ROOT).as_posix()+'::'+cls.name+'::'+node.name,
                            file=path.relative_to(PROJECT_ROOT).as_posix(),line=node.lineno))
    total=sum(v['records'] for split in counts.values() for v in split.values())
    assert total==5550
    write_json(target/'data_audit.json',dict(actual_task_labels_verified=total,by_split_and_kind=counts,
        formal_oracle='deque.pop for stack and deque.popleft for queue; compare complete final state with stored label',
        files_sha256=hashes,prior_benchmark_hashes_unchanged=True))
    write_json(target/'test_inventory.json',inventory)
    groups=[
        ('规范化去重与划分隔离','大小写/标点变体归组，首现顺序不变，集合间无全文指纹重合', ['test_story_normalized_duplicates_grouped_before_split','test_first_occurrence_and_normalized_duplicates']),
        ('操作序列划分','相同抽象序列不跨训练/验证/测试，测试栈/队列均衡', ['test_tasks_reproducible_and_test_balanced']),
        ('栈与队列语义','相同操作LIFO/FIFO结果不同，空结果、重复值与连续移除', ['test_stack_queue_have_different_semantics','test_production_stack_queue_empty_duplicate_and_consecutive_removes']),
        ('非法操作及下溢','空容器移除、清空后继续移除、未知操作抛错', ['test_production_simulator_rejects_underflow_and_unknown_operation']),
        ('FIFO对拍与规模','显式移除轨迹、空状态和固定随机轨迹对拍', ['test_fifo_keeps_order_duplicates_and_empty_state','test_fixed_random_traces_match_production_and_removed_order']),
        ('文档隔离与填充','样本不跨篇，短篇余下标签为-100', ['test_no_document_crossing_and_padding_masked','test_known_first_last_and_short_document']),
        ('答案右移与prompt屏蔽','答案首字符仍参与预测；prompt及填充不计损失', ['test_answer_shift_and_prompt_mask','test_task_answer_mask_matches_production']),
        ('上下文临界值','W+1 token提供W个输入/右移目标，任务再多1 token拒绝', ['test_exact_context_boundary','test_task_exact_window_plus_target_and_overflow']),
        ('空文档及空答案','拒绝空/单token文档、不匹配prompt和没有答案的任务', ['test_document_rejects_empty_short_or_misaligned_prompt','test_empty_task_answer_rejected_before_batching']),
        ('窗口索引与内存保护','非法起点、空batch、不合法形状/长度拒绝，分配前检查容量', ['test_invalid_requests_rejected','test_memory_guard_precedes_allocation']),
        ('复制与视图边界','修改源文档不改变物化窗口；batch不反向污染存储', ['test_materialized_is_copy_not_view','test_batch_outputs_do_not_alias_stores','test_shared_storage_counted_once']),
        ('BPE与文档编码','增量词表规则及编码对拍，不跨文档合并，gzip读回一致', ['test_matches_reference_rules_and_encodings','test_cached_document_encoding_matches_reference_without_crossing_boundaries','test_gzip_jsonl_retains_identical_records']),
        ('开头独立性','忽略标点/大小写，嵌套前缀命中；中间句不冒充开头', ['test_prefix_matching_handles_normalization_and_nested_prompts','test_matching_does_not_use_middle_sentences_as_openings']),
        ('混合训练目标','文档等权，不让长故事压过短任务；梯度有限', ['test_replay_objective_does_not_overweight_long_story']),
        ('初始化与随机流','可复现且不改变训练取样顺序', ['test_initialization_does_not_change_training_batch_order']),
        ('检查点与恢复','优化器恢复、C服务加载；warm-start不改源权重且重置新轮次', ['test_checkpoint_loads_in_ui_and_resumes_optimizer','test_warm_start_preserves_source_and_resets_experiment_step','test_resume_can_clear_warm_start_from_config']),
        ('真实CUDA精度路径','BF16实际更新、梯度有限、FP32保存加载一致', ['test_bf16_update_and_fp32_checkpoint_remain_compatible']),
        ('答案解析','重复元素保留；拒绝残缺/非法字符/前置说明；首列表后续文字按既有协议允许', ['test_malformed_answers_do_not_count','test_answer_parser_keeps_duplicates_and_rejects_incomplete_lists']),
        ('句末展示','追加/回退、未闭合双引号、称谓缩写、无标点如实标记', ['test_extend_to_first_complete_sentence','test_fallback_keeps_last_complete_sentence_and_raw_unchanged','test_unfinished_quote_is_not_a_complete_dialogue','test_abbreviation_and_no_punctuation']),
        ('故事生成上下文保护','提示256+预算256恰好512可进入生成，多1 token提前拒绝；无句末不伪造结束', ['test_story_context_exact_limit_and_overflow_guard','test_story_invalid_prompt_and_budget_fail_before_generation']),
        ('操作题生成上下文保护','题目加生成预算超窗口时，在调用生成器前拒绝，不丢早期操作', ['test_task_prompt_plus_generation_budget_guard_precedes_generation']),
    ]
    lines=['# B模块边界测试覆盖与正确性证据总表','',
        '更新：2026年12月3日。本轮只补充测试和证据，不修改训练/生成实现，不改PPT、A/C代码、正式数据或权重。下表是需求与测试证据对应关系，不是覆盖率工具报告，不声称达到100%分支覆盖。测试通过也不等于模型故事语义合格。', '',
        '## 核查方式','',
        '人工阅读测试与生产实现，按输入、标签、操作语义、存储、检查点和展示边界分类；仅对缺少直接证据的边界新增9个测试方法。已有A/C测试只引用，没有编辑。test_inventory.json保存全部测试方法与代码行号，tests.txt和junit.xml保存本次实际执行结果。', '',
        '|类别|边界及预期|对应可执行测试|','|---|---|---|']
    mapped=[]
    for category,expectation,names in groups:
        refs=[]
        for name in names:
            hits=[r for r in inventory if r['nodeid'].endswith('::'+name)]
            assert hits,name
            for hit in hits:
                refs.append(f'[{name}](../../../{hit["file"]}#L{hit["line"]})')
                mapped.append(hit['nodeid'])
        lines.append('|'+category+'|'+expectation+'|'+'；'.join(refs)+'|')
    lines += ['', '## 正式数据包含哪些边界','',
        '使用deque作为形式化状态机重新读取并核对所有5550条已保存标签；栈从尾移除、队列从头移除，逐条比较完整状态。规范化指纹/序列隔离已有测试另行验证，不能用标签核查代替。', '',
        '|集合|类型|题数|最终空状态|加入过重复值|含连续移除|操作长度|','|---|---|---:|---:|---:|---:|---|']
    for split,kinds in counts.items():
        for kind,c in kinds.items():
            lines.append(f'|{split}|{kind}|{c["records"]}|{c["final_empty"]}|{c["duplicate_added_values"]}|{c["consecutive_removes"]}|{c["min_steps"]}–{c["max_steps"]}|')
    lines += ['',
        '各统计维度可以重叠。非法操作、空输入及超长输入由合成单元测试覆盖，不属于现有合法模型题的准确率分母。模型正式测试仍为原50题49/50，不能把5550条程序标签核对改称模型答对5550题。', '',
        '## 单元测试、实际测评与压力实验分开解释','',
        '- 新增生成边界测试使用受控模型/Tokenizer和mock，只证明保护分支在生成前执行，不是假装真实权重完成512-token故事测试。',
        '- 正式V1加载、缓存与词表证据另见training_extension/c_service_verification.json、handoff/main_merge_smoke.json；故事实测见story_v1_expanded。',
        '- 去重12场景和FIFO11场景的正确性/性能见structure_benchmarks/results.json，不从单元测试耗时推算系统速度。',
        '- C的独立故事评分与本表的程序正确性是不同证据；故事仍有角色和因果不足，界面接入及录屏也不由本表认证。',
        '- 生产simulate当前未对未知kind字符串提供专门校验；既有入口只传stack/queue，本表不声称覆盖任意外部任务类型。未修改该行为。', '',
        '## 如何用于后续答辩材料','',
        '本轮不编辑任何PPT。后续只完善B自己的材料：正文可取“去重结果一致、标签右移/屏蔽、操作边界”三行，完整表放附录；引用A/C缓存或注意力证据时由其本人确认，不修改其页面。用显式预期和对拍说明正确性，不只展示测试总数。', '',
        '## 复现','', '```powershell',
        'python -m pytest tests -q --junitxml=outputs/boundary_recheck/junit.xml',
        'python -m src.training.audit_boundary_coverage --output outputs/boundary_recheck',
        '```','',
        '审计工具重新读取标签、计算文件哈希并整理现有测试清单；不生成模型预测、不训练、不改写数据。自动测试总数以该次tests.txt/JUnit为准，代码清单数量不能替代执行结果。']
    (target/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
    write_json(target/'mapping.json',dict(categories=len(groups),mapped_test_methods=sorted(set(mapped)),
        total_collected_methods=len(inventory),B_methods=sum('/test_b_' in r['file'] for r in inventory),
        code_or_ppt_modified=False,scope='New tests and B audit documentation only; not measured code coverage.'))
    print(f'{total} labels verified;{len(groups)} categories mapped;{len(inventory)} methods inventoried.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=PROJECT_ROOT/'docs/experiments/boundary_coverage')
    run(parser.parse_args().output)
