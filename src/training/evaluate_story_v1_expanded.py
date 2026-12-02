"""V1补充故事复核：先固定50个新开头，保留192/256-token原文与句末展示。"""
import argparse
import json
import re
from pathlib import Path

import torch

from config import PROJECT_ROOT
from .audit_story_prompts import seen_openings, words
from .checkpoint import load_checkpoint
from .prepare_data import fingerprint, read_jsonl, write_json
from .story_generation import generate_story, sentence_boundaries
from .trainer import file_hash


EXPECTED = 'b004ac286a2ed704a2de6b0ba74c990147141de7d96f2471b24bd5a24a788125'
TARGET = PROJECT_ROOT / 'docs/experiments/story_v1_expanded'
PROMPTS = PROJECT_ROOT / 'data/prepared/stories/additional_review_50.json'


def prepare():
    if PROMPTS.exists() or (TARGET / 'selection.json').exists():
        raise FileExistsError('保留已冻结提示；使用--run，不重新选择')
    folder = PROJECT_ROOT / 'data/prepared/stories'
    train = read_jsonl(folder / 'train_expanded_100k.jsonl.gz')
    test = read_jsonl(folder / 'test.jsonl')
    forbidden = set()
    for path in sorted((PROJECT_ROOT / 'docs/experiments').rglob('*.json')):
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
        except (ValueError, UnicodeError):
            continue
        if not isinstance(data, dict):
            continue
        for key in ('samples', 'records'):
            rows = data.get(key, [])
            if isinstance(rows, list):
                forbidden.update(words(r['prompt']) for r in rows if isinstance(r, dict) and isinstance(r.get('prompt'), str))
    for path in list(folder.glob('*prompts*.json')) + list((PROJECT_ROOT / 'data/prepared/story_v2').glob('*prompts*.json')):
        rows = json.loads(path.read_text(encoding='utf-8'))
        if isinstance(rows, list):
            forbidden.update(words(r['prompt']) for r in rows if isinstance(r, dict) and 'prompt' in r)
    candidates = []
    for row in test:
        first = re.split(r'(?<=[.!?])\s+', row['text'])[0]
        if 10 <= len(first) <= 160 and first[-1] in '.!?\"' and first.count('"') % 2 == 0:
            candidates.append(dict(id=row['id'], prompt=first))
    seen = seen_openings([r['prompt'] for r in candidates], [r['text'] for r in train])
    train_fingerprints = {fingerprint(r['text']) for r in train}
    assert all(fingerprint(r['text']) not in train_fingerprints for r in test)
    chosen, keys = [], set()
    for row in candidates:
        key = words(row['prompt'])
        if key not in seen and key not in forbidden and key not in keys:
            chosen.append(row)
            keys.add(key)
        if len(chosen) == 50:
            break
    if len(chosen) != 50:
        raise ValueError(f'独立候选不足50：{len(chosen)}，不自动放宽规则')
    write_json(PROMPTS, chosen)
    write_json(TARGET / 'selection.json', dict(
        role='Supplementary post-release review, not the original frozen final acceptance.',
        selection='First50 eligible original test documents, complete first sentence10..160characters; exclude all recorded/reserved prompt words and all97,434 training-document openings. No model outputs used for selection.',
        count=50, training_documents=len(train), test_documents=len(test),
        candidate_count=len(candidates), training_opening_overlap=0,
        training_full_document_overlap=0, previous_or_reserved_prompt_overlap=0,
        prompts_sha256=file_hash(PROMPTS), model_predictions_generated=False,
        source_test_sha256=file_hash(folder / 'test.jsonl'),
        training_sha256=file_hash(folder / 'train_expanded_100k.jsonl.gz'),
        checkpoint_sha256=EXPECTED,
        settings=dict(seed=42, temperature=.7, top_k=20, base_tokens=192, hard_tokens=256, use_kv_cache=True),
        caveat='No training-document opening match does not mean every phrase is novel; sampled generation is one seed only.'))
    print('Frozen50 prompts before any model generation.', flush=True)


def ends_at_boundary(text, prompt):
    return len(text.rstrip()) in set(sentence_boundaries(text.rstrip(), prompt))


def run():
    selection = json.loads((TARGET / 'selection.json').read_text(encoding='utf-8'))
    assert file_hash(PROMPTS) == selection['prompts_sha256']
    checkpoint = PROJECT_ROOT / 'data/models/member-B/finetune_model.pt'
    assert file_hash(checkpoint) == EXPECTED
    destination = TARGET / 'results.json'
    partial = TARGET / 'progress.jsonl'
    if destination.exists() or partial.exists():
        raise FileExistsError('保留全部输出；不覆盖或重新挑种子')
    torch.set_num_threads(2)
    model, tokenizer, _ = load_checkpoint(checkpoint, 'cuda')
    new = json.loads(PROMPTS.read_text(encoding='utf-8'))
    old = json.loads((PROJECT_ROOT / 'data/prepared/stories/acceptance_prompts_unseen.json').read_text(encoding='utf-8'))
    previous = json.loads((PROJECT_ROOT / 'docs/experiments/training_extension/story_test_finetune.json').read_text(encoding='utf-8'))
    old_text = {r['id']: r['continuation'] for r in previous['samples']}
    records = []
    for group, prompts in [('additional50', new), ('original10_recheck', old)]:
        for row in prompts:
            result = generate_story(model, tokenizer, row['prompt'])
            raw192 = tokenizer.decode(result['generated_token_ids'][:192])
            result.update(id=row['id'], group=group, raw_192=raw192,
                          raw_192_sentence_end=ends_at_boundary(raw192, row['prompt']),
                          raw_256_sentence_end=ends_at_boundary(result['raw_continuation'], row['prompt']))
            assert result['raw_continuation'].startswith(result['displayed_text'])
            if group == 'original10_recheck':
                result['matches_frozen_192_output'] = raw192 == old_text[row['id']]
                assert result['matches_frozen_192_output'], '与旧冻结输出不一致，先诊断不宣称纯展示变化'
            records.append(result)
            with partial.open('a', encoding='utf-8', newline='\n') as f:
                f.write(json.dumps(result, ensure_ascii=False) + '\n')
            print(f'{len(records)}/60 {group} {row["id"]}', flush=True)
    summary = {}
    for group in ('additional50', 'original10_recheck'):
        rows = [r for r in records if r['group'] == group]
        summary[group] = dict(count=len(rows), raw_192_sentence_end=sum(r['raw_192_sentence_end'] for r in rows),
                             raw_256_sentence_end=sum(r['raw_256_sentence_end'] for r in rows),
                             displayed_sentence_boundary=sum(r['sentence_boundary_detected'] for r in rows),
                             no_boundary_ids=[r['id'] for r in rows if not r['sentence_boundary_detected']],
                             all_display_prefixes_unchanged=True)
    write_json(destination, dict(checkpoint_sha256=EXPECTED, prompts_sha256=file_hash(PROMPTS),
                                device=torch.cuda.get_device_name(), torch=torch.__version__,
                                summary=summary, records=records,
                                note='Sentence-boundary heuristic is not grammatical correctness, semantic closure, or EOS. Additional50 are supplementary review, not new training or replacement of original acceptance.'))
    lines = ['# V1新增50组故事与原10组句末复核', '',
             '每组保留固定192-token原文、最多256-token原文及句末展示。展示为原文前缀，未补写、改写或挑选输出。句末不等于故事讲完。新增50组不是原冻结验收，C人工评分仍待填写。', '']
    for i, r in enumerate(records, 1):
        lines += [f'## {i}. {r["id"]}（{r["group"]}）', '', r['prompt'], '']
        for title, key in [('展示文本', 'displayed_text'), ('原192-token输出', 'raw_192'), ('完整256-token输出', 'raw_continuation')]:
            lines += [f'**{title}**', '', '```text', r[key], '```', '']
        lines += ['处理原因：' + r['stop_reason'], '']
    (TARGET / '全部续写与截断对照.md').write_text('\n'.join(lines), encoding='utf-8', newline='\n')
    score = ['# C独立评分表：V1新增50组故事', '',
             '请结合results.json与全部续写原文评分。每个维度独立记录，不合成为“故事准确率”。只看句末不能判断故事完成。若需要与历史192-token协议严格比较，评分raw_192；若评价界面展示，另评displayed_text并标注协议。', '',
             '|序号|ID|延续开头角色/主题|人物与事件一致|明显重复|核心事件有收束|备注|',
             '|---|---|---|---|---|---|---|']
    score += [f'|{i}|{r["id"]}|待评|待评|待评|待评||' for i, r in enumerate(records[:50], 1)]
    (TARGET / 'C独立评分表.md').write_text('\n'.join(score)+'\n', encoding='utf-8', newline='\n')
    assert file_hash(checkpoint) == EXPECTED
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    run() if args.run else prepare()
