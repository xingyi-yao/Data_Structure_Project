"""以词前缀树核对验收开头独立性；只按数据规则选择，不运行模型或挑效果。"""
import hashlib
import json
import re
from config import PROJECT_ROOT
from .prepare_data import read_jsonl, write_json


def words(text):
    return tuple(re.findall(r'[a-z0-9]+',text.lower()))


def seen_openings(prompts,documents):
    trie={}
    for prompt in prompts:
        key=words(prompt)
        if not key:
            raise ValueError('开头不能为空')
        node=trie
        for word in key:
            node=node.setdefault(word,{})
        node[None]=key
    seen=set()
    for text in documents:
        node=trie
        for word in words(text):
            node=node.get(word)
            if node is None:
                break
            if None in node:
                seen.add(node[None])
    return seen


def main():
    folder=PROJECT_ROOT/'data/prepared/stories'
    train_path=folder/'train_expanded_100k.jsonl.gz'
    train=read_jsonl(train_path)
    test=read_jsonl(folder/'test.jsonl')
    original_path=folder/'acceptance_prompts.json'
    original=json.loads(original_path.read_text(encoding='utf-8'))
    candidates=[]
    for row in test:
        first=re.split(r'(?<=[.!?])\s+',row['text'])[0]
        prompt=first if len(first)<=160 else row['text'][:120].rsplit(' ',1)[0]
        candidates.append(dict(id=row['id'],prompt=prompt))
    seen=seen_openings([r['prompt'] for r in candidates+original],[r['text'] for r in train])
    chosen=[]
    chosen_keys=set()
    for row in candidates:
        key=words(row['prompt'])
        if key not in seen and key not in chosen_keys:
            chosen.append(row)
            chosen_keys.add(key)
            if len(chosen)==10:
                break
    assert len(chosen)==10
    target=folder/'acceptance_prompts_unseen.json'
    write_json(target,chosen)
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    report=dict(policy='first ten original test stories with distinct normalized word openings absent from every training-document prefix; no model outputs used',
        normalization='lowercase ASCII alphanumeric words; punctuation and whitespace ignored',
        training_stories=len(train),test_stories=len(test),
        original_prompt_file=original_path.relative_to(PROJECT_ROOT).as_posix(),original_sha256=sha(original_path),
        original_prompt_overlap_ids=[r['id'] for r in original if words(r['prompt']) in seen],
        test_candidate_openings_seen_in_train=sum(words(r['prompt']) in seen for r in candidates),
        output=target.relative_to(PROJECT_ROOT).as_posix(),output_sha256=sha(target),
        selected_ids=[r['id'] for r in chosen],selected_opening_overlaps=0,
        original_file_preserved=True,model_predictions_generated=False,
        caution='No full normalized prompt equals a training-document prefix; does not claim no common shorter phrases or semantic similarities')
    write_json(PROJECT_ROOT/'docs/experiments/training_extension/story_prompt_integrity.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
