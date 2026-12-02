"""核查V2派生数据与留出独立性；不运行任何模型，不使用测试表现选参数。"""
import hashlib
import json
from pathlib import Path
from config import PROJECT_ROOT
from .prepare_data import read_jsonl,simulate,write_json


def main():
    root=PROJECT_ROOT
    folder=root/'data/prepared/story_v2'
    evidence=root/'docs/experiments/story_v2'
    manifest=json.loads((folder/'preparation_manifest.json').read_text(encoding='utf-8'))
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert all(sha(root/name)==value for name,value in manifest['files'].items())
    all_train={r['id']:r['fingerprint'] for r in read_jsonl(root/'data/prepared/stories/train_expanded_100k.jsonl.gz')}
    selected=read_jsonl(folder/'train_curriculum_reviewed.jsonl.gz')
    assert len({r['id'] for r in selected})==len(selected)
    assert all(all_train.get(r['id'])==r['fingerprint'] for r in selected)
    annotations=json.loads((evidence/'training_story_review.json').read_text(encoding='utf-8'))
    rejected={r['id'] for r in annotations['annotations'] if r['decision']=='exclude_from_v2_training'}
    assert not rejected.intersection(r['id'] for r in selected)
    assert len(selected)==annotations['final_training_documents']
    old_keys={r['sequence_hash'] for split in ('train','val','test') for r in read_jsonl(root/f'data/prepared/stack_queue/{split}.jsonl')}
    tasks=read_jsonl(folder/'final_tasks.jsonl')
    assert len(tasks)==50 and not old_keys.intersection(r['sequence_hash'] for r in tasks)
    for row in tasks:
        assert row['answer']=='['+', '.join(simulate(row['kind'],row['operations']))+']'
    assert all(sum(r['kind']==kind for r in tasks)==25 for kind in ('stack','queue'))
    dev=json.loads((folder/'development_prompts.json').read_text(encoding='utf-8'))
    final=json.loads((folder/'final_story_prompts.json').read_text(encoding='utf-8'))
    assert len(dev)==len(final)==10
    assert not {r['id'] for r in dev}.intersection(r['id'] for r in final)
    assert not set(all_train).intersection(r['id'] for r in dev+final)
    original=json.loads((root/'docs/experiments/training_extension/release_verification.json').read_text(encoding='utf-8'))
    assert all(sha(root/name)==value for name,value in original['checked_sha256'].items())
    result=dict(all_preparation_hashes_match=True,original_v1_models_data_tokenizer_unchanged=True,
        training_documents=len(selected),train_subset_of_original_train=True,review_rejections_absent=True,
        task_gold_labels_correct=True,task_groups_overlap_old_splits=0,new_final_tasks=50,
        development_final_story_id_overlap=0,story_holdout_id_overlap_training=0,
        final_model_predictions_generated=False,
        note='Opening-prefix independence is audited by preparation; full semantics are not automatically certified. This verification does not execute or grade final holdout models.')
    write_json(evidence/'data_verification.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
