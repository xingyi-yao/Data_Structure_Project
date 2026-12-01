"""V2只用原训练数据审阅/派生；提前固定新的开发和最终留出，不运行模型。"""
import gzip
import hashlib
import json
import random
import re
from collections import Counter
from config import PROJECT_ROOT
from src.tokenizer import load_tokenizer
from .prepare_data import read_jsonl, write_json, write_jsonl, render_task, simulate, digest
from .document_encoding import make_document_encoder
from .audit_story_prompts import seen_openings, words


def first_sentence(text):
    return re.split(r'(?<=[.!?])\s+',text)[0]


def main():
    root=PROJECT_ROOT
    target=root/'data/prepared/story_v2'
    evidence=root/'docs/experiments/story_v2'
    if (target/'preparation_manifest.json').exists():
        raise FileExistsError('V2准备已经完成，禁止覆盖已固定的留出数据')
    train=read_jsonl(root/'data/prepared/stories/train_expanded_100k.jsonl.gz')
    tokenizer=load_tokenizer(root/'data/prepared/tokenizer_bpe2048.json')
    encode=make_document_encoder(tokenizer)
    eligible=[]
    buckets={key:[] for key in ('short','medium','long','over_window')}
    reasons=Counter()
    for row in train:
        text=row['text']; ids=encode(text)
        n=len(ids)
        key='short' if n<=256 else 'medium' if n<=384 else 'long' if n<=513 else 'over_window'
        buckets[key].append(dict(**row,tokens=n))
        # 简单可重建规则，不假装自动判断因果或人物一致性。
        normalized_sentences=[re.sub(r'\W+',' ',s.lower()).strip() for s in re.split(r'(?<=[.!?])\s+',text)]
        if not 128<=n<=384:
            reasons['outside_128_384_tokens']+=1
        elif text.count('"')%2:
            reasons['odd_double_quote_count']+=1
        elif len(normalized_sentences)<5:
            reasons['fewer_than_five_sentence_segments']+=1
        elif len(set(normalized_sentences))<len(normalized_sentences):
            reasons['exact_normalized_sentence_repeat']+=1
        else:
            eligible.append(row)
    rng=random.Random(20261202)
    audited=[]
    for key,rows in buckets.items():
        for row in rng.sample(rows,25):
            audited.append(dict(**row,length_bucket=key))
    write_jsonl(target/'audit_100.jsonl',audited)
    # 一半短完整篇、一半原分布，避免只在非常简单短篇上继续训练。
    short=rng.sample(eligible,min(12000,len(eligible)))
    selected_ids={r['id'] for r in short}
    broad=rng.sample([r for r in train if r['id'] not in selected_ids],len(short))
    selected=short+broad
    rng.shuffle(selected)
    path=target/'train_curriculum.jsonl.gz'
    path.parent.mkdir(parents=True,exist_ok=True)
    payload=''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in selected).encode('utf-8')
    with path.open('wb') as raw:
        with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as stream:
            stream.write(payload)
    previous=[]
    for name in ('development_prompts.json','acceptance_prompts.json','acceptance_prompts_unseen.json'):
        previous.extend(json.loads((root/'data/prepared/stories'/name).read_text(encoding='utf-8')))
    used_ids={r['id'] for r in previous}
    used_words={words(r['prompt']) for r in previous}
    candidates={}
    for split in ('val','test'):
        candidates[split]=[dict(id=r['id'],prompt=first_sentence(r['text']))
            for r in read_jsonl(root/f'data/prepared/stories/{split}.jsonl')
            if r['id'] not in used_ids and 40<=len(first_sentence(r['text']))<=160]
    seen=seen_openings([r['prompt'] for rows in candidates.values() for r in rows],[r['text'] for r in train])
    prompt_ids={}
    for split,name in [('val','development_prompts.json'),('test','final_story_prompts.json')]:
        chosen=[]
        for row in candidates[split]:
            key=words(row['prompt'])
            if key not in seen and key not in used_words:
                chosen.append(row);used_words.add(key)
                if len(chosen)==10:
                    break
        assert len(chosen)==10
        write_json(target/name,chosen)
        prompt_ids[split]=[r['id'] for r in chosen]
    # 新50题在原所有集合的抽象序列之外，栈/队列同一序列成组，分层保持5/10/10。
    old_keys={r['sequence_hash'] for split in ('train','val','test')
        for r in read_jsonl(root/f'data/prepared/stack_queue/{split}.jsonl')}
    task_rng=random.Random(20261202)
    groups={0:[],1:[],2:[]};quotas={0:5,1:10,2:10};seen_keys=set(old_keys)
    while any(len(groups[k])<quotas[k] for k in groups):
        ops=[];size=0
        for _ in range(task_rng.randint(3,10)):
            if size and task_rng.random()<.42:
                ops.append(('remove',None));size-=1
            else:
                ops.append(('add',task_rng.choice('abcdef')));size+=1
        if not any(op=='remove' for op,_ in ops):continue
        key=digest(json.dumps(ops,separators=(',',':')))
        category=min(size,2)
        if key in seen_keys or len(groups[category])>=quotas[category]:continue
        seen_keys.add(key);groups[category].append(dict(sequence_hash=key,operations=ops))
    tasks=[]
    for group in groups.values():
        for row in group:
            for kind in ('stack','queue'):
                tasks.append(dict(id=f'task-v2-{kind}-'+row['sequence_hash'][:20],kind=kind,
                    operation_count=len(row['operations']),**row,**render_task(kind,row['operations'])))
    task_rng.shuffle(tasks)
    write_jsonl(target/'final_tasks.jsonl',tasks)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    manifest=dict(seed=20261202,original_training_documents=len(train),curriculum_documents=len(selected),
        short_complete_documents=len(short),original_distribution_documents=len(broad),short_pool=len(eligible),
        selection='Half 128..384 BPE-token stories with >=5 sentence segments, balanced double quotes and no exact normalized repeated sentence; half distinct original training documents. Structural filter, not semantic quality certification.',
        excluded_counts=dict(reasons),audit_documents=100,audit_strata={k:25 for k in buckets},
        full_training_length_buckets={k:len(v) for k,v in buckets.items()},
        entire_story_fits_512_input_fraction=sum(len(v) for k,v in buckets.items() if k!='over_window')/len(train),
        original_val_test_unchanged=True,tokenizer_sha256=sha(root/'data/prepared/tokenizer_bpe2048.json'),
        prompts_selection='First ten in original split order, complete first sentence 40..160 characters, not used in previous prompt files and no normalized training-document opening match; no model outputs used.',
        new_prompt_ids=prompt_ids,final_tasks=50,final_task_sequence_overlap_with_old_splits=0,
        final_tasks_selection='New seed20261202, 25 abstract sequences shared by stack/queue; terminal length strata 5 empty,10 singleton,10 longer; operation count3..10 and alphabetabcdef unchanged.',
        model_predictions_used=False,files={p.relative_to(root).as_posix():sha(p) for p in target.iterdir() if p.is_file()})
    write_json(target/'preparation_manifest.json',manifest)
    write_json(evidence/'preparation_manifest.json',manifest)
    # 记录实际生产取样是否覆盖完整篇，而不是凭截断猜测。
    from .dataset import DocumentDataset
    import torch
    dataset=DocumentDataset(audited,tokenizer,512)
    x,y=dataset.get_batch(1000,generator=torch.Generator().manual_seed(20261202))
    lengths=(y!=-100).sum(1)
    write_json(evidence/'window_audit.json',dict(draws=1000,width=512,
        active_target_tokens=int(lengths.sum()),mean_active_targets=float(lengths.float().mean()),
        full_width_draws=int((lengths==512).sum()),padding_targets_masked=True,
        implication='Documents <=513 tokens have exactly one start and are fully represented; longer documents use a random subwindow. Most current stories fit, so missing endings are not established as the main source of semantic errors.'))
    print(json.dumps({k:v for k,v in manifest.items() if k not in ('files','new_prompt_ids')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
