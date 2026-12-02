"""B的训练故事长度、字符及固定样本审阅；不读取最终测试集。"""
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
import numpy as np
from config import PROJECT_ROOT
from .prepare_data import read_jsonl, fingerprint, write_json, write_jsonl
from src.tokenizer import load_tokenizer


def main():
    source=PROJECT_ROOT/'data/prepared/stories/train.jsonl'
    vocabulary=PROJECT_ROOT/'data/prepared/tokenizer.json'
    rows=read_jsonl(source)
    tokenizer=load_tokenizer(vocabulary)
    lengths=[len(r['text']) for r in rows]
    unknown=Counter(c for r in rows for c in r['text'] if c not in tokenizer.stoi)
    keys=[fingerprint(r['text']) for r in rows]
    sample=random.Random(20261201).sample(rows,8)
    directory=PROJECT_ROOT/'docs/experiments/pretrain_pilot'
    summary=dict(source='data/prepared/stories/train.jsonl',documents=len(rows),characters=sum(lengths),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        tokenizer_sha256=hashlib.sha256(vocabulary.read_bytes()).hexdigest(),
        length=dict(min=min(lengths),median=float(np.median(lengths)),mean=float(np.mean(lengths)),
                    p90=float(np.percentile(lengths,90)),p95=float(np.percentile(lengths,95)),max=max(lengths)),
        context_coverage={str(w):dict(documents=sum(n<=w for n in lengths),fraction=sum(n<=w for n in lengths)/len(rows)) for w in (256,512,1024,2048)},
        unknown_characters=dict(unknown),normalized_duplicates=len(keys)-len(set(keys)),
        leftover_source_markers=sum('<|endoftext|>' in r['text'] for r in rows),
        ending_without_common_terminal_punctuation=sum(r['text'][-1] not in '.!?\"\'' for r in rows),
        ending_review_examples=[dict(id=r['id'],tail=r['text'][-160:]) for r in rows if ord(r['text'][-1]) not in (46,33,63,34,39)][:6],
        suspicious_low_letter_fraction=[r['id'] for r in rows if sum(c.isalpha() for c in r['text'])/len(r['text'])<.5],
        review_sample_ids=[r['id'] for r in sample], final_test_used=False,
        limitation='official training-file prefix subset; structural checks and eight samples do not certify all story semantics')
    assert not unknown and summary['normalized_duplicates']==0 and summary['leftover_source_markers']==0
    write_json(directory/'data_review.json',summary)
    write_jsonl(directory/'suspect_endings.jsonl',[
        dict(id=r['id'],characters=len(r['text']),tail=r['text'][-160:],
             status='candidate; punctuation heuristic, not all manually confirmed')
        for r in rows if ord(r['text'][-1]) not in (46,33,63,34,39)])
    text=['# 训练故事固定抽样审阅','','样本来自训练集，种子20261201；不是最终续写评测。TinyStories许可和来源见 data/sources/tinystories/NOTICE.md。','']
    for i,r in enumerate(sample,1):
        text += [f'## 样本{i}：{r["id"]}（{len(r["text"])}字符）','',r['text'],'']
    (directory/'TRAINING_SAMPLES.md').write_text('\n'.join(text),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
