"""全量还原、留出及存储计数核查；不运行模型或读取测试预测。"""
import hashlib
import json
from collections import Counter
from config import PROJECT_ROOT
from src.tokenizer import load_tokenizer
from .prepare_data import read_jsonl,write_json
from .document_encoding import make_document_encoder
from .audit_story_prompts import words


def main():
    root=PROJECT_ROOT;folder=root/'data/prepared/story_v2';ev=root/'docs/experiments/story_v2'
    info=json.loads((ev/'gpt4_review.json').read_text(encoding='utf-8'))
    path=root/info['output']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==info['output_sha256']
    rows=read_jsonl(path);assert len(rows)==info['training_documents']
    held={r['fingerprint'] for split in ('val','test') for r in read_jsonl(root/f'data/prepared/stories/{split}.jsonl')}
    prefixes=set()
    for parent,names in [(root/'data/prepared/stories',('development_prompts.json','acceptance_prompts.json','acceptance_prompts_unseen.json')),
                         (folder,('development_prompts.json','final_story_prompts.json'))]:
        for name in names:prefixes.update(words(r['prompt']) for r in json.loads((parent/name).read_text(encoding='utf-8')))
    by_first={}
    for prefix in prefixes:by_first.setdefault(prefix[0],[]).append(prefix)
    tokenizer=load_tokenizer(root/'data/prepared/tokenizer_bpe2048.json');encode=make_document_encoder(tokenizer)
    seen=set();hist=Counter();characters=0
    for row in rows:
        assert row['fingerprint'] not in held and row['fingerprint'] not in seen
        seen.add(row['fingerprint']);key=words(row['text'])
        assert not any(key[:len(p)]==p for p in by_first.get(key[0],[]))
        ids=encode(row['text']);assert tokenizer.decode(ids)==row['text']
        assert 128<=len(ids)<=513
        hist[len(ids)]+=1;characters+=len(row['text'])
    tokens=sum(k*v for k,v in hist.items())
    projections=[]
    for width in (64,128,256,512):
        windows=sum(max(1,k-width)*v for k,v in hist.items())
        projections.append(dict(width=width,windows=windows,lazy_token_bytes=tokens*8,
            materialized_xy_bytes=16*windows*width,measured=False))
    write_json(ev/'gpt4_data_verification.json',dict(documents=len(rows),characters=characters,tokens=tokens,
        tokenizer_roundtrip_all_passed=True,normalized_full_overlap_with_old_val_test=0,
        heldout_opening_overlap=0,all_documents_fit512_inputs_plus_target=True,
        token_length_histogram={str(k):v for k,v in sorted(hist.items())},capacity_projections=projections,
        caveat='At width512 each of these short stories has one start. This phase does not have many overlapping windows: do not reuse the 97k-corpus84x storage ratio as if measured here. Capacity is byte-count projection, not complete allocation benchmark.'))
    print('PASS:',len(rows),'stories; full roundtrip, old holdout and opening exclusion, length and capacity counts.')


if __name__=='__main__':main()
