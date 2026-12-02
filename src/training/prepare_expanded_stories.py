"""扩大故事训练来源；固定既有验证/测试与BPE词表，保留完整来源和排除记录。"""
import argparse
import gzip
import hashlib
import json
import os
import random
import statistics
from collections import Counter
from config import PROJECT_ROOT
from src.tokenizer import load_tokenizer
from .prepare_data import fetch_stories, read_jsonl, write_json
from .review_story_endings import acceptable_ending
from .document_encoding import make_document_encoder


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download',action='store_true')
    args=parser.parse_args()
    root=PROJECT_ROOT
    cache=root/'data/sources/tinystories/stories_100k.jsonl'
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    if args.download:
        fetch_stories(cache,100000)
    if not cache.exists():
        raise FileNotFoundError('先加--download取得固定版本来源缓存')
    source_meta=json.loads(cache.with_suffix('.metadata.json').read_text(encoding='utf-8'))
    assert sha(cache)==source_meta['source_cache_sha256']
    folder=root/'data/prepared/stories'
    original={name:read_jsonl(folder/f'{name}.jsonl') for name in ('train','val','test')}
    reserved={r['fingerprint'] for records in original.values() for r in records}
    base=read_jsonl(folder/'train_reviewed.jsonl')
    source=read_jsonl(cache)
    additional=[r for r in source if r['fingerprint'] not in reserved and acceptable_ending(r['text'])]
    rows=sorted(base+additional,key=lambda r:r['id'])
    random.Random(42).shuffle(rows)
    keys={r['fingerprint'] for r in rows}
    assert len(keys)==len(rows)
    for name in ('val','test'):
        assert not keys & {r['fingerprint'] for r in original[name]}
    tokenizer_path=root/'data/prepared/tokenizer_bpe2048.json'
    tokenizer=load_tokenizer(tokenizer_path)
    encode=make_document_encoder(tokenizer)
    lengths=[]
    for index,row in enumerate(rows):
        ids=encode(row['text'])
        assert tokenizer.decode(ids)==row['text']
        lengths.append(len(ids))
        if (index+1)%20000==0:
            print(f'Encoded and round-tripped {index+1:,}/{len(rows):,} stories',flush=True)
    target=folder/'train_expanded_100k.jsonl.gz'
    temporary=target.with_suffix('.tmp')
    with temporary.open('wb') as raw:
        with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0,compresslevel=6) as stream:
            for row in rows:
                stream.write((json.dumps(row,ensure_ascii=False)+'\n').encode('utf-8'))
    os.replace(temporary,target)
    split_hashes={name:sha(folder/f'{name}.jsonl') for name in ('val','test')}
    version=hashlib.sha256((sha(target)+split_hashes['val']+split_hashes['test']+sha(tokenizer_path)).encode()).hexdigest()
    report=dict(source_cache='data/sources/tinystories/stories_100k.jsonl',source_cache_sha256=sha(cache),
        source_metadata='data/sources/tinystories/stories_100k.metadata.json',source_stories=len(source),
        original_reviewed_training_stories=len(base),additional_training_stories=len(additional),
        training_stories=len(rows),characters=sum(len(r['text']) for r in rows),tokens=sum(lengths),
        median_tokens=statistics.median(lengths),max_tokens=max(lengths),
        token_length_histogram=dict(sorted(Counter(lengths).items())),
        context_coverage={str(w):sum(n<=w for n in lengths)/len(lengths) for w in (256,512,1024)},
        excluded_existing_split_stories=sum(r['fingerprint'] in reserved for r in source),
        excluded_new_ending_candidates=sum(r['fingerprint'] not in reserved and not acceptable_ending(r['text']) for r in source),
        output=target.relative_to(root).as_posix(),output_sha256=sha(target),compressed_bytes=target.stat().st_size,
        tokenizer_sha256=sha(tokenizer_path),tokenizer_retrained=False,
        original_split_hashes=split_hashes,cross_split_normalized_duplicates=0,
        original_splits_unchanged=True,full_training_roundtrip_verified=True,
        data_version=version,final_prompts_not_used=True,
        limitation='official train-file prefix, not uniform full-source sample; full-text fingerprint checks do not certify semantic deduplication or story logic')
    write_json(root/'docs/experiments/training_extension/expanded_data_manifest.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='token_length_histogram'},indent=2),flush=True)


if __name__=='__main__':
    main()
