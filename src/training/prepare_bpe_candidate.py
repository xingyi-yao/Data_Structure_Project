"""复用仓库既有BPE实现，准备独立候选词表；原字符词表与数据不覆盖。"""
import hashlib
import statistics
import time
import argparse
from config import PROJECT_ROOT
from src.tokenizer import BPETokenizer
from .prepare_data import ALPHABET, read_jsonl, write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--incremental',action='store_true')
    args=parser.parse_args()
    source=PROJECT_ROOT/'data/prepared/stories/train_reviewed.jsonl'
    rows=read_jsonl(source)
    start=time.perf_counter()
    # 只从训练故事学习合并；预先规定ASCII基础字符，确保操作题符号可表示。
    text='\n'.join(r['text'] for r in rows)+'\n'+ALPHABET
    algorithm={}
    print('Learning BPE from training stories only...',flush=True)
    if args.incremental:
        from .bpe_preparation import train_incremental_bpe
        tokenizer,algorithm=train_incremental_bpe(text,vocab_size=2048)
    else:
        tokenizer=BPETokenizer(text,vocab_size=2048)
    suffix='_incremental' if args.incremental else ''
    target=PROJECT_ROOT/f'data/prepared/tokenizer_bpe2048{suffix}.json'
    tokenizer.save(target)
    lengths=[]
    for row in rows:
        ids=tokenizer.encode(row['text'])
        assert tokenizer.decode(ids)==row['text']
        lengths.append(len(ids))
    task_checks=0
    for row in read_jsonl(PROJECT_ROOT/'data/prepared/stack_queue/train.jsonl'):
        prompt=tokenizer.encode(row['prompt'])
        full=tokenizer.encode(row['text'])
        assert full[:len(prompt)]==prompt, '答案监督起点必须与完整编码的前缀一致'
        assert tokenizer.decode(full)==row['text']
        assert len(full)<=256
        task_checks+=1
    sha=lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    manifest=dict(source='data/prepared/stories/train_reviewed.jsonl',source_sha256=sha(source),
        tokenizer=target.relative_to(PROJECT_ROOT).as_posix(),tokenizer_sha256=sha(target),
        implementation='existing src/tokenizer/bpe_tokenizer.py; unchanged',implementation_sha256=sha(PROJECT_ROOT/'src/tokenizer/bpe_tokenizer.py'),
        requested_vocab_size=2048,actual_vocab_size=tokenizer.vocab_size,base_characters=len(tokenizer.chars),
        learned_merges=len(tokenizer.merges),training_documents=len(rows),characters=sum(len(r['text']) for r in rows),
        tokens=sum(lengths),median_tokens=statistics.median(lengths),max_tokens=max(lengths),
        context_coverage={str(w):sum(n<=w for n in lengths)/len(lengths) for w in (256,512,1024)},
        all_training_stories_roundtrip=True,task_training_prefix_checks=task_checks,
        original_character_tokenizer_unchanged=True,validation_and_test_not_used_for_learning=True,
        wall_seconds=time.perf_counter()-start,preparation_algorithm=algorithm,
        caution='BPE token CE is not directly comparable with character CE; new vocabulary requires training new weights')
    write_json(PROJECT_ROOT/f'docs/experiments/training_extension/bpe_preparation{suffix}.json',manifest)
    print(manifest,flush=True)


if __name__=='__main__':
    main()
