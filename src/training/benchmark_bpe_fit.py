"""参考重计数与增量BPE的配对训练计时；不计编码、序列化或I/O。"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import time
import tracemalloc
from src.tokenizer import BPETokenizer
from src.training.bpe_preparation import train_incremental_bpe
from src.training.prepare_data import ALPHABET,read_jsonl,write_json

ROOT=Path(__file__).resolve().parents[2]


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def signature(tokenizer):
    return hashlib.sha256(json.dumps(tokenizer.to_dict(),sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def fit(kind,text,size):
    if kind=='reference':return BPETokenizer(text,size,2)
    return train_incremental_bpe(text,size,2)[0]
def summary(values):
    q=statistics.quantiles(values,n=4,method='inclusive')
    return dict(raw_seconds=values,median_seconds=statistics.median(values),q1_seconds=q[0],q3_seconds=q[2])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args();target=args.output
    if target.exists():raise FileExistsError('新运行请用新目录，保留已有实验')
    if os.environ.get('PYTHONHASHSEED')!='42':raise ValueError('启动前设置PYTHONHASHSEED=42')
    target.mkdir(parents=True)
    source=ROOT/'data/prepared/stories/train_reviewed.jsonl'
    frozen=ROOT/'data/prepared/tokenizer_bpe2048.json'
    sources=[source,frozen,ROOT/'src/tokenizer/bpe_tokenizer.py',ROOT/'src/training/bpe_preparation.py']
    sources += [ROOT/f'data/models/member-B/{name}_model.pt' for name in ('pretrain','finetune')]
    hashes={f.relative_to(ROOT).as_posix():sha(f) for f in sources}
    rows=read_jsonl(source);assert len(rows)==17906
    shuffled=list(rows);random.Random(42).shuffle(shuffled)
    plans=[(n,v,5) for n in (128,512,2048) for v in (256,1024,2048)]+[(17906,2048,3)]
    report=dict(source_sha256=hashes,benchmark_source_sha256=sha(__file__),
        environment=dict(python=sys.version,platform=platform.platform(),cpu=platform.processor(),hash_seed='42'),
        protocol=dict(seed=42,min_frequency=2,
            learning='Same exact Unicode text including newline joins and the fixed96-character ASCII alphabet for both algorithms.',
            timer='CPU perf_counter_ns, training construction only; cyclic GC disabled inside timed call and restored afterwards.',
            warmup='One full correctness fit per backend before timing, then alternating AB/BA order.',
            not_timed='Source loading, input joining, vocabulary comparisons, probe encoding, JSON, plotting, and memory profiling.',
            trials='Five per backend on9 subset cases; three per backend on the full original17,906-document2048-vocabulary case.',
            caveat='No affinity/CPU frequency locking; warm process, single host. Full preparation, encoding, model training and inference are not benchmarked.'),
        cases=[])
    write_json(target/'plan.json',dict(**report,planned_cases=[dict(documents=n,vocab_limit=v,repeats=k) for n,v,k in plans],model_or_vocabulary_output_generated=False))
    for n,size,repeats in plans:
        selected=rows if n==len(rows) else shuffled[:n]
        text='\n'.join(r['text'] for r in selected)+'\n'+ALPHABET
        case=dict(documents=n,vocab_limit=size,repeats=repeats,characters=len(text),
            selected_ids=[r['id'] for r in selected],input_text_sha256=hashlib.sha256(text.encode()).hexdigest())
        a=fit('reference',text,size);b=fit('incremental',text,size)
        assert a.to_dict()==b.to_dict()
        probes=[r['text'] for r in selected[:32]]+['aaaa aa abab abba 123!!\nA B']
        assert all(a.encode(t)==b.encode(t) and a.decode(a.encode(t))==t for t in probes)
        if n==len(rows):
            assert a.to_dict()==json.loads(frozen.read_text(encoding='utf-8'))
            case['matches_frozen_V1_tokenizer']=True
        case.update(actual_vocab_size=a.vocab_size,merges=len(a.merges),tokenizer_canonical_sha256=signature(a),
                    rules_identical=True,probe_texts_equal=len(probes))
        expected=a.to_dict();del a,b
        values={'reference':[],'incremental':[]};orders=[]
        for repeat in range(repeats):
            order=['reference','incremental'][::1 if repeat%2==0 else -1];orders.append(order)
            for kind in order:
                was_enabled=gc.isenabled();gc.disable()
                try:
                    start=time.perf_counter_ns();tokenizer=fit(kind,text,size);elapsed=(time.perf_counter_ns()-start)/1e9
                finally:
                    if was_enabled:gc.enable()
                assert tokenizer.to_dict()==expected
                values[kind].append(elapsed);del tokenizer
        case['orders']=orders
        case['timings']={k:summary(v) for k,v in values.items()}
        case['reference_over_incremental']=statistics.median(values['reference'])/statistics.median(values['incremental'])
        report['cases'].append(case);write_json(target/'progress.json',report)
        print('BPE',n,'V',size,'all rules equal; medians',
            {k:round(statistics.median(v),3) for k,v in values.items()},flush=True)
    # 内存另跑，避免tracemalloc使正式计时失真，只测明确的512篇/V1024场景。
    text='\n'.join(r['text'] for r in shuffled[:512])+'\n'+ALPHABET
    memory={}
    for kind in ('reference','incremental'):
        gc.collect();tracemalloc.start()
        tokenizer=fit(kind,text,1024)
        current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
        memory[kind]=dict(current_python_bytes=current,peak_python_bytes=peak,tokenizer_sha256=signature(tokenizer))
        del tokenizer
    assert memory['reference']['tokenizer_sha256']==memory['incremental']['tokenizer_sha256']
    report['memory']=dict(documents=512,vocab_limit=1024,backends=memory,
        note='Separate tracemalloc pass, not timed; Python tracked allocations only, input text was built before tracing; not RSS or GPU memory.')
    assert all(sha(ROOT/f)==h for f,h in hashes.items())
    report['checks']=dict(all_rules_and_probe_ids_equal=True,all_timed_vocabularies_equal=True,
        full_original_corpus_matches_frozen_tokenizer=True,production_data_vocab_and_weights_unchanged=True,
        no_model_training_or_PPT_edit=True)
    write_json(target/'results.json',report)
    print('Strict BPE benchmark completed.',flush=True)


if __name__=='__main__':main()
