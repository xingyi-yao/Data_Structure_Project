"""B补充：相同指纹的列表/集合去重，相同操作的列表/deque FIFO。"""
import argparse
from collections import deque
import gc
import hashlib
import json
import os
import platform
import random
import statistics
import sys
import time
from pathlib import Path

import psutil
from config import PROJECT_ROOT
from .prepare_data import fingerprint, read_jsonl, simulate, write_json


def deduplicate(items, backend, encode=False):
    seen = [] if backend == 'list' else set()
    result = []
    for i, item in enumerate(items):
        key = fingerprint(item) if encode else item
        if key not in seen:
            if backend == 'list':
                seen.append(key)
            else:
                seen.add(key)
            result.append(i)
    return result


def fifo_list(operations):
    state = []
    for op, value in operations:
        if op == 'add':
            state.append(value)
        elif op == 'remove' and state:
            state.pop(0)
        else:
            raise ValueError('非法操作序列')
    return state


def fifo_deque(operations):
    state = deque()
    for op, value in operations:
        if op == 'add':
            state.append(value)
        elif op == 'remove' and state:
            state.popleft()
        else:
            raise ValueError('非法操作序列')
    return list(state)


def trace_fifo(operations, backend):
    state = [] if backend == 'list' else deque()
    removed = []
    for op, value in operations:
        if op == 'add':
            state.append(value)
        elif op == 'remove' and state:
            removed.append(state.pop(0) if backend == 'list' else state.popleft())
        else:
            raise ValueError('非法操作序列')
    return list(state), removed


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summary(values):
    q = statistics.quantiles(values, n=4, method='inclusive')
    return dict(raw_seconds=values, median_seconds=statistics.median(values),
                q1_seconds=q[0], q3_seconds=q[2], min_seconds=min(values), max_seconds=max(values))


def paired_measure(functions, rounds=7, warmups=2):
    """相同任务交替先后；每次运行新建容器，I/O/造输入/校验在计时外。"""
    names = list(functions)
    for repeat in range(warmups):
        for name in names[::1 if repeat % 2 == 0 else -1]:
            functions[name]()
    elapsed = {name: [] for name in names}
    order = []
    for repeat in range(rounds):
        current = names[::1 if repeat % 2 == 0 else -1]
        order.append(current)
        for name in current:
            enabled = gc.isenabled()
            gc.disable()
            try:
                start = time.perf_counter_ns()
                result = functions[name]()
                stop = time.perf_counter_ns()
            finally:
                if enabled:
                    gc.enable()
            elapsed[name].append((stop-start)/1e9)
            del result
    return dict(measurements={name: summary(values) for name, values in elapsed.items()}, order=order)


def run(target):
    if (target/'results.json').exists():
        raise FileExistsError('使用新目录保存新运行，禁止覆盖旧实验')
    if os.environ.get('PYTHONHASHSEED') != '42':
        raise ValueError('请在启动Python前设置PYTHONHASHSEED=42')
    target.mkdir(parents=True, exist_ok=True)
    paths = [PROJECT_ROOT/'data/prepared/stories/train_expanded_100k.jsonl.gz']
    paths += [PROJECT_ROOT/f'data/prepared/stack_queue/{split}.jsonl' for split in ('train','val','test')]
    paths += [PROJECT_ROOT/f'data/models/member-B/{stage}_model.pt' for stage in ('pretrain','finetune')]
    before = {p.relative_to(PROJECT_ROOT).as_posix(): file_hash(p) for p in paths}
    report = dict(benchmark_source_sha256=file_hash(__file__), environment=dict(python=sys.version, platform=platform.platform(), cpu=platform.processor(),
        logical_cpus=psutil.cpu_count(), physical_cpus=psutil.cpu_count(logical=False),
        ram_bytes=psutil.virtual_memory().total, python_hash_seed='42'),
        protocol=dict(seed=42, warmups=2, repeats=7, gc='disabled only inside timed calls; restored afterwards',
        order='list first on even rounds; other backend first on odd rounds',
        timer='perf_counter_ns on CPU; no affinity pinning; OS scheduling may affect results',
        exclusions='input loading, synthetic plan creation, correctness checks, hashing of evidence, plotting, I/O',
        interpretation='Single host Python benchmark, warm data, not GPU/training speed or model accuracy. Hash keys are cached/reused; not a cold hash benchmark.'),
        source_hashes=before, deduplication=[], fifo=[], checks={})
    stories = read_jsonl(paths[0])
    rng = random.Random(42)
    pool = rng.sample(stories, 16000)
    assert len({fingerprint(r['text']) for r in pool}) == 16000
    for n in (250, 1000, 4000, 16000):
        for duplicate_fraction in (0., .5, .9):
            unique = round(n*(1-duplicate_fraction))
            chosen = list(range(unique)) + [rng.randrange(unique) for _ in range(n-unique)]
            rng.shuffle(chosen)
            texts = [pool[i]['text'] for i in chosen]
            # 每条记录均调用同一规范化指纹函数，包括重复文本。
            started = time.perf_counter_ns()
            keys = [fingerprint(text) for text in texts]
            preprocessing_seconds = (time.perf_counter_ns()-started)/1e9
            expected = deduplicate(keys, 'list')
            assert expected == deduplicate(keys, 'set')
            assert expected == deduplicate(texts, 'list', True) == deduplicate(texts, 'set', True)
            assert len(expected) == unique
            core = paired_measure({'list': lambda: deduplicate(keys,'list'), 'set': lambda: deduplicate(keys,'set')})
            end_to_end = paired_measure({'list': lambda: deduplicate(texts,'list',True), 'set': lambda: deduplicate(texts,'set',True)})
            seen_list = []
            seen_set = set()
            for index in expected:
                seen_list.append(keys[index])
                seen_set.add(keys[index])
            case = dict(records=n, unique=unique, duplicate_fraction=duplicate_fraction,
                selected_pool_indices=chosen, source_ids=[pool[i]['id'] for i in chosen],
                input_fingerprints_sha256=digest(keys), output_first_indices=expected,
                output_sha256=digest(expected), correctness='ordered first-occurrence indices identical in both modes',
                preprocessing_once_seconds=preprocessing_seconds, core=core, end_to_end=end_to_end,
                shallow_seen_container_bytes=dict(list=sys.getsizeof(seen_list),set=sys.getsizeof(seen_set)),
                memory_note='sys.getsizeof of seen containers after incremental construction; excludes shared input strings and output indices; not total process/RSS.')
            report['deduplication'].append(case)
            write_json(target/'progress.json', report)
            print(f'Dedup {n} duplicate={duplicate_fraction:.0%} passed and timed', flush=True)
    training_queues = []
    checked = 0
    for split in ('train','val','test'):
        for row in read_jsonl(PROJECT_ROOT/f'data/prepared/stack_queue/{split}.jsonl'):
            if row['kind'] != 'queue':
                continue
            ops = row['operations']
            a,b = trace_fifo(ops,'list'),trace_fifo(ops,'deque')
            assert a == b and a[0] == simulate('queue',ops)
            assert '['+', '.join(a[0])+']' == row['answer']
            checked += 1
            if split == 'train':
                training_queues.append(ops)
    actual = paired_measure({'list': lambda: [fifo_list(ops) for ops in training_queues],
                             'deque': lambda: [fifo_deque(ops) for ops in training_queues]})
    report['fifo'].append(dict(workload='actual_training_batch', requests=len(training_queues),
        operations=sum(map(len,training_queues)), max_steps=max(map(len,training_queues)),
        plan_sha256=digest(training_queues), correctness=True, timing=actual,
        interpretation='Batch of real short requests, each request creates a fresh queue; report per-request time by dividing total by requests.'))
    for width in (16,128,1024,8192,65536):
        for workload in ('fill_then_drain','steady_occupancy'):
            ops = [('add',str(i)) for i in range(width)]
            if workload == 'fill_then_drain':
                ops += [('remove',None)]*width
                expected_trace = ([], [str(i) for i in range(width)])
                cycles = width
            else:
                cycles = 16384
                for i in range(cycles):
                    ops.extend([('remove',None),('add',str(width+i))])
                expected_trace = ([str(i) for i in range(cycles,width+cycles)], [str(i) for i in range(cycles)])
            assert trace_fifo(ops,'list') == trace_fifo(ops,'deque') == expected_trace
            assert fifo_list(ops) == fifo_deque(ops) == expected_trace[0]
            measured = paired_measure({'list': lambda: fifo_list(ops), 'deque': lambda: fifo_deque(ops)})
            report['fifo'].append(dict(workload=workload, max_occupancy=width, removes=cycles,
                operations=len(ops), plan_sha256=digest(ops), expected_trace_sha256=digest(expected_trace),
                correctness='Every removed value and final state agree with explicit FIFO sequence', timing=measured,
                interpretation='Synthetic scalability workload, not the3..10-step model task distribution; timing includes initial fill and final state conversion.'))
            write_json(target/'progress.json',report)
            print(f'FIFO {workload} width={width} passed and timed',flush=True)
    assert before == {p.relative_to(PROJECT_ROOT).as_posix():file_hash(p) for p in paths}
    report['checks'] = dict(all_correctness_passed=True, real_queue_labels_checked=checked,
                            data_and_model_hashes_unchanged=True, production_backend_modified=False)
    write_json(target/'results.json',report)
    print('All benchmarks completed; data and weights unchanged.',flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=PROJECT_ROOT/'docs/experiments/structure_benchmarks')
    run(parser.parse_args().output)
