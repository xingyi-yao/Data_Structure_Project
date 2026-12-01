"""B：相同文档/起点下，物化x/y窗口与按需切片的正确性和CPU存储/取样实验。"""
import argparse
import gc
import hashlib
import json
import platform
import random
import statistics
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import torch
import psutil
from config import PROJECT_ROOT
from src.tokenizer import load_tokenizer
from .dataset import DocumentDataset
from .document_encoding import make_document_encoder
from .prepare_data import read_jsonl, write_json


def payload_bytes(tensors):
    """按唯一底层storage计数，避免把切片视图冒充复制或重复计数。"""
    storages = {(t.untyped_storage().data_ptr(), t.untyped_storage().nbytes()) for t in tensors}
    return sum(size for _, size in storages)


class WindowStore:
    def __init__(self, documents, width, pad_id, answer_starts=None):
        if not documents or type(width) is not int or width < 1:
            raise ValueError('需要非空文档和正整数窗口')
        if any(d.dtype != torch.long or d.device.type != 'cpu' or d.ndim != 1 for d in documents):
            raise TypeError('文档必须是CPU一维int64张量')
        self.lengths = [len(d) for d in documents]
        if min(self.lengths) < 2:
            raise ValueError('每篇至少两个token')
        self.width, self.pad_id = width, pad_id
        self.answer_starts = list(answer_starts) if answer_starts is not None else [0]*len(documents)
        if len(self.answer_starts) != len(documents):
            raise ValueError('答案位置数量不符')
        for length, start in zip(self.lengths, self.answer_starts):
            if type(start) is not int or not 0 <= start < length:
                raise ValueError('答案位置越界')
            if start and length > width+1:
                raise ValueError('不截断任务操作')
        self.counts = [max(1, n-width) for n in self.lengths]
        self.window_count = sum(self.counts)

    def validate_pairs(self, pairs):
        if not pairs:
            raise ValueError('batch不能为空')
        for doc, start in pairs:
            if type(doc) is not int or type(start) is not int or not 0 <= doc < len(self.lengths) or not 0 <= start < self.counts[doc]:
                raise IndexError('文档编号或窗口起点越界')


class LazyWindowStore(WindowStore):
    """与生产DocumentDataset相同的逐篇切片/填充；随机下标在计时外固定。"""
    def __init__(self, documents, width, pad_id, answer_starts=None):
        super().__init__(documents, width, pad_id, answer_starts)
        self.documents = tuple(documents)

    @property
    def storage_bytes(self):
        return payload_bytes(self.documents)

    def get_batch(self, pairs):
        self.validate_pairs(pairs)
        x = torch.full((len(pairs), self.width), self.pad_id, dtype=torch.long)
        y = torch.full_like(x, -100)
        for row, (doc, start) in enumerate(pairs):
            window = self.documents[doc][start:start+self.width+1]
            n = len(window)-1
            x[row, :n], y[row, :n] = window[:-1], window[1:]
            masked = max(0, self.answer_starts[doc]-start-1)
            y[row, :min(n, masked)] = -100
        return x, y


class MaterializedWindowStore(WindowStore):
    """真实保存两块独立连续x/y张量；不保留语料引用，不使用unfold视图充当物化。"""
    def __init__(self, documents, width, pad_id, answer_starts=None, max_bytes=256*1024**2):
        super().__init__(documents, width, pad_id, answer_starts)
        estimate = 2*self.window_count*width*8
        if estimate > max_bytes:
            raise MemoryError(f'物化预计{estimate}字节，超过预算{max_bytes}；未分配窗口')
        self.offsets = [0]
        for count in self.counts:
            self.offsets.append(self.offsets[-1]+count)
        self.x = torch.empty((self.window_count, width), dtype=torch.long)
        self.y = torch.empty_like(self.x)
        for index, ids in enumerate(documents):
            lo, hi = self.offsets[index:index+2]
            if len(ids) >= width+1:
                view = ids.unfold(0, width+1, 1)
                self.x[lo:hi].copy_(view[:, :-1])
                self.y[lo:hi].copy_(view[:, 1:])
            else:
                n = len(ids)-1
                self.x[lo].fill_(pad_id)
                self.y[lo].fill_(-100)
                self.x[lo, :n], self.y[lo, :n] = ids[:-1], ids[1:]
            masked = max(0, self.answer_starts[index]-1)
            if masked:
                self.y[lo:hi, :masked] = -100
        assert self.x.is_contiguous() and self.y.is_contiguous()
        assert self.x.untyped_storage().data_ptr() != self.y.untyped_storage().data_ptr()

    @property
    def storage_bytes(self):
        return payload_bytes((self.x, self.y))

    def get_batch(self, pairs):
        self.validate_pairs(pairs)
        indices = torch.tensor([self.offsets[doc]+start for doc, start in pairs], dtype=torch.long)
        return self.x[indices], self.y[indices]


def sample_pairs(lengths, width, batch_size, generator):
    # 必须先采所有文档号、再逐个采起点，和生产get_batch消耗相同随机数。
    ids = torch.randint(len(lengths), (batch_size,), generator=generator).tolist()
    return [(doc, int(torch.randint(max(1, lengths[doc]-width), (), generator=generator))) for doc in ids]


def assert_equal(first, second):
    assert all(torch.equal(a, b) for a, b in zip(first, second)), '输入或标签不一致'


def timing_summary(values):
    return dict(raw_seconds=values, median_seconds=statistics.median(values),
                min_seconds=min(values), max_seconds=max(values),
                p25_seconds=float(__import__('numpy').percentile(values, 25)),
                p75_seconds=float(__import__('numpy').percentile(values, 75)))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args):
    torch.set_num_threads(1)
    source = Path(getattr(args,'data',PROJECT_ROOT/'data/prepared/stories/train.jsonl'))
    vocabulary = Path(getattr(args,'tokenizer',PROJECT_ROOT/'data/prepared/tokenizer.json'))
    source = source if source.is_absolute() else PROJECT_ROOT/source
    vocabulary = vocabulary if vocabulary.is_absolute() else PROJECT_ROOT/vocabulary
    hashes = dict(train=sha(source), tokenizer=sha(vocabulary))
    all_rows = read_jsonl(source)
    chosen = random.Random(args.seed).sample(all_rows, max(args.documents))
    tokenizer = load_tokenizer(vocabulary)
    started = time.perf_counter()
    base = DocumentDataset(chosen, tokenizer, 1)
    common_encoding_seconds = time.perf_counter()-started
    budget = min(args.max_mib*1024**2, psutil.virtual_memory().available//8)
    report = dict(created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        protocol=dict(seed=args.seed, documents=args.documents, widths=args.widths, batch_size=args.batch_size,
            build_repeats=args.build_repeats, warmup_batches=args.warmup, rounds=args.rounds,
            batches_per_round=args.batches_per_round, torch_threads=1, device='cpu', memory_budget_bytes=budget,
            timing='CPU perf_counter_ns; JSON parsing/tokenization/random-plan generation/I/O/plotting outside measured intervals',
            build_timing='representation construction from shared immutable pre-tokenized documents; common corpus encoding excluded',
            storage='unique retained token tensor storage only; excludes Python metadata, process RSS, and temporary batches',
            materialized='separate independent int64 x and y copies; no views retained as windows',
            sampling='uniform document then uniform valid start, matching production; each round has a fresh precomputed plan shared by both stores'),
        environment=dict(python=platform.python_version(), torch=torch.__version__, system=platform.system(),
                         release=platform.release(), processor=platform.processor()),
        inputs=dict(train_path=source.relative_to(PROJECT_ROOT).as_posix(),
                    tokenizer_path=vocabulary.relative_to(PROJECT_ROOT).as_posix(),
                    full_train_documents=len(all_rows), hashes=hashes,
                    selected=[dict(id=r['id'], characters=len(r['text']),tokens=len(ids)) for r,ids in zip(chosen,base.documents)]),
        common_encoding_seconds=common_encoding_seconds, script_sha256=sha(__file__), cases=[])
    for count in args.documents:
        docs = base.documents[:count]
        for width in args.widths:
            windows = sum(max(1, len(d)-width) for d in docs)
            case = dict(documents=count, width=width, corpus_tokens=sum(map(len, docs)), windows=windows,
                        materialized_estimate_bytes=16*windows*width)
            if case['materialized_estimate_bytes'] > budget:
                case.update(status='skipped_before_allocation', reason='memory budget')
                report['cases'].append(case)
                continue
            stores, builds = {}, {}
            # 交替构建次序；销毁和GC不在构建计时范围内。
            elapsed = dict(lazy=[], materialized=[])
            for repeat in range(args.build_repeats):
                order = ('lazy', 'materialized') if repeat%2 == 0 else ('materialized', 'lazy')
                for name in order:
                    if name in stores:
                        del stores[name]
                        gc.collect()
                    begin = time.perf_counter_ns()
                    item = (LazyWindowStore(docs, width, base.pad_id) if name == 'lazy' else
                            MaterializedWindowStore(docs, width, base.pad_id, max_bytes=budget))
                    elapsed[name].append((time.perf_counter_ns()-begin)/1e9)
                    stores[name] = item
                    del item
            builds = {name: timing_summary(times) for name, times in elapsed.items()}
            lazy, materialized = stores['lazy'], stores['materialized']
            assert materialized.storage_bytes == case['materialized_estimate_bytes']
            boundaries = [(i, s) for i, n in enumerate(lazy.counts) for s in sorted({0, n-1})]
            for begin in range(0, len(boundaries), args.batch_size):
                pairs = boundaries[begin:begin+args.batch_size]
                assert_equal(lazy.get_batch(pairs), materialized.get_batch(pairs))
            generator = torch.Generator().manual_seed(args.seed)
            plans = [[sample_pairs(lazy.lengths, width, args.batch_size, generator) for _ in range(args.batches_per_round)]
                     for _ in range(args.rounds)]
            for round_plan in plans:
                for pairs in round_plan:
                    assert_equal(lazy.get_batch(pairs), materialized.get_batch(pairs))
            production = DocumentDataset(chosen[:count], tokenizer, width)
            ga, gb = (torch.Generator().manual_seed(args.seed) for _ in range(2))
            for _ in range(5):
                pairs = sample_pairs(lazy.lengths, width, args.batch_size, ga)
                assert_equal(lazy.get_batch(pairs), production.get_batch(args.batch_size, generator=gb))
            del production
            times = dict(lazy=[], materialized=[])
            for store in stores.values():
                for index in range(args.warmup):
                    store.get_batch(plans[0][index%len(plans[0])])
            for repeat in range(args.rounds):
                order = ('lazy', 'materialized') if repeat%2 == 0 else ('materialized', 'lazy')
                for name in order:
                    start = time.perf_counter_ns()
                    for pairs in plans[repeat]:
                        stores[name].get_batch(pairs)
                    times[name].append((time.perf_counter_ns()-start)/1e9/len(plans[repeat]))
            case.update(status='measured', token_storage_bytes={name: store.storage_bytes for name, store in stores.items()},
                batch_transient_token_bytes=16*args.batch_size*width, build=builds,
                batch={name: timing_summary(values) for name, values in times.items()},
                sampling_plan_sha256=hashlib.sha256(json.dumps(plans).encode()).hexdigest(),
                correctness=dict(boundary_pairs=len(boundaries), random_pairs=sum(map(len,plans))*args.batch_size,
                                 production_batches=5, integer_equality=True, document_crossing=False))
            case['storage_ratio_materialized_over_lazy'] = materialized.storage_bytes/lazy.storage_bytes
            case['batch_ratio_lazy_over_materialized'] = case['batch']['lazy']['median_seconds']/case['batch']['materialized']['median_seconds']
            report['cases'].append(case)
            print(f'PASS docs={count} W={width} storage={case["storage_ratio_materialized_over_lazy"]:.1f}x lazy_batch/materialized={case["batch_ratio_lazy_over_materialized"]:.2f}x', flush=True)
            del lazy, materialized, store, stores
            gc.collect()
    report['full_train_projection'] = []
    # BPE的字符数不等于token数，容量必须按实际编码长度计算。
    encode = make_document_encoder(tokenizer)
    full_lengths = [len(encode(r['text'])) for r in all_rows]
    for width in args.widths:
        windows = sum(max(1, length-width) for length in full_lengths)
        report['full_train_projection'].append(dict(width=width, windows=windows,
            lazy_token_bytes=8*sum(full_lengths), materialized_xy_bytes=16*windows*width,
            compact_shared_xy_window_bytes=8*windows*(width+1), measured=False))
    assert hashes == dict(train=sha(source), tokenizer=sha(vocabulary)), '正式输入被改动'
    report['input_hashes_unchanged'] = True
    report['final_test_used'] = report['gpu_training_run'] = False
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir/'results.json', report)
    render_report(report, args.output_dir)
    return report


def render_report(report, directory):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    cases = [c for c in report['cases'] if c['status']=='measured']
    focus = max(cases, key=lambda c: (c['width'], c['documents']))
    fixed = [c for c in cases if c['width']==focus['width']]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for name, label, color in (('materialized', 'Copied x/y windows', '#d67542'), ('lazy', 'Per-document tokens + slicing', '#287da8')):
        x = [c['documents'] for c in fixed]
        axes[0].plot(x, [c['token_storage_bytes'][name]/1024**2 for c in fixed], 'o-', label=label, color=color)
        axes[1].plot(x, [c['batch'][name]['median_seconds']*1e6 for c in fixed], 'o-', label=label, color=color)
        axes[1].fill_between(x, [c['batch'][name]['p25_seconds']*1e6 for c in fixed],
                            [c['batch'][name]['p75_seconds']*1e6 for c in fixed], color=color, alpha=.15)
    axes[0].set(ylabel='Retained token tensor storage (MiB)', yscale='log', title='Persistent storage (log scale)')
    axes[1].set(ylabel='Batch lookup time (microseconds)', title='Median with interquartile band')
    for ax in axes:
        ax.set_xlabel('Complete training documents')
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    fig.suptitle(f'Window storage trade-off | W={focus["width"]}, batch={report["protocol"]["batch_size"]}, CPU, 1 thread')
    fig.text(.5, .015, 'Identical document/start plans. Tokenization, RNG, I/O and GPU transfer excluded. Storage excludes Python metadata and batches.', ha='center', fontsize=8)
    fig.tight_layout(rect=(0,.04,1,.94))
    fig.savefig(directory/'window_tradeoff.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    fixed = [c for c in cases if c['documents']==focus['documents']]
    for name, label, color in (('materialized', 'Copied x/y windows', '#d67542'), ('lazy', 'Per-document tokens + slicing', '#287da8')):
        axes[0].plot([c['width'] for c in fixed], [c['token_storage_bytes'][name]/1024**2 for c in fixed], 'o-', label=label, color=color)
        axes[1].plot([c['width'] for c in fixed], [c['build'][name]['median_seconds']*1e3 for c in fixed], 'o-', label=label, color=color)
    axes[0].set(ylabel='Retained token tensor storage (MiB)', yscale='log', title='Storage across window widths')
    axes[1].set(ylabel='Representation construction (milliseconds)', title='Build cost after common tokenization')
    for ax in axes:
        ax.set_xlabel('Window width (tokens)')
        ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.suptitle(f'Window width experiment | {focus["documents"]} fixed training documents, CPU, 1 thread')
    fig.tight_layout()
    fig.savefig(directory/'window_width_and_build.png', dpi=180)
    plt.close(fig)
    lines = ['# 训练窗口存储选型实验', '', '本实验只使用训练集；不修改正式划分、词表或A/C代码。本命令只比较窗口表示，不执行模型训练。窗口宽度的单位为当前词表的token。', '',
        '## 协议与正确性', '',
        f'种子{report["protocol"]["seed"]}，固定选择最多{max(report["protocol"]["documents"])}篇训练故事，按文档规模{report["protocol"]["documents"]}取嵌套子集，窗口{report["protocol"]["widths"]}，batch{report["protocol"]["batch_size"]}。CPU单线程，{report["protocol"]["build_repeats"]}次构建、{report["protocol"]["warmup_batches"]}个预热batch、{report["protocol"]["rounds"]}轮计时，每轮{report["protocol"]["batches_per_round"]}个batch。原始每轮数据、环境、样本ID及输入哈希见 results.json。', '',
        f'两种方案均按完整文档取样，短文档输入用空格填充、标签用-100屏蔽。物化方案以unfold取视图后copy_到两块独立连续x/y张量，不保留窗口视图。每个场景比较所有文档首尾窗口、{report["protocol"]["rounds"]*report["protocol"]["batches_per_round"]*report["protocol"]["batch_size"]}对随机文档/起点，以及5个生产DocumentDataset batch。每轮使用不同的预生成随机计划，同轮两方案完全相同；顺序交替，预热不计时。数据正确性检查会触及存储，不能声称这些是冷缓存结果，也不能等同于全库随机访问性能。', '',
        '存储量来自唯一底层token张量storage的实际字节数，不是进程RSS；不含Python元数据、计时工具或临时batch。共同的JSON解析、词表编码和随机计划生成不在构建/取样计时内。构建计时是“已有token之后转换存储表示”的成本。', '',
        '## 实测表', '', '| 文档 | W | 按需存储MiB | 物化存储MiB | 物化/按需空间比 | 按需构建ms | 物化构建ms | 按需batch微秒 | 物化batch微秒 |', '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for c in cases:
        lines.append(f'| {c["documents"]} | {c["width"]} | {c["token_storage_bytes"]["lazy"]/1024**2:.3f} | {c["token_storage_bytes"]["materialized"]/1024**2:.3f} | {c["storage_ratio_materialized_over_lazy"]:.1f} | {c["build"]["lazy"]["median_seconds"]*1e3:.3f} | {c["build"]["materialized"]["median_seconds"]*1e3:.3f} | {c["batch"]["lazy"]["median_seconds"]*1e6:.1f} | {c["batch"]["materialized"]["median_seconds"]*1e6:.1f} |')
    lines += ['', '## 结论与PPT第5页口径', '',
        f'代表场景为{focus["documents"]}篇、W={focus["width"]}。物化x/y占用{focus["token_storage_bytes"]["materialized"]/1024**2:.2f}MiB，按需方案占用{focus["token_storage_bytes"]["lazy"]/1024**2:.3f}MiB，前者约为后者{focus["storage_ratio_materialized_over_lazy"]:.1f}倍；按需方案保留约{100/focus["storage_ratio_materialized_over_lazy"]:.2f}%的token存储。', '',
        f'按需batch中位数{focus["batch"]["lazy"]["median_seconds"]*1e6:.1f}微秒，物化batch中位数{focus["batch"]["materialized"]["median_seconds"]*1e6:.1f}微秒。比值以原始结果为准，不将空间节省写成取样加速。', '',
        '记文档总token数为S、文档数为M、窗口W、P=Σmax(1,L_i−W)。按需常驻token为Θ(S)，物化两块x/y为Θ(PW)；含共同编码的准备成本分别为Θ(S)和Θ(S+PW)。两者组成batch都需Θ(BW)的数据读写，并不是按需batch为O(1)。Python循环、填充与连续张量gather的常数不同，会影响实测速度。', '',
        '随着W变化，P也会变化：较长窗口减少合法起点，短文档则保留一个填充窗口。因此物化存储量不必随W严格单调增长。', '',
        '物化基线明确存x/y各一份；若只复制每个W+1窗口并共享x/y视图，可将常数约减半，仍为Θ(PW)。只对原语料使用unfold视图是另一种按需表示，不能当成已经复制了所有窗口。', '',
        '批次采样固定为“先均匀选文档，再均匀选该文档起点”，两方案分布相同；不把物化矩阵行均匀采样造成的长文档加权混入实验。', '',
        '## 全训练集的容量推算（不是分配实测）', '',
        '| W | 按需token GiB | 物化x/y GiB | 共享x/y窗口 GiB |', '|---:|---:|---:|---:|']
    for row in report['full_train_projection']:
        lines.append(f'| {row["width"]} | {row["lazy_token_bytes"]/1024**3:.3f} | {row["materialized_xy_bytes"]/1024**3:.2f} | {row["compact_shared_xy_window_bytes"]/1024**3:.2f} |')
    command='python -m src.training.window_storage_benchmark --data '+report['inputs']['train_path']+' --tokenizer '+report['inputs'].get('tokenizer_path','data/prepared/tokenizer.json')
    command+=' --documents '+' '.join(map(str,report['protocol']['documents']))+' --widths '+' '.join(map(str,report['protocol']['widths']))+' --output-dir '+directory.as_posix()
    lines += ['', f'容量由真实编码后的token长度精确计数后按int64字节数推算，未物化完整{report["inputs"].get("full_train_documents",18000):,}篇。任何超过预算的场景在分配前跳过；本次小场景逐项状态见JSON。上述存储不含模型、优化器、GPU显存、操作系统或Python对象。', '',
              '## 复现', '', '```powershell', command, '```', '',
              '默认结果目录为 docs/experiments/window_storage/。不同设备、线程数和运行负载会改变耗时；小样本CPU实测不能直接当作完整GPU训练吞吐量。']
    (directory/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=PROJECT_ROOT/'data/prepared/stories/train.jsonl')
    parser.add_argument('--tokenizer',type=Path,default=PROJECT_ROOT/'data/prepared/tokenizer.json')
    parser.add_argument('--documents', type=int, nargs='+', default=[8,32,64])
    parser.add_argument('--widths', type=int, nargs='+', default=[64,128,256,512])
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-mib', type=int, default=256)
    parser.add_argument('--build-repeats', type=int, default=3)
    parser.add_argument('--rounds', type=int, default=9)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--batches-per-round', type=int, default=32)
    parser.add_argument('--output-dir', type=Path, default=PROJECT_ROOT/'docs/experiments/window_storage')
    args = parser.parse_args()
    if any(x<1 for x in args.documents+args.widths+[args.batch_size,args.max_mib,args.build_repeats,args.rounds,args.batches_per_round]) or args.warmup<0:
        parser.error('规模/次数必须为正，预热不能为负')
    run(args)


if __name__ == '__main__':
    main()
