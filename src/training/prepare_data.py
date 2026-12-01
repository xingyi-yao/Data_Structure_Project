"""B 的可复现数据准备：完整故事去重划分、操作序列生成；不依赖训练库。"""
import argparse
import hashlib
import json
import random
import re
import string
import unicodedata
import urllib.request
import time
import gzip
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REVISION = 'f54c09fd23315a6f9c86f9dc80f725de7d8f9c64'
SOURCE = f'https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{REVISION}/TinyStories-train.txt'
ALPHABET = '\n' + string.printable[0:95]  # 冻结 ASCII 字符表，随后去重排序；不读取测试文本建词表。


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in records), encoding='utf-8', newline='\n')


def read_jsonl(path):
    if Path(path).suffix == '.gz':
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            return [json.loads(line) for line in stream if line.strip()]
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def normalize(text):
    text = text.replace('\u2018', "'").replace('\u2019', "'").replace('\u201c', '"').replace('\u201d', '"').replace('\u2014', '-').replace('\u2013', '-')
    text = unicodedata.normalize('NFKD', text)
    text = ''.join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r'[\t\r ]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text).strip()
    return text


def fingerprint(text):
    # 大小写、空白和标点不同的完整故事视作同一篇。
    return digest(' '.join(re.findall(r'[a-z0-9]+', text.lower())))


def fetch_stories(path, count=20000, source_url=None):
    """仅顺序读取官方 train 文件前缀，获得足够完整故事后关闭连接。"""
    source_url = SOURCE if source_url is None else source_url
    records, seen, reasons = [], set(), Counter()
    raw_hash = hashlib.sha256()
    read_bytes = 0
    pending, source_index, total_bytes = b'', 0, None
    delimiter = b'<|endoftext|>'
    # 分段读取并检查 Content-Range，避免下载链路提前关闭导致静默截断。
    while len(records) < count:
        end = read_bytes+1024*1024-1
        if total_bytes:
            end = min(end, total_bytes-1)
        request = urllib.request.Request(source_url+f'?range_start={read_bytes}', headers={
            'User-Agent': 'SmallGPT-Course-DataPrep/1.0', 'Range': f'bytes={read_bytes}-{end}'})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    value = response.headers.get('Content-Range', '')
                    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', value)
                    if response.status != 206 or not match or int(match[1]) != read_bytes:
                        raise ValueError(f'不合法的范围响应：{response.status} {value}')
                    total_bytes = int(match[3])
                    chunk = response.read()
                    if len(chunk) != int(match[2])-read_bytes+1:
                        raise ValueError('范围下载长度不符')
                    final_host = response.url.split('/')[2]
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(attempt+1)
        raw_hash.update(chunk)
        read_bytes += len(chunk)
        pending += chunk
        while delimiter in pending and len(records) < count:
            raw_story, pending = pending.split(delimiter, 1)
            text = normalize(raw_story.decode('utf-8'))
            source_index += 1
            if not (300 <= len(text) <= 2400):
                reasons['outside_300_2400_characters'] += 1
                continue
            if any(c not in ALPHABET for c in text):
                reasons['outside_frozen_ascii'] += 1
                continue
            key = fingerprint(text)
            if key in seen:
                reasons['normalized_duplicate'] += 1
                continue
            seen.add(key)
            records.append(dict(id='story-'+digest(text)[:20], source_index=source_index, text=text, fingerprint=key))
        print(f'downloaded={read_bytes:,} bytes accepted={len(records):,}/{count}', flush=True)
        if total_bytes and read_bytes >= total_bytes and len(records) < count:
            raise ValueError(f'完整故事不足：{len(records)} / {count}')
    write_jsonl(path, records)
    meta = dict(dataset='roneneldan/TinyStories', revision=REVISION, source_file=source_url.split('?')[0].rsplit('/',1)[-1], source_url=source_url,
                selection='first eligible complete stories in official train file; not a uniform sample of the full corpus',
                official_validation_used=False, requested_stories=count, source_stories_scanned=source_index,
                downloaded_prefix_bytes=read_bytes, downloaded_prefix_sha256=raw_hash.hexdigest(),
                complete_source_file_downloaded=False, rejection_counts=dict(reasons), redirect_host=final_host,
                license='CDLA-Sharing-1.0', source_cache_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    write_json(path.with_suffix('.metadata.json'), meta)
    return meta


def story_splits(records, seed):
    groups = {}
    for record in records:
        groups.setdefault(fingerprint(record['text']), record)
    ordered = sorted(groups.values(), key=lambda r: r['id'])
    random.Random(seed).shuffle(ordered)
    a, b = int(len(ordered)*.9), int(len(ordered)*.95)
    return dict(train=ordered[:a], val=ordered[a:b], test=ordered[b:])


def simulate(kind, operations):
    state = []
    for op, value in operations:
        if op == 'add':
            state.append(value)
        elif op == 'remove' and state:
            state.pop(-1 if kind == 'stack' else 0)
        else:
            raise ValueError('非法操作序列')
    return state


def render_task(kind, operations):
    label = 'Stack' if kind == 'stack' else 'Queue'
    add, remove = ('push', 'pop') if kind == 'stack' else ('enqueue', 'dequeue')
    lines = [label+':'] + [f'{add} {value}' if op == 'add' else remove for op, value in operations]
    prompt = '\n'.join(lines)+'\nFinal state: '
    answer = '['+', '.join(simulate(kind, operations))+']'
    return dict(prompt=prompt, answer=answer, text=prompt+answer+'\n')


def make_tasks(seed=42):
    rng = random.Random(seed)
    splits = dict(train=[], val=[], test=[])
    groups = {}
    while len(groups) < 2775:
        operations, size = [], 0
        for _ in range(rng.randint(3, 10)):
            if size and rng.random() < .42:
                operations.append(('remove', None)); size -= 1
            else:
                operations.append(('add', rng.choice('abcdef'))); size += 1
        if not any(op == 'remove' for op, _ in operations):
            continue
        # 同一抽象序列的栈、队列两种形式也必须进入同一集合。
        key = digest(json.dumps(operations, separators=(',', ':')))
        groups[key] = dict(sequence_hash=key, operations=operations)
    candidates = list(groups.values())
    rng.shuffle(candidates)
    test = []
    for category, quota in ((0, 5), (1, 10), (2, 10)):
        matches = [r for r in candidates if min(len(simulate('stack', r['operations'])), 2) == category]
        test.extend(matches[:quota])
    if len(test) != 25:
        raise ValueError('无法满足测试分层')
    held = {r['sequence_hash'] for r in test}
    rest = [r for r in candidates if r['sequence_hash'] not in held]
    for split, rows in dict(train=rest[250:], val=rest[:250], test=test).items():
        for row in rows:
            for kind in ('stack', 'queue'):
                splits[split].append(dict(id=f'task-{kind}-'+row['sequence_hash'][:20], kind=kind,
                    operation_count=len(row['operations']), **row, **render_task(kind, row['operations'])))
    for rows in splits.values():
        rng.shuffle(rows)
    return splits


def prepare(root=ROOT, seed=42, story_count=20000, download=False):
    cache = root/'data/sources/tinystories/stories.jsonl'
    prepared = [root/f'data/prepared/stories/{split}.jsonl' for split in ('train', 'val', 'test')]
    if not download and not cache.exists() and all(p.exists() for p in prepared):
        # 克隆后的离线重建：集合记录保留 source_index，可恢复下载缓存原顺序。
        rows = sorted([r for p in prepared for r in read_jsonl(p)], key=lambda r: r['source_index'])
        write_jsonl(cache, rows)
        meta_path = cache.with_suffix('.metadata.json')
        if meta_path.exists():
            expected = json.loads(meta_path.read_text(encoding='utf-8'))['source_cache_sha256']
            if hashlib.sha256(cache.read_bytes()).hexdigest() != expected:
                raise ValueError('离线重建缓存与来源记录不一致')
    if download or not cache.exists():
        fetch_stories(cache, story_count)
    stories = read_jsonl(cache)
    if len(stories) != story_count:
        raise ValueError('缓存故事数量与请求不一致；使用 --download 重新获取')
    bundles = dict(stories=story_splits(stories, seed), stack_queue=make_tasks(seed))
    stats = dict(seed=seed, tokenizer='fixed ASCII char; one character = one token', datasets={})
    paths = []
    for name, splits in bundles.items():
        sets = {split: {fingerprint(r['text']) if name == 'stories' else r['sequence_hash'] for r in rows} for split, rows in splits.items()}
        overlap = {f'{a}/{b}': len(sets[a]&sets[b]) for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test'))}
        if any(overlap.values()):
            raise ValueError('跨集合重复')
        info = dict(cross_split_duplicates=overlap, splits={})
        for split, rows in splits.items():
            target = root/f'data/prepared/{name}/{split}.jsonl'
            write_jsonl(target, rows)
            paths.append(target)
            texts = [r['text'] for r in rows]
            info['splits'][split] = dict(documents=len(rows), characters=sum(map(len, texts)), tokens=sum(map(len, texts)),
                min_characters=min(map(len, texts)), max_characters=max(map(len, texts)), sha256=hashlib.sha256(target.read_bytes()).hexdigest())
            if name == 'stack_queue':
                info['splits'][split]['by_kind'] = dict(Counter(r['kind'] for r in rows))
                info['splits'][split]['operation_lengths'] = dict(Counter(r['operation_count'] for r in rows))
        stats['datasets'][name] = info
    for split, filename, n in (('val', 'development_prompts.json', 10), ('test', 'acceptance_prompts.json', 10)):
        prompts = []
        for r in bundles['stories'][split][:n]:
            first = re.split(r'(?<=[.!?])\s+', r['text'])[0]
            prompt = first if len(first) <= 160 else r['text'][:120].rsplit(' ', 1)[0]
            prompts.append(dict(id=r['id'], prompt=prompt))
        write_json(root/f'data/prepared/stories/{filename}', prompts)
    chars = sorted(set(ALPHABET))
    write_json(root/'data/prepared/tokenizer.json', dict(type='char', version=1, chars=chars))
    stats['vocab_size'] = len(chars)
    for dataset in bundles.values():
        for rows in dataset.values():
            if any(set(r['text'])-set(chars) for r in rows):
                raise ValueError('词表覆盖检查失败')
    stats['data_version'] = digest(json.dumps({str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}, sort_keys=True))
    write_json(root/'data/prepared/statistics.json', stats)
    table = ['# 数据统计（准备完成，不代表训练完成）', '', '| 数据 | 集合 | 独立篇数/序列数 | 字符数 | 字符 token 数 |', '|---|---|---:|---:|---:|']
    for name, info in stats['datasets'].items():
        for split, s in info['splits'].items():
            table.append(f'| {name} | {split} | {s["documents"]:,} | {s["characters"]:,} | {s["tokens"]:,} |')
    table += ['', '跨集合规范化完整故事重复数、操作序列重复数均为 0。字符表预先固定，不从验证或测试集学习。', '',
              '故事按完整篇去重后划分 90%/5%/5%；操作序列按完整抽象操作分组，栈/队列两种形式进入同一集合。测试集栈/队列各25条。', '',
              '近重复检测：规范化大小写、空白和标点后的完整文本哈希。未声称完成语义级近重复检测。', '',
              '长度、SHA256、操作长度分布、词表大小及数据版本见 statistics.json。']
    (root/'data/prepared/STATISTICS.md').write_text('\n'.join(table)+'\n', encoding='utf-8', newline='\n')
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--stories', type=int, default=20000)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    prepare(seed=args.seed, story_count=args.stories, download=args.download)
