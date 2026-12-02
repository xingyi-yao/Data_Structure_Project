"""生成可审计的训练集结尾筛查版本，不覆盖原始划分或读取测试集。"""
import hashlib
import re
from config import PROJECT_ROOT
from .prepare_data import read_jsonl, write_json, write_jsonl


def acceptable_ending(text):
    return text.rstrip()[-1] in '.!?"\'' or re.search(r'\bthe\s+end\s*$', text, flags=re.I) is not None


def main():
    directory = PROJECT_ROOT/'data/prepared/stories'
    source = directory/'train.jsonl'
    rows = read_jsonl(source)
    kept, decisions = [], []
    for row in rows:
        acceptable = acceptable_ending(row['text'])
        if acceptable:
            kept.append(row)
        if row['text'][-1] not in '.!?"\'':
            decisions.append(dict(id=row['id'], tail=row['text'][-200:],
                decision='retain_explicit_the_end' if acceptable else 'exclude_from_reviewed_training',
                reason='显式The End结尾可接受' if acceptable else '缺少常用终止标点或The End；按保守规则排除，未断言全部都是截断'))
    target = directory/'train_reviewed.jsonl'
    write_jsonl(target, kept)
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = dict(original_documents=len(rows), reviewed_documents=len(kept), excluded_documents=len(rows)-len(kept),
        candidate_count=len(decisions), explicit_the_end_retained=sum(d['decision']=='retain_explicit_the_end' for d in decisions),
        source=source.relative_to(PROJECT_ROOT).as_posix(), source_sha256=sha(source),
        output=target.relative_to(PROJECT_ROOT).as_posix(), output_sha256=sha(target),
        policy='Terminal .!? or quote, or explicit case-insensitive The End; conservative structural policy, not semantic certification',
        original_splits_unchanged=True, validation_and_test_unchanged=True, no_generated_replacements=True)
    fingerprints = {row['fingerprint'] for row in kept}
    split_info = {}
    for name in ('val', 'test'):
        # 仅核查既有划分的全文指纹和文件哈希，不读取提示或生成评测结果。
        records = read_jsonl(directory/f'{name}.jsonl')
        overlap = len(fingerprints & {row['fingerprint'] for row in records})
        assert overlap == 0
        split_info[name] = dict(documents=len(records), sha256=sha(directory/f'{name}.jsonl'), overlap_with_reviewed_train=overlap)
    manifest.update(reviewed_characters=sum(len(r['text']) for r in kept),
        tokenizer_sha256=sha(directory.parent/'tokenizer.json'), splits=split_info)
    manifest['reviewed_version_sha256'] = hashlib.sha256((sha(target)+''.join(split_info[n]['sha256'] for n in ('val','test'))+manifest['tokenizer_sha256']).encode()).hexdigest()
    evidence = PROJECT_ROOT/'docs/experiments/training_extension'
    write_jsonl(evidence/'ending_decisions.jsonl', decisions)
    write_json(evidence/'reviewed_data_manifest.json', manifest)
    print(manifest)


if __name__ == '__main__':
    main()
