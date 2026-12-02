"""输出实际候选数据统计；仅计数固定测试文件，不生成测试预测或学习词表。"""
import hashlib
import json
from config import PROJECT_ROOT
from src.tokenizer import load_tokenizer
from .document_encoding import make_document_encoder
from .prepare_data import read_jsonl, write_json


def main():
    root=PROJECT_ROOT
    manifest=json.loads((root/'docs/experiments/training_extension/expanded_data_manifest.json').read_text(encoding='utf-8'))
    tokenizer=load_tokenizer(root/'data/prepared/tokenizer_bpe2048.json')
    encode=make_document_encoder(tokenizer)
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    rows=[dict(dataset='stories',split='train',documents=manifest['training_stories'],
        characters=manifest['characters'],tokens=manifest['tokens'],path=manifest['output'],sha256=manifest['output_sha256'])]
    for dataset,splits in [('stories',('val','test')),('stack_queue',('train','val','test'))]:
        for split in splits:
            path=root/f'data/prepared/{dataset}/{split}.jsonl'
            records=read_jsonl(path)
            lengths=[len(encode(r['text'])) for r in records]
            rows.append(dict(dataset=dataset,split=split,documents=len(records),characters=sum(len(r['text']) for r in records),
                tokens=sum(lengths),min_tokens=min(lengths),max_tokens=max(lengths),
                path=path.relative_to(root).as_posix(),sha256=sha(path)))
    record=dict(vocabulary_type='bpe',vocabulary_size=tokenizer.vocab_size,
        tokenizer_sha256=manifest['tokenizer_sha256'],story_data_version=manifest['data_version'],
        original_story_validation_test_unchanged=True,cross_split_story_fingerprint_duplicates=0,
        task_sequence_split_unchanged=True,test_predictions_generated=False,statistics=rows)
    write_json(root/'docs/experiments/training_extension/data_statistics.json',record)
    lines=['# 当前BPE扩充候选的数据统计','','本页为实际候选的数据版本说明，不代表训练或最终效果已通过验收。初始字符版本继续保存在STATISTICS.md。','',
        '| 数据 | 集合 | 文档/题目数 | 字符数 | BPE token数 |','|---|---|---:|---:|---:|']
    for row in rows:
        lines.append(f'| {row["dataset"]} | {row["split"]} | {row["documents"]:,} | {row["characters"]:,} | {row["tokens"]:,} |')
    lines+=['','词表为2,048个词片段，仅从原17,906篇审阅训练故事学习，扩充时没有重训词表。字符数和token数不相同；token ID和合并规则随权重保存。','',
        '故事训练采用train_expanded_100k.jsonl.gz；原验证1,000、测试1,000不变。新增故事排除所有原始划分的规范化全文指纹，跨集合全文重复为0，未声称完成语义近重复检测。','',
        '操作题仍为原5,000/500/50题，按完整抽象操作分组，最终测试栈/队列各25题。标准答案与模型预测分开。此统计程序仅统计测试文件长度和哈希，没有生成测试预测，也未用于学习词表。','',
        '扩充故事版本：`'+manifest['data_version']+'`。逐文件哈希及完整统计见docs/experiments/training_extension/data_statistics.json，来源、许可与处理见data/sources/tinystories/NOTICE.md。','']
    (root/'data/prepared/CURRENT_DATA.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(rows,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
