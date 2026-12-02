"""按公开审阅ID重建派生gzip，或只核对现有文件；不执行自动语义判定。"""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
from .prepare_data import read_jsonl


def reviewed_bytes(rows,annotations,reject_decision):
    ids=[r['id'] for r in annotations]
    if len(ids)!=len(set(ids)):raise ValueError('审阅ID重复，决策不明确')
    rejected={r['id'] for r in annotations if r['decision']==reject_decision}
    kept=[r for r in rows if r['id'] not in rejected]
    if not kept:raise ValueError('审阅后训练数据为空')
    buffer=io.BytesIO()
    with gzip.GzipFile(filename='',fileobj=buffer,mode='wb',mtime=0) as stream:
        stream.write(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in kept).encode('utf-8'))
    return buffer.getvalue(),len(rows)-len(kept)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--annotations',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reject-decision',default='exclude_from_v2_training')
    parser.add_argument('--verify-existing',action='store_true')
    args=parser.parse_args()
    data=json.loads(args.annotations.read_text(encoding='utf-8'))
    payload,removed=reviewed_bytes(read_jsonl(args.input),data['annotations'],args.reject_decision)
    if args.verify_existing:
        if args.output.read_bytes()!=payload:raise ValueError('重建内容与现有派生文件不同')
    else:
        if args.output.exists():raise FileExistsError('不覆盖已有数据；可用verify-existing核对')
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_bytes(payload)
    print(json.dumps(dict(removed=removed,sha256=hashlib.sha256(payload).hexdigest(),
        verified_existing=args.verify_existing)))


if __name__=='__main__':main()
