"""固定验证题子集用于开发；最终50题不参与参数选择。"""
import argparse
import random
import torch
from config import PROJECT_ROOT
from .prepare_data import read_jsonl, write_json
from .evaluate_tasks import score_checkpoint
from .trainer import file_hash


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--count',type=int,default=64)
    args=parser.parse_args()
    if args.count < 2 or args.count % 2:
        parser.error('count应为正偶数')
    torch.set_num_threads(2)
    path=PROJECT_ROOT/'data/prepared/stack_queue/val.jsonl'
    rows=read_jsonl(path)
    chosen=[]
    rng=random.Random(20261201)
    for kind in ('stack','queue'):
        chosen.extend(rng.sample([r for r in rows if r['kind']==kind],args.count//2))
    result=score_checkpoint(args.checkpoint,chosen,args.device,32)
    result.update(split='validation_subset',device=args.device,data_sha256=file_hash(path),selection_seed=20261201,
        selection_ids=[r['id'] for r in chosen],final_test_used=False,
        settings=dict(strategy='greedy',max_new_tokens=32,use_kv_cache=False))
    write_json(__import__('pathlib').Path(args.output),result)
    print(result['metrics'])


if __name__ == '__main__':
    main()
