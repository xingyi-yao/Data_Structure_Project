"""固定开发提示的长续写记录；原样输出，不自动将loss或词法规则当作故事评分。"""
import argparse
import json
import time
import torch
from config import PROJECT_ROOT
from src.inference.generate import generate
from .checkpoint import load_checkpoint
from .trainer import file_hash
from .prepare_data import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--tokens', type=int, default=384)
    parser.add_argument('--temperature', type=float, default=.7)
    parser.add_argument('--top-k', type=int, default=20)
    parser.add_argument('--prompts',default=str(PROJECT_ROOT/'data/prepared/stories/development_prompts.json'))
    parser.add_argument('--split',choices=('development','test'),default='development')
    args = parser.parse_args()
    torch.set_num_threads(2)
    prompts = __import__('pathlib').Path(args.prompts)
    model, tokenizer, state = load_checkpoint(args.checkpoint,args.device)
    rows = json.loads(prompts.read_text(encoding='utf-8'))
    results = []
    start = time.perf_counter()
    for row in rows:
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        ids = torch.tensor([tokenizer.encode(row['prompt'])],dtype=torch.long,device=args.device)
        output = generate(model,ids,args.tokens,args.temperature,args.top_k,True,strategy='sample')
        results.append(dict(**row,continuation=tokenizer.decode(output[0,ids.size(1):].tolist())))
    output = __import__('pathlib').Path(args.output)
    record = dict(checkpoint=str(args.checkpoint),sha256=file_hash(args.checkpoint),model=dict(model.config),
        stage=state['stage'],step=state['training_step'],prompts_sha256=file_hash(prompts),
        split=args.split,final_test_used=args.split=='test',device=args.device,settings=dict(seed=42,temperature=args.temperature,
        top_k=args.top_k,max_new_tokens=args.tokens,use_kv_cache=True),
        wall_seconds=time.perf_counter()-start,samples=results,
        note='raw outputs; manual review required; no seed/prompt selection')
    write_json(output,record)
    lines=['# 固定提示续写原文','',f'集合：{args.split}。这是模型原始输出记录，评分需另行填写；全部提示按原顺序保留。JSON保留逐字符输出，Markdown仅清除行末空格便于排版。','']
    for i,row in enumerate(results,1):
        formatted='\n'.join(line.rstrip() for line in row['continuation'].split('\n'))
        lines += [f'## {i}. {row["id"]}','','提示：'+row['prompt'],'','```text',formatted,'```','']
    output.with_suffix('.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(dict(output=str(output),samples=len(results),step=state['training_step'])))


if __name__ == '__main__':
    main()
