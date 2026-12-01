"""B 的操作题评测：模拟器提供标准答案，预测仅来自模型；默认使用验证集。"""
import argparse
import json
import re
from pathlib import Path
import torch
from config import PROJECT_ROOT
from src.inference.generate import generate
from .checkpoint import load_checkpoint
from .prepare_data import read_jsonl, simulate, write_json
from .trainer import file_hash


def parse_answer(text):
    match = re.match(r'\s*(\[(?:[a-f](?:,\s*[a-f])*)?\])', text)
    if match is None:
        return None
    inside = match[1][1:-1]
    return [] if not inside else [x.strip() for x in inside.split(',')]


def score_checkpoint(checkpoint, rows, device='cpu', max_new_tokens=32):
    model, tokenizer, _ = load_checkpoint(checkpoint, device)
    predictions = []
    for row in rows:
        gold = simulate(row['kind'], row['operations'])
        if row['answer'] != '['+', '.join(gold)+']':
            raise ValueError('数据标签与模拟器不一致')
        ids = torch.tensor([tokenizer.encode(row['prompt'])], dtype=torch.long, device=device)
        if ids.size(1)+max_new_tokens > model.context_length:
            raise ValueError('题目加输出预算超过上下文；禁止静默丢弃早期操作')
        output = generate(model, ids, max_new_tokens, strategy='greedy')
        text = tokenizer.decode(output[0, ids.size(1):].tolist())
        parsed = parse_answer(text)
        predictions.append(dict(id=row['id'], kind=row['kind'], prompt=row['prompt'], expected=row['answer'],
                                generated=text, parsed=parsed, correct=parsed == gold))
    metrics = {}
    for name in ('stack', 'queue', 'total'):
        chosen = [r for r in predictions if name == 'total' or r['kind'] == name]
        right = sum(r['correct'] for r in chosen)
        metrics[name] = dict(correct=right, total=len(chosen), accuracy=right/len(chosen) if chosen else None)
    return dict(checkpoint=str(checkpoint), sha256=file_hash(checkpoint), metrics=metrics, predictions=predictions)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pretrain', type=Path, required=True)
    p.add_argument('--finetune', type=Path, required=True)
    p.add_argument('--split', choices=('val', 'test'), default='val')
    p.add_argument('--data', type=Path, help='显式指定已冻结的独立题目文件；默认仍使用原split路径')
    p.add_argument('--device', default='cpu')
    p.add_argument('--max-new-tokens', type=int, default=32)
    p.add_argument('--output', type=Path, default=PROJECT_ROOT/'outputs/finetune/task_comparison.json')
    args = p.parse_args()
    if args.max_new_tokens < 1:
        p.error('max-new-tokens 必须大于零')
    path = args.data or PROJECT_ROOT/f'data/prepared/stack_queue/{args.split}.jsonl'
    rows = read_jsonl(path)
    # 加载第二个模型之前释放第一个模型；两者使用相同题目和解码设置。
    results = {name: score_checkpoint(ckpt, rows, args.device, args.max_new_tokens)
               for name, ckpt in (('pretrain', args.pretrain), ('finetune', args.finetune))}
    write_json(args.output, dict(split=args.split, data_path=str(path), data_sha256=file_hash(path),
               settings=dict(strategy='greedy', max_new_tokens=args.max_new_tokens, use_kv_cache=False), **results))
    print(json.dumps({name: result['metrics'] for name, result in results.items()}, indent=2))


if __name__ == '__main__':
    main()
