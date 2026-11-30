"""B 的故事前后对比导出；使用 C 的原生成接口，不修改其代码。"""
import argparse
import json
from pathlib import Path
from .checkpoint import load_checkpoint
from .trainer import record_samples


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--prompts', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--sample-tokens', type=int, default=160)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    if args.sample_tokens < 1:
        p.error('sample-tokens 必须大于零')
    model, tokenizer, state = load_checkpoint(args.checkpoint, args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    record_samples(model, tokenizer, args, state['training_step'], 'comparison')
    print(json.dumps(dict(output=str(args.output_dir/'samples_comparison.json'), stage=state.get('stage'))))


if __name__ == '__main__':
    main()
