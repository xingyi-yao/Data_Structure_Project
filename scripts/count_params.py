"""统计最终模型的参数量：实例化 GPT 并按模块分组计数。

复现命令（仓库根目录，Python 3.11 + PyTorch）：
    python scripts/count_params.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402

from src.model.gpt import GPT  # noqa: E402

# 最终模型配置（与仓库 config.ModelConfig 一致，vocab_size 来自语料实测）
CONFIG = dict(vocab_size=30, context_length=128, n_embd=64, n_layer=2, n_head=4)


def main():
    torch.manual_seed(42)
    model = GPT(**CONFIG)

    groups = defaultdict(int)
    total = 0
    for name, p in model.named_parameters():
        top = name.split(".")[0]
        if top == "blocks":
            top = f"blocks[{name.split('.')[1]}]"  # 每个 Block 单独一组
        groups[top] += p.numel()
        total += p.numel()

    # Block 内部细分（用第一个 Block 代表，结构相同）
    block_detail = defaultdict(int)
    for name, p in model.blocks[0].named_parameters():
        if name.startswith("attention."):
            key = "attention." + name.split(".")[1]
        elif name.startswith("feedforward.net."):
            key = "feedforward." + name.split(".")[1]
        else:
            key = name
        block_detail[key] += p.numel()

    print("=" * 56)
    print(f"模型配置: {CONFIG}")
    print("=" * 56)
    print(f"{'模块':<24}{'参数量':>12}")
    print("-" * 56)
    for name in sorted(groups, key=lambda k: (k.startswith("blocks"), k)):
        print(f"{name:<24}{groups[name]:>12,}")
    print("-" * 56)
    print(f"{'总计':<24}{total:>12,}")
    print()
    print(f"单个 Block 内部（{sum(block_detail.values()):,} 参数）:")
    for key in sorted(block_detail):
        print(f"  {key:<28}{block_detail[key]:>10,}")
    print()
    print(f"Block 数 n_layer={CONFIG['n_layer']}, "
          f"每 Block {sum(block_detail.values()):,} × {CONFIG['n_layer']} "
          f"= {sum(block_detail.values()) * CONFIG['n_layer']:,}")

    out = {
        "config": CONFIG,
        "total_params": total,
        "per_module": dict(groups),
        "per_block_detail": dict(block_detail),
    }
    out_path = PROJECT_ROOT / "outputs" / "diagnostics" / "model_params.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {out_path}")


if __name__ == "__main__":
    main()
