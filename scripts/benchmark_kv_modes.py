"""三模式 KV Cache 基准：每步复制数据量 + Greedy 一致性 + 耗时。

运行（仓库根目录，Python 3.11 + PyTorch）：
    python scripts/benchmark_kv_modes.py

口径说明
--------
- 预分配版「本步复制量」= cache.last_step_nbytes，即本步原位写入的新 K/V 字节数。
- 动态拼接版「本步复制量」= 该步 torch.cat 产出的完整新张量字节数
  （cache_nbytes(present_kv)）；首轮 past=None 时 append_layer_kv 直接返回
  新算的 K/V、不发生 cat，记为 0。cat 会复制「旧数据 + 新数据」全部位置，
  因此随缓存长度线性增长。
- none 模式每步全量重算，不做缓存复制，其开销不计入「复制量」对比。
"""

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model.gpt import GPT
from src.inference.kv_cache import cache_nbytes
from src.inference.generate_prealloc import build_cache, run_generate
from src.inference.kv_cache_prealloc import PreAllocatedKVCache
from src.inference.sampling import sample_next_token

CONFIG = dict(vocab_size=30, context_length=128, n_embd=64,
              n_layer=2, n_head=4, dropout=0.0)


def make_model(seed=42):
    torch.manual_seed(seed)
    return GPT(**CONFIG).eval()


def measure_prealloc(model, prompt, n_new):
    """手动复刻生成循环，逐步记录预分配版复制量。"""
    cache = build_cache(model, prompt)
    idx = prompt
    rows = []
    with torch.inference_mode():
        for step in range(n_new):
            if 0 < cache.length < model.context_length:
                idx_cond = idx[:, -1:]
                phase = "decode"
            else:
                idx_cond = idx[:, -model.context_length:]
                cache.reset()
                phase = "prefill_or_rebuild"
            logits, _ = model(idx_cond, cache=cache)
            next_token = sample_next_token(logits[:, -1, :], strategy="greedy")
            idx = torch.cat((idx, next_token), dim=1)
            rows.append(dict(step=step, phase=phase, cache_len=cache.length,
                             copied_bytes=cache.last_step_nbytes))
    return idx, rows, cache


def measure_dynamic(model, prompt, n_new):
    """手动复刻生成循环，逐步记录动态拼接版 cat 复制量。"""
    idx = prompt
    present = None
    rows = []
    with torch.inference_mode():
        for step in range(n_new):
            if present is not None and validate_len(present) < model.context_length:
                idx_cond = idx[:, -1:]
                previous = present
                phase = "decode"
            else:
                idx_cond = idx[:, -model.context_length:]
                previous = None
                phase = "prefill_or_rebuild"
            logits, present = model(idx_cond, past_kv=previous, use_cache=True)
            copied = 0 if previous is None else cache_nbytes(present)
            next_token = sample_next_token(logits[:, -1, :], strategy="greedy")
            idx = torch.cat((idx, next_token), dim=1)
            rows.append(dict(step=step, phase=phase,
                             cache_len=present[0][0].size(-2),
                             copied_bytes=copied))
    return idx, rows


def validate_len(present):
    return present[0][0].size(-2)


def timed(model, mode, prompt, n_new, repeats=3):
    # 预热
    run_generate(mode, model, prompt, 2, strategy="greedy")
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = run_generate(mode, model, prompt, n_new, strategy="greedy")
        ts.append(time.perf_counter() - t0)
    return min(ts), out


def main():
    torch.set_num_threads(1)
    model = make_model()
    torch.manual_seed(2024)
    prompt = torch.randint(0, CONFIG["vocab_size"], (1, 100))
    n_new = 27                      # 100 + 27 = 127 < 128，不触发重建，曲线干净

    # 1) 逐步复制量
    pre_out, pre_rows, cache = measure_prealloc(model, prompt, n_new)
    dyn_out, dyn_rows = measure_dynamic(model, prompt, n_new)

    print("=" * 78)
    print(f"配置: {CONFIG}  |  prompt=100, 生成 {n_new} 步, 最长缓存 127")
    print("=" * 78)
    print(f"{'步':>3} {'阶段':<18} {'缓存长':>6} {'预分配复制(B)':>14} {'动态cat复制(B)':>16} {'倍数':>8}")
    print("-" * 78)
    for p, d in zip(pre_rows, dyn_rows):
        ratio = d["copied_bytes"] / p["copied_bytes"] if p["copied_bytes"] else 0
        print(f"{p['step']:>3} {p['phase']:<18} {p['cache_len']:>6} "
              f"{p['copied_bytes']:>14,} {d['copied_bytes']:>16,} {ratio:>8.1f}x")

    pre_decode = [r["copied_bytes"] for r in pre_rows if r["phase"] == "decode"]
    dyn_decode = [r["copied_bytes"] for r in dyn_rows if r["phase"] == "decode"]
    print("-" * 78)
    print(f"预分配解码每步复制: 恒定 {pre_decode[0]:,} B ({pre_decode[0]/1024:.0f} KB)")
    print(f"动态解码每步复制  : {dyn_decode[0]:,} B → {dyn_decode[-1]:,} B（线性增长）")
    print(f"末步倍数          : {dyn_decode[-1]/pre_decode[0]:.1f}x")
    print(f"全程缓冲区分配次数: {cache.allocation_count}（预分配），动态版每步 1 次 cat")
    print(f"Greedy 输出一致    : {torch.equal(pre_out, dyn_out)}")

    # 2) 三模式完整生成一致性 + 耗时
    print()
    print("=" * 78)
    print("三模式 Greedy 一致性与耗时（同权重，repeats=3 取最快）")
    print("=" * 78)
    timing = {}
    outputs = {}
    for mode in ("none", "dynamic", "prealloc"):
        elapsed, out = timed(model, mode, prompt, n_new)
        timing[mode] = elapsed
        outputs[mode] = out
        print(f"  {mode:9s}: {elapsed*1000:8.2f} ms  ({n_new/elapsed:8.1f} tok/s)")
    print(f"  none==dynamic: {torch.equal(outputs['none'], outputs['dynamic'])}  "
          f"dynamic==prealloc: {torch.equal(outputs['dynamic'], outputs['prealloc'])}")

    # 3) 窗口满场景的复制量（含重建）
    torch.manual_seed(99)
    p2 = torch.randint(0, CONFIG["vocab_size"], (1, 120))
    _, pre2, c2 = measure_prealloc(model, p2, 20)
    _, dyn2 = measure_dynamic(model, p2, 20)
    rebuilds = sum(1 for r in pre2 if r["phase"] == "prefill_or_rebuild")
    print()
    print(f"窗口满场景 (prompt=120, 生成20步): 预分配 reset 次数={c2.reset_count}, "
          f"重建步数={rebuilds}, 全程分配次数={c2.allocation_count}")

    result = dict(
        config=CONFIG,
        scenario=dict(prompt_len=100, new_tokens=n_new, max_cache_len=127),
        per_step=dict(prealloc=pre_rows, dynamic=dyn_rows),
        summary=dict(
            prealloc_decode_bytes_per_step=pre_decode[0],
            dynamic_decode_bytes_first=dyn_decode[0],
            dynamic_decode_bytes_last=dyn_decode[-1],
            final_ratio=dyn_decode[-1] / pre_decode[0],
            prealloc_allocations=cache.allocation_count,
            greedy_equal=torch.equal(pre_out, dyn_out),
        ),
        timing_seconds=timing,
        greedy_equal_all_modes=dict(
            none_eq_dynamic=torch.equal(outputs["none"], outputs["dynamic"]),
            dynamic_eq_prealloc=torch.equal(outputs["dynamic"], outputs["prealloc"]),
        ),
        window_full=dict(prompt_len=120, new_tokens=20,
                         prealloc_reset_count=c2.reset_count,
                         rebuild_steps=rebuilds,
                         allocations=c2.allocation_count),
    )

    out_path = ROOT / "outputs" / "diagnostics" / "kv_cache_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入 {out_path}")


if __name__ == "__main__":
    main()
