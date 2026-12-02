"""预分配 KV Cache 的生成循环与三模式切换入口（A.md 第 3 项，A 新增）。

设计约定（与 C 的 generate.py 逐条对齐，不改 C 的文件）：
- Prefill：首轮输入整个 prompt（截断到 context_length），写入 P 个位置；
- Decode：后续仅输入刚生成的 1 个 token，写入 1 个位置；
- 窗口满：cache.length 达到 context_length 时 reset() 并用最后 limit 个 token
  重新 prefill（位置重新编号，与动态版「重建而非裁剪」的理由相同）；
- 切换新请求：每次调用先 reset()，同形状缓冲区直接复用。

run_generate(mode=...) 是 A 自带的三模式薄入口：
    none      → C 的 generate(use_kv_cache=False)
    dynamic   → C 的 generate(use_kv_cache=True)   （动态拼接，仓库基线）
    prealloc  → 本文件的 generate_prealloc         （预分配）
"""

import torch

from .generate import get_context_length, evaluating
from .generate import generate as baseline_generate
from .sampling import sample_next_token, validate_sampling
from .kv_cache_prealloc import PreAllocatedKVCache


def build_cache(model, input_ids: torch.Tensor) -> PreAllocatedKVCache:
    """从模型结构推断缓冲区形状，构造一次性分配的预分配缓存。"""
    block = model.blocks[0]
    attn = block.attention
    param = next(model.parameters())
    return PreAllocatedKVCache(
        batch_size=input_ids.size(0),
        n_layer=len(model.blocks),
        n_head=attn.n_head,
        head_dim=attn.head_dim,
        context_length=get_context_length(model),
        device=input_ids.device,
        dtype=param.dtype,
    )


def generate_prealloc(model, input_ids: torch.Tensor, max_new_tokens: int = 100,
                      temperature: float = 1.0, top_k: int | None = None,
                      *, context_length: int | None = None,
                      strategy: str = "greedy", cache=None) -> torch.Tensor:
    """预分配缓存版自回归生成，返回完整 prompt + 新 token。

    与 C 的 generate 语义一致：未约定 EOS/PAD，固定生成指定数量。
    cache 可由外部传入并复用；每次调用开头都会 reset（切换新请求零泄漏）。
    """
    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2 or min(input_ids.shape) < 1:
        raise ValueError("input_ids 必须是非空 [B,T] Tensor")
    if input_ids.dtype != torch.long:
        raise TypeError("input_ids 请使用 torch.long")
    if (input_ids < 0).any():
        raise ValueError("token ID 不可为负数")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens 必须为非负整数")
    validate_sampling(temperature, top_k, strategy)
    if max_new_tokens == 0:
        return input_ids.clone()

    limit = get_context_length(model, context_length)
    if cache is None:
        cache = build_cache(model, input_ids)
    else:
        cache.reset()

    idx = input_ids
    with evaluating(model):
        for _ in range(max_new_tokens):
            if 0 < cache.length < limit:
                # 逐 token 解码：只喂刚生成的最后一个 token，写入 1 个位置。
                idx_cond = idx[:, -1:]
                expected_length = cache.length + 1
            else:
                # 首轮 prefill 或窗口满重建：位置从 0 重新编号。
                idx_cond = idx[:, -limit:]
                cache.reset()
                expected_length = idx_cond.size(1)

            logits, _ = model(idx_cond, cache=cache)

            if not isinstance(logits, torch.Tensor) or logits.ndim != 3 \
                    or logits.shape[:2] != idx_cond.shape:
                raise ValueError("logits 需要是 [B,T,V]，T 等于本轮输入长度")
            if cache.length != expected_length:
                raise ValueError("预分配缓存长度与预期不符")

            # 位置 t 的输出预测 t+1，只取最后位置：[B,T,V] -> [B,V]。
            next_token = sample_next_token(
                logits[:, -1, :], temperature, top_k, strategy
            )
            idx = torch.cat((idx, next_token), dim=1)
    return idx


def run_generate(mode: str, model, input_ids: torch.Tensor,
                 max_new_tokens: int = 100, temperature: float = 1.0,
                 top_k: int | None = None, *, context_length: int | None = None,
                 strategy: str = "greedy", cache=None) -> torch.Tensor:
    """三模式切换入口（A 自带，不修改 C 的 generate.py）。

    mode ∈ {"none", "dynamic", "prealloc"}。
    三种模式共用同一套采样参数与窗口语义，仅缓存实现不同。
    """
    kwargs = dict(
        temperature=temperature, top_k=top_k,
        context_length=context_length, strategy=strategy,
    )
    if mode == "none":
        return baseline_generate(model, input_ids, max_new_tokens,
                                 use_kv_cache=False, **kwargs)
    if mode == "dynamic":
        return baseline_generate(model, input_ids, max_new_tokens,
                                 use_kv_cache=True, **kwargs)
    if mode == "prealloc":
        return generate_prealloc(model, input_ids, max_new_tokens,
                                 cache=cache, **kwargs)
    raise ValueError("mode 必须是 'none' / 'dynamic' / 'prealloc'")


__all__ = ["build_cache", "generate_prealloc", "run_generate"]
