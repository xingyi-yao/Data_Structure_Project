"""复现 A.md 第一项的两项验证。

1) 手写 CausalSelfAttention 与同权重 PyTorch SDPA 的最大绝对误差；
2) 修改输入后半段后，前半段输出的最大变化（因果性）。

兼容说明：仓库版 attention.py 自带 SDPAAttention，脚本直接使用；
若在缺少该类的旧版上运行，会自动定义一个等价回退类
（参数名相同、同样调用 F.scaled_dot_product_attention），因此 Python 3.9 也能复现。
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model.attention import CausalSelfAttention

try:
    from src.model.attention import SDPAAttention
except ImportError:

    class SDPAAttention(CausalSelfAttention):
        """仓库版缺失时的等价回退：复用 Q/K/V/proj 参数名，改用 SDPA 计算。"""

        def forward(self, x, past_kv=None, use_cache=False):
            B, T, D = x.shape
            q, k, v = [
                layer(x).reshape(B, T, self.n_head, self.head_dim).transpose(1, 2)
                for layer in (self.query, self.key, self.value)
            ]
            out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=0.0, is_causal=True
            )
            return self.proj(out.transpose(1, 2).contiguous().view(B, T, D))


def main():
    torch.manual_seed(42)

    kwargs = dict(n_embd=64, context_length=16, dropout=0.0, n_head=4)
    manual = CausalSelfAttention(**kwargs).eval()
    sdpa = SDPAAttention(**kwargs).eval()
    sdpa.load_state_dict(manual.state_dict(), strict=True)

    x = torch.randn(2, 16, 64)
    with torch.inference_mode():
        y_manual = manual(x)
        y_sdpa = sdpa(x)
        max_abs_error = (y_manual - y_sdpa).abs().max().item()

        altered = x.clone()
        altered[:, 8:] = torch.randn_like(altered[:, 8:])
        y_altered = manual(altered)
        prefix_max_change = (y_manual[:, :8] - y_altered[:, :8]).abs().max().item()

        B, T, D = x.shape
        H, dh = manual.n_head, manual.head_dim
        q_shape = tuple(manual.query(x).reshape(B, T, H, dh).transpose(1, 2).shape)
        scores_shape = tuple(torch.matmul(
            manual.query(x).reshape(B, T, H, dh).transpose(1, 2),
            manual.key(x).reshape(B, T, H, dh).transpose(1, 2).transpose(-2, -1),
        ).shape)

    result = {
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "device": "cpu",
            "dtype": "float32",
            "seed": 42,
        },
        "input": {"shape": [B, T, D], "n_head": H, "head_dim": dh, "dropout": 0.0},
        "shapes": {
            "x": [B, T, D],
            "q_k_v_after_split": list(q_shape),
            "attention_scores": list(scores_shape),
            "output_after_merge": [B, T, D],
        },
        "test_1_sdpa": {
            "metric": "max_abs_error(manual, sdpa)",
            "value": max_abs_error,
            "pass": max_abs_error < 1e-5,
        },
        "test_2_causality": {
            "metric": "max_abs_change(y[:, :8]) after altering x[:, 8:]",
            "value": prefix_max_change,
            "pass": prefix_max_change == 0.0,
        },
    }

    out = ROOT / "outputs" / "diagnostics" / "attention_verification.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("输入 [B,T,D]:", [B, T, D], "头数:", H, "每头维度:", dh)
    print("拆头后 Q/K/V:", q_shape, " 注意力分数:", scores_shape)
    print("测试1 手写 vs SDPA 最大绝对误差:", max_abs_error)
    print("测试2 前半段输出最大变化:", prefix_max_change)
    print("结果已写入:", out)

    assert result["test_1_sdpa"]["pass"]
    assert result["test_2_causality"]["pass"]


if __name__ == "__main__":
    main()
