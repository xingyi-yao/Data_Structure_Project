"""预分配 KV Cache 验证用例（A.md 第 3 项）。

运行（仓库根目录，Python 3.11 + PyTorch）：
    python -m unittest tests.test_kv_cache_prealloc -v

A.md 要求的四类场景 + 三项判据：
1. 首轮 prefill：有/无缓存 logits 一致
2. 逐 token 解码：预分配 vs 动态拼接 logits 数值对齐
3. 窗口满：行为与动态版一致
4. 切换新请求：reset 后零泄漏
5. Greedy 三模式逐 token 一致（主判据，不允许翻转）
6. 每步复制数据量（实测计数器）
7. 边界与校验
"""

import json
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model.gpt import GPT
from src.inference.kv_cache import cache_nbytes, validate_cache
from src.inference.kv_cache_prealloc import PreAllocatedKVCache
from src.inference.generate_prealloc import build_cache, run_generate


def make_model(seed=7, context_length=16):
    torch.manual_seed(seed)
    return GPT(vocab_size=30, context_length=context_length, n_embd=64,
               n_layer=2, n_head=4, dropout=0.0).eval()


class TestPrefillAndDecode(unittest.TestCase):
    """用例 1、2：数值正确性。"""

    def test_1_prefill_logits_close_and_greedy_identical(self):
        """FP32 logits容差一致；每个位置的Greedy token仍须完全相同。"""
        m = make_model()
        idx = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
        cache = build_cache(m, idx)
        with torch.inference_mode():
            plain = m(idx)[0]
            dynamic, present = m(idx, use_cache=True)
            prealloc, _ = m(idx, cache=cache)
        # 容差只用于FP32数值舍入，不容许生成判据放宽或掩盖NaN。
        torch.testing.assert_close(dynamic, plain, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(prealloc, plain, atol=1e-6, rtol=1e-5)
        self.assertTrue(torch.equal(dynamic.argmax(-1), plain.argmax(-1)))
        self.assertTrue(torch.equal(prealloc.argmax(-1), plain.argmax(-1)))
        self.assertEqual(cache.length, 5)
        self.assertEqual(validate_cache(present, expected_length=5), 5)

    def test_2_decode_logits_match_dynamic(self):
        """逐 token 解码：预分配与动态拼接每步 logits 最大绝对误差 ≤ 1e-6。"""
        m = make_model()
        idx = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
        cache = build_cache(m, idx)
        worst = 0.0
        with torch.inference_mode():
            _, present = m(idx, use_cache=True)
            m(idx, cache=cache)
            # 用固定 token 序列逐步推进，比较每一步完整 logits。
            for t in range(6):
                nxt = torch.tensor([[11 + t], [20 - t]])
                dyn_logits, present = m(nxt, past_kv=present, use_cache=True)
                pre_logits, _ = m(nxt, cache=cache)
                worst = max(worst, (dyn_logits - pre_logits).abs().max().item())
                self.assertEqual(cache.length, 6 + t)
        self.assertLessEqual(worst, 1e-6)
        # 顺带记录数值，供结果文档引用。
        self._worst = worst

    def test_2b_dynamic_cache_equals_sliding_window(self):
        """动态版缓存解码与无缓存全量重算逐步对齐（缓存语义基线）。"""
        m = make_model()
        idx = torch.tensor([[1, 2, 3, 4, 5]])
        with torch.inference_mode():
            _, present = m(idx, use_cache=True)
            for t in range(5):
                nxt = torch.tensor([[11 + t]])
                dyn_logits, present = m(nxt, past_kv=present, use_cache=True)
                # 全量重算：把已生成序列整体喂入（无缓存）。
                seq = torch.cat((idx, torch.tensor([[11 + i for i in range(t + 1)]])), dim=1)
                full_logits = m(seq)[0][:, -1:, :]
                self.assertLessEqual((dyn_logits - full_logits).abs().max().item(), 1e-5)


class TestWindowAndReuse(unittest.TestCase):
    """用例 3、4：窗口满重建与切换新请求。"""

    def test_3_window_full_rebuild(self):
        """窗口满后：三模式 Greedy 输出仍逐 token 一致。"""
        m = make_model(context_length=16)
        torch.manual_seed(3)
        prompt = torch.randint(0, 30, (2, 14))
        outs = {mode: run_generate(mode, m, prompt, 12, strategy="greedy")
                for mode in ("none", "dynamic", "prealloc")}
        self.assertTrue(torch.equal(outs["none"], outs["dynamic"]))
        self.assertTrue(torch.equal(outs["dynamic"], outs["prealloc"]))
        self.assertEqual(outs["prealloc"].shape[1], 26)

    def test_3b_prealloc_reset_on_window_full(self):
        """窗口满时预分配版确实发生 reset（位置重新编号、缓冲区复用）。"""
        m = make_model(context_length=8)
        cache = build_cache(m, torch.zeros((1, 1), dtype=torch.long))
        torch.manual_seed(5)
        prompt = torch.randint(0, 30, (1, 6))
        run_generate("prealloc", m, prompt, 6, strategy="greedy", cache=cache)
        self.assertGreater(cache.reset_count, 0, "窗口满应触发至少一次 reset")
        self.assertLessEqual(cache.length, 8)
        self.assertEqual(cache.allocation_count, 1, "全程不应重新分配缓冲区")

    def test_4_new_request_no_leak(self):
        """切换新请求：复用同一 cache 与全新 cache 输出完全一致（旧数据零泄漏）。"""
        m = make_model()
        torch.manual_seed(11)
        p1 = torch.randint(0, 30, (2, 5))
        p2 = torch.randint(0, 30, (2, 4))
        shared = build_cache(m, p1)
        a = run_generate("prealloc", m, p1, 6, strategy="greedy", cache=shared)
        b = run_generate("prealloc", m, p2, 6, strategy="greedy", cache=shared)
        fresh = build_cache(m, p2)
        c = run_generate("prealloc", m, p2, 6, strategy="greedy", cache=fresh)
        self.assertTrue(torch.equal(b, c), "复用缓冲区不得泄漏旧请求数据")
        # 且 prealloc 与 dynamic 对新请求也一致
        d = run_generate("dynamic", m, p2, 6, strategy="greedy")
        self.assertTrue(torch.equal(b, d))


class TestGreedyConsistency(unittest.TestCase):
    """用例 5：主判据 —— 同权重下三模式 Greedy 输出逐 token 相同。"""

    def test_5_three_modes_greedy_identical(self):
        m = make_model()
        cases = [(3, 8, "窗口未满"), (14, 12, "窗口满"), (1, 5, "短 prompt"),
                 (8, 10, "边界长度")]
        rows = []
        for P, N, tag in cases:
            torch.manual_seed(100 + P)
            prompt = torch.randint(0, 30, (2, P))
            outs = {mode: run_generate(mode, m, prompt, N, strategy="greedy")
                    for mode in ("none", "dynamic", "prealloc")}
            eq_nd = torch.equal(outs["none"], outs["dynamic"])
            eq_dp = torch.equal(outs["dynamic"], outs["prealloc"])
            self.assertTrue(eq_nd, f"{tag}: none 与 dynamic 不一致")
            self.assertTrue(eq_dp, f"{tag}: dynamic 与 prealloc 不一致（token 翻转）")
            rows.append(dict(prompt_len=P, new_tokens=N, case=tag,
                             none_eq_dynamic=eq_nd, dynamic_eq_prealloc=eq_dp,
                             tokens=outs["prealloc"][0].tolist()))
        self._rows = rows

    def test_5b_logits_max_abs_error(self):
        """辅判据：完整生成过程中预分配 vs 动态 logits 最大误差 ≤ 1e-6。"""
        m = make_model()
        idx = torch.tensor([[1, 2, 3, 4, 5]])
        cache = build_cache(m, idx)
        worst = 0.0
        with torch.inference_mode():
            _, present = m(idx, use_cache=True)
            m(idx, cache=cache)
            for t in range(8):
                nxt = torch.tensor([[10 + t]])
                dyn, present = m(nxt, past_kv=present, use_cache=True)
                pre, _ = m(nxt, cache=cache)
                worst = max(worst, (dyn - pre).abs().max().item())
        self.assertLessEqual(worst, 1e-6)
        self._logits_error = worst


class TestCopyAmount(unittest.TestCase):
    """用例 6：每步复制的数据量（实测计数器 + 动态版对照）。"""

    def test_6_per_step_copy_bytes(self):
        m = make_model()
        idx = torch.tensor([[1, 2, 3, 4, 5]])
        cache = build_cache(m, idx)
        dyn_cache = None
        steps = []
        with torch.inference_mode():
            # 首轮 prefill
            _, dyn_cache = m(idx, use_cache=True)
            m(idx, cache=cache)
            steps.append(dict(phase="prefill", T=5, cache_len=5,
                              prealloc_copied_bytes=cache.last_step_nbytes,
                              dynamic_cache_bytes=cache_nbytes(dyn_cache)))
            # 逐 token 解码
            for t in range(6):
                nxt = torch.tensor([[11 + t]])
                _, dyn_cache = m(nxt, past_kv=dyn_cache, use_cache=True)
                m(nxt, cache=cache)
                steps.append(dict(phase="decode", T=1, cache_len=cache.length,
                                  prealloc_copied_bytes=cache.last_step_nbytes,
                                  dynamic_cache_bytes=cache_nbytes(dyn_cache)))

        # 预分配：解码每步只写 1 个位置，字节数恒定。
        decode_bytes = [s["prealloc_copied_bytes"] for s in steps if s["phase"] == "decode"]
        self.assertEqual(len(set(decode_bytes)), 1, "预分配解码每步复制量应恒定")
        # 动态：缓存字节随长度线性增长（cat 复制全部旧数据）。
        dyn_bytes = [s["dynamic_cache_bytes"] for s in steps]
        self.assertTrue(all(dyn_bytes[i] < dyn_bytes[i + 1] for i in range(len(dyn_bytes) - 1)))
        self.assertEqual(cache.allocation_count, 1)

        result = dict(
            config=dict(batch_size=1, n_layer=2, n_head=4, head_dim=16,
                        context_length=16, dtype="float32"),
            steps=steps,
            prealloc_decode_bytes_per_step=decode_bytes[0],
            dynamic_bytes_last=dyn_bytes[-1],
            ratio_last=dyn_bytes[-1] / decode_bytes[0],
        )
        out = ROOT / "outputs" / "diagnostics" / "kv_cache_copy_steps.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        self._result = result


class TestBoundaries(unittest.TestCase):
    """用例 7：边界与校验。"""

    def test_7_capacity_and_validation(self):
        m = make_model(context_length=8)
        idx = torch.zeros((1, 1), dtype=torch.long)
        cache = build_cache(m, idx)

        # T=1 合法
        with torch.inference_mode():
            m(idx, cache=cache)
        self.assertEqual(cache.length, 1)

        # 超过 context_length 应报错
        with self.assertRaises(ValueError):
            cache.reset()
            cache.begin_step(9)

        # 写入形状错误
        cache.reset()
        cache.begin_step(1)
        with self.assertRaises(ValueError):
            cache.write(0, torch.zeros(1, 4, 2, 16), torch.zeros(1, 4, 2, 16))

        # 漏写层时 commit 应报错
        cache.reset()
        cache.begin_step(1)
        cache.write(0, torch.zeros(1, 4, 1, 16), torch.zeros(1, 4, 1, 16))
        with self.assertRaises(RuntimeError):
            cache.commit()

        # 与动态版 validate_cache 互操作
        cache.reset()
        with torch.inference_mode():
            m(torch.zeros((1, 3), dtype=torch.long), cache=cache)
        self.assertEqual(cache.validate(expected_length=3, expected_layers=2), 3)

    def test_7b_mode_validation(self):
        m = make_model()
        idx = torch.tensor([[1, 2, 3]])
        with self.assertRaises(ValueError):
            run_generate("bad_mode", m, idx, 2, strategy="greedy")


if __name__ == "__main__":
    unittest.main(verbosity=2)
