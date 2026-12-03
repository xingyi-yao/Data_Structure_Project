"""核对B计时汇总和次序均衡，不修改或放宽A的数值测试。"""
from collections import Counter
import unittest
from src.training.benchmark_v1_cache_modes import orders, summarized


class TestCacheBenchmarkProtocol(unittest.TestCase):
    def test_each_mode_occurs_twice_in_each_order_position(self):
        plan=orders()
        self.assertEqual(len(plan),6)
        self.assertEqual(len(set(plan)),6)
        for position in range(3):
            self.assertEqual(Counter(row[position] for row in plan),
                             {'none':2,'dynamic':2,'prealloc':2})

    def test_summary_uses_all_runs_median_and_actual_new_token_budget(self):
        rows=[{'seconds':v,'cuda_peak_extra_bytes':v*100} for v in (1,2,3,4,5,100)]
        result=summarized(rows,70)
        self.assertEqual(result['median_seconds'],3.5)
        self.assertEqual(result['tokens_per_second'],20)
        self.assertEqual(result['median_peak_extra_bytes'],350)
        self.assertEqual(len(result['runs']),6)
        self.assertEqual(result['q1_seconds'],2.25)
        self.assertEqual(result['q3_seconds'],4.75)
