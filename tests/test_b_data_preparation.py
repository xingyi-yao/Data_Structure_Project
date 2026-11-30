"""B 的数据完整性与可复现性检查（纯标准库，无需 PyTorch）。"""
import unittest
from src.training.prepare_data import make_tasks, simulate, story_splits, fingerprint


class TestPreparedData(unittest.TestCase):
    def test_stack_queue_have_different_semantics(self):
        operations = [('add', 'a'), ('add', 'b'), ('remove', None)]
        self.assertEqual(simulate('stack', operations), ['a'])
        self.assertEqual(simulate('queue', operations), ['b'])

    def test_story_normalized_duplicates_grouped_before_split(self):
        rows = [dict(id=str(i), text=f'A story about animal number {i}.') for i in range(100)]
        rows.append(dict(id='duplicate', text='A STORY about animal number 1!'))
        splits = story_splits(rows, 42)
        self.assertEqual(sum(map(len, splits.values())), 100)
        sets = [set(fingerprint(r['text']) for r in rows) for rows in splits.values()]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])

    def test_tasks_reproducible_and_test_balanced(self):
        first = make_tasks()
        self.assertEqual(first, make_tasks())
        self.assertEqual(sum(r['kind'] == 'stack' for r in first['test']), 25)
        self.assertEqual(sum(r['kind'] == 'queue' for r in first['test']), 25)
        sets = [set(r['sequence_hash'] for r in rows) for rows in first.values()]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        for rows in first.values():
            for row in rows:
                expected = '['+', '.join(simulate(row['kind'], row['operations']))+']'
                self.assertEqual(row['answer'], expected)


if __name__ == '__main__':
    unittest.main()
