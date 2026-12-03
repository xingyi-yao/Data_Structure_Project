import random
import unittest
from src.training.structure_benchmarks import deduplicate, fifo_list, fifo_deque, trace_fifo
from src.training.prepare_data import simulate


class StructureBenchmarksTests(unittest.TestCase):
    def test_first_occurrence_and_normalized_duplicates(self):
        texts=['Hello, WORLD!', 'Other story.', 'hello world', 'OTHER STORY', 'Final']
        for name in ('list','set'):
            self.assertEqual(deduplicate(texts,name,True),[0,1,4])
            self.assertEqual(deduplicate([],name),[])
            self.assertEqual(deduplicate(['a','b','a','b'],name),[0,1])

    def test_fifo_keeps_order_duplicates_and_empty_state(self):
        ops=[('add','a'),('add','b'),('add','a'),('remove',None)]
        for backend in ('list','deque'):
            self.assertEqual(trace_fifo(ops,backend),(['b','a'],['a']))
        for fn in (fifo_list,fifo_deque):
            self.assertEqual(fn([]),[])
            self.assertEqual(fn(ops),['b','a'])
            self.assertEqual(fn(ops+[('remove',None)]*2),[])
            for invalid in ([('remove',None)],[('unknown','x')],ops+[('remove',None)]*3):
                with self.assertRaises(ValueError):
                    fn(invalid)

    def test_fixed_random_traces_match_production_and_removed_order(self):
        rng=random.Random(42)
        for length in (3,10,100,1000):
            for _ in range(20):
                ops=[]
                depth=0
                added=[]
                removes=0
                for i in range(length):
                    if depth and rng.random()<.45:
                        ops.append(('remove',None)); depth-=1; removes+=1
                    else:
                        value=rng.choice('abcdef')
                        ops.append(('add',value)); added.append(value); depth+=1
                for backend in ('list','deque'):
                    self.assertEqual(trace_fifo(ops,backend),(added[removes:],added[:removes]))
                self.assertEqual(fifo_deque(ops),simulate('queue',ops))


if __name__ == '__main__':
    unittest.main()
