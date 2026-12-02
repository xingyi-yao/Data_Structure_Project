import unittest
from unittest.mock import patch
import torch
from src.training.window_storage_benchmark import LazyWindowStore, MaterializedWindowStore, payload_bytes
from src.training.dataset import DocumentDataset
from src.tokenizer import CharTokenizer


class TestWindowStorage(unittest.TestCase):
    def test_known_first_last_and_short_document(self):
        docs=[torch.tensor([1,2,3,4,5]),torch.tensor([6,7])]
        expected_x=torch.tensor([[1,2,3],[2,3,4],[6,0,0]])
        expected_y=torch.tensor([[2,3,4],[3,4,5],[7,-100,-100]])
        for cls in (LazyWindowStore,MaterializedWindowStore):
            with self.subTest(store=cls.__name__):
                store=cls(docs,3,0)
                x,y=store.get_batch([(0,0),(0,1),(1,0)])
                torch.testing.assert_close(x,expected_x)
                torch.testing.assert_close(y,expected_y)

    def test_task_answer_mask_matches_production(self):
        records=[dict(text='Q: [a]\n',prompt='Q: ')]
        tokenizer=CharTokenizer('Q: [a]\n')
        production=DocumentDataset(records,tokenizer,12,True)
        expected=production.get_batch(1,generator=torch.Generator().manual_seed(42))
        for cls in (LazyWindowStore,MaterializedWindowStore):
            store=cls(production.documents,12,production.pad_id,production.answer_starts)
            result=store.get_batch([(0,0)])
            torch.testing.assert_close(result[0],expected[0])
            torch.testing.assert_close(result[1],expected[1])
            self.assertEqual(tokenizer.decode(result[1][0,2:6].tolist()),'[a]\n')

    def test_exact_context_boundary(self):
        for length in (3,4,5):
            docs=[torch.arange(length)]
            lazy=LazyWindowStore(docs,3,9)
            materialized=MaterializedWindowStore(docs,3,9)
            for start in range(lazy.counts[0]):
                a,b=lazy.get_batch([(0,start)]),materialized.get_batch([(0,start)])
                torch.testing.assert_close(a[0],b[0]);torch.testing.assert_close(a[1],b[1])

    def test_materialized_is_copy_not_view(self):
        source=torch.arange(7)
        materialized=MaterializedWindowStore([source],3,0)
        expected=materialized.get_batch([(0,0)])[0].clone()
        source[0]=99
        torch.testing.assert_close(materialized.get_batch([(0,0)])[0],expected)
        self.assertEqual(materialized.storage_bytes,2*4*3*8)
        self.assertEqual(LazyWindowStore([source],3,0).storage_bytes,7*8)

    def test_memory_guard_precedes_allocation(self):
        with patch('torch.empty',side_effect=AssertionError('allocation must not happen')):
            with self.assertRaises(MemoryError):
                MaterializedWindowStore([torch.arange(20)],8,0,max_bytes=1)

    def test_invalid_requests_rejected(self):
        for cls in (LazyWindowStore,MaterializedWindowStore):
            with self.subTest(store=cls.__name__):
                store=cls([torch.arange(7)],3,0)
                for pairs in ([(-1,0)],[(0,-1)],[(1,0)],[(0,4)]):
                    with self.assertRaises(IndexError):store.get_batch(pairs)
                with self.assertRaises(ValueError):store.get_batch([])
                with self.assertRaises(ValueError):cls([],3,0)
                with self.assertRaises(ValueError):cls([torch.arange(1)],3,0)
                with self.assertRaises(ValueError):cls([torch.arange(7)],0,0)
                with self.assertRaises(TypeError):cls([torch.ones(3)],3,0)

    def test_shared_storage_counted_once(self):
        source=torch.arange(10)
        self.assertEqual(payload_bytes([source[:4],source[4:]]),80)

    def test_batch_outputs_do_not_alias_stores(self):
        for cls in (LazyWindowStore,MaterializedWindowStore):
            store=cls([torch.arange(7)],3,0)
            x,y=store.get_batch([(0,0)])
            x.fill_(99);y.fill_(99)
            x2,y2=store.get_batch([(0,0)])
            self.assertEqual(x2.tolist(),[[0,1,2]])
            self.assertEqual(y2.tolist(),[[1,2,3]])
