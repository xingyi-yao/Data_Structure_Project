"""B剩余边界缺项：显式预期结果、无截断以及生成前的上下文保护。"""
import unittest
from unittest.mock import patch
import torch
from src.tokenizer import CharTokenizer
from src.training.prepare_data import simulate
from src.training.dataset import DocumentDataset
from src.training.evaluate_tasks import parse_answer, score_checkpoint
from src.training.story_generation import generate_story


class TestBBoundaryCoverage(unittest.TestCase):
    def test_production_stack_queue_empty_duplicate_and_consecutive_removes(self):
        ops=[('add','a'),('add','b'),('add','a'),('remove',None),('remove',None)]
        self.assertEqual(simulate('stack',[]),[])
        self.assertEqual(simulate('queue',[]),[])
        self.assertEqual(simulate('stack',ops),['a'])
        self.assertEqual(simulate('queue',ops),['a'])
        # 不只比较最终相同状态，第二步移除之前两种语义明确不同。
        distinct=[('add','a'),('add','b'),('add','c'),('remove',None),('remove',None)]
        self.assertEqual(simulate('stack',distinct),['a'])
        self.assertEqual(simulate('queue',distinct),['c'])
        for kind in ('stack','queue'):
            self.assertEqual(simulate(kind,ops+[('remove',None)]),[])

    def test_production_simulator_rejects_underflow_and_unknown_operation(self):
        for kind in ('stack','queue'):
            for ops in ([('remove',None)],[('add','a'),('remove',None),('remove',None)],[('unknown','a')]):
                with self.subTest(kind=kind,ops=ops), self.assertRaises(ValueError):
                    simulate(kind,ops)

    def test_task_exact_window_plus_target_and_overflow(self):
        tokenizer=CharTokenizer('Q [a]\n')
        row={'text':'Q [a]','prompt':'Q '}
        dataset=DocumentDataset([row],tokenizer,4,True)
        x,y=dataset.get_batch(1)
        self.assertEqual(x.shape,(1,4))
        self.assertEqual(y[0,0].item(),-100)
        self.assertEqual(tokenizer.decode(y[0,1:].tolist()),'[a]')
        with self.assertRaisesRegex(ValueError,'禁止截断'):
            DocumentDataset([dict(row,text='Q [a]\n')],tokenizer,4,True)

    def test_document_rejects_empty_short_or_misaligned_prompt(self):
        tokenizer=CharTokenizer('Q a[]')
        for rows in ([],[{'text':''}],[{'text':'a'}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                DocumentDataset(rows,tokenizer,4)
        with self.assertRaises(ValueError):
            DocumentDataset([{'text':'Q []','prompt':'a '}],tokenizer,8,True)

    def test_empty_task_answer_rejected_before_batching(self):
        tokenizer=CharTokenizer('Q ')
        with self.assertRaisesRegex(ValueError,'答案不能为空'):
            DocumentDataset([{'text':'Q ','prompt':'Q '}],tokenizer,4,True)

    def test_answer_parser_keeps_duplicates_and_rejects_incomplete_lists(self):
        self.assertEqual(parse_answer(' [a, a, f] trailing text'),['a','a','f'])
        self.assertEqual(parse_answer(' []\n'),[])
        for raw in ('[a,','[a,]','[g]','explanation [a]','[a b]','[a; b]'):
            with self.subTest(raw=raw):
                self.assertIsNone(parse_answer(raw))

    def test_story_context_exact_limit_and_overflow_guard(self):
        model=torch.nn.Linear(1,1)
        model.context_length=512
        tokenizer=CharTokenizer('a .')
        output=torch.zeros((1,512),dtype=torch.long)
        with patch('src.training.story_generation.generate',return_value=output) as generator:
            result=generate_story(model,tokenizer,'a'*256)
            self.assertEqual(result['actual_generated_tokens'],256)
            self.assertFalse(result['sentence_boundary_detected'])
            self.assertEqual(result['displayed_text'],result['raw_continuation'])
            self.assertFalse(result['natural_story_end_detected'])
            generator.assert_called_once()
        with patch('src.training.story_generation.generate') as generator:
            with self.assertRaisesRegex(ValueError,'超过上下文'):
                generate_story(model,tokenizer,'a'*257)
            generator.assert_not_called()

    def test_story_invalid_prompt_and_budget_fail_before_generation(self):
        model=torch.nn.Linear(1,1)
        tokenizer=CharTokenizer('a .')
        for kwargs in ({'prompt':''},{'prompt':' '},{'prompt':'a','base_tokens':0},
                       {'prompt':'a','base_tokens':257,'hard_tokens':256},
                       {'prompt':'a','hard_tokens':True}):
            with self.subTest(kwargs=kwargs), patch('src.training.story_generation.generate') as generator:
                with self.assertRaises(ValueError):
                    generate_story(model,tokenizer,**kwargs)
                generator.assert_not_called()

    def test_task_prompt_plus_generation_budget_guard_precedes_generation(self):
        model=torch.nn.Linear(1,1)
        model.context_length=4
        tokenizer=CharTokenizer('Q []')
        rows=[dict(id='guard-only',kind='queue',operations=[],answer='[]',prompt='Q ')]
        with patch('src.training.evaluate_tasks.load_checkpoint',return_value=(model,tokenizer,{})), \
             patch('src.training.evaluate_tasks.generate') as generator:
            with self.assertRaisesRegex(ValueError,'禁止静默丢弃'):
                score_checkpoint('unused.pt',rows,max_new_tokens=3)
            generator.assert_not_called()
