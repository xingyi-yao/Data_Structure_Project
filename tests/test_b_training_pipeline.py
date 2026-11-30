import unittest
import math
import torch
from src.tokenizer import CharTokenizer
from src.training.dataset import DocumentDataset, ReplayDataset
from src.training.evaluate_tasks import parse_answer
from src.training.trainer import mixed_document_loss


class TestDocumentTraining(unittest.TestCase):
    def test_replay_objective_does_not_overweight_long_story(self):
        logits = torch.zeros((2, 4, 2))
        logits[0, :, 0] = 2.
        logits.requires_grad_()
        targets = torch.tensor([[0, 0, 0, 0], [0, -100, -100, -100]])
        loss = mixed_document_loss(logits, targets)
        expected = .5*(math.log1p(math.exp(-2.))+math.log(2.))
        self.assertAlmostEqual(loss.item(), expected, places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_no_document_crossing_and_padding_masked(self):
        tokenizer = CharTokenizer('ab ')
        dataset = DocumentDataset([{'text': 'aaa'}, {'text': 'bbb'}], tokenizer, 8)
        x, y = dataset.get_batch(20, generator=torch.Generator().manual_seed(42))
        self.assertTrue((y[:, 2:] == -100).all())
        for row in x:
            self.assertIn(tokenizer.decode(row[:2].tolist()), ('aa', 'bb'))

    def test_answer_shift_and_prompt_mask(self):
        tokenizer = CharTokenizer('Q: [a]\n')
        dataset = DocumentDataset([{'text': 'Q: [a]\n', 'prompt': 'Q: '}], tokenizer, 12, True)
        x, y = dataset.get_batch(1)
        self.assertEqual(y[0, :2].tolist(), [-100, -100])
        self.assertEqual(tokenizer.decode(y[0, 2:6].tolist()), '[a]\n')
        self.assertTrue((y[0, 6:] == -100).all())

    def test_task_cannot_silently_truncate_operations(self):
        with self.assertRaises(ValueError):
            DocumentDataset([{'text': 'Q: [a]\n', 'prompt': 'Q: '}], CharTokenizer('Q: [a]\n'), 3, True)

    def test_malformed_answers_do_not_count(self):
        self.assertEqual(parse_answer(' [a, b]\n'), ['a', 'b'])
        self.assertEqual(parse_answer('[]'), [])
        self.assertIsNone(parse_answer('answer: [a]'))
        self.assertIsNone(parse_answer('[a, z]'))
