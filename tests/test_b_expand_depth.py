import unittest
import torch
from src.model.gpt import GPT
from src.training.expand_depth import expand_model


class TestDepthExpansion(unittest.TestCase):
    def test_preserves_logits_and_new_blocks_can_learn(self):
        torch.manual_seed(7)
        source=GPT(12,context_length=12,n_embd=8,n_layer=2,n_head=2,dropout=0).eval()
        target=expand_model(source).eval()
        ids=torch.tensor([[1,2,3,4,5]])
        torch.testing.assert_close(source(ids)[0],target(ids)[0],rtol=0,atol=0)
        self.assertEqual(len(target.blocks),4)
        target.train()
        loss=target(ids,ids.roll(-1,1))[1]
        loss.backward()
        self.assertGreater(target.blocks[1].attention.proj.weight.grad.abs().sum().item(),0)
        self.assertGreater(target.blocks[1].feedforward.net[2].weight.grad.abs().sum().item(),0)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in target.parameters() if p.grad is not None))
