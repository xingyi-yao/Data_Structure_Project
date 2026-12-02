import unittest
import torch
from src.model.gpt import GPT
from src.training.trainer import initialize_for_training
from src.training.dataset import DocumentDataset
from src.tokenizer import CharTokenizer


class TestTrainingInitialization(unittest.TestCase):
    def test_default_keeps_module_parameters(self):
        model=GPT(96,128,64,1,0,4)
        before={k:v.clone() for k,v in model.state_dict().items()}
        initialize_for_training(model,'module_defaults')
        for name,value in model.state_dict().items():
            torch.testing.assert_close(value,before[name],rtol=0,atol=0)

    def test_small_normal_preserves_structure_and_is_reproducible(self):
        def build():
            torch.manual_seed(42)
            return initialize_for_training(GPT(96,128,64,1,0,4),'small_normal')
        a,b=build(),build()
        self.assertAlmostEqual(float(a.position_embedding.weight.detach().std()),.02,delta=.002)
        self.assertAlmostEqual(float(a.token_embedding.weight.detach().std()),.02,delta=.002)
        self.assertEqual(a.config,b.config)
        for name,value in a.state_dict().items():
            torch.testing.assert_close(value,b.state_dict()[name],rtol=0,atol=0)
        for module in a.modules():
            if isinstance(module,torch.nn.Linear) and module.bias is not None:
                self.assertTrue(torch.equal(module.bias,torch.zeros_like(module.bias)))
            if isinstance(module,torch.nn.LayerNorm):
                self.assertTrue(torch.equal(module.weight,torch.ones_like(module.weight)))
        x=torch.tensor([[0,1,2]])
        _,loss=a(x,torch.tensor([[1,2,3]]))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in a.parameters()))

    def test_unknown_strategy_rejected(self):
        with self.assertRaises(ValueError):
            initialize_for_training(GPT(3,8,8,1,0,1),'unknown')

    def test_initialization_does_not_change_training_batch_order(self):
        tokenizer=CharTokenizer('abc ')
        dataset=DocumentDataset([{'text':'abc '*20},{'text':'cba '*20}],tokenizer,16)
        batches=[]
        for strategy in ('module_defaults','small_normal'):
            torch.manual_seed(42)
            model=GPT(4,32,16,1,0,2)
            before=torch.get_rng_state().clone()
            initialize_for_training(model,strategy)
            self.assertTrue(torch.equal(before,torch.get_rng_state()))
            batches.append([dataset.get_batch(4) for _ in range(3)])
        for first,second in zip(*batches):
            torch.testing.assert_close(first[0],second[0],rtol=0,atol=0)
            torch.testing.assert_close(first[1],second[1],rtol=0,atol=0)
