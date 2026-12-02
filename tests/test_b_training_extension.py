import tempfile
import unittest
import json
from pathlib import Path
from unittest.mock import patch
import torch
from src.model.gpt import GPT
from src.tokenizer import CharTokenizer
from src.training.checkpoint import save_checkpoint, load_checkpoint
from src.training.prepare_data import write_jsonl
from src.training.review_story_endings import acceptable_ending
from src.training.trainer import parse_args, run_training, file_hash


class TestTrainingExtension(unittest.TestCase):
    def test_resume_can_clear_warm_start_from_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            config=root/'config.json'
            config.write_text(json.dumps({'warm_start':str(root/'source.pt')}),encoding='utf-8')
            args=parse_args(False,['--config',str(config),'--resume',str(root/'last.pt'),'--no-warm-start'])
            self.assertIsNone(args.warm_start)
            self.assertEqual(args.resume,root/'last.pt')

    @unittest.skipUnless(torch.cuda.is_available(), 'requires real CUDA')
    def test_bf16_update_and_fp32_checkpoint_remain_compatible(self):
        model = GPT(3,16,32,1,0,4).cuda()
        tokenizer = CharTokenizer('ab ')
        optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
        x = torch.tensor([[0,1,2]*5],device='cuda')
        y = torch.roll(x,-1,dims=1)
        before = model.lm_head.weight.detach().clone()
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
            _,loss = model(x,y)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        optimizer.step()
        self.assertFalse(torch.equal(before,model.lm_head.weight))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'bf16.pt'
            save_checkpoint(path,model,tokenizer,optimizer,training_step=1,validation_loss=float(loss.detach()))
            loaded, _, _ = load_checkpoint(path,'cpu')
            self.assertTrue(all(p.dtype == torch.float32 for p in loaded.parameters()))
            with torch.no_grad():
                torch.testing.assert_close(model(x)[0].cpu(),loaded(x.cpu())[0],atol=1e-4,rtol=1e-4)

    def test_ending_policy_keeps_explicit_end_without_inventing_text(self):
        for text in ('A happy day.', '"Bye!"', 'A happy day.\nThe End', 'A happy day. THE END'):
            self.assertTrue(acceptable_ending(text))
        for text in ('He was going to', 'Tom said,', 'THE'):
            self.assertFalse(acceptable_ending(text))

    def test_warm_start_preserves_source_and_resets_experiment_step(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer = CharTokenizer('ab ')
            tokenizer.save(root/'tokenizer.json')
            for split in ('train', 'val'):
                write_jsonl(root/f'{split}.jsonl', [{'text':'ab ab ab ab'}])
            model = GPT(3,8,8,1,0,2)
            save_checkpoint(root/'source.pt',model,tokenizer,training_step=999,stage='pretrain',
                training_config={'max_steps':999},metadata={'note':'source'})
            before = file_hash(root/'source.pt')
            args = parse_args(False, ['--warm-start',str(root/'source.pt'),
                '--data',str(root/'train.jsonl'),'--val-data',str(root/'val.jsonl'),
                '--tokenizer-path',str(root/'tokenizer.json'),'--checkpoint-dir',str(root/'checkpoints'),
                '--output-dir',str(root/'logs'),'--context-length','8','--n-embd','8','--n-layer','1',
                '--n-head','2','--dropout','0','--max-steps','1','--warmup-steps','0',
                '--batch-size','2','--eval-batches','1','--sample-tokens','0','--device','cpu',
                '--training-context-length','4'])
            with patch('src.training.trainer.initialize_for_training',side_effect=AssertionError('loaded weights must not reinitialize')), patch('src.training.trainer.plot_history'), patch('src.training.trainer.get_logger'):
                trained, _, history = run_training(args)
            _, _, state = load_checkpoint(root/'checkpoints/pretrain_last.pt')
            self.assertEqual(file_hash(root/'source.pt'),before)
            self.assertEqual(state['training_step'],1)
            self.assertEqual(state['config']['context_length'],8)
            self.assertEqual(state['training_config']['training_context_length'],4)
            self.assertEqual(state['parent_checkpoint']['training_step'],999)
            self.assertEqual(state['parent_checkpoint']['sha256'],before)
            self.assertEqual(state['parent_checkpoint']['mode'],'warm_start_reset_optimizer')
            self.assertEqual(len(history),1)
            self.assertFalse(torch.equal(model.lm_head.weight,trained.lm_head.weight))
            args.resume = root/'source.pt'
            with self.assertRaisesRegex(ValueError,'不能同时'):
                run_training(args)
            args.resume = None
            args.n_embd = 16
            args.output_dir = root/'unused_logs'
            args.checkpoint_dir = root/'unused_checkpoints'
            with self.assertRaisesRegex(ValueError,'结构不一致'):
                run_training(args)
            args.n_embd = 8
            args.training_context_length = 9
            with self.assertRaisesRegex(ValueError,'训练窗口'):
                run_training(args)
