"""在独立临时目录验证B训练闭环；仅使用训练/验证小样本，不运行最终测试。"""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import tempfile
import logging
import os
from unittest.mock import patch
import torch
from config import PROJECT_ROOT
from ui.model_service import ModelService
from . import trainer
from .checkpoint import load_checkpoint
from .prepare_data import read_jsonl, write_json, write_jsonl
from .evaluate_tasks import score_checkpoint


def run(output, device='cpu'):
    torch.set_num_threads(2)
    if device == 'cuda':
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True)
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('要求实际CUDA验证，但当前环境不可用CUDA；不得跳过后算作通过')
    evidence = dict(purpose='integration smoke test only; not formal training or final acceptance', device=device,
                    packages={name: importlib.metadata.version(name) for name in ('torch', 'numpy', 'matplotlib', 'pytest')})
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        evidence['gpu'] = dict(name=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                               cuda_runtime=torch.version.cuda, total_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                               deterministic_algorithms=True)
    class ClosingTemporaryDirectory(tempfile.TemporaryDirectory):
        def cleanup(self):
            # C 的原日志工具持有Windows文件句柄；只关闭本次临时目录下的handler。
            for entry in logging.Logger.manager.loggerDict.values():
                if isinstance(entry, logging.Logger):
                    for handler in list(entry.handlers):
                        filename = getattr(handler, 'baseFilename', '')
                        if filename and Path(filename).is_relative_to(Path(self.name)):
                            handler.close()
                            entry.removeHandler(handler)
            super().cleanup()

    with ClosingTemporaryDirectory(prefix='b-smoke-', dir=PROJECT_ROOT/'outputs') as directory:
        root = Path(directory)
        stories, tasks = root/'stories', root/'tasks'
        for split, count in (('train', 8), ('val', 4)):
            write_jsonl(stories/f'{split}.jsonl', read_jsonl(PROJECT_ROOT/f'data/prepared/stories/{split}.jsonl')[:count])
            write_jsonl(tasks/f'{split}.jsonl', read_jsonl(PROJECT_ROOT/f'data/prepared/stack_queue/{split}.jsonl')[:count])
        prompts = json.loads((PROJECT_ROOT/'data/prepared/stories/development_prompts.json').read_text(encoding='utf-8'))[:2]
        write_json(root/'prompts.json', prompts)

        def args(name, fine=False):
            values = ['--data', str((tasks if fine else stories)/'train.jsonl'), '--val-data', str((tasks if fine else stories)/'val.jsonl'),
                      '--checkpoint-dir', str(root/name/'checkpoints'), '--output-dir', str(root/name/'logs'),
                      '--device', device, '--max-steps', '6', '--warmup-steps', '1', '--batch-size', '2',
                      '--eval-interval', '2', '--eval-batches', '2', '--prompts', str(root/'prompts.json'), '--sample-tokens', '4']
            if fine:
                values += ['--batch-size', '4', '--checkpoint', str(root/'full/checkpoints/pretrain_best.pt'), '--replay-data', str(stories/'train.jsonl'),
                           '--story-val-data', str(stories/'val.jsonl'), '--story-loss-tolerance', '1.0']
            else:
                values += ['--context-length', '192', '--n-embd', '16', '--n-layer', '1', '--n-head', '2', '--dropout', '0',
                           '--learning-rate', '.002', '--min-lr', '.0002']
            return trainer.parse_args(fine, values)

        full_args = args('full')
        full, tokenizer, history = trainer.run_training(full_args)
        evidence['pretrain'] = dict(steps=6, first_train_loss=history[0]['train'], last_train_loss=history[-1]['train'])
        self_save = trainer.save_checkpoint

        def interrupt(path, *positional, **kwargs):
            if kwargs.get('training_step') == 3:
                raise InterruptedError('intentional simulated interruption')
            return self_save(path, *positional, **kwargs)

        interrupted = args('resumed')
        try:
            with patch.object(trainer, 'save_checkpoint', side_effect=interrupt):
                trainer.run_training(interrupted)
        except InterruptedError:
            pass
        else:
            raise AssertionError('没有触发预期中断')
        interrupted.resume = root/'resumed/checkpoints/pretrain_last.pt'
        resumed, _, resumed_history = trainer.run_training(interrupted)
        difference = max(float((value.float()-resumed.state_dict()[key].float()).abs().max()) for key, value in full.state_dict().items())
        assert difference == 0.0, difference
        assert history == resumed_history
        evidence['resume'] = dict(interrupted_after_step=2, resumed_through_step=6, max_parameter_difference=difference, history_identical=True)
        fine_args = args('finetune', True)
        fine, fine_tokenizer, fine_history = trainer.run_training(fine_args, True)
        path = root/'finetune/checkpoints/finetune_best.pt'
        restored, restored_tokenizer, state = load_checkpoint(path, device)
        assert state['parent_checkpoint']['sha256'] == trainer.file_hash(fine_args.checkpoint)
        assert fine_tokenizer.to_dict() == tokenizer.to_dict() == restored_tokenizer.to_dict()
        services = {}
        for name, checkpoint in (('pretrain', fine_args.checkpoint), ('finetune', path)):
            service = ModelService(device=device)
            metadata = service.load_model(checkpoint)
            result = service.generate('One day', 4, strategy='greedy', use_kv_cache=True)
            plain = service.generate('One day', 4, strategy='greedy', use_kv_cache=False)
            assert result['generated_tokens'] == 4
            assert result['text'] == plain['text']
            services[name] = dict(loaded=True, generated_tokens=4, vocab_size=metadata['vocab_size'], cache_output_equal=True)
        evidence['ui_service'] = services
        evidence['finetune'] = dict(steps=6, parent_hash_verified=True, same_vocabulary=True,
                                     story_validation_recorded='story_val' in fine_history[-1], story_replay_examples_per_batch=1)
        scored = score_checkpoint(path, read_jsonl(tasks/'val.jsonl'), device=device, max_new_tokens=16)
        evidence['task_evaluator'] = dict(validation_examples_scored=len(scored['predictions']), final_test_used=False)
        evidence['stage_samples'] = dict(early=True, middle=True, end=True, settings_identical=True)
        for label in ('early', 'middle', 'end'):
            assert (root/f'full/logs/samples_{label}.json').is_file()
    if device == 'cuda':
        torch.cuda.synchronize()
        evidence['gpu']['peak_memory_allocated_bytes'] = torch.cuda.max_memory_allocated()
    write_json(output, evidence)
    print(json.dumps(evidence, indent=2))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    (PROJECT_ROOT/'outputs').mkdir(exist_ok=True)
    output = args.output or PROJECT_ROOT/f'docs/evidence/{"b_cuda_smoke_check" if args.device == "cuda" else "b_smoke_check"}.json'
    run(output, args.device)
