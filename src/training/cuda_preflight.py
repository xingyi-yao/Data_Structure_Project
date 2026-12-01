"""B 的正式候选配置CUDA短运行：验证容量和闭环，不代替正式训练。"""
import argparse
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
import torch
from config import PROJECT_ROOT
from .trainer import parse_args, run_training
from .prepare_data import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=PROJECT_ROOT/'docs/evidence/b_cuda_preflight.json')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA不可用，检查失败，不允许跳过后报告通过')
    torch.set_num_threads(2)
    root = PROJECT_ROOT/'outputs'/('cuda-preflight-'+datetime.now().strftime('%Y%m%d-%H%M%S'))
    common = ['--device', 'cuda', '--max-steps', '10', '--warmup-steps', '2', '--eval-interval', '5',
              '--eval-batches', '2', '--sample-tokens', '0']
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    pre = parse_args(False, ['--config', str(PROJECT_ROOT/'configs/pretrain_stories.json'),
        '--checkpoint-dir', str(root/'pretrain/checkpoints'), '--output-dir', str(root/'pretrain/logs'), *common])
    model, tokenizer, history = run_training(pre)
    assert next(model.parameters()).device.type == 'cuda'
    configuration = dict(model.config)
    parameters = sum(p.numel() for p in model.parameters())
    torch.cuda.synchronize()
    pretrain_seconds = time.perf_counter()-start
    del model
    torch.cuda.empty_cache()
    start = time.perf_counter()
    fine = parse_args(True, ['--config', str(PROJECT_ROOT/'configs/finetune_stack_queue.json'),
        '--checkpoint', str(root/'pretrain/checkpoints/pretrain_best.pt'),
        '--checkpoint-dir', str(root/'finetune/checkpoints'), '--output-dir', str(root/'finetune/logs'), *common])
    model, _, fine_history = run_training(fine, True)
    assert next(model.parameters()).device.type == 'cuda'
    torch.cuda.synchronize()
    report = dict(purpose='GPU capacity and training integration preflight only; not formal experiment',
        gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
        torch=torch.__version__, cuda_runtime=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'], text=True).strip(),
        model=configuration, parameters=parameters, batch_size=pre.batch_size, pretrain_steps=10, finetune_steps=10,
        story_replay_fraction=fine.replay_fraction, pretrain_wall_seconds=pretrain_seconds,
        finetune_wall_seconds=time.perf_counter()-start, peak_memory_allocated_bytes=torch.cuda.max_memory_allocated(),
        pretrain_history=history, finetune_history=fine_history, local_artifacts=str(root), final_test_used=False)
    write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
