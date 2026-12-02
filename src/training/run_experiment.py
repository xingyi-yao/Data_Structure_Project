"""运行B预训练/微调实验，保留完整日志、阶段输出及权重来源；不改A/C源码。"""
import json
import os
import shutil
import sys
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from config import PROJECT_ROOT
from .trainer import parse_args, run_training, file_hash, record_samples
from .checkpoint import load_checkpoint
from .prepare_data import write_json


def main():
    finetune = '--finetune' in sys.argv
    arguments = [value for value in sys.argv[1:] if value != '--finetune']
    args = parse_args(finetune, arguments)
    if args.device != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('本实验要求真实CUDA设备')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    _, _, history = run_training(args, finetune)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    stage = 'finetune' if finetune else 'pretrain'
    best = args.checkpoint_dir/f'{stage}_best.pt'
    model, tokenizer, state = load_checkpoint(best, 'cuda')
    if state['training_step'] == args.max_steps and (args.output_dir/'samples_end.json').exists():
        shutil.copy2(args.output_dir/'samples_end.json',args.output_dir/'samples_best.json')
    else:
        record_samples(model,tokenizer,args,state['training_step'],'best')
    evidence = PROJECT_ROOT/'docs/experiments/training_extension'/args.output_dir.name
    evidence.mkdir(parents=True,exist_ok=True)
    for name in ('run_config.json','history.json','loss_curve.png','training_log.txt',
                 'samples_early.json','samples_middle.json','samples_end.json','samples_best.json'):
        if (args.output_dir/name).exists():
            shutil.copy2(args.output_dir/name,evidence/name)
    report = dict(stage=stage,step=state['training_step'],max_steps=args.max_steps,
        model=dict(model.config),parameters=sum(p.numel() for p in model.parameters()),
        gpu=torch.cuda.get_device_name(0),torch=torch.__version__,precision=args.precision,
        peak_memory_allocated_bytes=torch.cuda.max_memory_allocated(),
        wall_seconds_including_evaluation_and_samples=elapsed,
        checkpoint=str(best),checkpoint_sha256=file_hash(best),parent_checkpoint=state.get('parent_checkpoint'),
        best_validation_loss=state['validation_loss'],last_evaluation=history[-1],
        data_sha256=file_hash(args.data),val_sha256=file_hash(args.val_data or args.data.with_name('val.jsonl')),
        tokenizer_sha256=file_hash(args.tokenizer_path),final_test_used=False,
        quality_status='requires actual output review; validation loss alone is not acceptance')
    write_json(evidence/'run_summary.json',report)
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
