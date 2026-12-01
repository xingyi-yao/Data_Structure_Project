"""B的独立GPU试跑和证据归档；沿用现有模型，不修改A/C实现。"""
import json
import os
from pathlib import Path
import shutil
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from config import PROJECT_ROOT
from .trainer import parse_args, run_training, file_hash, record_samples
from .checkpoint import load_checkpoint
from .prepare_data import write_json


def main():
    args=parse_args()
    if args.device!='cuda' or not torch.cuda.is_available():
        raise RuntimeError('本试跑要求真实CUDA设备')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start=time.perf_counter()
    _,_,history=run_training(args)
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    best_path=args.checkpoint_dir/'pretrain_best.pt'
    model,tokenizer,state=load_checkpoint(best_path,'cuda')
    if state['training_step']==args.max_steps and (args.output_dir/'samples_end.json').exists():
        # 权重/提示/种子/采样设置相同，复用完全相同的末期输出，不重复生成。
        shutil.copy2(args.output_dir/'samples_end.json', args.output_dir/'samples_best.json')
    else:
        record_samples(model,tokenizer,args,state['training_step'],'best')
    directory=PROJECT_ROOT/'docs/experiments/pretrain_pilot'/args.output_dir.name
    directory.mkdir(parents=True,exist_ok=True)
    for name in ('history.json','run_config.json','training_log.txt','loss_curve.png','samples_early.json','samples_middle.json','samples_end.json','samples_best.json'):
        shutil.copy2(args.output_dir/name,directory/name)
    summary=dict(purpose='independent pretraining pilot, not final experiment',gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__,cuda_runtime=torch.version.cuda,deterministic_algorithms=True,
        steps=args.max_steps,initialization=args.initialization,model=dict(model.config),parameters=sum(p.numel() for p in model.parameters()),
        batch_size=args.batch_size,wall_seconds_including_data_evaluation_samples_and_plotting=elapsed,
        peak_memory_allocated_bytes=torch.cuda.max_memory_allocated(),best_step=state['training_step'],
        best_val_loss=state['validation_loss'],first_evaluation=history[0],last_evaluation=history[-1],
        checkpoint_path=str(best_path),checkpoint_sha256=file_hash(best_path),
        training_data_sha256=file_hash(args.data),validation_data_sha256=file_hash(args.val_data),
        tokenizer_sha256=file_hash(args.tokenizer_path),development_prompts_sha256=file_hash(args.prompts),
        checkpoint_uploaded_to_git=False,final_test_used=False,
        note='total timing is not step throughput; no claim of coherent stories until actual samples reviewed')
    write_json(directory/'pilot_summary.json',summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
