"""开发集上的有界解码诊断；不改C生成代码、不接触最终测试提示。"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import json
import torch
from config import PROJECT_ROOT
from src.inference.generate import generate
from .checkpoint import load_checkpoint
from .prepare_data import write_json
from .trainer import file_hash


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    path=PROJECT_ROOT/'checkpoints/pilot_stories_1024_small_init_rng42_1000/pretrain_best.pt'
    model,tokenizer,state=load_checkpoint(path,'cuda')
    prompts=json.loads((PROJECT_ROOT/'data/prepared/stories/development_prompts.json').read_text())[:2]
    results=[]
    for row in prompts:
        ids=torch.tensor([tokenizer.encode(row['prompt'])],dtype=torch.long,device='cuda')
        for label,strategy,temperature,topk in (('greedy','greedy',1.,None),('sample_t0.5','sample',.5,20)):
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(42);torch.cuda.manual_seed_all(42)
                out=generate(model,ids,96,temperature,topk,False,strategy=strategy)
            results.append(dict(id=row['id'],prompt=row['prompt'],mode=label,
                                continuation=tokenizer.decode(out[0,ids.size(1):].tolist())))
    value=dict(checkpoint_sha256=file_hash(path),step=state['training_step'],seed=42,
               max_new_characters=96,use_kv_cache=False,final_test_used=False,results=results)
    write_json(PROJECT_ROOT/'docs/experiments/pretrain_pilot/decoding_probe.json',value)
    print(json.dumps(value,indent=2))


if __name__=='__main__':main()
