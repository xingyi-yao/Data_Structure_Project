"""B的试跑诊断：固定batch拟合、位置嵌入干预；不改动或覆盖原检查点。"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from config import PROJECT_ROOT
from .checkpoint import load_checkpoint
from .dataset import DocumentDataset
from .evaluate import evaluate
from .prepare_data import read_jsonl,write_json
from .trainer import file_hash


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    path=PROJECT_ROOT/'checkpoints/pilot_stories_1024_1000/pretrain_best.pt'
    original_hash=file_hash(path)
    model,tokenizer,_=load_checkpoint(path,'cuda')
    model.eval()
    validation=DocumentDataset(read_jsonl(PROJECT_ROOT/'data/prepared/stories/val.jsonl'),tokenizer,model.context_length)
    normal=evaluate(model,validation,batch_size=16,eval_batches=5,device='cuda')['loss']
    old_position=model.position_embedding.weight.detach().clone()
    position_std=float(old_position.std())
    token_std=float(model.token_embedding.weight.detach().std())
    with torch.no_grad(): model.position_embedding.weight.zero_()
    zero=evaluate(model,validation,batch_size=16,eval_batches=5,device='cuda')['loss']
    with torch.no_grad(): model.position_embedding.weight.copy_(old_position)
    rows=read_jsonl(PROJECT_ROOT/'data/prepared/stories/train.jsonl')[:2]
    ids=torch.tensor([tokenizer.encode(r['text'][:129]) for r in rows],dtype=torch.long,device='cuda')
    x,y=ids[:,:-1],ids[:,1:]
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=0)
    with torch.no_grad(): initial=float(model(x,y)[1])
    losses=[dict(step=0,loss=initial)]
    for step in range(1,201):
        optimizer.zero_grad(set_to_none=True)
        _,loss=model(x,y)
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if step in (25,50,100,200):
            with torch.no_grad(): value=float(model(x,y)[1])
            losses.append(dict(step=step,loss=value))
    assert original_hash==file_hash(path)
    result=dict(source_checkpoint_sha256=original_hash,token_embedding_std=token_std,position_embedding_std=position_std,
        validation_windows=80,validation_original_loss=normal,validation_zero_position_loss=zero,
        zero_position_note='inference-only intervention, not a trained model; not proof that position information is unnecessary',
        fixed_batch=dict(training_story_ids=[r['id'] for r in rows],batch_size=2,context_length=128,
                         dropout_disabled=True,steps=200,learning_rate=.001,losses=losses),
        diagnostic_weights_saved=False,source_checkpoint_unchanged=True,final_test_used=False)
    write_json(PROJECT_ROOT/'docs/experiments/pretrain_pilot/diagnosis.json',result)
    print(result)


if __name__=='__main__':main()
