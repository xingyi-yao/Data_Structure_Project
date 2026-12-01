"""B侧容量实验：保留旧Block并插入零输出残差Block，不修改A的GPT实现。"""
import argparse
import json
from pathlib import Path
import torch
from src.model.gpt import GPT
from .checkpoint import load_checkpoint,save_checkpoint
from .trainer import file_hash,initialize_for_training
from .prepare_data import write_json


def expand_model(source):
    """每个原Block之后插入一个初始恒等Block；eval输出须对拍。"""
    config=dict(source.config,n_layer=source.config['n_layer']*2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261202)
        target=initialize_for_training(GPT(**config),'small_normal')
    for name in ('token_embedding','position_embedding','final_norm','lm_head'):
        getattr(target,name).load_state_dict(getattr(source,name).state_dict())
    for i,block in enumerate(source.blocks):
        target.blocks[2*i].load_state_dict(block.state_dict())
        inserted=target.blocks[2*i+1]
        with torch.no_grad():
            inserted.attention.proj.weight.zero_(); inserted.attention.proj.bias.zero_()
            inserted.feedforward.net[2].weight.zero_(); inserted.feedforward.net[2].bias.zero_()
    return target


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(2)
    source,tokenizer,state=load_checkpoint(args.source,'cpu')
    if state.get('stage')!='pretrain':raise ValueError('容量候选仅接收预训练源')
    target=expand_model(source)
    source.eval();target.eval()
    cases=[]
    with torch.inference_mode():
        rng=torch.Generator().manual_seed(20261202)
        for width in (1,16,128,512):
            ids=torch.randint(tokenizer.vocab_size,(1,width),generator=rng)
            a=source(ids)[0];b=target(ids)[0]
            torch.testing.assert_close(a,b,rtol=0,atol=0)
            cases.append(dict(tokens=width,logits_exactly_identical=True))
    parent=dict(path=str(args.source),sha256=file_hash(args.source),training_step=state['training_step'],
                mode='depth_expansion_identity_residual_initialization; untrained extra layers')
    save_checkpoint(args.output,target,tokenizer,stage='pretrain',parent_checkpoint=parent,
        metadata=dict(capacity_initialization=True,original_layers=len(source.blocks),
        inserted_layers=len(source.blocks),source_validation_loss=state['validation_loss'],
        caution='Step0 transformed initialization, not a newly trained model; no external pretrained model.'))
    report=dict(source=parent,target=str(args.output),target_sha256=file_hash(args.output),
        source_config=dict(source.config),target_config=dict(target.config),
        source_parameters=sum(p.numel() for p in source.parameters()),
        target_parameters=sum(p.numel() for p in target.parameters()),cpu_equivalence=cases,
        method='Copy embeddings, head, normalization and each old block; insert pre-norm residual blocks with zero attention/FFN output projection weights and biases. Extra blocks initially add zero.',
        scope='B initialization utility only, A/C source unchanged',
        reference='https://arxiv.org/abs/1511.05641',
        reference_scope='Function-preserving network expansion is a general idea; this residual implementation is verified here, not a claim of exact reproduction of that paper.')
    write_json(args.report,report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
