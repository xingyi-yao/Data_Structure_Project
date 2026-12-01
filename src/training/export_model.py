"""导出供演示加载的精简权重；训练断点原样留在本地，不修改C的UI。"""
import argparse
from pathlib import Path
import torch
from .checkpoint import load_checkpoint
from .trainer import file_hash
from .prepare_data import write_json


def export_model(source, target):
    source, target = Path(source), Path(target)
    state = torch.load(source,map_location='cpu',weights_only=True)
    keys = ('model_state_dict','config','tokenizer','tokenizer_hash','training_step',
            'validation_loss','best_validation_loss','stage','parent_checkpoint',
            'training_config','data_signature','metadata')
    artifact = {key:state[key] for key in keys if key in state}
    artifact['export_source'] = dict(checkpoint_sha256=file_hash(source),
        note='inference artifact; optimizer/RNG omitted; use source checkpoint for exact resume')
    target.parent.mkdir(parents=True,exist_ok=True)
    torch.save(artifact,target)
    original, _, _ = load_checkpoint(source,'cpu')
    loaded, _, _ = load_checkpoint(target,'cpu')
    for name, tensor in original.state_dict().items():
        if not torch.equal(tensor,loaded.state_dict()[name]):
            raise AssertionError(f'导出权重不一致: {name}')
    manifest = dict(path=str(target),sha256=file_hash(target),bytes=target.stat().st_size,
        original_checkpoint_sha256=file_hash(source),model_config=artifact['config'],
        stage=artifact['stage'],training_step=artifact['training_step'],
        validation_loss=artifact['validation_loss'],metadata=artifact.get('metadata',{}),
        parent_checkpoint=artifact.get('parent_checkpoint'),
        weights_exactly_equal=True,optimizer_included=False)
    write_json(target.with_suffix('.manifest.json'),manifest)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    print(export_model(args.source,args.output))


if __name__ == '__main__':
    main()
