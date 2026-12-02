"""将B交付权重放到现有UI默认位置；已有不同文件先备份，不改UI代码。"""
import argparse
import os
from pathlib import Path
import shutil
from config import PROJECT_ROOT
from .trainer import file_hash
from .prepare_data import write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-directory',type=Path,default=PROJECT_ROOT/'data/models/member-B')
    args=parser.parse_args()
    # 先核对两份来源，避免只有一份有效时就更换演示文件。
    sources={stage:args.model_directory/f'{stage}_model.pt' for stage in ('pretrain','finetune')}
    for source in sources.values():
        if not source.is_file():
            raise FileNotFoundError(source)
        import json
        manifest=json.loads(source.with_suffix('.manifest.json').read_text(encoding='utf-8'))
        if file_hash(source)!=manifest['sha256']:
            raise ValueError(f'交付权重哈希不符：{source.name}')
    destination=PROJECT_ROOT/'checkpoints'
    destination.mkdir(exist_ok=True)
    operations=[]
    for stage,source in sources.items():
        target=destination/f'{stage}_best.pt'
        source_hash=file_hash(source)
        backup=None
        if target.exists() and file_hash(target)!=source_hash:
            backup=destination/'member-B-backup'/f'{stage}_{file_hash(target)}.pt'
            backup.parent.mkdir(exist_ok=True)
            if not backup.exists():
                shutil.copy2(target,backup)
        temporary=destination/f'{stage}_B_install.tmp'
        shutil.copy2(source,temporary)
        os.replace(temporary,target)
        assert file_hash(target)==source_hash
        operations.append(dict(stage=stage,source=str(source),destination=str(target),
            sha256=source_hash,backup=str(backup) if backup else None))
    report=PROJECT_ROOT/'outputs/demo_weight_installation.json'
    write_json(report,dict(operations=operations,ui_source_unchanged=True))
    print(report)


if __name__=='__main__':
    main()
