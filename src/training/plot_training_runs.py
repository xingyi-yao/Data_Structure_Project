"""汇总实际完成的训练曲线；不同模型分面，不将loss当作故事评分。"""
import json
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from config import PROJECT_ROOT


def main():
    root=PROJECT_ROOT/'docs/experiments'
    runs=[('128-dim: initial + extension',[(root/'pretrain_pilot/pilot_stories_1024_small_init_rng42_1000/history.json',0),
          (root/'pretrain_pilot/stories_extension_5000/history.json',1000)]),
          ('256-dim candidate',[(root/'training_extension/stories_capacity256_5000/history.json',0)]),
          ('BPE: base + expanded corpus',[(root/'training_extension/stories_bpe2048_5000/history.json',0),
           (root/'training_extension/stories_bpe_expanded_10000/history.json',5000)]),
          ('Task fine-tuning',[(root/'training_extension/stack_queue_joint_10000/history.json',0)])]
    active=[(title,files) for title,files in runs if any(p.exists() for p,_ in files)]
    fig,axes=plt.subplots(1,len(active),figsize=(6*len(active),4),squeeze=False)
    for ax,(title,files) in zip(axes[0],active):
        history=[]
        for path,offset in files:
            if path.exists():
                history.extend([dict(row,step=row['step']+offset) for row in json.loads(path.read_text(encoding='utf-8'))])
        for key in ('train','val','story_val'):
            chosen=[row for row in history if key in row]
            if chosen:
                ax.plot([r['step'] for r in chosen],[r[key] for r in chosen],label=key)
        if title.startswith('128'):
            ax.axvline(1000,color='gray',ls=':',lw=1)
        unit='Character' if title.startswith(('128','256')) else 'BPE token'
        ax.set(title=title,xlabel='Training updates',ylabel=unit+' cross entropy')
        ax.grid(alpha=.2)
        ax.legend()
    fig.tight_layout()
    destination=root/'training_extension/training_curves.png'
    fig.savefig(destination,dpi=170)
    plt.close(fig)
    # 两张独立图供PPT与报告使用，避免把字符/BPE误差放在同一量纲比较。
    for title,files in active:
        if title.startswith(('128','256')):
            continue
        history=[]
        for path,offset in files:
            if path.exists():
                history.extend([dict(row,step=row['step']+offset) for row in json.loads(path.read_text(encoding='utf-8'))])
        fine=not title.startswith('BPE')
        if fine:
            fig,(ax,story_ax)=plt.subplots(1,2,figsize=(12,4.8))
        else:
            fig,ax=plt.subplots(figsize=(8,4.8))
        for key,label in (('train','Training set'),('val','Validation set'),('story_val','Story validation')):
            chosen=[row for row in history if key in row]
            if chosen:
                target=story_ax if fine and key=='story_val' else ax
                target.plot([r['step'] for r in chosen],[r[key] for r in chosen],label=label)
        if title.startswith('BPE'):
            ax.axvline(5000,color='gray',ls=':',label='Corpus expansion / LR restart')
        else:
            manifest=PROJECT_ROOT/'data/models/member-B/finetune_model.manifest.json'
            if manifest.exists():
                state=json.loads(manifest.read_text(encoding='utf-8'))
                baseline=state['metadata'].get('story_baseline_loss')
                if baseline is not None:
                    story_ax.axhline(baseline,color='gray',ls='--',label='Before fine-tuning')
                    story_ax.axhline(baseline+.15,color='gray',ls=':',label='Eligibility limit')
        ax.set(title=title,xlabel='Training updates',ylabel='BPE token cross entropy')
        ax.grid(alpha=.2)
        ax.legend(fontsize=9)
        if fine:
            ax.set_yscale('log')
            ax.set_title('Task answer loss')
            story_ax.set(title='Story language loss',xlabel='Fine-tuning updates',ylabel='BPE token cross entropy')
            story_ax.grid(alpha=.2)
            story_ax.legend(fontsize=9)
        fig.tight_layout()
        name='pretraining_bpe_curve.png' if title.startswith('BPE') else 'finetuning_curve.png'
        fig.savefig(root/'training_extension'/name,dpi=170)
        plt.close(fig)
    print(destination)


if __name__=='__main__':
    main()
