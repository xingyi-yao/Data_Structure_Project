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
          ('Task fine-tuning',[(root/'training_extension/stack_queue_joint_5000/history.json',0)])]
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
        ax.set(title=title,xlabel='Training updates',ylabel='Character cross entropy')
        ax.grid(alpha=.2)
        ax.legend()
    fig.tight_layout()
    destination=root/'training_extension/training_curves.png'
    fig.savefig(destination,dpi=170)
    plt.close(fig)
    print(destination)


if __name__=='__main__':
    main()
