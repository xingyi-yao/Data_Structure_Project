"""按真实历史绘制V2各新优化轮次，分开横轴避免伪称连续调度。"""
import json
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from config import PROJECT_ROOT


def main():
    root=PROJECT_ROOT/'docs/experiments'
    specs=[('4-layer refinement','stories_v2_refine_2000'),
           ('8-layer capacity candidate','stories_v2_depth8_8000'),
           ('GPT4-source candidate','stories_v2_gpt4_6000'),
           ('Joint task + story','stack_queue_story_v2_6000')]
    active=[(label,root/'training_extension'/name/'history.json') for label,name in specs
        if (root/'training_extension'/name/'history.json').exists()]
    fig,axes=plt.subplots(1,len(active),figsize=(6*len(active),4.7),squeeze=False)
    for ax,(label,path) in zip(axes[0],active):
        rows=json.loads(path.read_text(encoding='utf-8'))
        for key in ('train','val','story_val'):
            chosen=[r for r in rows if key in r]
            if chosen:ax.plot([r['step'] for r in chosen],[r[key] for r in chosen],label=key)
        ax.set(title=label,xlabel='Updates within this new optimization run',ylabel='BPE token cross entropy')
        ax.grid(alpha=.2);ax.legend()
    fig.tight_layout()
    target=root/'story_v2/training_curves.png'
    fig.savefig(target,dpi=170);plt.close(fig)
    print(target)


if __name__=='__main__':main()
