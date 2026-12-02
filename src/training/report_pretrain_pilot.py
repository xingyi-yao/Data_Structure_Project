"""从真实试跑记录生成报告和图，不训练模型、不生成或改写模型样例。"""
import json
from pathlib import Path
from config import PROJECT_ROOT
from .prepare_data import read_jsonl,write_json


def main():
    directory=PROJECT_ROOT/'docs/experiments/pretrain_pilot'
    names=('pilot_stories_1024_1000','pilot_stories_1024_small_init_rng42_1000')
    runs=[json.loads((directory/name/'pilot_summary.json').read_text()) for name in names]
    histories=[json.loads((directory/name/'history.json').read_text()) for name in names]
    review=json.loads((directory/'data_review.json').read_text())
    diagnosis=json.loads((directory/'diagnosis.json').read_text())
    replay=json.loads((directory/'sampling_replay.json').read_text())
    probe=json.loads((directory/'decoding_probe.json').read_text())
    assert replay['counts_verified'] and replay['data_sampling_streams_equal']
    for key in ('training_data_sha256','validation_data_sha256','tokenizer_sha256','development_prompts_sha256','steps','model','batch_size'):
        assert runs[0][key]==runs[1][key],key
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for label,history,color in zip(('Module default initialization','Small normal initialization'),histories,('#777777','#247f9b')):
        axes[0].plot([r['step'] for r in history],[r['val'] for r in history],'o-',label=label,color=color)
    for key,color in (('train','#d67542'),('val','#247f9b')):
        axes[1].plot([r['step'] for r in histories[1]],[r[key] for r in histories[1]],'o-',label=key,color=color)
    axes[0].set_title('Validation loss: same data/order and step budget')
    axes[1].set_title('Small normal: train and validation')
    for ax in axes:
        ax.set(xlabel='Training step',ylabel='Cross entropy per valid character token')
        ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.suptitle('Development pilots: lower loss does not yet imply coherent stories')
    fig.tight_layout()
    fig.savefig(directory/'pilot_loss_comparison.png',dpi=180);plt.close(fig)
    lengths=[len(r['text']) for r in read_jsonl(PROJECT_ROOT/'data/prepared/stories/train.jsonl')]
    fig,ax=plt.subplots(figsize=(8,4.5))
    ax.hist(lengths,bins=24,color='#71a9b9',edgecolor='white')
    for width,color in ((512,'#d67542'),(1024,'#325c80')):
        ax.axvline(width,color=color,linestyle='--',label=f'{width} chars: {review["context_coverage"][str(width)]["fraction"]:.1%} fit entirely')
    ax.set(xlabel='Story length (characters)',ylabel='Training stories',title='Training length review: 18,000 stories')
    ax.legend(fontsize=9);fig.tight_layout()
    fig.savefig(directory/'story_lengths.png',dpi=180);plt.close(fig)
    summary=dict(pilots_completed=2,steps_per_pilot=1000,context_length=1024,
        parameters=runs[1]['parameters'],batch_size=16,default_best_val_loss=runs[0]['best_val_loss'],
        small_normal_best_val_loss=runs[1]['best_val_loss'],
        story_generation_ready=False,formal_training_started=False,finetuning_started=False,
        configuration_status='1024 and small_normal are candidate choices; generation acceptance not passed',
        unique_training_stories_seen=replay['reconstructed_unique_training_stories'],
        sampling_counts_verified=True,final_test_used=False,
        issue='continued spelling fragments and repetitions under sampling/greedy; initialization alone insufficient')
    write_json(directory/'review_summary.json',summary)
    lines=['# 故事数据审阅与1000步GPU试跑报告','','## 一句话结论','',
        '**两次1000步试跑均实际完成，训练流程有效、GPU资源够用，但续写还不能用于展示。没有把loss下降写成故事能力已经达标。**','',
        '## 这次具体做了什么','',
        '1. 审阅训练集的长度、字符和固定八篇故事，未使用最终测试集挑配置。',
        '2. 根据长度把试跑上下文从原候选512调为1024，只调整B配置。',
        '3. 在RTX 5070上分别从零训练1000步：原模块初始化与小方差正态初始化。',
        '4. 做固定两段文字拟合、位置嵌入干预和解码检查，保留所有原始结果。','',
        '## 数据结论','',
        f'18,000篇训练故事中位长度{review["length"]["median"]:.0f}字符。512能完整覆盖4.24%，1024能覆盖81.4%。词表外字符、规范化全文重复、结束标记残留均为0。119篇结尾可疑，抽查存在停在半句话的条目；详见 DATA_REVIEW.md。没有在训练过程中删除、补写或重分语料。','',
        '## 同预算试跑结果','',
        '| 初始化 | 步数 | 第100步验证loss | 最佳验证loss | 最佳步数 | 峰值分配显存GiB |',
        '|---|---:|---:|---:|---:|---:|']
    for label,r in zip(('模块默认','小方差正态std=0.02'),runs):
        lines.append(f'| {label} | {r["steps"]} | {r["first_evaluation"]["val"]:.4f} | {r["best_val_loss"]:.4f} | {r["best_step"]} | {r["peak_memory_allocated_bytes"]/1024**3:.2f} |')
    lines += ['', '两次均为字符词表96、1024上下文、128维、4层、4头、batch16，参数948,992。数据、验证窗口、提示、解码参数和学习率计划一致；初始化额外随机数已隔离，CPU抽样流与两份检查点对拍一致。只改变整体初始化策略，不可归因到某一层；这是单种子的探索，不是多种子统计结论。', '',
        '小方差策略同时调整Linear/Embedding权重分布及Linear偏置，不修改A/C源文件或模型结构。已有权重加载、恢复和微调时不重新初始化。', '',
        '验证loss为固定种子抽取20个batch、按有效token加权的估计，不是遍历全部验证集。墙钟时间包含读数据、评估、采样和绘图，不能用于证明初始化改变了计算速度。', '',
        '## 模型实际写出了什么','',
        '以下固定使用开发提示列表第一项，原样显示，不修正模型拼写。其余十个开发提示的各阶段输出全部保存在对应试跑目录。','']
    for label,name in zip(('模块默认','小方差正态'),names):
        sample=json.loads((directory/name/'samples_best.json').read_text())['samples'][0]
        lines += [f'### {label}', '', '提示：'+sample['prompt'],'','```text',sample['continuation'],'```','']
    lines += ['这些输出仍有大量非正常拼写和缺乏连贯情节的问题。Greedy/较低温度的额外检查仍出现重复或碎片，见 decoding_probe.json；不能通过更换解码方式就声称问题已解决。此观察不是C的最终独立评分，不填写最终X/N。','',
        '## 诊断说明','',
        f'从第一个试跑权重出发，对训练集固定两段128字符文本继续拟合200步，loss由{diagnosis["fixed_batch"]["losses"][0]["loss"]:.4f}降到{diagnosis["fixed_batch"]["losses"][-1]["loss"]:.4f}。诊断权重未保存，原检查点哈希不变。这证明固定样本可被学会，不等同于未见故事泛化通过。', '',
        f'将位置嵌入临时置零后，80个固定验证窗口的loss由{diagnosis["validation_original_loss"]:.4f}变为{diagnosis["validation_zero_position_loss"]:.4f}，没有改善。因此没有据此删除位置编码或判定A实现错误。', '',
        f'随机流重放与检查点完全吻合：1000步×16段=16,000次抽样，实际涉及{replay["reconstructed_unique_training_stories"]:,}篇不同训练故事，占18,000篇的{replay["reconstructed_story_fraction"]:.2%}，有效预测目标{replay["reconstructed_valid_next_token_targets"]:,}个。抽样允许重复，不能把1000步称为所有故事都看过一遍。覆盖不足是继续验证训练预算的理由，不是已证明的唯一根因。', '',
        '目前未见训练loss远低于验证loss的明显分离；更像训练预算、容量或优化设置仍有限制，但尚未确认单一根因。119篇结尾问题不能解释全部生成失败。', '',
        '## 下一步','',
        '先验证更长训练预算是否能学会完整词句，同时处理可疑结尾清单；保留按需数据组织和1024候选上下文。暂不进入任务微调，也不把本轮权重当成正式展示模型。若延长训练仍没有成句，再进行模型容量等单因素对照，不盲目同时改多个条件。', '',
        'configs/pretrain_stories.json保留为下一轮候选，不能理解为已经完成正式效果验收；本轮完整1000步配置在 configs/pretrain_pilot_1024*.json。若改变总步数或数据，使用独立目录/实验，不把更改调度称为原1000步的精确续训。', '',
        '## 文件与复现','',
        '- data_review.json、DATA_REVIEW.md、TRAINING_SAMPLES.md：统计及真实样本审阅。',
        '- 两个试跑子目录：原始日志、history、配置、early/middle/end/best续写和loss曲线。',
        '- diagnosis.json、sampling_replay.json、decoding_probe.json：诊断与随机流证据。',
        '- pilot_summary.json中的本地路径和SHA256定位试跑权重；权重未上传Git，不冒充正式模型。', '',
        '```powershell', 'python -m src.training.review_story_data',
        'python -m src.training.pretrain_pilot --config configs/pretrain_pilot_1024.json',
        'python -m src.training.pretrain_pilot --config configs/pretrain_pilot_1024_small_init.json',
        'python -m src.training.diagnose_pilot', 'python -m src.training.replay_pilot_sampling',
        'python -m src.training.probe_pilot_decoding', 'python -m src.training.report_pretrain_pilot', '```', '',
        '使用CUDA环境。已有同名产物时请指定新output/checkpoint目录或按原配置恢复，不覆盖旧实验。生成与数据质量结论均保留局限，未读取最终50题或最终10个验收提示。']
    (directory/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
