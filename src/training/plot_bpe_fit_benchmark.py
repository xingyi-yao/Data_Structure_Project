"""从严格配对BPE fit记录生成图表，不重新计时。"""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True)
    args=p.parse_args();target=args.input;r=json.loads((target/'results.json').read_text(encoding='utf-8'))
    fig,axes=plt.subplots(1,3,figsize=(14,4.6),layout='constrained')
    for name,color in [('reference','#155e75'),('incremental','#c2410c')]:
        rows=[c for c in r['cases'] if c['vocab_limit']==2048]
        axes[0].plot([c['documents'] for c in rows],[c['timings'][name]['median_seconds'] for c in rows],'o-',color=color,label=name)
        axes[0].fill_between([c['documents'] for c in rows],
            [c['timings'][name]['q1_seconds'] for c in rows],[c['timings'][name]['q3_seconds'] for c in rows],color=color,alpha=.15)
        rows=[c for c in r['cases'] if c['documents']==2048]
        axes[1].plot([c['vocab_limit'] for c in rows],[c['timings'][name]['median_seconds'] for c in rows],'o-',color=color,label=name)
    axes[0].set(xscale='log',yscale='log',xlabel='Training stories',ylabel='Median fit time (s)',title='Vocabulary limit: 2048')
    axes[1].set(yscale='log',xlabel='Vocabulary limit',ylabel='Median fit time (s)',title='Training stories: 2048')
    memory=r['memory']['backends']
    axes[2].bar(['reference','incremental'],[memory[k]['peak_python_bytes']/2**20 for k in ('reference','incremental')],color=['#155e75','#c2410c'])
    axes[2].set(ylabel='Peak Python tracked allocations (MiB)',title='Separate memory run: 512 stories, V1024')
    for ax in axes[:2]:ax.grid(alpha=.2,which='both');ax.legend(fontsize=8)
    fig.suptitle('BPE rule learning only | identical text/rules | 5 repeats on subsets, 3 on full corpus')
    fig.savefig(target/'bpe_fit_tradeoff.png',dpi=160);plt.close(fig)
    lines=['# BPE词表构建：严格性能对照','',
        '本实验比较C原BPETokenizer参考重计数实现，与B的数据准备增量实现。两者接收完全相同文本、目标词表大小、最低频次及相同ID并列规则。正式模型权重、数据和已冻结BPE词表没有改变；学习的是分词词表，不是重新训练语言模型。', '',
        '## 方法','',
        '只用17,906篇原审阅训练语料，不读取验证/测试来学习规则。这是V1当初学习词表的实际输入；后续语言模型训练扩充至97,434篇，仍使用该冻结词表。固定种子42打乱一次，使用嵌套128/512/2048篇子集，各测词表上限256/1024/2048；另用原顺序完整17,906篇、上限2048。每份输入均按真实流程用换行连接故事并附加固定96字符字母表，输入SHA与ID清单保留。', '',
        '每场景两算法先完整拟合一次核对，作为预热；随后交替先后顺序，子集各5轮、全量各3轮。CPU perf_counter_ns只测fit构造，循环GC仅在该调用内暂时关闭后恢复；编码、规则序列化和比较、I/O及绘图都不计入。每次计时输出的全部规则都在计时外再次核对。报告所有轮次、中位数及IQR，不选择最快一次。', '',
        '拟合前后检查源训练数据、冻结词表、两份模型及两种实现文件哈希不变；每个场景的全部规则/ID顺序一致，并对32篇训练文档和重叠字符探针做编码对拍及还原。完整17,906篇拟合规则还必须与现有V1冻结词表完全一致。', '',
        '## 实测','',
        '|篇数|目标词表|实际词表|正式轮次/方案|参考中位秒|增量中位秒|参考/增量|',
        '|---:|---:|---:|---:|---:|---:|---:|']
    for c in r['cases']:
        lines.append(f'|{c["documents"]}|{c["vocab_limit"]}|{c["actual_vocab_size"]}|{c["repeats"]}|{c["timings"]["reference"]["median_seconds"]:.4f}|{c["timings"]["incremental"]["median_seconds"]:.4f}|{c["reference_over_incremental"]:.2f}|')
    full=r['cases'][-1]
    lines += ['',f'完整原训练语料、2048词表：参考约{full["timings"]["reference"]["median_seconds"]:.3f}秒，增量约{full["timings"]["incremental"]["median_seconds"]:.3f}秒，耗时比{full["reference_over_incremental"]:.2f}。这是相同输入和目标下的词表拟合对照，不是413.28与110.98秒两次历史全流程耗时的直接比较。', '',
        '## 空间与算法取舍','',
        '另在512篇、V1024场景进行tracemalloc独立运行，不影响正式计时。只记录Python追踪到的内存，输入文本在追踪前已建好，不是RSS、GPU显存或全量17906篇的峰值。', '',
        '|方案|追踪到的峰值MiB|','|---|---:|']
    for name in ('reference','incremental'):
        lines.append(f'|{name}|{memory[name]["peak_python_bytes"]/2**20:.3f}|')
    lines += ['',
        '参考实现每次合并都重扫所有当前词段，统计相邻对并更新序列。增量实现先建频次表、词对到词段的倒排索引，再用惰性最大堆选择高频词对，只重算受影响词段，减少对无关内容的扫描；额外索引和堆记录需要空间。本内存场景的增量总峰值反而更低，因此不能只按辅助结构数量推断实际峰值，也不外推为全量语料一定更省内存。', '',
        '一次堆操作为O(log H)，但整个BPE不是因此就变成O(n log n)：仍有初始扫描、受影响词段的扫描/排序、多次更新与失效堆项清理。应按“减少重复工作，付出额外索引空间”解释。该实验比较完整增量方案，不是只替换堆这一项的消融，不能把全部收益单独归因于堆。', '',
        '![拟合时间和空间](bpe_fit_tradeoff.png)','',
        '## 可用于汇报的说法','',
        '“词表学习需要反复找出最常见的相邻token对。参考实现每轮重数全部词段；我们维护频次、受影响词段索引和堆，只更新变化部分。相同语料和规则下，两者构建的词表完全相同，拟合耗时如表所示；代价是维护更多辅助结构。”', '',
        '不要改称语言模型训练、编码速度或整个数据准备同比加速。所有测量来自当前单机、热进程，未固定CPU频率/亲和性，保留原始轮次以展示波动。PPT本轮不修改。', '',
        '## 复现','', '```powershell',"$env:PYTHONHASHSEED='42'",'python -m src.training.benchmark_bpe_fit --output outputs/bpe_fit_recheck',
        'python -m src.training.plot_bpe_fit_benchmark --input outputs/bpe_fit_recheck','```','',
        '使用新目录；程序拒绝覆盖旧结果。该命令只构建临时词表并保存测量记录，不写回已冻结词表或正式模型。']
    (target/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
    print('Saved strict BPE report and figure from existing JSON.',flush=True)


if __name__=='__main__':main()
