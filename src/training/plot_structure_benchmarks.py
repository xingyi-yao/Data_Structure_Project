"""仅用已保存数据绘图和生成报告，不重新计时或选择性丢弃轮次。"""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from config import PROJECT_ROOT


def median(case, mode, backend):
    return case[mode]['measurements'][backend]['median_seconds']


def plot(target):
    data=json.loads((target/'results.json').read_text(encoding='utf-8'))
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.8),layout='constrained')
    for duplicate,color in zip((0.,.5,.9),('#155e75','#c2410c','#6d28d9')):
        rows=[r for r in data['deduplication'] if r['duplicate_fraction']==duplicate]
        for backend,style in [('list','-'),('set','--')]:
            for ax,mode in zip(axes,('core','end_to_end')):
                values=[median(r,mode,backend)*1000 for r in rows]
                lows=[r[mode]['measurements'][backend]['q1_seconds']*1000 for r in rows]
                highs=[r[mode]['measurements'][backend]['q3_seconds']*1000 for r in rows]
                ax.plot([r['records'] for r in rows],values,marker='o',ls=style,color=color,
                        label=f'{backend}, {duplicate:.0%} duplicates')
                ax.fill_between([r['records'] for r in rows],lows,highs,color=color,alpha=.09)
    for ax,title in zip(axes,('Lookup with precomputed fingerprints','Fingerprint computation + lookup')):
        ax.set(xscale='log',yscale='log',xlabel='Input records',ylabel='Median time (ms)',title=title)
        ax.grid(alpha=.2,which='both')
    axes[0].legend(fontsize=8)
    fig.suptitle('Deduplication: identical ordered results | 7 repeats, IQR bands | CPU')
    fig.savefig(target/'dedup_timing.png',dpi=160)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.6),layout='constrained')
    rows=[r for r in data['deduplication'] if r['duplicate_fraction']==0]
    for backend,color in [('list','#155e75'),('set','#c2410c')]:
        ax.plot([r['records'] for r in rows],
                [r['shallow_seen_container_bytes'][backend]/1024 for r in rows],'o-',label=backend,color=color)
    ax.set(xscale='log',yscale='log',xlabel='Unique fingerprints',ylabel='Seen-container size (KiB)',
           title='Lookup speed has a memory cost')
    ax.text(.02,.97,'Shallow containers only; shared strings/output excluded',transform=ax.transAxes,
            va='top',fontsize=8)
    ax.legend(loc='lower right');ax.grid(alpha=.2,which='both')
    fig.savefig(target/'dedup_container_memory.png',dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4.8),layout='constrained')
    actual=data['fifo'][0]
    axes[0].bar(['list','deque'],[median(actual,'timing',k)*1e6/actual['requests'] for k in ('list','deque')],
                color=['#155e75','#c2410c'])
    axes[0].set(title=f'Real training queues ({actual["requests"]} requests)',ylabel='Median microseconds / request')
    axes[0].text(.02,.97,'3-10 operations; fresh queue per request',transform=axes[0].transAxes,
                 va='top',fontsize=8)
    for ax,workload,title in zip(axes[1:],('fill_then_drain','steady_occupancy'),('Fill, then drain','16,384 FIFO cycles after fill')):
        rows=[r for r in data['fifo'] if r['workload']==workload]
        for backend,color in [('list','#155e75'),('deque','#c2410c')]:
            ax.plot([r['max_occupancy'] for r in rows],
                    [median(r,'timing',backend)*1000 for r in rows],'o-',label=backend,color=color)
            ax.fill_between([r['max_occupancy'] for r in rows],
                [r['timing']['measurements'][backend]['q1_seconds']*1000 for r in rows],
                [r['timing']['measurements'][backend]['q3_seconds']*1000 for r in rows],color=color,alpha=.12)
        ax.set(xscale='log',yscale='log',xlabel='Maximum queue occupancy',ylabel='Median workload time (ms)',title=title)
        ax.legend();ax.grid(alpha=.2,which='both')
    fig.suptitle('FIFO: actual short tasks vs synthetic scalability | CPU, 7 repeats')
    fig.savefig(target/'fifo_timing.png',dpi=160)
    plt.close(fig)
    focus=next(r for r in data['deduplication'] if r['records']==16000 and r['duplicate_fraction']==0)
    burst=next(r for r in data['fifo'] if r['workload']=='fill_then_drain' and r['max_occupancy']==65536)
    steady=next(r for r in data['fifo'] if r['workload']=='steady_occupancy' and r['max_occupancy']==65536)
    lines=['# 补充实验：哈希去重与FIFO数据结构选型','',
        '本实验只补充数据结构正确性与CPU性能证据，不重新训练、不修改生产后端、不改变数据标签和V1权重。所有原始轮次、输入计划、ID、输出校验值及环境在results.json。', '',
        '## 实验协议','',
        '种子42、启动前PYTHONHASHSEED=42；每方案2轮预热、7轮正式计时，交替先后，每次调用新建容器。计时器perf_counter_ns；只在计时调用内关闭循环GC，结束恢复。读取、造输入、对拍、绘图和I/O不计时。未固定CPU亲和性，缓存为热态，不能声称无系统噪声。曲线显示中位数与四分位带，原始值不删。', '',
        '## 一、列表与哈希集合去重','',
        '从97,434篇V1训练故事中用固定种子取16,000篇互异故事作为池。规模250/1000/4000/16000，构造0%/50%/90%重复比例，每条输入的来源和顺序保存。使用同一个生产fingerprint函数（小写、词提取、SHA256）定义重复；不同语义但相似故事不作语义去重。按首次出现保留原顺序，两后端及两计时模式的输出下标全部相同。', '',
        '已有指纹模式不计共同的指纹计算；完整流程模式逐条计算相同指纹再查找，包含该共同成本。下载和前期ASCII清洗不是本实验计时范围。已有指纹字符串的哈希会被预热和复用，此模式不是冷哈希实验。', '',
        '|输入篇数|重复比例|唯一篇数|已有指纹：列表ms|集合ms|完整流程：列表ms|集合ms|',
        '|---:|---:|---:|---:|---:|---:|---:|']
    for r in data['deduplication']:
        values=[median(r,mode,backend)*1000 for mode in ('core','end_to_end') for backend in ('list','set')]
        lines.append(f'|{r["records"]}|{r["duplicate_fraction"]:.0%}|{r["unique"]}|'+ '|'.join(f'{v:.4f}' for v in values)+'|')
    lines += ['',
        f'代表场景（16,000篇、无重复）：已有指纹查找列表/集合中位耗时比为{median(focus,"core","list")/median(focus,"core","set"):.2f}；包含共同指纹计算后为{median(focus,"end_to_end","list")/median(focus,"end_to_end","set"):.2f}。比值仅适用于本场景，不把查找加速说成整个数据准备或训练同比加速。', '',
        f'空间取舍：该场景增量构建的seen列表浅容器为{focus["shallow_seen_container_bytes"]["list"]:,}字节，seen集合为{focus["shallow_seen_container_bytes"]["set"]:,}字节。只计sys.getsizeof容器，不含共享输入字符串及输出下标，不是进程峰值内存。两方案都需保存唯一指纹，集合用额外槽位换平均查找速度。', '',
        '复杂度：以n条输入、u个唯一指纹计，列表查找最坏累计O(nu)，全唯一时O(n²)；集合预期查找/插入O(1)，累计预期O(n)，但不保证所有哈希情形最坏O(1)。两者seen空间O(u)。完整流程还包含遍历全文和计算指纹的共同成本，不能忽略文本长度。', '',
        '工程结论：项目已经使用集合表达“是否见过该指纹”。本实验给既有选型补充证据，不是本轮将生产代码由列表升级成集合。', '',
        '![去重耗时](dedup_timing.png)','', '![去重容器空间](dedup_container_memory.png)','',
        '## 二、列表FIFO与deque','',
        f'首先核对全部训练/验证/测试队列题，共{data["checks"]["real_queue_labels_checked"]}条：所有移除值、最终状态、生产simulate结果和已保存答案一致。真实计时采用{actual["requests"]}条训练队列题（每题3至10步），每题新建队列，不拿单个长队列冒充真实任务。', '',
        '压力实验另测先填充再清空，以及初始填充后16,384轮出队/入队，容量16/128/1024/8192/65536。输入计划固定在计时外；计时含初始填充、循环和返回最终状态。列表直接返回原列表，deque转列表，符合统一列表结果接口，不给列表额外加复制成本。压力输入是合成规模实验，不是模型训练或测试题。', '',
        '|负载|规模|列表中位ms|deque中位ms|列表/deque耗时比|', '|---|---:|---:|---:|---:|']
    for r in data['fifo']:
        a,b=median(r,'timing','list'),median(r,'timing','deque')
        lines.append(f'|{r["workload"]}|{r.get("max_occupancy",r.get("requests"))}|{a*1000:.4f}|{b*1000:.4f}|{a/b:.2f}|')
    a,b=median(actual,'timing','list'),median(actual,'timing','deque')
    lines += ['',f'真实短题：列表约{a*1e6/actual["requests"]:.3f}微秒/题，deque约{b*1e6/actual["requests"]:.3f}微秒/题。这是整批中位数除以题数，不是逐题时延分位数。', '',
        f'65,536元素填满再清空：列表/deque耗时比{median(burst,"timing","list")/median(burst,"timing","deque"):.2f}；相同容量下固定循环实验比值{median(steady,"timing","list")/median(steady,"timing","deque"):.2f}。不要把压力实验比值写成实际短题或GPU训练收益。', '',
        '复杂度：列表append为摊还O(1)，pop(0)需搬移后续引用，随当前队列长度为O(q)；deque两端操作O(1)。填充n项再清空，列表搬移总量Θ(n²)，deque总操作Θ(n)。稳定容量q、k轮出入队时，列表Θ(q+kq)，dequeΘ(q+k)，返回最终列表另有Θ(q)。', '',
        '工程结论：deque更适合有较长FIFO状态的扩展；当前仅3至10步的标签生成以实测短题为准，不承诺收益。生产simulate仍使用原列表，数据和标签哈希未变，模型49/50也不因本实验改变。', '',
        '![FIFO耗时](fifo_timing.png)','',
        '## PPT如何呈现','',
        '- 主讲仍以窗口存储选型为B主线；补充一张“去重用集合、长FIFO用deque”的结果卡，附录提供两张耗时图和容器空间图。',
        '- 每项按“同一功能→两个结构→理论预测→对拍→规模实测→取舍”讲，避免只报一个最快倍数。',
        '- 哈希查找优势配合集合容器空间成本；FIFO同时展示真实短题和压力输入，解释复杂度优势何时才重要。',
        '- 本实验是数据准备/标准答案生成的结构对照，和神经模型的学习效果、推理速度分别陈述。', '',
        '## 复现','', '```powershell', "$env:PYTHONHASHSEED='42'", 'python -m src.training.structure_benchmarks --output outputs/structure_benchmarks_recheck',
        'python -m src.training.plot_structure_benchmarks --output outputs/structure_benchmarks_recheck','```','',
        '使用新目录，工具拒绝覆盖已有最终结果。正式图仅从保存的JSON绘制，没有为追求好看而重测或删除轮次。']
    (target/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
    print('Saved3 figures and Chinese report from existing JSON.',flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=PROJECT_ROOT/'docs/experiments/structure_benchmarks')
    plot(p.parse_args().output)
