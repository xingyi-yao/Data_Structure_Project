"""从正式V1三模式已保存JSON绘图，不重测、不筛轮次。"""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

MODES=('none','dynamic','prealloc')
COLORS={'none':'#64748b','dynamic':'#0369a1','prealloc':'#c2410c'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    args=p.parse_args();target=args.input
    r=json.loads((target/'results.json').read_text(encoding='utf-8'))
    good=[c for c in r['cases'] if c['performance_eligible']]
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12.6,4.8),layout='constrained')
    for ax,name in zip(axes,('task_prompt','long480')):
        rows=[c for c in good if c['prompt']==name]
        for mode in MODES:
            x=[c['new_tokens'] for c in rows]
            ax.plot(x,[c['timings'][mode]['median_seconds']*1000 for c in rows],'o-',color=COLORS[mode],label=mode)
            ax.fill_between(x,[c['timings'][mode]['q1_seconds']*1000 for c in rows],
                [c['timings'][mode]['q3_seconds']*1000 for c in rows],color=COLORS[mode],alpha=.15)
        if rows:
            boundary=512-rows[0]['prompt_tokens']
            if min(x)<=boundary<=max(x):
                ax.axvline(boundary,ls=':',color='black',alpha=.5,label=f'P+N=512 (N={boundary})')
            ax.set(title=f'Fixed prefix: {rows[0]["prompt_tokens"]} tokens',xlabel='New tokens N',ylabel='Median request time (ms)')
            ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.suptitle('Formal V1 | FP32 CUDA, batch1 Greedy | 6 balanced rounds, IQR bands')
    fig.savefig(target/'v1_cache_timing.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12.6,4.8),layout='constrained')
    for ax,name in zip(axes,('task_prompt','long480')):
        rows=[c for c in good if c['prompt']==name]
        for mode in MODES:
            ax.plot([c['new_tokens'] for c in rows],
                [c['timings'][mode]['median_peak_extra_bytes']/2**20 for c in rows],
                'o-',color=COLORS[mode],label=mode)
        ax.set(title=f'Prefix: {rows[0]["prompt_tokens"]} tokens',xlabel='New tokens N',ylabel='Median peak extra allocated (MiB)')
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('GPU allocation peak above model/input baseline | includes temporary tensors, not only cache')
    fig.savefig(target/'v1_cache_peak_memory.png',dpi=160);plt.close(fig)
    # 同一个长提示N=64场景同时包含prefill、增量decode与窗口重建。
    focus=next(c for c in good if c['prompt']=='long480' and c['new_tokens']==64)
    fig,axes=plt.subplots(1,2,figsize=(12.6,4.8),layout='constrained')
    for mode in ('dynamic','prealloc'):
        steps=focus['traces'][mode]
        if mode=='dynamic':
            values=[s['logical_cache_bytes']/2**20 for s in steps]
            label='dynamic: valid K/V tensor payload'
        else:
            values=[s['physical_cache_bytes']/2**20 for s in steps]
            label='prealloc: full buffer capacity'
        axes[0].plot([s['step'] for s in steps],values,'-',label=label,color=COLORS[mode])
    axes[0].plot([s['step'] for s in focus['traces']['prealloc']],
        [s['logical_cache_bytes']/2**20 for s in focus['traces']['prealloc']],
        '--',label='prealloc: valid slice payload',color='#15803d')
    # 保留全部步骤数据，图只展示真正增量decode阶段；重建单独标注，不把重建混为1-token写入。
    for mode,key,label in [('dynamic','cat_output_bytes','dynamic: cat output payload'),
                           ('prealloc','cache_buffer_write_bytes','prealloc: new K/V writes')]:
        steps=[s for s in focus['traces'][mode] if s['phase']=='decode']
        axes[1].plot([s['step'] for s in steps],[s[key]/1024 for s in steps],'-',
            label=label,color=COLORS[mode])
    rebuilds=sum(s['phase']=='rebuild' for s in focus['traces']['prealloc'])
    axes[0].set(xlabel='Generation step (0-based)',ylabel='K/V payload / capacity (MiB)',title='Logical payload vs reserved cache capacity')
    axes[1].set(xlabel='Incremental decode step',ylabel='Payload written / copied (KiB)',title='Incremental decode only; full rebuild excluded')
    axes[1].annotate('8 KiB per step',xy=(24,8),xytext=(15,420),
                     arrowprops={'arrowstyle':'->','color':COLORS['prealloc']},color=COLORS['prealloc'],fontsize=9)
    for ax in axes:
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle(f'P=480, N=64 | {rebuilds} full-window rebuilds | per-step data saved for all phases')
    fig.savefig(target/'v1_cache_storage_and_copy.png',dpi=160);plt.close(fig)
    lines=['# 正式V1三模式缓存benchmark','',
        '本轮由B增加只读测量入口，在独立C代码树2ede454上运行；该树与当前main的0fb483e相同。未修改A/C实现、生成协议、权重或PPT。正式模型为V1微调权重，4层4头、256维、词表2048、上下文512，4,339,200参数。完整环境、输入、代码/权重哈希、每轮耗时和逐步缓存记录见results.json。', '',
        '## 先固定条件，再检查正确性','',
        'FP32、无autocast、CUDA matmul TF32关闭、batch1、Greedy。短提示为原50题测试集第一题，编码32-token；长提示按原测试故事顺序取首篇至少480-token文本的前480-token，作为固定长度压力输入，不做语义评分。短提示生成32/64/128/256/512-token，长提示生成16/32/64/128-token，共9场景；输出前固定plan.json，未按效果选题或改种子。', '',
        '每场景先用三模式原完整生成入口对拍全部token，再每模式预热2次。正式计时采用三模式的全部6个排列各一次，使每模式在每个先后位置出现两次。每次请求重新构造缓存，预分配的创建/清零计入耗时；模型和CUDA分配器为热态，不称冷启动。CPU perf_counter_ns计时前后CUDA同步，记录6轮原始值与中位数、四分位带。每个计时结果在计时结束后再次逐token核对。', '',
        '加载、编码、输入构造、输出搬CPU/比较、forward hook跟踪和绘图不计时。hook只用于另一遍正确性/缓存观测，计时期间移除。未改变GPU功耗/频率策略，结论限当前单机环境。', '',
        f'正确性：{sum(c["all_three_equal"] for c in r["cases"])}/{len(r["cases"])}场景三路完整输出一致。若不一致，工具保留失败场景且不计时，不删除后当全部成功。', '',
        '## 三模式请求耗时','',
        '|提示token|新token|窗口重建次数|无缓存ms|动态ms|预分配ms|无缓存/动态|动态/预分配|',
        '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for c in r['cases']:
        if not c['performance_eligible']:
            lines.append(f'|{c["prompt_tokens"]}|{c["new_tokens"]}|—|不计时|输出不一致|输出不一致|—|—|')
            continue
        values=[c['timings'][m]['median_seconds']*1000 for m in MODES]
        rebuilds=sum(s['phase']=='rebuild' for s in c['traces']['prealloc'])
        ratios=c['relative_time_ratios']
        lines.append(f'|{c["prompt_tokens"]}|{c["new_tokens"]}|{rebuilds}|'+ '|'.join(f'{v:.3f}' for v in values)+f'|{ratios["none_over_dynamic"]:.3f}|{ratios["dynamic_over_prealloc"]:.3f}|')
    lines += ['',
        '比值大于1表示分母模式更快，小于1表示分母更慢。所有结果对应完整请求，不能把每步复制量下降当成总耗时同比下降；小模型、batch1的Python调度、算子启动、投影、注意力及采样等成本仍在。本轮未做算子级profiling，不能锁定某项为唯一瓶颈。不同模式比较微小差距时应结合原始轮次与IQR，不从中位数单点宣称普遍优势。', '',
        '本机实测摘要：9场景动态缓存较无缓存的中位耗时比约1.026至1.092，即收益有限；预分配在9场景都比动态版略慢，不能宣称预分配端到端加速。跨窗场景动态增量峰值约23.509MiB、预分配约19.509MiB；短请求预分配反而更占空间。其可验证价值是减少增量缓存复制、固定缓存容量以及特定场景的峰值取舍，不能扩展为所有输入更省显存。', '',
        '![耗时曲线](v1_cache_timing.png)','',
        '## 显存与缓存占用','',
        '每轮先记录活跃模型/输入的CUDA allocated基线，再重置峰值统计。报告max_memory_allocated减基线的增量峰值，包含logits、attention中间张量、缓存和拼接等短时对象；不是仅KV的占用，也不是整个设备显存或CUDA reserved。它与下面逐步缓存payload/容量分开。', '',
        '|提示token|新token|无缓存增量峰值MiB|动态MiB|预分配MiB|', '|---:|---:|---:|---:|---:|']
    for c in good:
        lines.append(f'|{c["prompt_tokens"]}|{c["new_tokens"]}|'+ '|'.join(f'{c["timings"][m]["median_peak_extra_bytes"]/2**20:.3f}' for m in MODES)+'|')
    lines += ['',
        'V1每个有效位置的K+V payload为2×4层×4头×64维×4字节=8192字节；预分配512位置物理缓冲为4MiB。动态KV按当前有效长度增长，短输入占用更小。预分配有效切片payload不等于实际已分配缓冲；二者均记录，不用切片大小冒充物理容量。', '',
        '增量decode时，动态版cat输出包含旧+新K/V，payload随历史长度增长；预分配只向新位置写8192字节。首轮动态KV直接返回新算K/V，不发生cat，不能计作同一种复制；重建时预分配会写整个512窗口。逐步JSON保留prefill/decode/rebuild所有阶段，图的复制对照仅取增量decode，不隐去重建成本。', '',
        '![显存峰值](v1_cache_peak_memory.png)','', '![缓存容量和复制量](v1_cache_storage_and_copy.png)','',
        '## 为什么跨窗口后收益可能下降','',
        '当历史超512时，三种模式都使用最后512-token并重新编号位置。缓存版不能只裁掉旧K/V冒充等价，会重建整窗；一旦每步都在滑动，每一步都重新prefill，增量decode的优势不再持续。最后一次forward缓存的是预测当前新token前的历史：P+N=512的场景不等同于已经发生重建；实际次数以hook记录为准。', '',
        '理论上，固定模型宽度，动态每步缓存拼接量Θ(t)，预分配增量写入Θ(1)；但注意力仍访问t个历史位置，整个解码步不因此变成Θ(1)。缓存使用空间Θ(L·H·T·d)，无缓存没有持久KV但仍有计算中间张量。', '',
        '## 交付给C与后续PPT口径','',
        '- 现在有正式V1、三模式、多个长度、窗口内/外、公平重复计时、缓存占用和原始数据，补充原单次界面计时的证据缺口。该证据不要求修改现有界面。',
        '- 可以讲“预分配减少历史K/V反复复制”，是否更快按实际曲线回答；指定场景的结果须同时标设备、P、N与是否重建，不只挑最快轮次。',
        '- 耗时图保持全部预定场景，微小或负收益也保留，用来说明结构复杂度与端到端性能的区别；PPT本轮不编辑，A/C页面由其本人决定呈现。',
        '- 既有prefill严格零误差测试的4.768e-7失败仍未处理。本次输出对拍成功不等于该回归测试已修复，保留在c_v1_compatibility报告中。', '',
        '## 复现','', '在带A/C预分配实现的代码树作为runtime，使用已支持CUDA的Python。为避免Python提前绑定错误的src包，建议按文件运行：', '',
        '```powershell','python src/training/benchmark_v1_cache_modes.py --runtime-root <带预分配实现的代码目录> --output outputs/v1_cache_recheck',
        'python src/training/plot_v1_cache_modes.py --input outputs/v1_cache_recheck','```','',
        '输出目录必须不存在，工具不覆盖历史。脚本不训练模型、不改缓存实现；图和报告只从JSON重建，不重新选择样例或轮次。']
    (target/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
    print('Saved3 figures and full V1 cache report from existing data.',flush=True)


if __name__=='__main__':
    main()
