"""B侧只读三模式正式权重benchmark；以文件方式运行，可指定独立运行时。"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

MODES=('none','dynamic','prealloc')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')


def orders():
    return list(itertools.permutations(MODES))


def summarized(rows,new_tokens):
    values=[r['seconds'] for r in rows]
    q=statistics.quantiles(values,n=4,method='inclusive')
    return dict(median_seconds=statistics.median(values),q1_seconds=q[0],q3_seconds=q[2],
        tokens_per_second=new_tokens/statistics.median(values),
        median_peak_extra_bytes=statistics.median(r['cuda_peak_extra_bytes'] for r in rows),
        runs=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    runtime=args.runtime_root.resolve();target=args.output.resolve()
    if target.exists():
        raise FileExistsError('使用新目录；禁止覆盖既有运行')
    target.mkdir(parents=True)
    sys.path.insert(0,str(runtime))
    import torch
    from ui.model_service import ModelService
    from src.inference.generate_prealloc import run_generate
    from src.inference.kv_cache import cache_nbytes
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    checkpoint=runtime/'data/models/member-B/finetune_model.pt'
    assert sha(checkpoint)=='b004ac286a2ed704a2de6b0ba74c990147141de7d96f2471b24bd5a24a788125'
    service=ModelService(device='cuda');service.load_model(checkpoint)
    model=service.model;limit=service.context_length
    assert limit==512
    tracked_before=subprocess.check_output(['git','status','--porcelain'],cwd=runtime,text=True)
    assert not tracked_before.strip()
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=runtime,text=True).strip()
    model_paths=['src/model/gpt.py','src/model/block.py','src/model/attention.py',
        'src/inference/generate.py','src/inference/generate_prealloc.py','src/inference/kv_cache_prealloc.py']
    report=dict(benchmark_source_sha256=sha(__file__),runtime_commit=revision,
        runtime_source_sha256={p:sha(runtime/p) for p in model_paths},checkpoint_sha256=sha(checkpoint),
        model_config=service.config,parameters=sum(p.numel() for p in model.parameters()),
        environment=dict(python=sys.version,torch=torch.__version__,device=torch.cuda.get_device_name(),
            platform=platform.platform(),threads=torch.get_num_threads(),
            cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,precision='FP32;no autocast'),
        protocol=dict(strategy='greedy',batch_size=1,warmups_per_mode_per_case=2,repeats_per_mode=6,
            timed_orders=[list(p) for p in orders()],
            timing='perf_counter_ns; CUDA synchronize before/after; cold request caches created inside each timed call, warm model/allocator',
            cache_policy='No cross-request buffer reuse in timing. Prealloc construction and zeroing are included.',
            not_timed='loading, encoding, input construction, output CPU transfer/equality checks, hook tracing, plotting and I/O',
            memory='CUDA allocated peak minus live model/input baseline, measured each run; not reserved memory or whole device usage',
            correctness='All three full output token sequences must agree before timing; every warmup/timed output also checked after timer.'),
        cases=[])
    tasks=runtime/'data/prepared/stack_queue/test.jsonl'
    short=json.loads(tasks.read_text(encoding='utf-8').splitlines()[0])
    short_ids=service.encode_prompt(short['prompt'])
    long_source=None
    stories=runtime/'data/prepared/stories/test.jsonl'
    for line in stories.read_text(encoding='utf-8').splitlines():
        row=json.loads(line);tokens=service.tokenizer.encode(row['text'])
        if len(tokens)>=480:
            long_source=row;long_tokens=tokens[:480];break
    assert long_source is not None
    long_ids=torch.tensor([long_tokens],dtype=torch.long,device='cuda')
    plans=[('task_prompt',short_ids,n) for n in (32,64,128,256,512)]
    plans += [('long480',long_ids,n) for n in (16,32,64,128)]
    prompts=dict(task_prompt=dict(source_id=short['id'],prompt=short['prompt'],token_ids=short_ids[0].tolist()),
        long480=dict(source_id=long_source['id'],source='First original test story with at least480 encoded tokens; first480 tokens used as a fixed stress prefix, not a story-quality evaluation.',token_ids=long_tokens))
    report['prompts']=prompts
    report['input_source_sha256']={p.relative_to(runtime).as_posix():sha(p) for p in (tasks,stories)}
    save(target/'plan.json',dict(**{k:v for k,v in report.items() if k!='cases'},
        planned_cases=[dict(prompt=name,prompt_tokens=ids.shape[1],new_tokens=n,
                            total_output_tokens=ids.shape[1]+n) for name,ids,n in plans],model_outputs_generated=False))

    def generate(mode,ids,n):
        return run_generate(mode,model,ids,n,strategy='greedy')

    def trace(mode,ids,n):
        steps=[]
        def hook(module,inputs,kwargs,result):
            width=inputs[0].shape[1]
            row=dict(step=len(steps),forward_input_tokens=width)
            if mode=='none':
                row.update(phase='prefill' if not steps else 'full_recompute',logical_cache_bytes=0,
                    cache_buffer_write_bytes=0,cat_output_bytes=0)
            elif mode=='dynamic':
                present=result[1]
                row.update(phase='prefill' if not steps else ('decode' if kwargs.get('past_kv') is not None else 'rebuild'),
                    logical_cache_bytes=cache_nbytes(present),
                    cat_output_bytes=cache_nbytes(present) if kwargs.get('past_kv') is not None else 0,
                    cache_buffer_write_bytes=0)
            else:
                cache=result[1]
                row.update(phase='prefill' if not steps else ('decode' if width==1 else 'rebuild'),
                    logical_cache_bytes=cache.valid_nbytes,physical_cache_bytes=cache.nbytes,
                    cache_buffer_write_bytes=cache.last_step_nbytes,cat_output_bytes=0)
            steps.append(row)
        handler=model.register_forward_hook(hook,with_kwargs=True)
        try:
            output=generate(mode,ids,n)
            torch.cuda.synchronize()
            values=output[0].tolist()
        finally:
            handler.remove()
        del output
        return values,steps

    for name,ids,n in plans:
        case=dict(prompt=name,prompt_tokens=ids.shape[1],new_tokens=n,
            crosses_window=ids.shape[1]+n>limit,total_output_tokens=ids.shape[1]+n,
            outputs={},traces={})
        for mode in MODES:
            output,steps=trace(mode,ids,n)
            case['outputs'][mode]=output
            case['traces'][mode]=steps
        case['all_three_equal']=all(case['outputs'][m]==case['outputs']['none'] for m in MODES)
        case['performance_eligible']=case['all_three_equal']
        if not case['all_three_equal']:
            case['status']='No timing: correctness failed; do not hide this case.'
            report['cases'].append(case);save(target/'progress.json',report)
            print(name,n,'CORRECTNESS FAILED; not timed',flush=True)
            continue
        expected=case['outputs']['none']
        for round_index in range(2):
            for mode in MODES[::1 if round_index==0 else -1]:
                output=generate(mode,ids,n);torch.cuda.synchronize()
                assert output[0].tolist()==expected
                del output
        rows={m:[] for m in MODES}
        for round_index,mode_order in enumerate(orders()):
            for mode in mode_order:
                torch.cuda.synchronize()
                baseline=torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                start=time.perf_counter_ns()
                output=generate(mode,ids,n)
                torch.cuda.synchronize()
                end=time.perf_counter_ns()
                peak=torch.cuda.max_memory_allocated()
                row=dict(round=round_index,mode_order=list(mode_order),seconds=(end-start)/1e9,
                    cuda_baseline_allocated_bytes=baseline,cuda_peak_allocated_bytes=peak,
                    cuda_peak_extra_bytes=peak-baseline)
                assert output[0].tolist()==expected, 'Timed output changed; do not accept timing as a valid comparison.'
                rows[mode].append(row)
                del output
        case['timings']={mode:summarized(rows[mode],n) for mode in MODES}
        case['relative_time_ratios']=dict(none_over_dynamic=case['timings']['none']['median_seconds']/case['timings']['dynamic']['median_seconds'],
            none_over_prealloc=case['timings']['none']['median_seconds']/case['timings']['prealloc']['median_seconds'],
            dynamic_over_prealloc=case['timings']['dynamic']['median_seconds']/case['timings']['prealloc']['median_seconds'])
        report['cases'].append(case);save(target/'progress.json',report)
        print(name,'P',ids.shape[1],'N',n,'equal; medians',
            {m:round(case['timings'][m]['median_seconds'],4) for m in MODES},flush=True)
    assert sha(checkpoint)==report['checkpoint_sha256']
    assert all(sha(runtime/p)==h for p,h in report['runtime_source_sha256'].items())
    assert subprocess.check_output(['git','status','--porcelain'],cwd=runtime,text=True)==tracked_before
    report['checks']=dict(runtime_and_checkpoint_unchanged=True,all_cases_equal=all(c['all_three_equal'] for c in report['cases']),
        timing_cases=sum(c['performance_eligible'] for c in report['cases']),planned_cases=len(plans),PPT_modified=False)
    save(target/'results.json',report)
    print('Formal V1 cache benchmark complete.',flush=True)


if __name__=='__main__':
    main()
