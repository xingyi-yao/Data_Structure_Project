"""B侧故事展示包装：保留原始输出，只选择句末展示；不改C生成器。"""
import argparse
import json
import re
import time
from pathlib import Path
import torch
from config import PROJECT_ROOT
from src.inference.generate import generate, get_context_length
from src.optimization.benchmark import seeded, synchronize
from .checkpoint import load_checkpoint
from .trainer import file_hash
from .prepare_data import write_json


def sentence_boundaries(text, prompt=''):
    """英文句末启发式；排除常见称谓缩写及未闭合双引号，不宣称语义完结。"""
    for match in re.finditer(r'[.!?]+["\')\]]*(?=\s|$)', text):
        end = match.end()
        prefix = text[:end]
        if re.search(r'\b(?:Mr|Mrs|Ms|Dr|Prof|St)\.$', prefix.rstrip("\"')]"), re.I):
            continue
        if (prompt.count('"') + prefix.count('"')) % 2:
            continue
        yield end


def select_display(raw, base_prefix, prompt=''):
    ends = list(sentence_boundaries(raw, prompt))
    after = [end for end in ends if end >= len(base_prefix)]
    if after:
        end, reason = after[0], 'sentence_boundary_after_base_budget'
    elif ends:
        end, reason = ends[-1], 'last_complete_sentence_within_hard_budget'
    else:
        return dict(displayed_text=raw, stop_reason='hard_budget_no_detected_sentence_boundary',
                    sentence_boundary_detected=False, omitted_characters=0)
    return dict(displayed_text=raw[:end], stop_reason=reason,
                sentence_boundary_detected=True, omitted_characters=len(raw)-end)


def generate_story(model, tokenizer, prompt, *, base_tokens=192, hard_tokens=256,
                   temperature=.7, top_k=20, seed=42):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('故事开头不能为空')
    if type(base_tokens) is not int or type(hard_tokens) is not int or not 1 <= base_tokens <= hard_tokens:
        raise ValueError('要求1 <= base_tokens <= hard_tokens')
    device = next(model.parameters()).device
    prompt_ids = tokenizer.encode(prompt)
    # 不让本包装的追加预算挤出开头，长输入由调用者明确缩短或调整预算。
    if len(prompt_ids) + hard_tokens > get_context_length(model):
        raise ValueError('提示与硬预算超过上下文；请缩短提示或降低预算，禁止静默丢失故事开头')
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with seeded(seed, device):
        synchronize(device)
        start = time.perf_counter()
        output = generate(model, ids, hard_tokens, temperature, top_k, True, strategy='sample')
        synchronize(device)
        seconds = time.perf_counter()-start
    new_ids = output[0, len(prompt_ids):].tolist()
    raw = tokenizer.decode(new_ids)
    display = select_display(raw, tokenizer.decode(new_ids[:base_tokens]), prompt)
    return dict(prompt=prompt, raw_continuation=raw, **display,
                generated_token_ids=new_ids, actual_generated_tokens=len(new_ids),
                generation_seconds=seconds, tokens_per_second=len(new_ids)/seconds,
                settings=dict(base_tokens=base_tokens, hard_tokens=hard_tokens, temperature=temperature,
                              top_k=top_k, seed=seed, use_kv_cache=True),
                natural_story_end_detected=False,
                note='Full hard budget generated once. Display is an unchanged prefix ending at a heuristic sentence boundary; this is not semantic completion or EOS. Timing counts all generated tokens.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--prompt')
    parser.add_argument('--prompts',type=Path)
    parser.add_argument('--output',type=Path,default=PROJECT_ROOT/'outputs/story_display.json')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--base-tokens',type=int,default=192)
    parser.add_argument('--hard-tokens',type=int,default=256)
    args=parser.parse_args()
    if bool(args.prompt)==bool(args.prompts):
        parser.error('必须且只能提供prompt或prompts文件')
    if args.output.exists():
        raise FileExistsError('使用新输出路径，保留历史输出')
    torch.set_num_threads(2)
    model, tokenizer, state=load_checkpoint(args.checkpoint,args.device)
    rows=json.loads(args.prompts.read_text(encoding='utf-8')) if args.prompts else [dict(id='interactive',prompt=args.prompt)]
    records=[dict(id=row['id'],**generate_story(model,tokenizer,row['prompt'],base_tokens=args.base_tokens,hard_tokens=args.hard_tokens)) for row in rows]
    write_json(args.output,dict(checkpoint=str(args.checkpoint),checkpoint_sha256=file_hash(args.checkpoint),
        device=args.device,stage=state.get('stage'),records=records))
    lines=['# B侧句末展示与完整原文','','句末处理只改变展示终点，不表示故事语义已经结束；JSON保留所有实际生成token及耗时。','']
    for row in records:
        lines += ['## '+row['id'],'',row['prompt'],'','展示：','```text',row['displayed_text'].rstrip(),'```','',
                  '原因：'+row['stop_reason'],'','完整原文：','```text',row['raw_continuation'].rstrip(),'```','']
    args.output.with_suffix('.md').write_text('\n'.join(lines),encoding='utf-8')
    if args.prompt:
        print(records[0]['displayed_text'])
    print(json.dumps(dict(output=str(args.output),count=len(records),sentence_boundaries=sum(r['sentence_boundary_detected'] for r in records))))


if __name__=='__main__':
    main()
