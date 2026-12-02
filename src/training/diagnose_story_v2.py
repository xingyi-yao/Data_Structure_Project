"""V2只读诊断：数据/接口/缓存对拍、同来源泛化与开头消融；不训练、不用最终留出。"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import hashlib
import json
import random
import re
import urllib.request
from pathlib import Path
import torch
from torch.nn import functional as F
from config import PROJECT_ROOT
from src.tokenizer import load_tokenizer
from src.inference.generate import generate
from src.optimization.benchmark import seeded
from ui.model_service import ModelService
from .checkpoint import load_checkpoint
from .dataset import DocumentDataset
from .document_encoding import make_document_encoder
from .prepare_data import read_jsonl,write_json,write_jsonl,normalize,fingerprint,ALPHABET
from .audit_story_prompts import seen_openings,words


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def opening(text):return re.split(r'(?<=[.!?])\s+',text)[0]


def reserved_openings(root):
    paths=[root/f'data/prepared/stories/{name}' for name in ('development_prompts.json','acceptance_prompts.json','acceptance_prompts_unseen.json')]
    paths += [root/'data/prepared/story_v2/development_prompts.json',root/'data/prepared/story_v2/final_story_prompts.json']
    return {words(row['prompt']) for path in paths for row in json.loads(path.read_text(encoding='utf-8'))}


def fresh_holdout(root,tokenizer,target):
    manifest=target/'holdout_manifest.json'
    output=target/'holdout.jsonl'
    if manifest.exists():
        data=json.loads(manifest.read_text(encoding='utf-8'))
        assert sha(output)==data['sha256']
        rows=read_jsonl(output)
        assert not any(words(r['text'])[:len(p)]==p for r in rows for p in reserved_openings(root))
        return rows
    meta=json.loads((root/'data/sources/tinystories/stories_gpt4_30k.metadata.json').read_text(encoding='utf-8'))
    start=meta['downloaded_prefix_bytes'];end=start+1024*1024-1
    request=urllib.request.Request(meta['source_url']+f'?range_start={start}',
        headers={'Range':f'bytes={start}-{end}','User-Agent':'B-readonly-diagnostic'})
    with urllib.request.urlopen(request,timeout=90) as response:
        content_range=response.headers.get('Content-Range','')
        if response.status!=206 or not content_range.startswith(f'bytes {start}-'):
            raise ValueError('需要固定来源下一段的真实Range响应')
        payload=response.read()
    # 跨段第一个片段可能不是完整故事，末片也可能未结束；两端都丢弃。
    segments=payload.split(b'<|endoftext|>')[1:-1]
    original=read_jsonl(root/'data/prepared/stories/train_expanded_100k.jsonl.gz')
    gpt4=read_jsonl(root/'data/prepared/story_v2/train_gpt4_reviewed.jsonl.gz')
    forbidden={r['fingerprint'] for r in original+gpt4}
    for split in ('val','test'):
        forbidden.update(r['fingerprint'] for r in read_jsonl(root/f'data/prepared/stories/{split}.jsonl'))
    encode=make_document_encoder(tokenizer);candidates=[];seen=set();reserved=reserved_openings(root)
    for segment in segments:
        text=normalize(segment.decode('utf-8'));key=fingerprint(text)
        if not 300<=len(text)<=2400 or set(text)-set(ALPHABET) or key in forbidden or key in seen:continue
        text_words=words(text)
        if any(text_words[:len(p)]==p for p in reserved):continue
        ids=encode(text)
        sentences=re.split(r'(?<=[.!?])\s+',text)
        normalized=[re.sub(r'\W+',' ',s.lower()).strip() for s in sentences]
        if not 128<=len(ids)<=513 or len(sentences)<5 or text.count('"')%2 or len(set(normalized))!=len(normalized):continue
        if text[-1] not in '.!?"\'' and not text.lower().endswith('the end'):continue
        seen.add(key)
        candidates.append(dict(id='diagnostic-'+hashlib.sha256(text.encode()).hexdigest()[:20],text=text,fingerprint=key,prompt=opening(text)))
    seen_starts=seen_openings([r['prompt'] for r in candidates],[r['text'] for r in original+gpt4])
    chosen=[r for r in candidates if words(r['prompt']) not in seen_starts][:32]
    if len(chosen)!=32:raise ValueError(f'独立候选不足32，实际{len(chosen)}；不放宽规则后偷偷使用')
    write_jsonl(output,chosen)
    write_json(manifest,dict(source=meta['source_url'],range_start=start,range_end=end,content_range=content_range,
        downloaded_bytes=len(payload),downloaded_sha256=hashlib.sha256(payload).hexdigest(),
        selection='First32 complete structurally eligible stories after old downloaded prefix, excluding all ancestral training and old val/test full fingerprints, and any ancestral training-document opening match. No model outputs used.',
        documents=32,sha256=sha(output),training_overlap=0,old_validation_test_overlap=0,training_opening_overlap=0,
        role='Diagnostic holdout only, never training and not the previously frozen final acceptance set.',license='CDLA-Sharing-1.0'))
    return chosen


def generate_one(model,tokenizer,prompt,tokens=96,cache=True,strategy='sample'):
    device=next(model.parameters()).device
    ids=torch.tensor([tokenizer.encode(prompt)],dtype=torch.long,device=device)
    if ids.shape[1]+tokens>model.context_length:raise ValueError('诊断禁止滑掉开头')
    with seeded(42,device):out=generate(model,ids,tokens,.7,20,cache,strategy=strategy)
    return dict(prompt=prompt,generated_ids=out[0,ids.shape[1]:].tolist(),
        continuation=tokenizer.decode(out[0,ids.shape[1]:].tolist()),strategy=strategy,use_kv_cache=cache,new_tokens=tokens)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=PROJECT_ROOT/'checkpoints/stories_v2_gpt4_extension_8000/pretrain_best.pt')
    parser.add_argument('--output-dir',type=Path,default=PROJECT_ROOT/'docs/experiments/story_v2_diagnosis')
    args=parser.parse_args();root=PROJECT_ROOT;target=args.output_dir
    if (target/'results.json').exists():raise FileExistsError('诊断已完成，不覆盖原始结果')
    target.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    model,tokenizer,state=load_checkpoint(args.checkpoint,'cuda');model.eval()
    assert tokenizer.to_dict()==load_tokenizer(root/'data/prepared/tokenizer_bpe2048.json').to_dict()
    print('phase1: fixed checkpoint/tokenizer loaded; selecting independent same-source holdout',flush=True)
    holdout=fresh_holdout(root,tokenizer,target)
    train=read_jsonl(root/'data/prepared/story_v2/train_gpt4_reviewed.jsonl.gz')
    encode=make_document_encoder(tokenizer);rng=random.Random(20261202);rng.shuffle(train)
    buckets={};lengths={}
    for row in train:
        n=len(encode(row['text']));buckets.setdefault(n//64,[]).append(row);lengths[row['id']]=n
    matched=[]
    for row in holdout:
        n=len(encode(row['text']));key=n//64
        assert buckets.get(key),'同长度档训练样本不足'
        matched.append(buckets[key].pop())
    write_jsonl(target/'matched_training_32.jsonl',matched)
    print('phase2: checking actual x/y, encoding, padding and teacher-forced losses',flush=True)
    results=[];production_errors=[]
    with torch.inference_mode():
        for split,rows in [('training',matched),('same_source_unseen',holdout)]:
            for row in rows:
                ids=tokenizer.encode(row['text']);assert ids==encode(row['text']) and tokenizer.decode(ids)==row['text']
                x=torch.tensor([ids[:-1]],device='cuda');y=torch.tensor(ids[1:],device='cuda')
                logits,loss=model(x,y.unsqueeze(0));nll=F.cross_entropy(logits[0],y,reduction='none')
                px,py=DocumentDataset([row],tokenizer,512).get_batch(1,'cuda',torch.Generator().manual_seed(42))
                assert px[0,:len(ids)-1].tolist()==ids[:-1]
                assert py[0,:len(ids)-1].tolist()==ids[1:] and (py[0,len(ids)-1:]==-100).all()
                plogits,ploss=model(px,py)
                diff=float((plogits[0,:len(ids)-1]-logits[0]).abs().max())
                production_errors.append(diff)
                torch.testing.assert_close(ploss,loss,rtol=1e-4,atol=2e-5)
                ws=torch.tensor([tokenizer.tokens[v].isspace() for v in ids[1:]],device='cuda')
                k=len(tokenizer.encode(opening(row['text'])))
                altered=x.clone();altered[:,:k]=tokenizer.encode(' ')[0]
                anll=F.cross_entropy(model(altered)[0][0],y,reduction='none')
                begin=min(k-1,len(ids)-2);stop=min(begin+32,len(y))
                row_result=dict(id=row['id'],split=split,tokens=len(ids),opening_tokens=k,
                    total_loss=float(nll.sum()),targets=len(y),correct_top1=int((logits[0].argmax(-1)==y).sum()),
                    whitespace_targets=int(ws.sum()),whitespace_loss=float(nll[ws].sum()),
                    nonwhitespace_targets=int((~ws).sum()),nonwhitespace_loss=float(nll[~ws].sum()),
                    opening_ablation_first32_loss=float(anll[begin:stop].mean()),
                    full_opening_first32_loss=float(nll[begin:stop].mean()),
                    opening_ablation_delta=float((anll[begin:stop]-nll[begin:stop]).mean()))
                if len(results)<4:
                    with torch.autocast(device_type='cuda',dtype=torch.bfloat16):_,bfloss=model(x,y.unsqueeze(0))
                    row_result['bf16_minus_fp32_loss']=float(bfloss-loss)
                results.append(row_result)
    groups={}
    for split in ('training','same_source_unseen'):
        rows=[r for r in results if r['split']==split];total=sum(r['targets'] for r in rows)
        groups[split]=dict(documents=len(rows),mean_tokens=sum(r['tokens'] for r in rows)/len(rows),
            token_ce=sum(r['total_loss'] for r in rows)/total,top1_accuracy=sum(r['correct_top1'] for r in rows)/total,
            whitespace_fraction=sum(r['whitespace_targets'] for r in rows)/total,
            whitespace_ce=sum(r['whitespace_loss'] for r in rows)/sum(r['whitespace_targets'] for r in rows),
            nonwhitespace_ce=sum(r['nonwhitespace_loss'] for r in rows)/sum(r['nonwhitespace_targets'] for r in rows),
            opening_ablation_mean_delta=sum(r['opening_ablation_delta'] for r in rows)/len(rows))
    print('phase3: full/cache/C-service comparisons on actual8-layer weights',flush=True)
    dev=json.loads((root/'data/prepared/story_v2/development_prompts.json').read_text(encoding='utf-8'))
    cache_checks=[];samples=[]
    with torch.inference_mode():
        for width in (16,128,510):
            ids=torch.randint(tokenizer.vocab_size,(1,width),device='cuda')
            full=model(ids)[0][:,-1]
            _,past=model(ids[:,:-1],use_cache=True)
            cached=model(ids[:,-1:],past_kv=past,use_cache=True)[0][:,-1]
            torch.testing.assert_close(full,cached,rtol=1e-4,atol=2e-5)
            a=generate(model,ids,8,use_kv_cache=False,strategy='greedy');b=generate(model,ids,8,use_kv_cache=True,strategy='greedy')
            cache_checks.append(dict(input_tokens=width,max_logit_error=float((full-cached).abs().max()),greedy_ids_equal=torch.equal(a,b)))
        for row in dev[:2]:
            a=generate_one(model,tokenizer,row['prompt']);b=generate_one(model,tokenizer,row['prompt'],cache=False)
            cache_checks.append(dict(id=row['id'],sampling_ids_equal=a['generated_ids']==b['generated_ids']))
            samples.extend([dict(id=row['id'],kind='cached_control',**a),dict(id=row['id'],kind='uncached_control',**b),
                dict(id=row['id'],kind='greedy_control',**generate_one(model,tokenizer,row['prompt'],strategy='greedy'))])
        service=ModelService(device='cuda');service.load_model(args.checkpoint)
        c=service.generate(dev[0]['prompt'],max_new_tokens=96,temperature=.7,top_k=20,use_kv_cache=True,seed=42)
        ui_equal=c['new_text']==samples[0]['continuation'];assert ui_equal
    print('phase4: fixed training/unseen raw continuations, no tuning or filtering',flush=True)
    for split,rows in [('training',matched),('same_source_unseen',holdout)]:
        for row in rows[:4]:
            samples.append(dict(id=row['id'],kind=split,reference_text=row['text'],
                **generate_one(model,tokenizer,opening(row['text']))))
    record=dict(checkpoint=str(args.checkpoint),checkpoint_sha256=sha(args.checkpoint),model_config=dict(model.config),
        stage=state['stage'],step=state['training_step'],device=torch.cuda.get_device_name(),torch=torch.__version__,
        tokenizer_exact_match=True,actual_production_encoding_shift_padding_pass=True,
        max_padded_vs_unpadded_logit_error=max(production_errors),groups=groups,
        per_document=results,cache_checks=cache_checks,c_service_output_equal=ui_equal,samples=samples,
        generation_protocol=dict(seed=42,temperature=.7,top_k=20,new_tokens=96),
        training_performed=False,original_final_acceptance_used=False,
        cautions=['Diagnostic32+32 sample only, not a universal generalization score.',
            'Token/whitespace CE is not semantic story correctness.',
            'Opening ablation uses space replacement, is out-of-distribution, and later gold history still supplies information; a positive effect does not establish reliable entity tracking.',
            'Different valid continuations need not match reference text.',
            'No final acceptance prompts or task tests were used to select parameters.'])
    write_json(target/'results.json',record)
    lines=['# V2诊断原始续写','','固定顺序与统一参数，未经改写或挑选。训练篇与未见篇参考原文在JSON，不能用逐字不同判定续写失败。','']
    for row in samples:
        lines += ['## '+row['kind']+' / '+row['id'],'','提示：'+row['prompt'],'','```text',row['continuation'].rstrip(),'```','']
    (target/'raw_continuations.md').write_text('\n'.join(lines),encoding='utf-8',newline='\n')
    print(json.dumps(dict(groups=groups,cache_checks=cache_checks,c_service_output_equal=ui_equal,
        max_padded_vs_unpadded_logit_error=max(production_errors)),indent=2))


if __name__=='__main__':main()
