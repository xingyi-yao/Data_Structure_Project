"""官方更高质量GPT4语料候选；固定旧词表与留出，准备不等于采用。"""
import argparse
import gzip
import hashlib
import json
import re
from collections import Counter
from config import PROJECT_ROOT
from src.tokenizer import load_tokenizer
from .prepare_data import REVISION,fetch_stories,read_jsonl,write_json
from .document_encoding import make_document_encoder
from .audit_story_prompts import words


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download',action='store_true')
    args=parser.parse_args()
    root=PROJECT_ROOT
    cache=root/'data/sources/tinystories/stories_gpt4_30k.jsonl'
    source=f'https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{REVISION}/TinyStoriesV2-GPT4-train.txt'
    if args.download or not cache.exists():fetch_stories(cache,30000,source_url=source)
    folder=root/'data/prepared/story_v2'
    output=folder/'train_gpt4_complete.jsonl.gz'
    if output.exists():raise FileExistsError('GPT4候选已经固定，禁止覆盖')
    tokenizer=load_tokenizer(root/'data/prepared/tokenizer_bpe2048.json')
    encode=make_document_encoder(tokenizer)
    excluded_fingerprints={r['fingerprint'] for split in ('val','test') for r in read_jsonl(root/f'data/prepared/stories/{split}.jsonl')}
    prompt_keys=set()
    paths=[root/f'data/prepared/stories/{name}' for name in ('development_prompts.json','acceptance_prompts.json','acceptance_prompts_unseen.json')]
    paths += [folder/'development_prompts.json',folder/'final_story_prompts.json']
    for path in paths:
        prompt_keys.update(words(r['prompt']) for r in json.loads(path.read_text(encoding='utf-8')))
    by_first={}
    for key in prompt_keys:by_first.setdefault(key[0],[]).append(key)
    review_path=root/'docs/experiments/story_v2/training_story_review.json'
    rejected={r['id'] for r in json.loads(review_path.read_text(encoding='utf-8'))['annotations'] if r['decision']=='exclude_from_v2_training'}
    original_ids={r['id'] for r in read_jsonl(root/'data/prepared/stories/train_expanded_100k.jsonl.gz')}
    counts=Counter();selected=[];lengths=[]
    for row in read_jsonl(cache):
        text=row['text'];key=words(text)
        if row['fingerprint'] in excluded_fingerprints:
            counts['old_validation_or_test_full_duplicate']+=1;continue
        if any(key[:len(prefix)]==prefix for prefix in by_first.get(key[0],[])):
            counts['heldout_or_old_development_opening_match']+=1;continue
        if row['id'] in rejected:
            counts['previous_manual_rejection']+=1;continue
        ids=encode(text)
        if not 128<=len(ids)<=513:
            counts['outside_128_513_bpe_tokens']+=1;continue
        sentences=[re.sub(r'\W+',' ',s.lower()).strip() for s in re.split(r'(?<=[.!?])\s+',text)]
        if text.count('"')%2 or len(set(sentences))!=len(sentences) or len(sentences)<5:
            counts['quote_sentence_structure']+=1;continue
        if text[-1] not in '.!?"\'' and not text.lower().endswith('the end'):
            counts['ending_without_terminal_marker']+=1;continue
        selected.append(row);lengths.append(len(ids))
    assert len(selected)>1000,'Insufficient GPT4 complete stories'
    with output.open('wb') as raw:
        with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as stream:
            stream.write(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected).encode('utf-8'))
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    report=dict(source=source,source_metadata=cache.with_suffix('.metadata.json').relative_to(root).as_posix(),
        official_card='https://huggingface.co/datasets/roneneldan/TinyStories/blob/main/README.md',
        rationale='Official card describes GPT4-only version as higher quality than original GPT3.5/GPT4 mixture; this is a hypothesis for this project, not guaranteed model improvement.',
        candidate_only=True,source_accepted_documents=30000,selected_documents=len(selected),tokens=sum(lengths),
        minimum_tokens=min(lengths),maximum_tokens=max(lengths),median_tokens=sorted(lengths)[len(lengths)//2],
        excluded_counts=dict(counts),training_overlap_with_previous_training=sum(r['id'] in original_ids for r in selected),
        normalized_full_overlap_with_old_val_test=0,heldout_opening_overlap=0,
        tokenizer_sha256=sha(root/'data/prepared/tokenizer_bpe2048.json'),
        output=output.relative_to(root).as_posix(),output_sha256=sha(output),license='CDLA-Sharing-1.0',
        note='Complete selected stories fit512 inputs plus right-shift target; no external pretrained weights; no final model predictions used. Selection is a source prefix, not uniformly random whole dataset.')
    write_json(root/'docs/experiments/story_v2/gpt4_data_manifest.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
