"""B的数据准备加速：增量更新词对频次，输出既有BPE可加载的同一规则格式。"""
from collections import Counter, defaultdict
import heapq
from src.tokenizer.bpe_tokenizer import BPETokenizer, _PIECES, _merge_pair


def train_incremental_bpe(text, vocab_size=2048, min_frequency=2):
    if not isinstance(text,str) or not text:
        raise ValueError('需要非空训练文本')
    chars=sorted(set(text))
    if type(vocab_size) is not int or vocab_size<len(chars):
        raise ValueError('词表上限不足以容纳基础字符')
    if type(min_frequency) is not int or min_frequency<1:
        raise ValueError('最低频次必须为正整数')
    char_ids={char:i for i,char in enumerate(chars)}
    pieces=Counter(_PIECES.findall(text))
    sequences=[tuple(char_ids[c] for c in piece) for piece in pieces]
    frequencies=list(pieces.values())
    counts=Counter()
    owners=defaultdict(set)
    for index,ids in enumerate(sequences):
        for pair,occurrences in Counter(zip(ids,ids[1:])).items():
            counts[pair]+=occurrences*frequencies[index]
            owners[pair].add(index)
    heap=[(-count,pair) for pair,count in counts.items()]
    heapq.heapify(heap)
    merges=[]
    affected_word_updates=0
    while len(chars)+len(merges)<vocab_size:
        while heap:
            negative,pair=heapq.heappop(heap)
            if -negative==counts[pair] and counts[pair]>0:
                break
        else:
            break
        if counts[pair]<min_frequency:
            break
        changed=set()
        for index in sorted(owners[pair]):
            ids=sequences[index]
            old=Counter(zip(ids,ids[1:]))
            new_ids=_merge_pair(ids,pair,len(chars)+len(merges))
            new=Counter(zip(new_ids,new_ids[1:]))
            for item in old.keys() | new.keys():
                delta=(new[item]-old[item])*frequencies[index]
                if delta:
                    counts[item]+=delta
                    changed.add(item)
                if item in old and item not in new:
                    owners[item].discard(index)
                elif item in new and item not in old:
                    owners[item].add(index)
            sequences[index]=new_ids
            affected_word_updates+=1
        merges.append(pair)
        for item in changed:
            if counts[item]>0:
                heapq.heappush(heap,(-counts[item],item))
    tokenizer=BPETokenizer.from_dict(dict(type='bpe',version=1,pre_tokenizer='unicode_groups_v1',
        chars=chars,merges=[list(pair) for pair in merges]))
    return tokenizer,dict(unique_pieces=len(pieces),merges=len(merges),
        affected_word_updates=affected_word_updates,
        algorithm='weighted pair counts + pair-to-piece inverted index + lazy-update max heap; same frequency and ID tie-break rules')
