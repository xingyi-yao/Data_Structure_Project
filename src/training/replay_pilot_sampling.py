"""重放CPU抽样随机流，并与两份检查点的状态对拍；不重训、不读取测试集。"""
import torch
from config import PROJECT_ROOT
from src.model.gpt import GPT
from .prepare_data import read_jsonl, write_json


def main():
    torch.set_num_threads(2)
    base=PROJECT_ROOT/'checkpoints'
    first=torch.load(base/'pilot_stories_1024_1000/pretrain_last.pt',map_location='cpu',weights_only=True)
    second=torch.load(base/'pilot_stories_1024_small_init_rng42_1000/pretrain_last.pt',map_location='cpu',weights_only=True)
    rows=read_jsonl(PROJECT_ROOT/'data/prepared/stories/train.jsonl')
    config=first['config']
    torch.manual_seed(42)
    model=GPT(**config)
    seen=set();valid_tokens=0
    for _ in range(1000):
        indices=torch.randint(len(rows),(16,)).tolist()
        for index in indices:
            length=len(rows[index]['text'])
            torch.randint(max(1,length-config['context_length']),())
            seen.add(index)
            valid_tokens+=min(length-1,config['context_length'])
    state=torch.get_rng_state()
    matches_first=torch.equal(state,first['torch_rng_state'])
    matches_second=torch.equal(state,second['torch_rng_state'])
    result=dict(method='replay seed, identical constructor and per-step document/start randint; compare final CPU RNG state to saved checkpoints',
        matches_default_checkpoint_rng=matches_first,matches_small_init_checkpoint_rng=matches_second,
        data_sampling_streams_equal=torch.equal(first['torch_rng_state'],second['torch_rng_state']),
        reconstructed_draws=16000,reconstructed_unique_training_stories=len(seen),training_stories=len(rows),
        reconstructed_story_fraction=len(seen)/len(rows),reconstructed_valid_next_token_targets=valid_tokens,
        counts_verified=matches_first and matches_second,final_test_used=False)
    write_json(PROJECT_ROOT/'docs/experiments/pretrain_pilot/sampling_replay.json',result)
    print(result)


if __name__=='__main__':main()
