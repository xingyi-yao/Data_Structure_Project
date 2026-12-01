"""B 的两阶段训练器：保持 main 模型、Tokenizer、生成与 UI 接口不变。"""
import argparse
import hashlib
import json
import math
from contextlib import nullcontext
from pathlib import Path
import torch
from config import PROJECT_ROOT, ModelConfig
from src.model.gpt import GPT
from src.tokenizer import load_tokenizer
from src.utils import get_device, set_seed
from src.utils.logger import get_logger
from .dataset import DocumentDataset, ReplayDataset
from .evaluate import estimate_loss, evaluate
from .checkpoint import save_checkpoint, load_checkpoint
from .prepare_data import read_jsonl


def parser(finetune=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path)
    paths = dict(data=f'data/prepared/{"stack_queue" if finetune else "stories"}/train.jsonl',
                 tokenizer_path='data/prepared/tokenizer.json', checkpoint_dir='checkpoints',
                 output_dir=f'outputs/{"finetune" if finetune else "training"}',
                 prompts='data/prepared/stories/development_prompts.json')
    if finetune:
        paths.update(checkpoint='checkpoints/pretrain_best.pt', replay_data='data/prepared/stories/train.jsonl',
                     story_val_data='data/prepared/stories/val.jsonl')
    for name, value in paths.items():
        p.add_argument('--'+name.replace('_', '-'), type=Path, default=PROJECT_ROOT/value)
    p.add_argument('--val-data', type=Path)
    p.add_argument('--resume', type=Path)
    p.add_argument('--device', default='auto')
    p.add_argument('--precision', choices=('fp32', 'bf16'), default='fp32')
    p.add_argument('--training-context-length', type=int, help='实际训练窗口；不改变检查点的模型上下文上限')
    integers = dict(batch_size=16, max_steps=1000, eval_interval=100, eval_batches=20,
                    seed=42, warmup_steps=100, sample_tokens=160)
    if not finetune:
        integers.update(context_length=256, n_embd=128, n_layer=4, n_head=4)
        p.add_argument('--warm-start', type=Path, help='从预训练权重开启新实验；重置优化器、步数及随机流，区别于严格resume')
        p.add_argument('--no-warm-start', dest='clear_warm_start', action='store_true',
                       help='清除配置中的warm-start；恢复该轮训练时与--resume搭配')
        p.add_argument('--initialization', choices=('module_defaults', 'small_normal'), default='module_defaults')
    for name, value in integers.items():
        p.add_argument('--'+name.replace('_', '-'), type=int, default=value)
    floats = dict(learning_rate=1e-5 if finetune else 3e-4, min_lr=1e-6 if finetune else 3e-5,
                  weight_decay=.1, grad_clip=1.0)
    if finetune:
        floats.update(replay_fraction=.25, story_loss_tolerance=.2)
    else:
        floats['dropout'] = .1
    for name, value in floats.items():
        p.add_argument('--'+name.replace('_', '-'), type=float, default=value)
    return p


def parse_args(finetune=False, argv=None):
    p = parser(finetune)
    initial, _ = p.parse_known_args(argv)
    if initial.config:
        actions = {a.dest: a for a in p._actions}
        for key, value in json.loads(initial.config.read_text(encoding='utf-8')).items():
            if key not in actions or key in ('help', 'config'):
                p.error(f'未知配置字段：{key}')
            action = actions[key]
            value = action.type(value) if value is not None and action.type else value
            if isinstance(value, Path) and not value.is_absolute():
                value = PROJECT_ROOT/value
            if action.choices and value not in action.choices:
                p.error(f'{key} 不在允许取值中')
            p.set_defaults(**{key: value})
    args = p.parse_args(argv)
    if getattr(args,'clear_warm_start',False):
        args.warm_start = None
    return args


def get_lr(step, warmup_steps, max_steps, max_lr, min_lr):
    if warmup_steps and step <= warmup_steps:
        return max_lr*step/warmup_steps
    progress = min(1., max(0., (step-warmup_steps)/max(1, max_steps-warmup_steps)))
    return min_lr+.5*(1+math.cos(math.pi*progress))*(max_lr-min_lr)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def initialize_for_training(model, strategy):
    """B的从零训练初始化选项；加载/恢复已有权重时绝不重新初始化。"""
    if strategy == 'module_defaults':
        return model
    if strategy != 'small_normal':
        raise ValueError('未知初始化策略')
    def initialize(module):
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
            torch.nn.init.normal_(module.weight, mean=0., std=.02)
            if isinstance(module, torch.nn.Linear) and module.bias is not None:
                torch.nn.init.zeros_(module.bias)
    # 初始化额外抽随机数，不能顺带改变随后抽文档/窗口的CPU随机流。
    # 模型此时尚在CPU；保留GPU dropout的随机流不变。
    with torch.random.fork_rng(devices=[]):
        model.apply(initialize)
    return model


def mixed_document_loss(logits, targets):
    """混合训练时每个样本等权，避免长故事token淹没短任务答案。"""
    losses = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1), ignore_index=-100, reduction='none').reshape_as(targets)
    counts = (targets != -100).sum(dim=1)
    if (counts == 0).any():
        raise ValueError('混合batch中存在没有监督目标的文档')
    return (losses.sum(dim=1)/counts).mean()


def plot_history(history, path):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots()
    for key in ('train', 'val'):
        ax.plot([r['step'] for r in history], [r[key] for r in history], label=key)
    ax.set(xlabel='Training step', ylabel='Cross entropy loss')
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def record_samples(model, tokenizer, args, step, label):
    if not args.sample_tokens:
        return
    from src.inference.generate import generate
    rows = json.loads(args.prompts.read_text(encoding='utf-8'))
    device = next(model.parameters()).device
    devices = [device.index or 0] if device.type == 'cuda' else []
    result = []
    for row in rows:
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(args.seed)
            if devices:
                torch.cuda.manual_seed_all(args.seed)
            ids = torch.tensor([tokenizer.encode(row['prompt'])], dtype=torch.long, device=device)
            tokens = generate(model, ids, args.sample_tokens, .8, min(20, tokenizer.vocab_size), False, strategy='sample')
            result.append(dict(id=row['id'], prompt=row['prompt'], continuation=tokenizer.decode(tokens[0, ids.size(1):].tolist())))
    settings = dict(seed=args.seed, temperature=.8, top_k=min(20, tokenizer.vocab_size), max_new_tokens=args.sample_tokens, use_kv_cache=False)
    (args.output_dir/f'samples_{label}.json').write_text(json.dumps(dict(step=step, settings=settings, samples=result), ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def run_training(args, finetune=False):
    warm_start = getattr(args, 'warm_start', None)
    if warm_start and args.resume:
        raise ValueError('warm-start 与 resume 不能同时使用')
    for name in ('batch_size', 'max_steps', 'eval_interval', 'eval_batches'):
        if getattr(args, name) < 1:
            raise ValueError(f'{name} 必须大于零')
    if not 0 <= args.warmup_steps < args.max_steps or args.sample_tokens < 0:
        raise ValueError('warmup_steps 必须小于总步数；sample_tokens 不能为负')
    for name in ('learning_rate', 'min_lr', 'grad_clip', 'weight_decay'):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0 or (name == 'learning_rate' and value == 0):
            raise ValueError(f'{name} 不合法')
    if args.min_lr > args.learning_rate:
        raise ValueError('min_lr 不能大于 learning_rate')
    if finetune and (not math.isfinite(args.story_loss_tolerance) or args.story_loss_tolerance < 0):
        raise ValueError('故事损失容差必须是有限非负数')
    prefix = 'finetune' if finetune else 'pretrain'
    if not args.resume and (any(args.checkpoint_dir.glob(f'{prefix}_*.pt')) or (args.output_dir/'history.json').exists()):
        raise ValueError('输出目录已有本阶段产物；请用 --resume 或新的输出/检查点目录，避免覆盖旧实验')
    set_seed(args.seed)
    device, stage = get_device(args.device), 'finetune' if finetune else 'pretrain'
    precision = getattr(args, 'precision', 'fp32')
    if precision == 'bf16' and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
        raise ValueError('bf16训练要求支持BF16的CUDA设备')
    source = args.resume or (args.checkpoint if finetune else warm_start)
    state = {}
    frozen = load_tokenizer(args.tokenizer_path)
    if source:
        model, tokenizer, state = load_checkpoint(source, device)
        if tokenizer.to_dict() != frozen.to_dict():
            raise ValueError('检查点词表与冻结词表不一致')
        if finetune and not args.resume and state.get('stage', 'pretrain') != 'pretrain':
            raise ValueError('新微调必须从预训练检查点开始')
        if warm_start and state.get('stage', 'pretrain') != 'pretrain':
            raise ValueError('warm-start 必须来自预训练检查点')
        if warm_start:
            requested = ModelConfig(tokenizer.vocab_size, args.context_length, args.n_embd, args.n_layer, args.dropout, args.n_head).to_dict()
            if requested != dict(model.config):
                raise ValueError('warm-start配置与权重结构不一致；改变容量须从零训练')
    else:
        tokenizer = frozen
        config = ModelConfig(tokenizer.vocab_size, args.context_length, args.n_embd, args.n_layer, args.dropout, args.n_head)
        model = initialize_for_training(GPT(**config.to_dict()), args.initialization).to(device)
    training_context = getattr(args, 'training_context_length', None)
    if training_context is None:
        training_context = model.context_length
    if not 1 <= training_context <= model.context_length:
        raise ValueError('训练窗口必须在1和模型上下文上限之间')
    val_path = args.val_data or args.data.with_name('val.jsonl')
    files = [args.data, val_path]
    datasets = {name: DocumentDataset(read_jsonl(path), tokenizer, training_context, answer_only=finetune)
                for name, path in (('train', args.data), ('val', val_path))}
    training_data, story_val, baseline = datasets['train'], None, None
    if finetune:
        story_val = DocumentDataset(read_jsonl(args.story_val_data), tokenizer, model.context_length)
        files.append(args.story_val_data)
        baseline = state.get('metadata', {}).get('story_baseline_loss') if args.resume else None
        if baseline is None:
            baseline = evaluate(model, story_val, batch_size=args.batch_size, eval_batches=args.eval_batches, device=device)['loss']
        if args.replay_fraction:
            replay = DocumentDataset(read_jsonl(args.replay_data), tokenizer, training_context)
            training_data = ReplayDataset(training_data, replay, args.replay_fraction)
            files.append(args.replay_data)
    signature = hashlib.sha256(json.dumps([file_hash(p) for p in files]).encode()).hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    start, best, history = 0, float('inf'), []
    if args.resume:
        if 'optimizer_state_dict' not in state:
            raise ValueError('断点缺少优化器状态')
        if state.get('stage', 'pretrain') != stage or state.get('data_signature') != signature:
            raise ValueError('续训阶段或数据与检查点不一致')
        for key in ('max_steps', 'warmup_steps', 'learning_rate', 'min_lr', 'batch_size', 'replay_fraction', 'story_loss_tolerance', 'initialization', 'precision', 'training_context_length'):
            old = state.get('training_config', {})
            if key in old and old[key] != getattr(args, key, None):
                raise ValueError(f'续训配置变化：{key}')
        optimizer.load_state_dict(state['optimizer_state_dict'])
        start, best, history = state['training_step'], state['best_validation_loss'], list(state.get('history', []))
        torch.set_rng_state(state['torch_rng_state'])
        if device.type == 'cuda' and 'cuda_rng_states' in state:
            torch.cuda.set_rng_state_all(state['cuda_rng_states'])
    if start >= args.max_steps:
        raise ValueError('总步数必须大于已完成步数')
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(args.checkpoint_dir/f'{stage}_tokenizer.json')
    logger = get_logger(args.output_dir/'training_log.txt')
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (args.output_dir/'run_config.json').write_text(json.dumps(config, indent=2)+'\n', encoding='utf-8')
    parent = state.get('parent_checkpoint') if args.resume else (dict(path=str(source), sha256=file_hash(source),
        training_step=state.get('training_step'), mode='finetune' if finetune else 'warm_start_reset_optimizer') if source else None)
    milestones = {max(1, args.max_steps//10): 'early', max(1, args.max_steps//2): 'middle', args.max_steps: 'end'}
    model.train()
    for step in range(start+1, args.max_steps+1):
        lr = get_lr(step, args.warmup_steps, args.max_steps, args.learning_rate, args.min_lr)
        for group in optimizer.param_groups:
            group['lr'] = lr
        x, y = training_data.get_batch(args.batch_size, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16) if precision == 'bf16' else nullcontext():
            if isinstance(training_data, ReplayDataset):
                logits, _ = model(x)
                loss = mixed_document_loss(logits, y)
            else:
                _, loss = model(x, y)
        if not torch.isfinite(loss):
            raise RuntimeError(f'第 {step} 步 Loss 非有限')
        loss.backward()
        if args.grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        if step in milestones:
            record_samples(model, tokenizer, args, step, milestones[step])
            save_checkpoint(args.checkpoint_dir/f'{stage}_{milestones[step]}.pt', model, tokenizer, optimizer,
                            training_step=step, stage=stage, parent_checkpoint=parent, training_config=config,
                            data_signature=signature, metadata={'purpose': 'stage snapshot; not best model selection'})
        if step % args.eval_interval == 0 or step == args.max_steps:
            losses = estimate_loss(model, datasets, batch_size=args.batch_size, eval_batches=args.eval_batches, device=device)
            eligible = True
            if story_val is not None:
                losses['story_val'] = evaluate(model, story_val, batch_size=args.batch_size, eval_batches=args.eval_batches, device=device)['loss']
                eligible = losses['story_val'] <= baseline+args.story_loss_tolerance
            if not all(math.isfinite(v) for v in losses.values()):
                raise RuntimeError('验证 Loss 非有限')
            history.append(dict(step=step, learning_rate=lr, eligible=eligible, **losses))
            improved = eligible and losses['val'] < best
            if improved:
                best = losses['val']
            metadata = dict(story_baseline_loss=baseline, retention_eligible=eligible,
                            retention_note='validation CE guard only; held-out continuation still required')
            kwargs = dict(training_step=step, validation_loss=losses['val'], best_validation_loss=best,
                          history=history, training_config=config, data_signature=signature, stage=stage,
                          parent_checkpoint=parent, metadata=metadata)
            save_checkpoint(args.checkpoint_dir/f'{stage}_last.pt', model, tokenizer, optimizer, **kwargs)
            if improved:
                save_checkpoint(args.checkpoint_dir/f'{stage}_best.pt', model, tokenizer, optimizer, **kwargs)
            logger.info('step=%d train=%.6f val=%.6f best=%.6f retention_eligible=%s', step, losses['train'], losses['val'], best, eligible)
            (args.output_dir/'history.json').write_text(json.dumps(history, indent=2)+'\n', encoding='utf-8')
            plot_history(history, args.output_dir/'loss_curve.png')
    if best == float('inf'):
        raise RuntimeError('没有满足故事验证损失条件的候选，仅保留 last；不得宣称能力保留通过')
    return model, tokenizer, history


def main(finetune=False):
    run_training(parse_args(finetune), finetune)
