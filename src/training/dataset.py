from pathlib import Path
import torch
from torch.utils.data import Dataset
from .document_encoding import make_document_encoder


class TextDataset(Dataset):
    """连续 token 窗口；标签只在此处右移一位。"""
    def __init__(self, tokens, context_length):
        if type(context_length) is not int or context_length < 1:
            raise ValueError("context_length 必须为正整数")
        self.tokens = torch.as_tensor(tokens, dtype=torch.long).cpu()
        if self.tokens.ndim != 1 or len(self.tokens) <= context_length:
            raise ValueError(f"每个数据集至少需要 {context_length + 1} 个 token")
        if (self.tokens < 0).any():
            raise ValueError("token ID 不能为负数")
        self.context_length = context_length

    def __len__(self):
        return len(self.tokens) - self.context_length

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        window = self.tokens[index:index + self.context_length + 1]
        return window[:-1], window[1:]

    def get_batch(self, batch_size, device="cpu", generator=None):
        return get_batch(self, batch_size, device, generator)


def get_batch(dataset, batch_size, device="cpu", generator=None):
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size 必须为正整数")
    indices = torch.randint(len(dataset), (batch_size,), generator=generator)
    pairs = [dataset[int(i)] for i in indices]
    x, y = zip(*pairs)
    return torch.stack(x).to(device), torch.stack(y).to(device)


def split_text(text, val_fraction=0.1):
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction 必须介于 0 和 1")
    split = int(len(text) * (1 - val_fraction))
    if split == 0 or split == len(text):
        raise ValueError("语料太短，无法拆分训练集与验证集")
    return text[:split], text[split:]


def prepare_data(raw_path, output_dir, val_fraction=0.1, val_path=None):
    text = Path(raw_path).read_text(encoding="utf-8")
    train, val = (text, Path(val_path).read_text(encoding="utf-8")) if val_path else split_text(text, val_fraction)
    if not train or not val:
        raise ValueError("训练文本和验证文本均不能为空")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in (("train", train), ("val", val)):
        (directory / f"{name}.txt").write_text(content, encoding="utf-8")
    return train, val


class DocumentDataset(Dataset):
    """只在单篇文档内取窗口；短文档以 ignore_index=-100 屏蔽填充标签。"""
    def __init__(self, records, tokenizer, context_length, answer_only=False):
        if not records or type(context_length) is not int or context_length < 1:
            raise ValueError('文档不能为空，context_length 必须为正整数')
        self.context_length = context_length
        self.pad_id = tokenizer.encode(' ')[0]
        self.documents, self.answer_starts = [], []
        encode = make_document_encoder(tokenizer)
        for row in records:
            ids = torch.tensor(encode(row['text']), dtype=torch.long)
            if len(ids) < 2:
                raise ValueError('每篇文档至少需要两个 token')
            if answer_only:
                if len(ids) > context_length + 1:
                    raise ValueError('任务样本超过上下文，禁止截断操作；请增大 context_length')
                if not row['text'].startswith(row['prompt']):
                    raise ValueError('任务 text 必须以 prompt 开头')
                answer_start = len(encode(row['prompt']))
                if answer_start >= len(ids):
                    raise ValueError('任务答案不能为空')
            else:
                answer_start = 0
            self.documents.append(ids)
            self.answer_starts.append(answer_start)

    def __len__(self):
        return len(self.documents)

    def get_batch(self, batch_size, device='cpu', generator=None):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('batch_size 必须为正整数')
        x = torch.full((batch_size, self.context_length), self.pad_id, dtype=torch.long)
        y = torch.full_like(x, -100)
        indices = torch.randint(len(self), (batch_size,), generator=generator)
        for b, index in enumerate(indices.tolist()):
            ids = self.documents[index]
            max_start = max(0, len(ids)-self.context_length-1)
            start = int(torch.randint(max_start+1, (), generator=generator))
            window = ids[start:start+self.context_length+1]
            n = len(window)-1
            x[b, :n], y[b, :n] = window[:-1], window[1:]
            masked = max(0, self.answer_starts[index]-start-1)
            y[b, :min(masked, n)] = -100
        if not (y != -100).any():
            raise ValueError('batch 没有有效预测目标')
        return x.to(device), y.to(device)


class ReplayDataset:
    """将部分故事训练样本混入任务微调，复用同一冻结词表。"""
    def __init__(self, primary, stories, fraction=.25):
        if not 0 <= fraction < 1:
            raise ValueError('故事混合比例应在 [0,1)')
        self.primary, self.stories, self.fraction = primary, stories, fraction

    def get_batch(self, batch_size, device='cpu', generator=None):
        count = min(batch_size-1, int(batch_size*self.fraction))
        # batch_size=1 时按概率重放，避免比例永久变成0。
        if batch_size == 1 and float(torch.rand((), generator=generator)) < self.fraction:
            return self.stories.get_batch(1, device, generator)
        a = self.primary.get_batch(batch_size-count, device, generator)
        if count == 0:
            return a
        b = self.stories.get_batch(count, device, generator)
        return tuple(torch.cat((u, v), dim=0) for u, v in zip(a, b))
