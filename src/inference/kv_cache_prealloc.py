"""预分配 KV Cache（A.md 第 3 项，A 新增）。

与动态拼接版 src/inference/kv_cache.py 并列存在，不修改后者。

设计要点：
- 构造时一次性为每层分配一对 [B, H, context_length, head_dim] 缓冲区；
- 每个解码步只把新 token 的 K/V 原位写入 length 位置，不复制旧数据、不分配新张量；
- read() 返回 [:length+T] 的有效视图，窗口外数据在结构上不可达；
- reset() 只把 length 归零，缓冲区直接复用于新请求（这正是预分配的价值）；
- copied_elements / last_step_elements 统计每步实际写入的元素数，用于交付
  A.md 要求的「每步复制的数据量」证据。
"""

import torch


class PreAllocatedKVCache:
    """一次性分配、原位写入、按有效长度读取的逐层 KV Cache。"""

    def __init__(self, *, batch_size: int, n_layer: int, n_head: int,
                 head_dim: int, context_length: int, device=None,
                 dtype: torch.dtype = torch.float32):
        for name, value in dict(batch_size=batch_size, n_layer=n_layer,
                                n_head=n_head, head_dim=head_dim,
                                context_length=context_length).items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} 必须为正整数")
        if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
            raise ValueError("dtype 必须是浮点 torch.dtype")

        self.batch_size = batch_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.head_dim = head_dim
        self.context_length = context_length
        self.dtype = dtype

        shape = (batch_size, n_head, context_length, head_dim)
        # 全程唯一一次内存分配；之后不再申请 K/V 张量。
        self.keys = [torch.zeros(shape, device=device, dtype=dtype)
                     for _ in range(n_layer)]
        self.values = [torch.zeros(shape, device=device, dtype=dtype)
                       for _ in range(n_layer)]

        self.length = 0                 # 已提交的有效长度
        self._step_tokens = 0           # 本步待写入的 token 数
        self._write_offset = 0          # 本步写入起点 = begin_step 时的 length
        self._written_layers = set()    # 本步已写入的层，防止漏写/重复写
        self.step_count = 0             # 已提交的步数
        self.reset_count = 0            # reset 次数（窗口重建 / 切换新请求）
        self.copied_elements = 0        # 累计写入元素数（K+V）
        self.last_step_elements = 0     # 最近一步写入元素数（K+V）
        self.allocation_count = 1       # 缓冲区分配次数，恒为 1

    # ---- 容量与统计 ----------------------------------------------------
    @property
    def element_size(self) -> int:
        return torch.empty((), dtype=self.dtype).element_size()

    @property
    def nbytes(self) -> int:
        """物理缓冲区字节数（恒定），与动态版当前缓存的字节数含义不同。"""
        return sum(t.numel() * t.element_size() for pair in
                   zip(self.keys, self.values) for t in pair)

    @property
    def valid_nbytes(self) -> int:
        """当前有效视图的字节数。"""
        per_token = 2 * self.n_layer * self.batch_size * self.n_head * self.head_dim
        return per_token * self.length * self.element_size

    @property
    def last_step_nbytes(self) -> int:
        return self.last_step_elements * self.element_size

    # ---- 逐步写入协议 --------------------------------------------------
    def begin_step(self, n_tokens: int) -> int:
        """开始一步：校验容量并返回写入起点 past_length（用于位置编码与 mask 偏移）。"""
        if type(n_tokens) is not int or n_tokens < 1:
            raise ValueError("n_tokens 必须为正整数")
        if self.length + n_tokens > self.context_length:
            raise ValueError(
                f"缓存容量不足：length={self.length} + T={n_tokens} "
                f"> context_length={self.context_length}；生成循环应先 reset 并重建"
            )
        self._step_tokens = n_tokens
        self._write_offset = self.length
        self._written_layers = set()
        self.last_step_elements = 0
        return self._write_offset

    def write(self, layer_id: int, key: torch.Tensor, value: torch.Tensor) -> None:
        """原位写入本步新 token 的 K/V；不分配新张量、不触碰旧数据。"""
        if self._step_tokens < 1:
            raise RuntimeError("请先调用 begin_step")
        if not 0 <= layer_id < self.n_layer:
            raise ValueError("layer_id 越界")
        if layer_id in self._written_layers:
            raise RuntimeError(f"第 {layer_id} 层本步重复写入")
        expected = (self.batch_size, self.n_head, self._step_tokens, self.head_dim)
        if tuple(key.shape) != expected or tuple(value.shape) != expected:
            raise ValueError(f"K/V 形状应为 {expected}，实际 {tuple(key.shape)}")
        if key.dtype != self.dtype or value.dtype != self.dtype:
            raise ValueError("K/V dtype 与缓冲区不一致")
        if key.device != self.keys[layer_id].device:
            raise ValueError("K/V device 与缓冲区不一致")

        end = self._write_offset + self._step_tokens
        # 唯一的写入动作：切片赋值，等价于 copy_，不产生新张量。
        self.keys[layer_id][:, :, self._write_offset:end, :] = key
        self.values[layer_id][:, :, self._write_offset:end, :] = value
        self._written_layers.add(layer_id)

        written = key.numel() + value.numel()
        self.copied_elements += written
        self.last_step_elements += written

    def read(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """返回本步计算所需的完整有效视图 [B,H,length+T,D]（K, V）。"""
        if self._step_tokens < 1:
            raise RuntimeError("请先调用 begin_step")
        end = self._write_offset + self._step_tokens
        return (self.keys[layer_id][:, :, :end, :],
                self.values[layer_id][:, :, :end, :])

    def commit(self) -> None:
        """提交本步：所有层写完后 length 一次性推进（避免层间长度错位）。"""
        if self._step_tokens < 1:
            raise RuntimeError("请先调用 begin_step")
        if len(self._written_layers) != self.n_layer:
            raise RuntimeError("并非所有层都在本步写入了 K/V")
        self.length = self._write_offset + self._step_tokens
        self.step_count += 1
        self._step_tokens = 0
        self._written_layers = set()

    def reset(self) -> None:
        """切换新请求 / 窗口满重建：length 归零，缓冲区直接复用（不清零、不重分配）。

        旧数据仍在内存中，但 read() 只暴露 [:length+T]，旧数据在结构上不可达，
        因此不会泄漏到新请求的计算中。
        """
        self.length = 0
        self._step_tokens = 0
        self._write_offset = 0
        self._written_layers = set()
        self.last_step_elements = 0
        self.reset_count += 1

    # ---- 与动态版约定的互操作 ------------------------------------------
    def layer_views(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """返回与动态版 past_kv 同构的逐层 (K,V) 视图列表（便于校验/对照）。"""
        if self.length < 1:
            raise ValueError("缓存为空，无法导出视图")
        return [(k[:, :, :self.length, :], v[:, :, :self.length, :])
                for k, v in zip(self.keys, self.values)]

    def validate(self, *, batch_size=None, expected_length=None,
                 expected_layers=None, device=None) -> int:
        """复用 C 的 validate_cache 校验导出的视图，返回缓存长度。"""
        from .kv_cache import validate_cache
        return validate_cache(self.layer_views(), batch_size=batch_size,
                              expected_length=expected_length,
                              expected_layers=expected_layers, device=device)


__all__ = ["PreAllocatedKVCache"]
