# 预分配 KV Cache 实施方案（A.md 第 3 项 · 已确认并实施完成）

> 目标原文：在动态拼接版旁新增预分配版；三种模式可切换（无缓存 / 动态拼接 / 预分配）；
> 测试覆盖首轮、逐 token 解码、窗口满、切换新请求；同权重下 Greedy 输出逐 token 一致；
> 给出每步复制的数据量。
> 配套设计图：`kv_cache_prealloc_design.svg`｜**实施结果与实测数据：`kv_cache_prealloc.md`**

**已确认的三个选择（2026-11-30）**
1. 三模式入口用 **A 自带 dispatcher**（不动 C 的 `generate.py`）；
2. **面向仓库 3.11 环境开发**（代码用原生 3.11 写法、无兼容层）；
3. **同意 greedy 一致性判据**：token 序列逐个相等为主、logits 数值差 ≤1e-6 为辅、
   不允许 token 翻转。

**实施状态**：5 步全部完成，11 个 unittest 用例全过；三模式 Greedy 输出逐 token 一致；
每步复制量实测 1 KB（恒定）vs 动态版 101→126 KB（末步 126 倍）。详见 `kv_cache_prealloc.md`。

## 一、现状与问题

仓库现有的动态拼接版（`src/inference/kv_cache.py`，C 的部分，**不动它**）：

- 缓存格式：`[(K_层0, V_层0), (K_层1, V_层1), ...]`，每个 K/V 形状 `[B, H, T_cache, head_dim]`
- 每生成一个 token，`append_layer_kv` 用 `torch.cat` 把旧 K/V 和新 K/V **拼成一个全新张量**
- 问题：`cat` 每步都要 ①申请一块新内存 ②把旧数据整体复制过去。缓存越长复制越多，
  解码到第 t 步时每步复制约 `2 × n_layer × B×H×t×d_head` 个浮点数——**随 t 线性增长**

本项目最终配置（B=1, H=4, n_layer=2, d_head=16, context_length=128）下的每步复制量：

| 阶段 | 动态拼接版 | 预分配版（本方案） |
| --- | --- | --- |
| 首轮 prefill（P 个 token） | 0（首次无旧数据，直接返回） | P 个位置原位写入 |
| 解码第 t 步 | 复制全部 t 个旧位置：**256×t 浮点数**（t=128 时 128 KB） | 只写 1 个新位置：**256 浮点数（1 KB）** |
| 窗口满重建 | 重新 prefill 128 个 token（无复制） | 原位重写 128 个位置 |
| 内存分配次数 | 每步 1 次（cat） | **全程 0 次**（初始化后不再分配） |

→ 满窗时每步复制量 **128 KB vs 1 KB，差 128 倍**，且预分配版消除了反复 malloc/释放的开销。

## 二、核心设计

### 1. 数据结构：`PreAllocatedKVCache`（新文件 `src/inference/kv_cache_prealloc.py`）

```python
class PreAllocatedKVCache:
    def __init__(self, *, batch_size, n_layer, n_head, head_dim,
                 context_length, device=None, dtype=torch.float32):
        # 一次性分配：每层一对 [B, H, context_length, head_dim] 缓冲区
        self.keys   = [torch.zeros(batch_size, n_head, context_length, head_dim, ...) for _ in range(n_layer)]
        self.values = [同上]
        self.length = 0          # 有效长度（已写入的位置数）
        self.copied_elements = 0 # 每步复制量计数器（交付 A.md 要求的证据）

    def append(self, layer, k_new, v_new):
        # 原位写入：keys[layer][:, :, length : length+T, :] = k_new（零分配、零旧数据复制）
        self.copied_elements += k_new.numel() + v_new.numel()

    def get(self, layer):
        # 返回有效视图 keys[layer][:, :, :length, :]（未写入区域永远不会被读到）
        ...

    def reset(self):
        # 切换新请求 / 窗口满重建：length 归零，缓冲区直接复用，无需重新分配
        self.length = 0
```

关键点：**缓冲区只在构造时分配一次**；解码每步只把新 token 的 K/V 写进 `[:, :, length, :]`
这一个位置；注意力读取的是 `[:length]` 视图，窗口外的旧数据/垃圾值在结构上不可达。

### 2. 与模型对接：cache 协议（改 A 自己的三个文件，各加一个分支）

- `attention.py` 的 `forward` 增加可选参数 `cache`：若有，则
  `past_length = cache.length` → 计算 k/v 后调 `cache.append(layer_id, k, v)` →
  用 `cache.get(layer_id)` 的视图做 `q @ K^T`（因果 mask 与位置偏移沿用动态版已有的偏移逻辑）
- `block.py`、`gpt.py` 透传该参数；`gpt.forward` 识别 cache 对象类型自动走预分配分支
- 兼容性：原有三条调用路径（无缓存 / 训练 / 动态拼接）行为不变，`cache` 默认为 `None`

### 3. 生成循环：`generate_prealloc`（新文件 `src/inference/generate_prealloc.py`）

与 `generate.py`（C）的语义**逐条对齐**，只是缓存操作换成本方案：

1. **首轮 prefill**：整段 prompt 一次写入缓冲区（`length = P`）
2. **逐 token 解码**：只输入刚生成的 1 个 token，写入 `length` 位置后 `length += 1`
3. **窗口满**：`length + 1 > context_length` 时 `reset()` 并用最后 128 个 token 重新 prefill
   （位置从 0 重新编号——与动态版"重建而非裁剪"的理由相同：深层状态依赖已移除的历史）
4. **切换新请求**：新 prompt 调用时 `reset()`，缓冲区形状不变即直接复用（这正是预分配
   对"服务多请求"的价值）；不同形状则新建 cache 对象

### 4. 三种模式如何切换

**默认方案**：A 交付一个薄入口 `run_generate(model, input_ids, mode=..., ...)`：

- `mode="none"` → 每步全量重算（等价 C 的 `generate(use_kv_cache=False)`）
- `mode="dynamic"` → 直接调用 C 的 `generate(use_kv_cache=True)`（不复制 C 的循环逻辑）
- `mode="prealloc"` → 走 A 的 `generate_prealloc`

测试和 benchmark 都通过这个入口切换，满足"三种模式可切换"；C 的 `generate.py` 一行不改。
（备选：与 C 协商合并成统一参数——需要跨分工改动，暂不默认。）

## 三、正确性验证（测试清单，`tests/test_kv_cache_prealloc.py`）

| 用例 | 验证内容 |
| --- | --- |
| 1. 首轮 prefill | 有/无缓存的 logits 逐元素相等（同权重、eval、固定 seed） |
| 2. 逐 token 解码 | 逐步 logits 与动态版最大绝对误差 ≤ 1e-6 量级 |
| 3. 窗口满 | prompt+生成超过 128 后行为与动态版一致（同样重建、位置重编号） |
| 4. 切换新请求 | reset 后新 prompt 的输出与全新 cache 对象完全一致（旧数据零泄漏） |
| 5. **Greedy 三模式一致** | 同权重下，无缓存 / 动态 / 预分配三种模式生成的 token 序列**逐 token 相同** |
| 6. 每步复制量 | 用 `copied_elements` 计数器实测各阶段复制量，对照第一节的公式表 |
| 7. 不越界 | 缓冲区长度、写入位置、mask 偏移的边界检查（T=1、T=128、超长报错） |

**已知风险与对策**：预分配读取的是非连续视图，matmul 内核与 `cat` 出来的连续张量可能不同，
浮点结果可能有 1e-7 级差异；极少数近持平的 logit 可能翻转 greedy 选择。对策：主判据用
"逐 token 输出序列一致"（A.md 的原话），数值差异单独报告；若出现个别翻转，如实记录并分析。

## 四、落地顺序（5 步，每步可单独验证）

1. **对齐基线**：以仓库带 `past_kv/use_cache` 的 attention/block/gpt 为基础，
   先跑通"动态版可用"，复用已有等价性测试
2. **实现 `PreAllocatedKVCache`**：数据结构 + 校验 + nbytes/复制计数
3. **接入 attention**：cache 协议分支 + 位置/mask 偏移复用
4. **`generate_prealloc` + 三模式入口**：四类场景语义对齐
5. **测试 + 基准**：上表 7 个用例；`scripts/benchmark_kv_modes.py` 输出三模式
   每步复制量与 tokens/s，结果写入 `outputs/diagnostics/`（不入库，入库副本在 `docs/evidence/`），
   整理进 `docs/kv_cache_prealloc.md`

## 五、交付物清单

| 文件 | 类型 | 说明 |
| --- | --- | --- |
| `src/inference/kv_cache_prealloc.py` | 新增 | 预分配缓存类（C 的 `kv_cache.py` 不动） |
| `src/inference/generate_prealloc.py` | 新增 | 预分配版生成循环 + 三模式入口 `run_generate` |
| `src/model/attention.py` / `block.py` / `gpt.py` | 扩展 | 各加一个 cache 协议分支（A 自己的文件） |
| `tests/test_kv_cache_prealloc.py` | 新增 | 上表 7 个用例 |
| `scripts/benchmark_kv_modes.py` | 新增 | 每步复制量 + 速度对比 |
| `docs/kv_cache_prealloc.md` | 新增 | 原理说明、复制量对照表、结果 |
| `docs/kv_cache_prealloc_design.svg` | 新增 | 设计图（本方案配图） |

## 六、三个决策点（已确认）

1. **三模式入口**：已确认用 A 自带 dispatcher（`run_generate(mode=...)`），C 的 `generate.py` 保持不动。
2. **开发环境**：已确认面向仓库 3.11 环境（Python 3.11 + PyTorch，CPU 实测）。
   代码使用原生 3.11 写法，无兼容层；C 的 `kv_cache.py` / `generate.py` / `sampling.py` 未改动。
3. **判据**：已确认"输出序列逐 token 相等"为主判据 + logits 数值差异为辅，
   允许 1e-6 级数值误差但不允许 token 翻转。实测 logits 误差为 0.0，无翻转。
