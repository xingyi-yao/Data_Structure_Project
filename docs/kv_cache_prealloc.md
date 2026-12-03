# 预分配 KV Cache：原理、实现与实测结果（A.md 第 3 项）

> 方案：`kv_cache_prealloc_plan.md`｜设计图：`kv_cache_prealloc_design.svg`｜判据说明：`greedy_criterion.svg`
> 代码：`src/inference/kv_cache_prealloc.py`、`src/inference/generate_prealloc.py`，以及
> `src/model/{attention,block,gpt}.py` 中新增的 cache 协议分支。
> 证据：`docs/evidence/kv_cache_copy_steps.json`、`docs/evidence/kv_cache_benchmark.json`
> （脚本默认写入 `outputs/diagnostics/`，该目录不入库，入库副本放在 `docs/evidence/`）

## 一、为什么需要预分配版

仓库的动态拼接版（`src/inference/kv_cache.py`，C 的部分，本项**不修改**）每生成一个 token
都要执行 `torch.cat((old_K, new_K))`：申请一个更大的新张量，把**旧数据整体复制**过去，
再追加新 token 的 K/V。缓存越长，每步复制越多，且每步都有一次内存分配。

预分配版在构造时一次性为每层分配一对 `[B, H, context_length, head_dim]` 缓冲区，
之后每个解码步**只把 1 个新 token 的 K/V 原位写入写入指针位置**，不复制旧数据、不分配新张量；
注意力读取 `[:length]` 的有效视图，窗口外的数据在结构上不可达。

| | 动态拼接 | 预分配 |
| --- | --- | --- |
| 内存分配 | 每步 1 次 cat | **全程 1 次**（初始化） |
| 解码每步复制 | 随缓存长度线性增长 | **恒定 1 KB** |
| 窗口满 / 新请求 | 重建缓存 | `reset()` 只把 length 归零，缓冲区直接复用 |

## 二、实现要点

**`PreAllocatedKVCache`**（`src/inference/kv_cache_prealloc.py`）

- `keys[i]` / `values[i]`：每层一对 `[B,H,L,D]` 的 `torch.zeros` 缓冲区，构造时一次性分配
- 一步的写入分三个动作，避免多层之间 length 错位：
  `begin_step(T)` 锁定写入起点并返回 `past_length` → 每层 `write(layer_id, k, v)`
  切片赋值 → 所有层写完后 `commit()` 一次性推进 `length`
- `read(layer_id)` 返回 `[:length+T]` 视图，供 `q @ Kᵀ` 使用
- `reset()` 只把 `length=0`，不清零、不重分配；旧数据仍在内存但永远不会被 `read` 暴露
- `copied_elements` / `last_step_elements`：累计与本步写入元素数，用于复制量证据
- 内置校验：容量越界、形状/dtype/device 不符、重复写某层、漏写层后 commit 等都会报错

**模型侧 cache 协议**（A 自己的三个文件，各加一个分支，原有路径不变）

- `attention.forward(x, past_kv, use_cache, cache, layer_id)`：`cache` 存在时把新 K/V
  写入缓冲区并读取完整视图，否则走原来的 `append_layer_kv`；位置编码偏移与因果 mask 偏移
  由 `begin_step` 给出的 `past_length` 驱动，与动态版完全复用同一套逻辑
- `block` 透传 `cache / layer_id`；`gpt` 负责 `begin_step` / `commit` 与逐层循环
- 三种调用方式互不混用（同时传入会报错），训练路径 `model(idx, targets)` 行为不变

**`generate_prealloc` + `run_generate`（三模式入口）**

`run_generate(mode, ...)` 是 A 自带的薄 dispatcher，**C 的 `generate.py` 一行未改**：

| mode | 走哪条路径 |
| --- | --- |
| `none` | C 的 `generate(use_kv_cache=False)`，每步全量重算 |
| `dynamic` | C 的 `generate(use_kv_cache=True)`，动态拼接 |
| `prealloc` | A 的 `generate_prealloc`，预分配 |

生成循环语义与 C 的 `generate` 逐条对齐：首轮 prefill 整段 prompt → 逐 token 只喂最后 1 个
token → 窗口满 `reset()` 后用最后 `limit` 个 token 重新 prefill（位置重新编号，
不采用「裁掉 K/V 头部」，因为深层状态依赖已移除的历史）→ 切换新请求时开头先 `reset()`。

## 三、正确性验证（11 个用例全部通过）

复现：

```bash
python -m unittest tests.test_kv_cache_prealloc -v
```

| A.md 要求 | 对应用例 | 结果 |
| --- | --- | --- |
| 首轮 | `test_1_prefill_logits_identical` | 无缓存 / 动态 / 预分配 logits 最大误差 **0.0** |
| 逐 token 解码 | `test_2_decode_logits_match_dynamic` | 与动态版逐步 logits 最大误差 **0.0** |
| 窗口满 | `test_3_window_full_rebuild`、`test_3b` | 三模式输出一致；确实触发 reset；全程分配次数 1 |
| 切换新请求 | `test_4_new_request_no_leak` | 复用缓冲区与全新缓冲区输出**完全相同**（零泄漏） |
| Greedy 逐 token 一致 | `test_5_three_modes_greedy_identical` | 4 组场景（含窗口满）三模式**逐 token 相同，无翻转** |
| 辅判据 | `test_5b_logits_max_abs_error` | 完整生成过程 logits 最大误差 **0.0**（≤1e-6） |
| 每步复制量 | `test_6_per_step_copy_bytes` | 预分配恒定；动态线性增长；写入 JSON |
| 边界 | `test_7*` | 容量/形状/漏写/模式校验均按预期报错 |

**主判据结论**：同权重下，无缓存 / 动态拼接 / 预分配三种模式的 Greedy 输出序列
逐 token 完全相同，未发生任何 token 翻转；logits 数值误差为 0.0，远优于 1e-6 容差。

> 说明：实测环境为 Python 3.11 + PyTorch 2.14（CPU、float32）。预分配读取的是
> 非连续视图，理论上可能与 `cat` 产生的连续张量有 1e-7 级内核差异；实测为 0.0，
> 即便出现微小差异，只要不改变 argmax 即不违反主判据。

## 四、每步复制的数据量（实测，最终配置）

复现：

```bash
python scripts/benchmark_kv_modes.py
```

配置：`context_length=128, n_embd=64, n_layer=2, n_head=4, head_dim=16, B=1, float32`；
prompt=100，生成 27 步（最长缓存 127，不触发重建）。

口径：预分配 = 本步实际写入字节数；动态 = 该步 `torch.cat` 产出的完整新张量字节数
（首轮 `past=None` 不发生 cat，记 0）。每层每 token 的 K/V 共
`2 × 2层 × 4头 × 16维 × 4字节 = 1024 B`。

| 步 | 阶段 | 缓存长 | 预分配复制 | 动态 cat 复制 | 倍数 |
| --- | --- | --- | --- | --- | --- |
| 0 | prefill | 100 | 102,400 B | 0 B | — |
| 1 | decode | 101 | **1,024 B** | 103,424 B | 101x |
| 10 | decode | 110 | **1,024 B** | 112,640 B | 110x |
| 20 | decode | 120 | **1,024 B** | 122,880 B | 120x |
| 26 | decode | 126 | **1,024 B** | 129,024 B | **126x** |

- 预分配解码每步复制**恒定 1 KB**；动态版从 101 KB 线性增长到 126 KB，末步相差 **126 倍**
  （满窗 128 时即方案预估的 **128 KB / 128 倍**）。
- 预分配全程缓冲区分配次数 = **1**；动态版每步 1 次 `cat`。
- 窗口满场景（prompt=120，生成 20 步）：预分配触发 12 次 `reset()` 并重建，
  **全程分配次数仍为 1**，行为与动态版一致。

**耗时**（同机 CPU，repeats=3 取最快，27 步）：

| 模式 | 耗时 | 吞吐 |
| --- | --- | --- |
| none（无缓存） | 42.76 ms | 631 tok/s |
| dynamic（动态拼接） | 17.59 ms | 1535 tok/s |
| prealloc（预分配） | 17.22 ms | 1568 tok/s |

无缓存明显慢于两种缓存模式（约 2.4x），证明缓存本身有效。动态与预分配在这个
**极小模型 + CPU** 上耗时接近（2% 以内，且会随机器与单次运行波动）——复制量优势主要体现在
内存带宽与分配次数上，在更大模型 / 长上下文 / GPU 场景才显著。此处如实记录，不夸大为速度结论。

## 五、交付物与分工边界

| 文件 | 归属 | 说明 |
| --- | --- | --- |
| `src/inference/kv_cache_prealloc.py` | A 新增 | 预分配缓存类 |
| `src/inference/generate_prealloc.py` | A 新增 | 生成循环 + `run_generate` 三模式入口 |
| `src/model/attention.py` / `block.py` / `gpt.py` | A 修改 | 各加 cache 协议分支，原调用路径不变 |
| `tests/test_kv_cache_prealloc.py` | A 新增 | 11 个用例 |
| `scripts/benchmark_kv_modes.py` | A 新增 | 复制量 / 耗时基准 |
| `docs/kv_cache_prealloc*.md` / `*.svg` | A 新增 | 方案、设计图、判据图、本文档 |
| `src/inference/kv_cache.py` / `generate.py` / `sampling.py` | **C 的文件** | 仓库基线，**未改动**；`run_generate` 的 none / dynamic 模式直接调用 C 的 `generate` |

运行环境：仓库根目录，Python 3.11 + PyTorch（CPU 实测）。
`tests/test_kv_cache_prealloc.py` 与仓库原有 48 个用例一起跑通（59 个，1 个跳过）。
