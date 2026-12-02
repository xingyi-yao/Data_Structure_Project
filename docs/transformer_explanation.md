# 手写 Transformer：结构说明与验证证据

> 对应 A.md 第 1 项：讲清并验证手写 Transformer。  
> 目标：证明不仅写出了模型，而且知道它怎么算、为什么算得对。

## 0. 一句话结论

主模型用自己写的 `CausalSelfAttention` 计算注意力；在 CPU / float32 / seed=42 / 输入 `[2,16,64]` / 4 头 / 每头 16 维的条件下，它与同权重 PyTorch SDPA 的**最大绝对误差为 1.1920928955078125e-07（约 1.19×10⁻⁷）**；把输入后半段 `x[:, 8:]` 换成随机数后，前半段输出 `y[:, :8]` 的**最大变化为 0.0**。前者说明计算与标准实现一致，后者说明模型没有偷看未来。

## 1. 结构图

![手写 Transformer 结构图](transformer_structure.svg)

如果 SVG 在答辩 PPT 或文档里显示异常，可直接用同目录下的 `transformer_structure.svg` 原文件插入（矢量图，放大不糊）。

**结构图必须画出的五件事**（这也是答辩讲解的顺序）：

1. **整体数据流**：token ID 与位置 ID → 嵌入相加 → N 个 Transformer Block → 最终 LayerNorm → `lm_head` → logits `[B,T,V]`。
2. **Q/K/V 的形状变化**：`[B,T,D] → Linear → [B,T,D] → reshape 拆头 → [B,T,H,d_head] → transpose → [B,H,T,d_head]`；分数是 `[B,H,T,T]`；合头后回到 `[B,T,D]`。
3. **多头如何拆分与合并**：`D = H × d_head = 4 × 16 = 64`；每个头独立做 `softmax(QKᵀ/√d_head)·V`，最后把 4 个头拼回 64 维再过输出投影。
4. **因果掩码**：下三角保留、上三角置 `−inf`，softmax 后上三角变成 0；所以位置 t 的输出只包含 t 及之前的信息。
5. **两处残差 + Pre-LN**：`x ← x + Dropout(Attention(LN1(x)))`，`x ← x + FFN(LN2(x))`；FFN 是 `D → 4D → GELU → D`（本例 64→256→64）。

图中蓝色为手写注意力路径，绿色为嵌入/FFN，红色为因果掩码；SDPA 不画在主路径上，只在验证结果里作为对照出现。

## 2. 沿着一个短输入走一遍（维度走查）

示例配置：`B=2, T=16, D=64, H=4, d_head=16, dropout=0`（eval 模式）。

| 步骤          | 代码位置                                                            | 张量形状           | 含义                                   |
| ----------- | --------------------------------------------------------------- | -------------- | ------------------------------------ |
| 输入          | `gpt.py` forward                                                | `[2,16]`       | token ID，位置 ID 由 `arange(T)` 生成      |
| 嵌入相加        | `gpt.py`                                                        | `[2,16,64]`    | token embedding + position embedding |
| Q/K/V 投影    | `attention.py` `self.query/key/value`                           | `[2,16,64]` ×3 | 每个位置产生三组向量                           |
| reshape 拆头  | `attention.py` `.reshape(B,T,H,dh)`                             | `[2,16,4,16]`  | 把 64 维平均分成 4 个 16 维的头                |
| transpose   | `attention.py` `.transpose(1,2)`                                | `[2,4,16,16]`  | 把「头」放到 batch 后面，便于并行算                |
| 分数          | `attention.py` `scores = (q @ kᵀ) * scale`                      | `[2,4,16,16]`  | `scale = 1/√16 = 0.25`               |
| 掩码          | `attention.py` `masked_fill(~mask, -inf)`                       | `[2,4,16,16]`  | 上三角（未来位置）被屏蔽                         |
| 权重          | `attention.py` `softmax(scores, dim=-1)`                        | `[2,4,16,16]`  | 每行和为 1，未来位置为 0                       |
| 聚合          | `attention.py` `weights @ v`                                    | `[2,4,16,16]`  | 每个位置混入了可见位置的信息                       |
| 合头 + 输出投影   | `attention.py` `.transpose().contiguous().view()` + `self.proj` | `[2,16,64]`    | 4 个头拼回原维度                            |
| 残差①         | `block.py`                                                      | `[2,16,64]`    | `x + Dropout(attn(LN1(x)))`          |
| FFN         | `feedforward.py`                                                | `[2,16,64]`    | `64→256→GELU→256→64→Dropout`         |
| 残差② + 最终归一化 | `block.py` / `gpt.py`                                           | `[2,16,64]`    | `x + FFN(LN2(x))`，最后 `final_norm`    |
| 输出          | `gpt.py` `lm_head`                                              | `[2,16,V]`     | 每个位置的下一个 token 分数                    |

## 3. 因果掩码为什么能防止偷看未来

`causal_mask = torch.tril(torch.ones(T, T, dtype=torch.bool))`，即只允许 `j ≤ i` 的位置参与第 `i` 个位置的注意力。未来位置被填成 `−inf`，softmax 后恰好变成 0（不是近似 0）。因此改变第 8 个位置之后的输入，只可能影响第 8 个位置之后的输出；第 0～7 个位置的输出在数学上完全不变。这就是第二项验证的理论依据，也是它实测为严格 `0.0` 而不是一个很小数的原因。

## 4. 两项验证（条件、结果、怎么讲）

| 验证            | 条件                                                     | 实测结果                                          | 说明                                         |
| ------------- | ------------------------------------------------------ | --------------------------------------------- | ------------------------------------------ |
| 手写注意力 vs SDPA | CPU、float32、seed=42、`[2,16,64]`、4 头、每头 16 维、eval、同权重加载 | 最大绝对误差 **1.1920928955078125e-07**（≈1.19×10⁻⁷） | 数量级是 float32 舍入误差，证明手写公式、缩放、mask、合头与标准实现一致 |
| 因果性           | 同一输入，把 `x[:, 8:]` 替换为随机数，比较 `y[:, :8]`                 | 最大变化 **0.0**                                  | 前半段完全不受未来输入影响，证明没有偷看未来                     |

仓库里对应的测试是 `tests/test_attention.py`（`test_manual_matches_sdpa`、`test_reference_causality`、`test_shape_causality_and_equivalence`）。`scripts/verify_attention.py` 可独立复现这两个数值（对真实模块 `CausalSelfAttention` 与同权重的 `SDPAAttention`），实测结果入库于 `docs/evidence/attention_verification.json`。

**复现命令**（仓库根目录，Python 3.11 + PyTorch）：

```bash
python scripts/verify_attention.py
```

仓库整合版需要 Python 3.11（新代码用了 Python 3.10 的类型联合写法），在仓库根目录可跑：

```bash
python -m unittest tests.test_attention -v
python -m src.optimization.attention_benchmark --lengths 64 128 256
```

**答辩 30 秒讲法**：

> 我的注意力是自己按公式写的：输入 64 维先投影成 Q、K、V，平均拆成 4 个 16 维的头，每头算 QKᵀ 除以 √16，加上因果掩码再 softmax，乘回 V 后把头拼回 64 维。为了证明算对，我用同一组权重把它和 PyTorch 的 SDPA 对比，最大绝对误差只有 1.19×10⁻⁷；为了证明没有看未来，我把输入后半段换成随机数，前半段输出的最大变化是 0。这两项结果说明我的实现既正确又满足自回归约束。

**可能被追问的点**：

- *为什么误差不是 0？* — 手写实现与 SDPA 的矩阵乘累加顺序/内核不同，float32 舍入差异在 10⁻⁷ 量级属正常。
- *为什么因果性变化恰好是 0？* — 掩码把未来位置的权重置为 `−inf`，softmax 后严格为 0，所以未来输入对前面的输出没有任何贡献路径。
- *SDPA 是不是主模型？* — 不是。`SDPAAttention` 只用于数值对照和性能实验，正式训练/生成走的是手写的 `CausalSelfAttention`。

## 5. 证据文件清单

- `docs/transformer_structure.svg` — 结构图（可直接插入报告/PPT）
- `docs/transformer_explanation.md` — 本说明
- `scripts/verify_attention.py` — 可复现的两项验证脚本
- `docs/evidence/attention_verification.json` — 实测结果（含环境、形状、两项指标）
- `docs/transformer_plain_explanation.md`、`docs/embedding_lookup.svg` — 通俗版逐步讲解与配图

关键数值（1.19×10⁻⁷ 与 0.0）已直接写在本说明中，不依赖 JSON 文件；脚本默认把结果写到 `outputs/diagnostics/`，该目录不入库，入库副本放在 `docs/evidence/`。
