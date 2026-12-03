# 最终模型架构与参数量（A.md 第 2 项）

> 配套图：`architecture_structure.svg`（整体结构 + Block 内部 + LayerNorm 位置，橙色标注）。
> 参数量由 `scripts/count_params.py` 实例化真实模型统计，证据存于 `docs/evidence/model_params.json`。
> 复现命令（仓库根目录）：`python scripts/count_params.py`

## 一、结构 → 文件 / 类 映射表（含 LayerNorm 位置）

每个结构对应哪个文件、哪个类，参数量是多少：

| 结构 | 文件 / 类 | 是什么 | 参数量 |
| --- | --- | --- | --- |
| 输入 `idx` | `src/model/gpt.py` · `GPT.forward` | `[B,T]` 的 token ID 整数矩阵 | 0 |
| `token_embedding` | `src/model/gpt.py` · `GPT` | `nn.Embedding(30, 64)`，token ID → 64 维字义向量 | 1,920 |
| `position_embedding` | `src/model/gpt.py` · `GPT` | `nn.Embedding(128, 64)`，位置 → 64 维位置向量 | 8,192 |
| `embedding_dropout` | `src/model/gpt.py` · `GPT` | `nn.Dropout(0.1)`，嵌入相加后的随机失活 | 0 |
| `ln1` | `src/model/block.py` · `TransformerBlock` | **LayerNorm(64)，注意力之前**（Pre-LN） | 128 |
| `attention` | `src/model/attention.py` · `CausalSelfAttention` | 因果自注意力，4 个线性层 Q/K/V/proj | 16,640 |
| `ln2` | `src/model/block.py` · `TransformerBlock` | **LayerNorm(64)，FFN 之前**（Pre-LN） | 128 |
| `feedforward` | `src/model/feedforward.py` · `FeedForward` | 64→256→GELU→64→Dropout | 33,088 |
| `blocks` | `src/model/block.py` · `TransformerBlock` | 一个 Block 合计 49,984，共堆叠 **2 层** | 99,968 |
| `final_norm` | `src/model/gpt.py` · `GPT` | **LayerNorm(64)，lm_head 之前（最后一处）** | 128 |
| `lm_head` | `src/model/gpt.py` · `GPT` | `nn.Linear(64, 30, bias=False)`，输出预测分数 | 1,920 |
| 输出 `logits` | `src/model/gpt.py` · `GPT.forward` | `[B,T,30]`，每个位置对 30 个 token 打分 | 0 |

**LayerNorm 放在哪里（共 5 处，全部是"先归一化、再进子层"的 Pre-LN 风格）：**

1. 每个 Block 内 `ln1`：注意力之前 —— `x + Dropout(Attn(ln1(x)))`
2. 每个 Block 内 `ln2`：FFN 之前 —— `x + FFN(ln2(x))`
3. 2 个 Block 共 2×2 = 4 处，再加输出前的 `final_norm` 共 **5 处**，合计参数 5 × 128 = 640

> 为什么放在子层**之前**（Pre-LN）：归一化后的数值更稳定，梯度能沿残差通路直接回传，比"之后归一化"（Post-LN）更容易训练。GPT-2 用的正是 Pre-LN。

## 二、最终模型配置表

| 项目 | 值 | 来源 / 说明 |
| --- | --- | --- |
| 层数 `n_layer` | **2** | `config.py` · `ModelConfig` 默认，即 2 个 TransformerBlock |
| 注意力头数 `n_head` | **4** | `config.py` · `ModelConfig` 默认 |
| 每头维度 `d_head` | 16 | 64 ÷ 4，硬约束 `n_embd % n_head == 0` |
| 嵌入维度 `n_embd` | **64** | `config.py` · `ModelConfig` 默认，一个 token 用 64 个数字表示 |
| 上下文长度 `context_length` | **128** | `config.py` · `ModelConfig` 默认，一次最多处理 128 个 token |
| 词表大小 `vocab_size` | **30** | 语料实测（26 个字母去掉 j + 空格 + `. : ? \n`），由 `CharTokenizer` 决定 |
| FFN 隐藏维度 | 256 | 4 × n_embd，GPT-2 同款比例 |
| dropout | 0.1 | `config.py` · `ModelConfig` 默认 |
| **总参数量** | **112,128**（约 0.11 M） | `count_params.py` 实测 |

**参数量构成**（合计 112,128）：

| 模块 | 参数量 |
| --- | --- |
| token_embedding（30×64） | 1,920 |
| position_embedding（128×64） | 8,192 |
| Block × 2（每个 49,984） | 99,968 |
| final_norm | 128 |
| lm_head（64×30，无 bias） | 1,920 |

单个 Block 内部（49,984）：ln1 128 + attention 16,640（Q/K/V/proj 四个 64×64 线性层各 4,160）+ ln2 128 + FFN 33,088（64×256+256=16,640 与 256×64+64=16,448）。

## 三、与 GPT-2 的对照（"GPT-2 风格"指什么）

结构上逐项对应 GPT-2：因果自注意力、Pre-LN 残差、FFN 隐藏层 4 倍扩展、学习式位置嵌入、输出前最终 LayerNorm。差别只在规模：

| | GPT-2 最小版 | 本项目 |
| --- | --- | --- |
| 层数 | 12 | 2 |
| 头数 | 12（每头 64 维） | 4（每头 16 维） |
| 嵌入维度 | 768 | 64 |
| 上下文长度 | 1024 | 128 |
| 词表大小 | 50,257（BPE） | 30（字符级） |
| 参数量 | 约 124 M | 112,128 |

一处细节差异：GPT-2 的 `lm_head` 与 token embedding **共享权重**（weight tying），本项目 `lm_head` 是独立参数（多出 1,920 个参数），这是最小实现里常见的选择。

## 四、复现方式

```bash
python scripts/count_params.py
```

脚本会用最终配置实例化 `GPT(vocab_size=30, context_length=128, n_embd=64, n_layer=2, n_head=4)`，逐个 `named_parameters()` 计数并按模块分组，总数 112,128 即实测值，不依赖任何手算。
