---
title: "LLM 架构与自回归推理本质"
---

大语言模型（LLM）在生产环境中的服务质量、吞吐上限与单位 Token 成本，本质上由两个底层事实共同决定：**Decoder-only Transformer 的算子结构**，以及**自回归生成（Autoregressive Decoding）引发的计算—访存分裂**。本章从经典与现代 Transformer 架构切入，建立从词元化、注意力前向、KV Cache 显存账本、Roofline 算术强度到采样输出的完整系统心智模型，并直接对照 `mini-sglang` 真实源码建立工程映射。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · 现代 Transformer 算子链</div>
    <p>从原始 Encoder-Decoder 演进至 Decoder-only：掌握 Tokenizer/Embedding、RoPE、GQA、Pre-RMSNorm 与 SwiGLU 的数学形式及融合算子实现。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · 训练 vs 推理两阶段分裂</div>
    <p>训练依靠 Causal Mask 实现序列并行；推理步间串行、步内并行，分裂为计算密集的 Prefill 与带宽受限的 Decode。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · Roofline 与 KV 显存账本</div>
    <p>精确推导 GEMM 算术强度、硬件拐点与逐 Token KV Cache 字节公式，量化定位 Compute-bound 与 Memory-bound 边界。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · 采样策略与生产场景瓶颈</div>
    <p>拆解 Temperature、Top-K、Top-P 的概率分布重塑与 FlashInfer 采样实现，定位 Agent 循环与多轮对话的真实瓶颈。</p>
  </div>
</div>

---

## <span class="step-badge">01</span> LLM 能力边界、工程生态与推理成本约束

### 1.1 定义、演进脉络与概率边界

大语言模型（Large Language Model, LLM）是基于深度神经网络在海量语料上预训练得到的条件概率模型。给定前文词元序列 $x_{<t} = (x_1, x_2, \dots, x_{t-1})$，模型的核心计算目标是估计词表 $\mathcal{V}$ 上下一个词元 $x_t$ 的条件概率分布：

$$
P(x_t \mid x_1, x_2, \dots, x_{t-1}; \theta)
$$

当参数规模（数十亿至万亿级参数）与训练语料规模跨过阈值后，这一单一的 Next-Token Prediction 目标涌现出代码生成、多步推理、跨语言翻译与工具编排能力。现代 LLM 的关键演进节点如下：

- **2017 年**：Google 提出 Transformer（*Attention Is All You Need*），以全并行的自注意力机制取代 RNN/CNN 的序列递归结构。
- **2018–2019 年**：分化出双向编码器（BERT）与自回归解码器（GPT）两条路线，确立“大规模预训练 + 任务适配”范式。
- **2020 年**：GPT-3（175B 参数）验证了大规模自回归模型的少样本上下文学习（In-Context Learning）能力与 Scaling Law。
- **2022 年至今**：ChatGPT 推动对话与 Agent 应用爆发；LLaMA、Qwen、DeepSeek 等开源系列推动底层架构全面演进至 **Decoder-only + RoPE + RMSNorm + GQA/MLA + SwiGLU/MoE**。

<div markdown=1 class="intuition-box">
<p class="box-label">工程边界认知</p>

LLM 本质上是基于训练分布进行高维条件概率外推的统计模型，因此存在四类确定性边界：（1）**幻觉（Hallucination）**——输出局部概率高但与客观事实不符的序列；（2）**知识截断**——参数记忆静态冻结在训练语料截止时间；（3）**有限上下文窗口**——注意力计算复杂度与 KV Cache 显存限制了单次前向可容纳的 Token 上限；（4）**缺乏原生因果执行与实时环境感知**——需依赖外部工具与执行器闭环验证。
</div>

### 1.2 核心工程概念图谱

在深入推理引擎底层之前，先统一贯穿全书的模型基础术语与上层应用生态概念：

| 层次 | 术语 | 精确工程定义 |
| :--- | :--- | :--- |
| **模型基础** | **Token（词元）** | 分词器（Tokenizer，如 BPE）切分的最小离散输入单位，映射为整型 ID（例如 DeepSeek 词表下 1 Token $\approx 1.6\text{–}1.7$ 个汉字）。 |
| **模型基础** | **Embedding（词嵌入）** | 将离散 Token ID 查表映射为 $d_{\text{model}}$ 维连续稠密向量的表示层，编码语义与句法特征。 |
| **模型基础** | **Parameters（参数量）** | 模型可学习权重张量的元素总数（如 8B $= 8 \times 10^9$ 个浮点数）；BF16/FP16 下单参数占 2 Bytes。 |
| **模型基础** | **Autoregressive Generation** | 自回归生成：每步将历史序列（Prompt + 已生成 Token）作为条件，串行输出下一个 Token，直至遇到 EOS 或达到长度上限。 |
| **模型基础** | **Context Window（上下文窗口）** | 单次推理可处理的最大 Token 总数（含输入与输出）；现代长上下文旗舰模型可达 128K–1M Tokens。 |
| **应用系统** | **Prompt Engineering** | 通过结构化指令、约束与少样本示例调控模型输出分布的输入设计方法。 |
| **应用系统** | **Context Engineering** | 在有限上下文窗口内动态编排系统指令、历史记忆、检索片段与工具状态的系统工程，同时约束注意力稀释与 Token 成本。 |
| **应用系统** | **RAG（检索增强生成）** | 在前向推理前从外部向量库/搜索引擎检出高相关文档并注入上下文，缓解知识陈旧与幻觉问题。 |
| **应用系统** | **Skill / Agent / Harness** | **Skill** 是封装特定任务流程与工具规范的可复用模块；**Harness** 是负责工具调度、记忆管理与执行循环的运行时底座；三者构成工程等式：**模型（推理核心）+ Harness（执行底座）= Agent（智能体）**。 |

### 1.3 为什么高效推理引擎是生产刚需

在对话助手、长文本写作/翻译、AI 编程工具（Claude Code、Codex、Cursor 等）大规模落地的背景下，推理层的**延迟**与**显存成本**直接决定产品生死：

- **显存与成本瓶颈**：自回归解码要求缓存历史 Token 的 Key/Value 状态（KV Cache），显存占用随批次大小 $B$ 和序列长度 $S$ 线性扩张。在高并发服务中，超过 **70%** 的 GPU HBM 会被 KV Cache 占据；一旦发生缓存驱逐（Eviction），被迫重算历史前缀会使单位 Token 成本上升 **2–3.5 倍**（在部分中型企业智能客服集群中，KV Cache 瓶颈与驱逐重算开销甚至占到单月总运营成本的 78%）。
- **交互延迟 SLO**：用户体验由两大指标锚定——**首字延迟 TTFT**（Time To First Token，取决于 Prefill）与**逐字延迟 TPOT**（Time Per Output Token，取决于 Decode）。满足人类流畅阅读速度（$\text{TPOT} \le 150\ \text{ms/token}$，交互式编码与 Agent 场景往往要求 $< 20\text{–}40\ \text{ms/token}$）是推理系统调度与算子优化的硬约束。

---

## <span class="step-badge">02</span> 现代 Decoder-only Transformer 核心架构与算子演进

原始 Transformer（2017）采用 Encoder-Decoder 双塔结构（见图 1），左侧编码器做双向自注意力，右侧解码器通过掩码自注意力（Masked Self-Attention）执行因果自回归。现代通用 LLM（LLaMA、Qwen、Mistral、DeepSeek 等）统一收敛为 **Decoder-only** 架构：仅保留堆叠 $L$ 层的因果解码器 Block，并对位置编码、注意力头结构、归一化与前馈网络进行了面向长上下文与高吞吐推理的系统升级。

![图 1. 原始 Transformer 的 Encoder-Decoder 整体架构](assets/images/part1/1-1-transformer.png)

下面沿着一个输入请求在现代 Decoder-only 模型中的完整前向张量流，逐组件剖析经典数学定义、现代 SOTA 演进，以及 `mini-sglang` 中的真实代码落点。

### 2.1 Tokenizer、VocabParallelEmbedding 与 LMHead

1. **输入端**：原始文本经 Tokenizer 编码为形状为 $[N]$ 的整型序列 `input_ids`（推理引擎通常将批次中变长请求展平打包为 Ragged 1D 序列，而非低效的 Padding 2D 张量），查表权重矩阵 $W_E \in \mathbb{R}^{|V| \times d}$ 得到初始隐状态 $X^{(0)} \in \mathbb{R}^{N \times d}$。
2. **输出端**：经过 $L$ 层 Decoder Block 与末层归一化后，通过输出投影矩阵 $W_{\text{lm}} \in \mathbb{R}^{|V| \times d}$ 计算词表维度的未归一化对数概率（Logits）：$z = h W_{\text{lm}}^\top \in \mathbb{R}^{B \times |V|}$。部分模型启用 `tie_word_embeddings=True` 复用 $W_E$ 以节省显存。

<div markdown=1 class="intuition-box">
<p class="box-label">mini-sglang 工程细节：Prefill 末 Token 裁剪</p>

查看 `minisgl/layers/embedding.py` 中的 `ParallelLMHead.forward()` 可以发现一个关键推理优化：在 Prefill 阶段，虽然前向计算了全部 $N$ 个输入 Token 的隐状态，但我们**只需要预测每个请求的下一个 Token**。因此 `ParallelLMHead` 通过 `indices = batch.attn_metadata.get_last_indices(bs)` 仅提取每个序列末尾位置的隐状态 `x[indices]` 执行词表大矩阵乘，避免了将数千个中间输入 Token 投影到十几万维词表的巨额无效 GEMM 与显存分配。
</div>

### 2.2 位置编码：从 Sinusoidal 到 RoPE（旋转位置编码）

自注意力矩阵运算 $QK^\top$ 对输入序列具有**置换不变性（Permutation Invariance）**——若不注入位置信息，集合 $\{\text{A}, \text{B}, \text{C}\}$ 的任意排列会产生相同的注意力输出。

#### 经典基线：正余弦绝对位置编码（Sinusoidal PE）

原始 Transformer 对位置 $pos \in \{0, 1, \dots, N-1\}$ 和维度配对索引 $i \in \{0, 1, \dots, d_{\text{model}}/2 - 1\}$ 定义无参三角编码，并与词嵌入直接相加 $X = \text{Embedding} + PE(pos)$：

$$
\begin{align*}
PE_{(pos, 2i)} &= \sin\!\left(\frac{pos}{10000^{2i / d_{\text{model}}}}\right) \\
PE_{(pos, 2i+1)} &= \cos\!\left(\frac{pos}{10000^{2i / d_{\text{model}}}}\right)
\end{align*}
$$

该构造具备两个优良数学性质：
- **多尺度频率谱**：低维索引（小 $i$）波长短、频率高，精细区分相邻位置；高维索引（大 $i$）波长长、频率低，表征长程跨度。
- **线性相对偏移**：由三角和角公式，$PE_{pos+k}$ 可表示为 $PE_{pos}$ 经仅依赖偏移量 $k$ 的 $2\times 2$ 旋转矩阵变换得到。

#### 现代标配：RoPE（Rotary Position Embedding）

Sinusoidal PE 在输入层做**加法注入**，经过多层的线性投影 $W^Q, W^K$ 后相对位置关系会被交叉项稀释。现代 LLM（LLaMA / Qwen / DeepSeek）改用 **RoPE**：不在 Embedding 阶段加位置向量，而是在每一层 Attention 计算点积前，直接对 $q_m$ 和 $k_n$ 的每对相邻二维分量 $(x_{2i}, x_{2i+1})$ 施加角度为 $m\theta_i$ 的二维正交旋转（其中 $\theta_i = \text{base}^{-2i/d_h}$）：

$$
R_{\Theta, m}^{(i)} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix}
$$

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 为什么 RoPE 天然编码精确相对位置</p>

利用二维旋转矩阵的正交性 $(R_{\Theta, m})^\top R_{\Theta, n} = R_{\Theta, n - m}$，位置 $m$ 的 Query 与位置 $n$ 的 Key 的点积精确化简为：

$$
\langle R_{\Theta, m} q_m,\, R_{\Theta, n} k_n \rangle = q_m^\top R_{\Theta, m}^\top R_{\Theta, n} k_n = q_m^\top R_{\Theta, n - m} k_n
$$

内积结果**严格仅依赖于相对距离 $(n - m)$**，同时保持向量欧氏模长不变，且与 KV Cache 完全兼容——每个历史 Token 的 Key 在写入 KV Cache 前施加一次旋转即可永久复用。
</div>

在 `minisgl/layers/rotary.py` 中，`RotaryEmbedding` 在初始化时一次性预计算全部位置的 `_cos_sin_cache`（支持 `default`、`llama3` 分段频率缩放与 `yarn` 长上下文外推），前向直接调用 FlashInfer 融合算子 `apply_rope_with_cos_sin_cache_inplace(positions, query, key, head_size, cos_sin_cache)` 原地完成旋转，零额外显存分配。

### 2.3 注意力机制：从 MHA 到 GQA（分组查询注意力）

![图 2. 多头注意力机制（Multi-Head Attention）结构](assets/images/part1/1-2-MultiHeadAttention.png)

#### 缩放点积注意力与多头切分（MHA）

给定隐状态 $X \in \mathbb{R}^{N \times d_{\text{model}}}$，线性投影得到 $Q = XW^Q, K = XW^K, V = XW^V$。将通道维度切分为 $h$ 个独立子空间（每头维度 $d_k = d_{\text{model}} / h$，原始论文为 $d_{\text{model}}=512, h=8, d_k=64$），各头并行执行缩放点积注意力：

$$
\text{Head}_i = \text{Attention}(Q_i, K_i, V_i) = \text{softmax}\!\left(\frac{Q_i K_i^\top}{\sqrt{d_k}} + M_{\text{causal}}\right) V_i
$$

$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{Head}_1, \dots, \text{Head}_h)\, W^O
$$

其中 $M_{\text{causal}}$ 在上三角位置（$j > i$）置为 $-\infty$ 以阻止未来信息泄露；缩放因子 $\frac{1}{\sqrt{d_k}}$ 的推导非常直接：若 $q, k$ 各分量独立服从零均值单位方差分布，则点积 $q^\top k = \sum_{r=1}^{d_k} q_r k_r$ 的方差为 $d_k$；除以 $\sqrt{d_k}$ 可将 logits 方差重置为 $1$，避免进入 $\text{softmax}$ 梯度饱和区。

#### 从 MHA → MQA → GQA 的推理显存与带宽压缩

标准 MHA 中 Query、Key、Value 头数相等（$H_q = H_{kv}$）。在 Decode 阶段，每生成 1 个 Token 都必须从 HBM 读出所有历史 Token 的全部 $H_{kv}$ 个头，KV Cache 体积与带宽开销极高。现代模型采用 **GQA（Grouped-Query Attention）**：将 $H_q$ 个 Query 头均匀划分为 $H_{kv}$ 组（组大小 $g = H_q / H_{kv}$），同一组内的 $g$ 个 Query 头共享 1 组 Key/Value 头：

| 注意力变体 | KV 头数 $H_{kv}$ | KV Cache 显存与 Decode 读取带宽 | 表达能力与精度 | 代表模型 |
| :--- | :---: | :---: | :--- | :--- |
| **MHA** | $H_q$ | $1\times$（基线，最高） | 最强 | GPT-3、LLaMA-1/2 7B |
| **GQA** | $H_q / g$（常见 $g=4,8$） | $1/g$（压缩 $4\times\text{–}8\times$） | 几乎无损于 MHA | LLaMA-3、Qwen2/3、Mistral |
| **MQA** | $1$ | $1/H_q$（极限压缩） | 长上下文精度略降 | Falcon、PaLM、StarCoder |
| **MLA** | 低秩潜向量 $c^{KV} \in \mathbb{R}^{d_c}$ | 较 MHA 压缩 $>90\%$ | 媲美甚至超越 MHA | DeepSeek-V2/V3/R1 |

在 `minisgl/models/utils.py` 的 `RopeAttn` 与 `minisgl/layers/attention.py` 的 `AttentionLayer` 中，系统把 $W^Q, W^K, W^V$ 合并为单次大矩阵乘 `LinearQKVMerged`（输出维度 $(H_q + 2 H_{kv}) d_h$），切分出 `q, k, v` 后按需执行 Qwen3 引入的 **QK-Norm**（`q_norm` / `k_norm`）与 RoPE，再交由 FlashInfer / FlashAttention 后端原生支持 GQA 广播计算——**无需在显存中物理复制 K/V 张量**。

### 2.4 归一化与残差连接：从 Post-LayerNorm 到 Pre-RMSNorm 融合

![图 3. 残差连接与层归一化（Add & Norm）](assets/images/part1/1-3-Add&Norm.png)

深层网络（32–128 层）面临梯度消失/爆炸与激活分布偏移两大难题，Transformer 通过**残差连接**与**归一化**协同解决：

- **残差连接（Residual Connection）**：$y = x + F(x)$，让子层学习相对恒等映射的增量修正 $F(x) = H(x) - x$，在反向传播时提供 $\frac{\partial y}{\partial x} = I + \frac{\partial F}{\partial x}$ 的无损梯度直通路径。
- **Post-Norm vs Pre-Norm**：原始论文采用 Post-Norm $\text{LayerNorm}(x + \text{Sublayer}(x))$，但在超深模型上需要精细 Warmup 才能收敛；现代 LLM 普遍采用 **Pre-Norm** $x + \text{Sublayer}(\text{Norm}(x))$，保持主干残差通路完全无归一化阻断，训练极其稳定。

#### LayerNorm 到 RMSNorm 的算子精简

经典 LayerNorm 对单 Token 隐藏向量 $v \in \mathbb{R}^d$ 同时计算均值 $\mu$ 与标准差 $\sigma$：

$$
\mu = \frac{1}{d}\sum_{i=1}^{d} v_i, \quad \sigma = \sqrt{\frac{1}{d}\sum_{i=1}^{d}(v_i - \mu)^2 + \varepsilon}, \quad \text{LayerNorm}(v) = \gamma \odot \frac{v - \mu}{\sigma} + \beta
$$

实验表明 LayerNorm 稳定性的核心贡献来自**尺度不变性（Rescaling）**而非均值平移（Re-centering）。现代 LLM 普遍改用 **RMSNorm（Root Mean Square Layer Normalization）**，移除减均值 $\mu$ 与偏置项 $\beta$：

$$
\text{RMS}(v) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} v_i^2 + \varepsilon}, \quad \text{RMSNorm}(v) = \frac{v}{\text{RMS}(v)} \odot \gamma
$$

RMSNorm 减少了一次全维度均值归约与偏置访存。更进一步，在推理引擎中（如 `minisgl/layers/norm.py` 的 `RMSNormFused`），会将上一子层的**残差相加（Add）**与当前子层的 **RMSNorm** 合并为单个 CUDA Kernel `fused_add_rmsnorm(x, residual, weight, eps)`，直接省去一次 HBM 读写往返。

### 2.5 前馈网络（FFN）：从 ReLU MLP 到 SwiGLU

![图 4. 前馈网络（Feed Forward）结构](assets/images/part1/1-4-FeedForward.png)

注意力层负责跨 Token 信息混合，而逐位置前馈网络（Position-wise FFN）独立作用于每个 Token 的特征通道，承载模型绝大多数的参数记忆与非线性特征变换。

- **激活函数的三个基本要求**：（1）**非线性**（避免多层线性映射坍缩为单层矩阵乘）；（2）**几乎处处可微**（支持梯度下降，ReLU 在 $x=0$ 处使用次梯度）；（3）**计算高效**（单次推理被调用数十亿次）。
- **经典 ReLU FFN**（原始 Transformer：$512 \to 2048 \to 512$，扩展倍率 $4\times$）：

$$
\text{FFN}_{\text{ReLU}}(x) = \max(0, x W_1 + b_1) W_2 + b_2
$$

- **现代 SwiGLU 门控网络**（LLaMA / Qwen 标配）：引入门控投影 $W_{\text{gate}}$、升维投影 $W_{\text{up}}$ 与降维投影 $W_{\text{down}}$ 三个无偏置线性层，通过 SiLU（Swish）激活逐元素门控相乘：

$$
\text{SwiGLU}(x) = \Big(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\Big) W_{\text{down}}, \qquad \text{SiLU}(z) = z \cdot \frac{1}{1 + e^{-z}}
$$

为了与传统 $4\times$ FFN（参数量 $2 \times d \times 4d = 8d^2$）保持相同参数量与计算预算，SwiGLU 将中间维度 $d_{\text{ff}}$ 设为 $\approx \frac{8}{3} d$（工程上常向上取整至 128 或 256 的倍数，以对齐 Tensor Core 分块），总参数量仍为 $3 \times d \times \frac{8}{3}d = 8d^2$。在 `minisgl/models/utils.py` 的 `GatedMLP` 中，$W_{\text{gate}}$ 与 $W_{\text{up}}$ 合并为一次列并行 GEMM `gate_up_proj`，输出交由 FlashInfer 融合算子 `silu_and_mul` 一步完成切分、SiLU 与逐元素乘法。

### 2.6 经典 Transformer 到现代 SOTA 架构演进总览

| 组件 / 维度 | 原始 Transformer (2017) | 现代主流演进 → 前沿 SOTA |
| :--- | :--- | :--- |
| 整体架构 | Encoder-Decoder | → Decoder-only → MoE（稀疏混合专家） |
| 位置编码 | Sinusoidal 绝对正余弦 | → Learned PE → ALiBi → **RoPE**（+ YaRN/NTK 外推）→ NoPE |
| 注意力机制 | MHA（多头注意力） | → MQA → **GQA** → **MLA** → NSA / DSA |
| 注意力范围 | 全局稠密注意力 | → 滑动窗口（SWA）→ 稀疏/块稀疏 → 全局/局部混合 |
| 归一化方法 | LayerNorm | → **RMSNorm** → QK-Norm / 双重归一化 |
| 归一化位置 | Post-Norm | → **Pre-Norm**（配合 Fused Add+RMSNorm） |
| 激活与 FFN | ReLU + Dense MLP ($4d$) | → GeLU → **SwiGLU** ($\frac{8}{3}d$) → 细粒度 MoE FFN |
| KV 处理 | 无缓存逐次重算 | → KV Cache → PagedAttention → RadixAttention → KV 量化 |
| 计算精度 | FP32 | → FP16 / BF16 → **FP8** → INT8 / INT4 (W4A16/AWQ) |

{% details 点击展开：mini-sglang 中 LlamaForCausalLM 完整前向源码剖析 %}

下面直接查看 `upstream-minisgl/python/minisgl/models/llama.py` 的真实实现。不到 80 行代码清晰呈现了现代 Decoder-only Transformer 的全部核心组件与融合技巧：

```python
# 来源: minisgl/models/llama.py
class LlamaDecoderLayer(BaseOP):
    def __init__(self, config: ModelConfig, layer_id: int):
        self.self_attn = LlamaAttn(config, layer_id)          # 合并 QKV 投影 + RoPE + GQA Attention + O 投影
        self.mlp = LlamaMLP(config)                           # 合并 Gate/Up 投影 + silu_and_mul + Down 投影
        self.input_layernorm = RMSNormFused(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNormFused(config.hidden_size, config.rms_norm_eps)
        self._layer_id = layer_id

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # 1. 第 0 层 residual=None 执行普通 RMSNorm；后续层直接把上一层 MLP 输出与残差融合相加再 Norm
        x, residual = self.input_layernorm.forward(x, residual)
        # 2. GQA 自注意力（内部调用全局 attn_backend 写入并读取 Paged KV Cache）
        x = self.self_attn.forward(x)
        # 3. 融合 Attention 残差加法 + Post-Attention RMSNorm
        x, residual = self.post_attention_layernorm.forward(x, residual)
        # 4. SwiGLU 前馈网络
        x = self.mlp.forward(x)
        return x, residual

class LlamaModel(BaseOP):
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens.forward(input_ids)
        residual: torch.Tensor | None = None
        for layer in self.layers.op_list:
            x, residual = layer.forward(x, residual)
        # 末层再次利用 RMSNormFused 把最后一层 MLP 输出加回残差并归一化
        return self.norm.forward(x, residual)[0]
```

**工程要点**：注意 `residual` 并非在每层末尾显式做 `x = x + residual`，而是被“延迟传递”到下一层的 `RMSNormFused` 内部做 `fused_add_rmsnorm` 融合执行——这让一个 32 层模型直接省去 64 次独立的张量加法 Kernel Launch 与 HBM 读写。

{% enddetails %}

---

## <span class="step-badge">03</span> 训练 vs 推理：自回归机制、成本账本与协同设计

### 3.1 计算范式的根本分歧

虽然训练与推理在单步数学形式上都是估计条件概率 $P(\text{token}_i \mid \text{token}_{<i})$，但前文来源与并行结构截然不同：

![图 5. 训练与推理在条件概率输入来源上的核心差异](assets/images/part1/2-1-训练vs推理.png)

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>训练阶段（Training）</h4>
    <ul>
      <li><strong>输入来源</strong>：已知完整标注序列（Ground-Truth，即 Teacher Forcing）。</li>
      <li><strong>计算模式</strong>：配合 <strong>Causal Mask</strong> 在一次前向中<strong>全序列并行</strong>计算所有位置的预测与交叉熵 Loss，并保存中间激活供反向传播更新权重。</li>
      <li><strong>单 Token 算力</strong>：前向 $\approx 2N$ + 反向 $\approx 4N = \mathbf{6N\ \text{FLOPs}}$。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>推理阶段（Inference）</h4>
    <ul>
      <li><strong>输入来源</strong>：用户 Prompt + 模型先前自回归生成的 Token。</li>
      <li><strong>计算模式</strong>：权重冻结、无反向传播；必须等第 $t$ 个 Token 采样完成才能作为第 $t+1$ 步输入，呈现<strong>步间串行、步内并行</strong>特征。</li>
      <li><strong>单 Token 算力</strong>：仅前向 $\approx \mathbf{2N\ \text{FLOPs}}$，但必须用 KV Cache 缓存历史 K/V 以避免 $\mathcal{O}(S^3)$ 重复计算。</li>
    </ul>
  </div>
</div>

### 3.2 8B 模型训练 vs 规模化推理成本量化

为什么工业界要在推理引擎（SGLang / vLLM / TensorRT-LLM）上投入巨大精力？用一组 8B（$N = 8 \times 10^9$，BF16）模型的精确算力账本即可看清长期成本结构：

<div markdown=1 class="formula-card">
<p class="box-label">成本账本 · 8B 模型单次预训练 vs 生产日活推理</p>

1. **完整预训练一次**：
   - 按 Chinchilla Scaling Law 最优数据配比（$D \approx 20N$），训练语料 $D = 1.6 \times 10^{11}$ Tokens。
   - 总浮点运算量：$C_{\text{train}} = 6ND = 6 \times 8 \times 10^9 \times 1.6 \times 10^{11} \approx 7.68 \times 10^{21}\ \text{FLOPs}$。
   - 按 NVIDIA H100 BF16 Tensor Core 理论峰值 $989\ \text{TFLOPs}$ 估算（不计 MFU 折损），约需 $\frac{7.68 \times 10^{21}}{86400 \times 9.89 \times 10^{14}} \approx 90$ 张 H100 训练 **1 天**；计入实际 40%–50% MFU，一次性训练投入约数十万美元。
2. **线上推理服务（输入 512 Tokens + 输出 128 Tokens）**：
   - 单次请求仅前向传播：$C_{\text{req}} \approx 2N \times (S_{\text{in}} + S_{\text{out}}) = 2 \times 8 \times 10^9 \times 640 \approx 1.02 \times 10^{13}\ \text{FLOPs}$。
   - 若日活服务 100 万次请求，月度算力与 GPU 租赁成本即达数万美元，**年度累计推理总成本远超一次性预训练成本**——而且这还未计入 Decode 阶段低算力利用率导致的额外卡数放大。
</div>

### 3.3 设计时绑定，运行时协作

![图 6. 训练与推理的闭环协作关系](assets/images/part1/2-2-训练与推理协作.png)

训练与推理并非割裂的上下游，而是深度耦合的系统闭环：

1. **推理嵌入在训练循环中**：每个 Epoch 的验证评估、以及后训练强化学习（RLHF / GRPO / PPO）中的大规模 Rollout 采样，本质上都是高吞吐在线推理（如今生产级 RL 框架如 verl、slime、OpenRLHF 均直接内嵌 SGLang 作为 Rollout 引擎）。
2. **训练期架构决策锁死推理上限**：
   - **显存硬约束**：70B 模型在 FP16/BF16 下仅权重即占 $\sim 140\ \text{GB}$，直接决定最少需要多卡张量并行（TP）。
   - **注意力与 KV 结构**：GQA、MLA、滑动窗口注意力必须在预训练阶段确立，部署期无法无损改造。
   - **量化友好性**：INT8 / FP8 / INT4 低比特推理若结合量化感知训练（QAT）或 FP8 原生训练，可显著抑制量化精度退化。

---

## <span class="step-badge">04</span> Prefill vs Decode 深度拆解与 KV Cache 显存精确推导

### 4.1 一次请求的完整 Token 生命周期

![图 7. 一次 LLM 推理请求中 Token 的完整生命周期](assets/images/part1/2-3-一个token的生命周期.png)

一个标准推理请求从进入引擎到返回完整文本，经历四个确定阶段：

1. **请求调度（Scheduling）**：Tokenizer 将 Prompt 编码为 Token ID 序列，推理引擎调度器（如 SGLang Scheduler）检查显存余量与前缀缓存，将其编排进入执行 Batch。
2. **预填充阶段（Prefill）**：将整段 Prompt 的所有 $N$ 个输入 Token **一次性并行**送入模型执行前向传播，计算并写入所有层的初始 KV Cache，在最后一个位置采样输出**第 1 个生成 Token**。此阶段耗时主导 **TTFT**。
3. **解码阶段（Decode）**：进入自回归循环——每步仅输入**上一步刚生成的 1 个 Token**，计算其 $q_t, k_t, v_t$，将 $(k_t, v_t)$ 追加写入 KV Cache，再让 $q_t$ 与全部历史 $K_{1:t}, V_{1:t}$ 做注意力计算并采样下一个 Token，直至触发 EOS 或达到 `max_tokens`。单步耗时主导 **TPOT / ITL**。
4. **流式解码返回（Detokenize & Stream）**：Detokenizer 将新生成的 Token ID 增量解码为 UTF-8 字符串，通过 SSE 流式推回客户端。

### 4.2 Prefill 与 Decode 的算力与流量定量对比

以经典的 **LLaMA-7B（MHA，FP16/BF16）** 为剖析基准：层数 $L = 32$，隐藏维度 $d = 4096$，SwiGLU 中间维度 $d_{\text{ff}} \approx \frac{8}{3}d = 10923$，头数 $H_q = H_{kv} = 32$（$d_h = 128$），模型权重体积 $\approx 14\ \text{GB}$。假设当前处理总计 $N = 3000$ 个输入 Token（例如 2 个并发请求合计 3000 Tokens）：

#### Prefill 阶段定量账本（并行处理 $N=3000$ Tokens）

单层前向传播包含三部分核心矩阵乘（回顾矩阵乘 $[M, K] \times [K, N]$ 的浮点运算次数为 $2MKN$）：

- **QKV 投影 + 输出投影 $W^O$**：4 个 $d \times d$ 矩阵乘，共 $2 \times 4 \times N d^2 = 8 N d^2$ FLOPs。
- **SwiGLU FFN**：$W_{\text{gate}}, W_{\text{up}}$（$d \times \frac{8}{3}d$）与 $W_{\text{down}}$（$\frac{8}{3}d \times d$），共 $2 \times 3 \times N \cdot \frac{8}{3} d^2 = 16 N d^2$ FLOPs。
- **Attention 核心计算**：$Q K^\top$（$[N, d_h] \times [d_h, N]$ 跨 $H_q$ 头）与 $\text{Score} \cdot V$（$[N, N] \times [N, d_h]$），合计 $2 \times 2 \times N^2 d = 4 N^2 d$ FLOPs（考虑 Causal Mask 下三角减半为 $2N^2d$，理论估算常按稠密上界 $4N^2d$ 计）。

$$
\text{FLOPs}_{\text{prefill}} \approx L \times \bigl(24 N d^2 + 4 N^2 d\bigr)
$$

代入 $L=32, d=4096, N=3000$：
- 线性投影 + FFN 项：$24 \times 3000 \times 4096^2 \approx 1.21 \times 10^{12}\ \text{FLOPs/层}$；
- Attention 二次项：$4 \times 3000^2 \times 4096 \approx 1.47 \times 10^{11}\ \text{FLOPs/层}$；
- **32 层总计算量** $\approx 32 \times (1.21 + 0.147) \times 10^{12} \approx \mathbf{43.4\ \text{TFLOPs}}$。在 A100 40GB（FP16 峰值 $312\ \text{TFLOPS}$）上，纯计算理论下界约 **$139\ \text{ms}$**。
- **HBM 内存流量**：读取全部权重 $14\ \text{GB}$ + 写入 3000 Tokens 的 KV Cache（$3000 \times 0.5\ \text{MB} \approx 1.5\ \text{GB}$）$\approx \mathbf{15.5\ \text{GB}}$。在 A100 40GB（$1.6\ \text{TB/s}$）上搬运仅需 $\sim 9.7\ \text{ms}$。**计算耗时远大于访存耗时**，一次权重读取被 3000 个 Token 充分摊销！

![图 8. 不同 Prompt 长度下线性层与注意力层 FLOPs 增长对比](assets/images/part1/2-4-不同Prompt的FLOPs对比.png)

如图 8 所示，当 $N \ll 6d$（如几千 Token 以内）时，总计算量由 $24Nd^2$ 主导，呈近似线性增长；当序列进入超长上下文区间（$N > 6d \approx 24\text{K}$）后，Attention 二次项 $4N^2d$ 迅速反超并主导 Prefill 延迟。

#### Decode 阶段定量账本（历史长度 $S=3000$，生成 1 个新 Token）

每步仅前向 1 个新 Token（$N=1$），其 Query 与历史 $S$ 个 Key/Value 做向量-矩阵乘：

$$
\text{FLOPs}_{\text{decode}} \approx L \times \bigl(24 d^2 + 4 S d\bigr)
$$

代入 $S = 3000$：
- 线性投影 + FFN 项：$24 \times 4096^2 \approx 4.03 \times 10^8\ \text{FLOPs/层}$；
- Attention 项：$4 \times 3000 \times 4096 \approx 4.92 \times 10^7\ \text{FLOPs/层}$；
- **32 层总计算量** $\approx \mathbf{14.4\ \text{GFLOPs}}$ —— 在 A100 上纯计算理论仅需 **$0.046\ \text{ms}$**！
- **HBM 内存流量**：每次生成 1 个 Token 仍必须完整读出 $14\ \text{GB}$ 权重 + 读出 $1.5\ \text{GB}$ 历史 KV Cache + 写入 $0.5\ \text{MB}$ 新 KV $\approx \mathbf{15.5\ \text{GB}}$。按 A100 40GB 理论带宽 $1.6\ \text{TB/s}$ 计算，数据搬运至少耗时：

$$
t_{\text{mem}} = \frac{15.5\ \text{GB}}{1600\ \text{GB/s}} \approx \mathbf{9.7\ \text{ms}}
$$

**对比触目惊心**：内存搬运耗时（$9.7\ \text{ms}$）是算力耗时（$0.046\ \text{ms}$）的 **200 倍以上**！而且随着 Decode 推进，KV Cache 持续膨胀（生成 2000 Token 后增至 $2.5\ \text{GB}$），单步带宽与显存容量压力双双恶化。

### 4.3 KV Cache 显存占用的精确公式推导

为了在任意模型架构（MHA / GQA）和精度（BF16 / FP8）下准确核算显存，直接从张量物理布局出发推导 KV Cache 通用公式：

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · KV Cache 显存精确账本</p>

对于单个 Token，在模型的每一层都需要保存其 Key 向量与 Value 向量（系数 $2$），每个向量包含 $H_{kv}$ 个 KV 注意力头，每头维度为 $d_h$，单个元素占 $b_{\text{dtype}}$ 字节（BF16/FP16 为 $2$ 字节，FP8/INT8 为 $1$ 字节）。跨全部 $L$ 层累加：

$$
\text{Bytes}_{\text{KV/token}} = 2 \times L \times H_{kv} \times d_h \times b_{\text{dtype}}
$$

对于并发批次大小为 $B$、平均输入长度 $S_{\text{in}}$、平均输出长度 $S_{\text{out}}$ 的总活跃请求集合，所需总 KV Cache 显存为：

$$
\text{Total KV Cache Bytes} = B \times (S_{\text{in}} + S_{\text{out}}) \times 2 \times L \times H_{kv} \times d_h \times b_{\text{dtype}}
$$

在张量并行度为 $\text{TP}$ 的多卡部署下，每张卡仅存储 $H_{kv}^{\text{local}} = H_{kv} / \text{TP}$ 个头（见 `minisgl/kvcache/mha_pool.py` 中 `MHAKVCache._kv_buffer` 的物理张量形状 `(2, num_layers, num_pages, page_size, local_kv_heads, head_dim)`）。
</div>

代入三款代表性模型（均取 BF16，$b_{\text{dtype}}=2$）校验量级差异：

| 模型 | 注意力结构 | $L$ | $H_q / H_{kv}$ | $d_h$ | 单 Token KV 大小 | $B=32, S=4096$ 总 KV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LLaMA-7B** | MHA | 32 | 32 / 32 | 128 | $524{,}288\ \text{B}$ ($512\ \text{KiB}$) | **$68.7\ \text{GB}$**（单卡 80GB 濒临 OOM） |
| **Qwen3-8B** | GQA ($4\times$) | 36 | 32 / 8 | 128 | $147{,}456\ \text{B}$ ($144\ \text{KiB}$) | **$19.3\ \text{GB}$**（释放出充足并发空间） |
| **LLaMA-3-70B** | GQA ($8\times$) | 80 | 64 / 8 | 128 | $327{,}680\ \text{B}$ ($320\ \text{KiB}$) | **$42.9\ \text{GB}$**（需配合 TP 分摊权重与 KV） |

<p markdown=1 class="takeaway"><strong>工程法则：</strong>GQA 将 8B 级别模型的单 Token KV 显存从 512 KiB 压缩至 144 KiB（缩小 3.56 倍），直接决定了同等 80 GB HBM 下最大并发 Batch 上限与长上下文吞吐能力。</p>

下面使用交互式计算器，在 **Qwen3-8B + 单卡 H100 (80 GB, 989 TFLOPs, 3.35 TB/s)** 上实时拖动输入长度 $S_{\text{in}}$、并发批次 $B$ 与输出长度 $S_{\text{out}}$，直观观察：（1）增大 $B$ 如何几乎不增加 TPOT 却线性拉升系统总吞吐；（2）长上下文 + 高并发下显存如何撞上 80 GB HBM 天花板。

<div class="interactive-widget" data-widget="sgl-prefill-decode"></div>

---

## <span class="step-badge">05</span> Roofline 模型与推理瓶颈定量定位

### 5.1 Roofline 模型与算术强度拐点

GPU 上任意算子的实际执行速度，受限于**算力天花板**（Tensor Core 峰值 $\text{Peak}_{\text{compute}}$，单位 FLOP/s）与**带宽天花板**（HBM 带宽 $\text{BW}_{\text{mem}}$，单位 Byte/s）二者中的较小值。**Roofline 模型**用**算术强度（Arithmetic Intensity, AI）**统一刻画算子特性：

$$
\text{AI} = \frac{\text{总浮点运算次数（FLOPs）}}{\text{实际 HBM 读写数据量（Bytes）}} \qquad \left[\text{FLOP/Byte}\right]
$$

硬件平台的计算能力与带宽刚好达到平衡时的临界算术强度，称为**硬件拐点（Ridge Point）**：

$$
\text{AI}_{\text{ridge}} = \frac{\text{Peak}_{\text{compute}}\ (\text{FLOP/s})}{\text{BW}_{\text{mem}}\ (\text{Byte/s})}
$$

由此得到 Roofline 性能上界方程：

$$
\text{Performance}(\text{AI}) = \min\!\Big(\text{Peak}_{\text{compute}},\; \text{AI} \times \text{BW}_{\text{mem}}\Big)
$$

![图 9. Roofline 模型结构与算术强度拐点示意图](assets/images/part1/2-5-Rooflinemodel.png)

- **$\text{AI} < \text{AI}_{\text{ridge}}$（左侧斜坡：Memory-bound）**：计算单元大量时间在“等数据”，实际性能 $\approx \text{AI} \times \text{BW}_{\text{mem}}$，单纯提升算力无效，必须**减少数据搬运量**或**提升数据复用率（增大 AI）**。
- **$\text{AI} \ge \text{AI}_{\text{ridge}}$（右侧平台：Compute-bound）**：带宽供给充足，Tensor Core 满载，必须依赖**更低精度算力（如 FP8 Tensor Core）**、**算法剪枝/稀疏**或**更高算力硬件**突破上限。

![图 10. 借助 Roofline 模型定位推理瓶颈与优化方向的标准流程](assets/images/part1/2-6-借助Rooflinemodel定位推理优化的方法.png)

### 5.2 从基础 GEMM 到 Prefill / Decode 的算术强度推导

LLM 推理中超过 90% 的运算落在通用矩阵乘（GEMM）上。考虑 BF16（2 Bytes/元素）下的矩阵乘 $C_{M \times N} = A_{M \times K} \times B_{K \times N}$：

- **浮点运算量**：每个输出元素需 $K$ 次乘加（$2K$ FLOPs），总计 $\text{FLOPs} = 2MKN$。
- **HBM 搬运量**：读 $A$（$MK$）+ 读 $B$（$KN$）+ 写 $C$（$MN$），总计 $\text{Bytes} = 2(MK + KN + MN)$。
- **算术强度**：

$$
\text{AI}_{\text{GEMM}} = \frac{2MKN}{2(MK + KN + MN)} = \frac{MKN}{MK + KN + MN} = \frac{1}{\frac{1}{N} + \frac{1}{M} + \frac{1}{K}}
$$

<div markdown=1 class="intuition-box">
<p class="box-label">核心洞察：Batch / Token 数 M 如何决定瓶颈</p>

观察倒数表达式 $\text{AI}_{\text{GEMM}} = \left(\frac{1}{M} + \frac{1}{N} + \frac{1}{K}\right)^{-1}$：在 LLM 线性层中，$K, N$ 均为隐藏层规模（如 $4096$），而 $M$ 是本次前向同时处理的 Token 总数。
- 当 $M = 1$（单请求 Decode，退化为矩阵-向量乘 GEMV）时，$\frac{1}{M} = 1$ 主导分母，$\text{AI} < 1$，**死锁在严重 Memory-bound 区**；
- 当 $M$ 增大到数百（Prefill 或大 Batch Decode）时，权重矩阵 $B_{K\times N}$ 从 HBM 读入一次后被 $M$ 个 Token 复用，$\text{AI} \approx M$ 线性跃升，跨过硬件拐点进入 Compute-bound 区！
</div>

将上述分析推广至整层 Transformer（沿用 LLaMA-7B BF16 配置，$12d^2$ 权重参数）：

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 单请求 Prefill vs Decode 算术强度（$B=1$）与批处理推广</p>

1. **Prefill（输入长度 $N$）**：
   - HBM 流量：$\text{Bytes}_{\text{prefill}} = L \cdot (12d^2 + 2Nd) \times 2$
   - 算术强度：

$$
\text{AI}_{\text{prefill}} = \frac{L(24Nd^2 + 4N^2d)}{2L(12d^2 + 2Nd)} = \frac{4Nd(6d + N)}{4d(6d + N)} = \mathbf{N}
$$

   *(注：计入 KV 写入流量 $2Nd$ 后，分母变为 $24d^2 + 8Nd$，$\text{AI}_{\text{prefill}} = \frac{N(6d+N)}{6d+2N}$，当 $N \ll 3d$ 时仍高度近似于 $N$。)*

2. **Decode（$B=1$，历史长度 $S$）**：
   - HBM 流量（权重 $12d^2$ + 输入输出 $2d$ + 读取历史 KV $2Sd$）：$\text{Bytes}_{\text{decode}} = L \cdot (12d^2 + 2d + 2Sd) \times 2$
   - 算术强度：

$$
\text{AI}_{\text{decode}}(B=1) = \frac{24d^2 + 4Sd}{24d^2 + 4d + 4Sd} \approx \mathbf{1\ \text{FLOP/Byte}}
$$

3. **大 Batch Decode（并发 $B$ 个请求）的本质分裂**：
   $B$ 个请求**共享权重读取**（分摊 $B\times$），但各自拥有**独立的 KV Cache**（无法跨请求共享，除公共前缀外）：

$$
\text{AI}_{\text{decode}}(B) = \frac{B(24d^2 + 4Sd)}{24d^2 + 4Bd + 4BSd}
$$

   - **线性层（QKV / O / FFN）**：$\text{AI} \approx B$，增大 Batch $B$ 可将其推向 Compute-bound；
   - **Attention 层**：每条请求的 KV 独立读取，MHA 下即使 $B$ 很大，Attention 算子本身的 $\text{AI}$ 仍恒为 $\approx 1$；唯有 **GQA**（$g$ 个 Query 头共享 1 组 KV 头）可将 Attention 算术强度提升 $g$ 倍至 $\approx g$！
</div>

#### 数值实例：LLaMA-7B on A100 40GB vs H100 SXM

- **A100 40GB 拐点**：$\text{AI}_{\text{ridge}} = \frac{312\ \text{TFLOPS}}{1.6\ \text{TB/s}} = \mathbf{195\ \text{FLOP/Byte}}$（H100 SXM 拐点更高：$\frac{989}{3.35} \approx \mathbf{295\ \text{FLOP/Byte}}$，意味着现代 GPU 算力增速远快于 HBM 带宽增速，Decode 带宽墙更加严峻）。
- **Prefill（$N = 100$）**：$\text{AI}_{\text{prefill}} \approx 100\ \text{FLOP/Byte}$（仍低于 195，但当 $N \ge 200$ 或多请求打包后即跨入 Compute-bound）。
- **Decode（$B = 1, S = 100$）**：$\text{AI}_{\text{decode}} = \frac{4.03\times 10^8 + 1.64\times 10^6}{4.03\times 10^8 + 1.64\times 10^4 + 1.64\times 10^6} \approx \mathbf{1.0\ \text{FLOP/Byte}}$，硬件算力利用率不足 $\frac{1}{195} \approx 0.5\%$！

| 阶段 | 核心瓶颈 | 典型算术强度 | SGLang 针对性系统优化方向 |
| :--- | :--- | :---: | :--- |
| **Prefill** | Compute-bound（长序列下尤甚） | $\sim N$（常 $> 200$） | Chunked Prefill 避免阻塞、RadixAttention 复用公共前缀、FlashAttention-3 / FlashInfer、FP8 矩阵乘、PD 分离 |
| **Decode** | 强 Memory-bound（权重 + KV 带宽） | 线性层 $\sim B$，Attention $\sim g$ | Continuous Batching 抬高 $B$、W4A16/FP8 权重量化、KV Cache 量化、CUDA Graph 消除发射延迟、投机解码（Speculative Decoding） |

---

## <span class="step-badge">06</span> 采样策略（Sampling）：从 Logits 到最终 Token

模型前向传播的终点是 `LMHead` 输出的未归一化分数向量（Logits）$z = (z_1, z_2, \dots, z_{|V|}) \in \mathbb{R}^{|V|}$。采样器（Sampler）负责按用户参数将 $z$ 转换为最终离散输出 Token ID $y_t$，在**确定性准确度**与**生成多样性**之间进行精确调控。

### 6.1 核心采样算法与数学形式

#### 1. 贪婪解码（Greedy Decoding）

直接选取 Logit 最大的词元，完全确定、无随机性（等价于 $T \to 0^+$）：

$$
y_t = \arg\max_{i \in \mathcal{V}} z_i
$$

#### 2. 温度缩放（Temperature Scaling）

在 Softmax 之前用标量温度 $T > 0$ 缩放 Logits（为防止指数上溢，工程上先减去 $z_{\max} = \max_j z_j$）：

$$
p_i = \frac{\exp\!\big((z_i - z_{\max}) / T\big)}{\sum_{j=1}^{|V|} \exp\!\big((z_j - z_{\max}) / T\big)}
$$

- **$0 < T < 1$**：放大高分与低分的差值，分布变尖锐、熵降低，输出更保守稳定（适合代码、数学、结构化 JSON）。
- **$T = 1$**：保持模型原始校准概率分布。
- **$T > 1$**：压缩差值，分布变平坦、熵升高，低概率长尾词被采样的几率上升（适合创意写作，但过大易引入语无伦次）。

#### 3. Top-K 截断采样

按概率降序仅保留前 $K$ 个候选词元构成集合 $\mathcal{V}_K$，将其余词元概率置零并重新归一化：

$$
p'_i = \begin{cases} \dfrac{p_i}{\sum_{j \in \mathcal{V}_K} p_j}, & i \in \mathcal{V}_K \\[6pt] 0, & i \notin \mathcal{V}_K \end{cases}
$$

Top-K 的局限在于 $K$ 是固定整数，无法自适应局部熵变化：当模型极度确信下一个词（如 `import num` 后接 `py`）时，固定 $K=50$ 仍会把 49 个极低概率噪声词纳入候选；而存在大量合理同义词时，过小的 $K$ 又会过早截断多样性。

#### 4. Top-P（Nucleus 核采样）

将词元按概率降序排列 $p_{(1)} \ge p_{(2)} \ge \dots \ge p_{(|V|)}$，选取**累积概率首次达到阈值 $P \in (0, 1]$** 的最小前缀集合 $\mathcal{V}_P$ 并重归一化：

$$
\mathcal{V}_P = \arg\min_{\mathcal{S} \subseteq \mathcal{V}} |\mathcal{S}| \quad \text{s.t.} \quad \sum_{i \in \mathcal{S}} p_i \ge P
$$

Top-P 能随当前步分布的熵**动态伸缩候选集大小**：高确定性步骤自动收缩至 1–2 个 Token，开放式发散步骤自动放宽至数十个 Token。

#### 5. 联合执行管线与生产级扩展

实际推理引擎通常按固定顺序级联执行：**Penalties（重复/频率惩罚） → 约束解码 Mask（如 SGLang 的 XGrammar / FSM 屏蔽非法 JSON 词元） → Temperature 缩放 + Softmax → Top-K 过滤 → Top-P 核过滤 → 多项式采样（Multinomial）**。

{% details 点击展开：minisgl/engine/sample.py 采样器真实源码剖析 %}

在 `upstream-minisgl/python/minisgl/engine/sample.py` 中，`Sampler` 将批量请求的异构采样参数打包为 GPU 张量，并调用 FlashInfer 高性能融合采样 Kernel（避免 PyTorch 原生对十几万维词表执行全排序的昂贵开销）：

```python
# 来源: minisgl/engine/sample.py
def sample_impl(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor | int | None,
    top_p: torch.Tensor | float | None,
) -> torch.Tensor:
    import flashinfer.sampling as sampling

    # 1. 融合 Temperature 缩放 + Softmax（Hopper SM90 架构启用 PDL 降低 Kernel 启动间隙）
    probs = sampling.softmax(logits, temperatures, enable_pdl=is_sm90_supported())
    if top_k is None and top_p is None:
        return sampling.sampling_from_probs(probs)
    if top_p is None:
        return sampling.top_k_sampling_from_probs(probs, top_k)
    if top_k is None:
        return sampling.top_p_sampling_from_probs(probs, top_p)
    # 2. 联合 Top-K + Top-P 拒绝采样（Dual-Pivot Rejection Sampling），避免对 150K 词表做完整排序
    return sampling.top_k_top_p_sampling_from_probs(probs, top_k, top_p)

class Sampler:
    def prepare(self, batch: Batch) -> BatchSamplingArgs:
        params = [r.sampling_params for r in batch.reqs]
        if all(p.is_greedy for p in params):          # 零开销快路径：整批均为 Greedy
            return BatchSamplingArgs(temperatures=None)

        MIN_P = MIN_T = 1e-6                          # 防止 temperature=0 引发除零 NaN
        ts = [max(0.0 if p.is_greedy else p.temperature, MIN_T) for p in params]
        top_ks = [p.top_k if p.top_k >= 1 else self.vocab_size for p in params]
        top_ps = [min(max(p.top_p, MIN_P), 1.0) for p in params]
        ...

    def sample(self, logits: torch.Tensor, args: BatchSamplingArgs) -> torch.Tensor:
        if args.temperatures is None:                 # Greedy 快路径直接 argmax
            return torch.argmax(logits, dim=-1)
        # Logits 先转 FP32 保证 Softmax 与累积概率的数值精度
        return sample_impl(logits.float(), args.temperatures, args.top_k, args.top_p)
```

**生产 SGLang 对比**：`mini-sglang` 保留了最核心的 Greedy / Temperature / Top-K / Top-P 主链路；生产级 SGLang 在此基础上进一步支持 `min_p`、`frequency_penalty` / `presence_penalty` / `repetition_penalty`、`logprobs` 返回，以及结合 XGrammar 的零开销重叠约束解码（Constrained Decoding）。

{% enddetails %}

---

## <span class="step-badge">07</span> 真实生产场景的推理瓶颈剖析

理论上的单次 Prefill/Decode 账本，在真实业务负载下会被特定交互模式成倍放大。下面剖析两类最具代表性的生产工作负载——它们正是后续章节 **RadixAttention**、**Chunked Prefill** 与 **PD 分离** 的直接设计动因。

### 7.1 Agent 协作工作流

现代编程与任务型 Agent（如 Claude Code）普遍运行在多步工具调用循环中：`模型生成工具调用 → 外部执行器运行 → 工具输出追加回上下文 → 模型再次推理`。

- **高频重复 Prefill 与极高读写比**：每一轮循环中，系统提示词（System Prompt）、海量工具 Schema 定义与前序多步轨迹保持完全一致，但若无前缀缓存，推理引擎被迫反复重算整段前缀。实测本地编码 Agent 往往每生成 1 个输出 Token，就需要回读高达 **18 个**工具观测与历史输入 Token，Prefill 算力被大量浪费在重复前缀上。
- **上下文快速膨胀**：代码文件读取、测试日志、Web 检索结果持续注入上下文，导致后续轮次的 Prefill 计算量（含 $4N^2d$ 二次项）与 KV Cache 占用急剧爬升。
- **跨 Agent 串行同步放大尾延迟**：在分布式多智能体流水线中，上游 Agent 的输出成为下游 Agent 的 Prompt，网络序列化延迟与 GPU 调度队列等待叠加，直接拉长端到端任务完成时间。

### 7.2 长程多轮对话

在多轮对话中，每轮新请求都必须携带全部历史问答，序列长度随轮次线性增长：

- **TTFT 随轮次线性恶化**：假设每轮对话净增 200 Tokens，单请求有效 Prefill 吞吐为 1000 tokens/s，则无前缀复用时：第 1 轮 $\text{TTFT} \approx 200\ \text{ms}$，第 10 轮飙升至 $2000\ \text{ms}$，长对话中 Prefill 等待将主导用户体感。
- **KV Cache 挤压并发吞吐**：当上下文达到 100K Tokens 级时，单条会话即可占据数十 GB 显存（例如 Qwen3-8B 单条 100K 会话即占 $\sim 14.7\ \text{GB}$ KV Cache），能并发批处理的请求数 $B$ 被迫骤降，进而导致 Decode 阶段算术强度 $\text{AI} \approx B$ 坍塌、整机吞吐崩盘。

<p markdown=1 class="takeaway"><strong>承上启下：</strong>正是因为 Agent 与多轮对话中存在大量跨请求/跨轮次的共享前缀与长尾 Prefill，SGLang 才以 <strong>RadixAttention</strong>（基于基数树的跨请求自动 KV 复用）、<strong>Chunked Prefill</strong> 与 <strong>PD Disaggregation</strong> 作为核心架构支柱。下一章我们将深入 GPU 硬件微架构、推理引擎核心数据结构与标准化压测体系。</p>

---

## <span class="step-badge">08</span> 课后思考与自测题

1. **核心机制**：为什么自注意力机制必须引入位置编码？相比原始的正余弦加法位置编码（Sinusoidal PE），现代 LLM 采用的 RoPE 在数学性质与 KV Cache 兼容性上有何优势？
2. **训练与推理对比**：从参数更新、并行维度、单 Token FLOPs 与长期部署成本四个角度，对比 LLM 训练与推理的异同，并解释“设计时绑定，运行时协作”。
3. **Prefill vs Decode 与 Roofline 分析**：假设在 NVIDIA H100 SXM（BF16 峰值 $989\ \text{TFLOPS}$，HBM 带宽 $3.35\ \text{TB/s}$）上部署 Qwen3-8B（$L=36, d=4096, H_q=32, H_{kv}=8, d_h=128$）：
   - 计算该硬件的 Roofline 拐点 $\text{AI}_{\text{ridge}}$；
   - 推导当单卡并发 $B = 1$ 与 $B = 64$ 时，Decode 阶段线性层与 Attention 层分别处于 Compute-bound 还是 Memory-bound；
   - 计算 $B = 64$、平均序列总长 $S = 8192$ 时的 KV Cache 总显存，判断是否会发生 OOM。
4. **真实场景诊断**：在“金融多文档 RAG + 长程多轮对话”系统中，每一轮既会注入检索到的长篇财报段落，又会保留完整历史问答。请指出该场景在 Prefill、Decode 与显存管理三个维度的核心瓶颈，并给出对应的系统优化思路。

{% details 点击展开：自测题核心参考要点 %}

1. **位置编码与 RoPE**：
   - 自注意力 $QK^\top$ 是集合内两两内积，对 Token 顺序完全置换不变，必须显式注入位置信息。
   - Sinusoidal PE 在输入端相加，经过多层线性投影后相对位置特征会被混合干扰；RoPE 直接在每层对 $q_m, k_n$ 做正交旋转，使内积 $q_m^\top R_{n-m} k_n$ **严格只依赖相对距离 $n-m$**，且历史 Key 旋转后直接落盘 KV Cache 永久有效，无需随新 Token 到达而重算。
2. **训练 vs 推理**：
   - 训练更新权重、靠 Causal Mask 序列全并行、单 Token 约 $6N$ FLOPs；推理冻结权重、步间串行/步内并行、单 Token 约 $2N$ FLOPs 但受限于 HBM 带宽与 KV Cache 容量。
   - 规模化线上服务的累计推理总成本往往远高于单次预训练；而 GQA/MLA、层数与 QAT 量化等架构选择必须在训练前就面向推理效率协同定型。
3. **H100 + Qwen3-8B 定量计算**：
   - **硬件拐点**：$\text{AI}_{\text{ridge}} = 989 / 3.35 \approx \mathbf{295.2\ \text{FLOP/Byte}}$。
   - **瓶颈定位**：$B=1$ 时线性层 $\text{AI} \approx 1$、Attention $\text{AI} \approx 4$（受益于 $g = H_q/H_{kv} = 4$），均严重 Memory-bound；$B=64$ 时线性层 $\text{AI} \approx 64 < 295.2$ 仍处于 Memory-bound 但吞吐提升近 $64\times$，而 Attention 层由于各请求 KV 独立读取，$\text{AI}$ 仍锁定在 $\approx 4$（强 Memory-bound）。
   - **KV 显存**：单 Token KV 为 $2 \times 36 \times 8 \times 128 \times 2 = 147{,}456\ \text{B}$；总 KV $= 64 \times 8192 \times 147{,}456\ \text{B} \approx \mathbf{77.3\ \text{GB}}$。加上模型权重 $\sim 16\ \text{GB}$，总计 $\sim 93.3\ \text{GB} > 80\ \text{GB}$，**必然 OOM**（需开启 FP8 KV Cache、限制并发数或扩展 TP=2）。
4. **金融 RAG + 多轮对话诊断**：
   - **瓶颈**：（a）RAG 长文档片段 + 多轮历史导致 Prompt 长度激增，TTFT 随轮次线性/二次增长；（b）高并发下长上下文 KV Cache 迅速耗尽 HBM，触发驱逐重算并限制最大 Batch；（c）超长 Prefill 若与正在进行的 Decode 同批混合，会导致 Decode 产生严重长尾停顿（Head-of-Line Blocking）。
   - **优化方向**：使用 **RadixAttention** 跨轮次自动缓存系统提示、热门财报文档片段与对话前缀；启用 **Chunked Prefill** 将长文档拆块避免卡死 Decode；结合 **PagedAttention** 消除显存碎片，并在高并发场景采用 **KV 量化 / HiCache 分层卸载 / PD 分离**。

{% enddetails %}
