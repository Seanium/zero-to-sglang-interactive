---
title: "模型前向、采样生成与 KV Cache 优化"
---

<div class="guide-hero-grid">
  <div markdown=1 class="guide-card accent-blue">
    <div class="guide-card-title">01 · 全局 Context 与 Qwen3 前向链路</div>
    从 `input_ids` 查表到 `RMSNormFused` 延迟残差、`QK-Norm + RoPE + GQA`、`SwiGLU` 门控 MLP，再到 `ParallelLMHead` 末位切片，打通 `[N, C]` 打包布局的完整前向。
  </div>
  <div markdown=1 class="guide-card accent-green">
    <div class="guide-card-title">02 · Logits 采样与自回归引擎</div>
    剖析 Greedy / Temperature / Top-k / Top-p 的数学行为，对应 `Sampler` 的 FlashInfer 核函数与 `Engine.forward_batch` 异步回传流水线。
  </div>
  <div markdown=1 class="guide-card accent-amber">
    <div class="guide-card-title">03 · 从 $O(n^2)/O(n^3)$ 到 $O(n)$</div>
    量化无 KV Cache 时历史 K/V 重复投影与注意力重算的精确复杂度，厘清 Prefill 计算受限与 Decode 带宽受限的底层成因。
  </div>
  <div markdown=1 class="guide-card accent-red">
    <div class="guide-card-title">04 · MHAKVCache 与 Warp 级写核</div>
    拆解 6D 物理显存池、`page_table` 与 `out_loc` 映射、`store.cu` 128-bit 向量化写核，以及 `NaivePrefixCache` 到前缀复用的架构解耦。
  </div>
</div>

前面我们已经看清了 `mini-sglang` 的多进程架构与请求流转路径。本章下潜到 GPU 执行引擎内部，完整打通两条核心链路：**单步前向传播 + 采样生成（Forward & Sampling）**，以及让长序列自回归成为可能的 **KV Cache 物理池、地址映射与读写核函数**。

所有源码剖析均直接对应 `upstream-minisgl/python/minisgl/` 的真实实现，并标注与生产级 SGLang 的架构对照。

---

## <span class="step-badge">01</span> Token 到 Logits：完整 Forward Pass 数据流

大模型单步前向传播（Forward Pass）的本质是一个**无状态函数**：输入一段 token ID 序列（以及当前步的 KV 缓存与元信息），经过 Embedding、多层 Transformer Block、Final Norm 与 LM Head，输出预测下一个 token 的未归一化分数 `logits`。

### 1.1 Tokenize、Embedding 与张量布局差异

文本首先由 Tokenizer（常见算法包括 BPE、WordPiece、SentencePiece）切分为子词单元并映射为整数 ID 序列。Tokenizer 只做查表式符号映射，不参与神经网络计算。进入 GPU 后，Embedding 层以形状为 `[vocab_size, hidden_size]` 的可学习矩阵按行索引，将整数 ID 转化为静态初始表示。

![图 3-1：Tokenize 与 Embedding 将原始文本依次映射为离散 Token ID 与连续初始向量](assets/images/part2/3-1-tokenize与embedding.png)

在阅读推理框架源码时，必须先区分**教学规则布局**与**引擎打包布局（Ragged / Flattened Packing）**：

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>概念教学布局：<code>[B, T, C]</code></h4>
    规则三维张量，$B$ 为 batch size，$T$ 为序列长度，$C$ 为 `hidden_size`。适合推导矩阵维度与因果掩码，但在多请求变长场景下需要大量 padding，浪费算力与显存。
  </div>
  <div markdown=1 class="compare-card">
    <h4>mini-sglang 实际布局：<code>[N, C]</code></h4>
    将当前 batch 中所有请求本轮待计算的 token 展平拼成一维 `input_ids`，总长度 $N = \sum_i \text{extend\_len}_i$，零 padding。请求边界由 Attention 元数据 `cu_seqlens_q / cu_seqlens_k` 界定。
  </div>
</div>

### 1.2 位置编码（RoPE）与注意力机制（GQA + QK-Norm + Causal Mask）

Embedding 查表本身对顺序不敏感，`"猫追狗"` 与 `"狗追猫"` 查出的向量集合完全相同。现代 LLM 主流采用 **RoPE（Rotary Position Embedding，旋转位置编码）**：不在输入端相加绝对位置向量，而是在每层 Attention 中对投影后的 $Q$ 和 $K$ 按 token 绝对位置 $m$ 做二维子空间正交旋转，使得内积 $q_m^\top k_n$ 自然只依赖相对位置差 $m - n$。**$V$ 向量不做 RoPE 旋转**。

每个 token 独立完成 Embedding 后，Attention 是第一个让 token 之间交换信息的算子：

1. **Q/K/V 线性投影**：将隐藏状态 $x \in \mathbb{R}^{N \times C}$ 投影到 Query、Key、Value 三个子空间。工程实现中通常把 $W_Q, W_K, W_V$ 拼接为单个矩阵乘 `qkv_proj`（`LinearQKVMerged`），减少 kernel 启动次数并提升 GEMM 利用率。

![图 3-2：输入隐藏状态经 Q/K/V 线性投影进入三个语义子空间](assets/images/part2/3-2-QKV投影.png)

2. **多头拆分与 GQA（Grouped-Query Attention）**：将投影输出重排为多头视图。标准 MHA 中 $H_q = H_{kv}$；现代 LLM（如 Llama 3、Qwen3）广泛采用 GQA，令多个 Query 头（每组 $G = H_q / H_{kv}$ 个）共享同一组 Key/Value 头，直接将 KV Cache 显存与 Decode 带宽开销压缩 $G$ 倍。注意 `head_dim`（$D$）在 Qwen3 等架构中是独立配置，不能默认 $C = H_q \cdot D$。

![图 3-3：Q/K/V 沿特征维切分为多个独立注意力头](assets/images/part2/3-3-多头拆分.png)

3. **QK-Norm（Qwen3 特性）与注意力计算**：在应用 RoPE 之前，Qwen3 对每个头的 $Q$ 和 $K$ 分别做头内 RMSNorm（`has_qk_norm=True`），抑制深层训练与长上下文中的注意力 logits 爆炸。随后计算缩放点积注意力：

![图 3-4：多头注意力并行计算缩放点积并拼接输出](assets/images/part2/3-4-多头注意力计算.png)

4. **Causal Mask（因果掩码）**：将上三角（$j > i$ 的未来位置）注意力分数置为 $-\infty$，经 Softmax 后权重归零，从数学上保证第 $t$ 个 token 仅能依赖 $1 \dots t$ 的历史信息，绝不泄漏未来。

![图 3-5：Causal Mask 屏蔽未来位置，保证自回归因果性](assets/images/part2/3-5-CausalMask.png)

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · GQA 缩放点积注意力与 RoPE 相对位置性质</p>

记第 $h$ 个 Query 头对应 KV 组索引 $g = \lfloor h / G \rfloor$（其中 $G = H_q / H_{kv}$），经头内 RMSNorm 与位置旋转 $\mathbf{R}_{\Theta, m}$ 后得到 $\tilde{q}_{m, h} = \mathbf{R}_{\Theta, m} q_{m, h}$ 与 $\tilde{k}_{n, g} = \mathbf{R}_{\Theta, n} k_{n, g}$。利用旋转矩阵的正交性 $\mathbf{R}_{\Theta, m}^\top \mathbf{R}_{\Theta, n} = \mathbf{R}_{\Theta, n-m}$：

$$
\tilde{q}_{m,h}^\top \tilde{k}_{n,g} = q_{m,h}^\top \mathbf{R}_{\Theta, m}^\top \mathbf{R}_{\Theta, n} k_{n,g} = q_{m,h}^\top \mathbf{R}_{\Theta, n-m} k_{n,g}
$$

加上下三角因果掩码 $M_{m,n} = 0\ (n \le m),\ -\infty\ (n > m)$ 后，单头注意力输出为：

$$
\text{Attn}(Q, K, V)_{m, h} = \sum_{n=1}^{m} \operatorname{softmax}_n\!\left(\frac{\tilde{q}_{m,h}^\top \tilde{k}_{n,g}}{\sqrt{D}} + M_{m,n}\right) v_{n, g}
$$

</div>

### 1.3 Transformer Block：Pre-Norm、残差与门控 MLP（SwiGLU）

单个 Decoder Layer 由**跨 token 通信的 Self-Attention** 与**单 token 独立变换的 MLP/FFN** 串联组成，现代 LLM 普遍采用 **Pre-Norm** 结构（Norm 置于子层之前，深层梯度流更稳定）：

![图 3-6：Pre-Norm Transformer Block 完整数据流（RMSNorm + Attention + Residual + RMSNorm + MLP + Residual）](assets/images/part2/3-6-TransformerBlock结构.png)

- **RMSNorm（Root Mean Square Layer Normalization）**：省去 LayerNorm 的均值中心化步骤，仅按均方根缩放，计算更轻且减少一次归约访存：

$$
\operatorname{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{C}\sum_{i=1}^{C} x_i^2 + \varepsilon}} \odot \gamma
$$

- **SwiGLU 门控 MLP**：将输入同时投影为 `gate` 与 `up` 两路（工程上合并为单次矩阵乘 `gate_up_proj`），通过 SiLU 激活门控逐元素相乘后再经 `down_proj` 投回 $C$ 维：

$$
\operatorname{SwiGLU}(x) = \left(\operatorname{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\right) W_{\text{down}}, \quad \operatorname{SiLU}(z) = z \cdot \sigma(z)
$$

堆叠 $L$ 层 Block 后，经最终 `Final RMSNorm` 输出高度上下文化的隐藏状态 $h^{(L)} \in \mathbb{R}^{N \times C}$。

### 1.4 LM Head 与 Logits

`LM Head` 是模型顶部的线性投影层（$W_{\text{lm}} \in \mathbb{R}^{V \times C}$，部分模型如 Qwen3-0.6B/1.7B 开启 `tie_word_embeddings=True` 与 Embedding 共享权重），将隐藏状态映射到词表空间得到 **logits**：

![图 3-7：LM Head 将最后一层隐藏状态线性映射到词表维度，输出未归一化分数 Logits](assets/images/part2/3-7-LMHead与Logits.png)

- **Logits 不是概率**：它是未经归一化的原始实数打分，可正可负，各分量之和不为 1。
- **训练 vs 推理的投影裁剪**：训练时需要对全部 $T$ 个位置的 logits 计算交叉熵损失；推理时仅需**每条请求的最后一个位置**来预测下一个 token，其余位置的词表投影在 Prefill 阶段可以直接跳过（极大节省 $[N, C] \times [C, V]$ 的大矩阵乘开销，其中 $V$ 常高达 $151{,}936$）。

### 1.5 现代 LLM 核心结构演进速查

| 模块 | 原始 Transformer | 现代 SOTA 变体（Qwen3 / Llama 3 / DeepSeek） | 推理工程收益 |
| --- | --- | --- | --- |
| **FFN / MLP** | 稠密双层 ReLU MLP | **SwiGLU / MoE（Mixture of Experts）** | SwiGLU 提升表达力；MoE 按 token 路由 Top-k 专家，解耦总参数量与单步激活 FLOPs |
| **Attention** | MHA（$H_q = H_{kv}$） | **GQA / MQA / MLA** | 减少 KV 头数或压缩低秩潜变量，大幅压低 KV Cache 显存与 Decode 带宽瓶颈 |
| **归一化** | LayerNorm | **RMSNorm + Fused Residual Add** | 去掉均值减法，与残差加法融合为单次 kernel，减少 HBM 读写 |
| **Norm 位置** | Post-Norm | **Pre-Norm** | 恒等残差主路贯穿深层，避免深层激活发散 |
| **位置编码** | 绝对正弦 / 可学习位置 | **RoPE（含 Llama3 / YaRN 外推）** | 内积天然携带相对位置，支持长上下文频域缩放 |
| **注意力核函数** | 显式物化 $T \times T$ 矩阵 | **FlashAttention / FlashInfer** | 分块在 SRAM 内完成在线 Softmax，消除 $O(T^2)$ HBM 中间读写 |

---

## <span class="step-badge">02</span> mini-sglang 前向源码剖析：Global Context 与 Qwen3 实现

在 `mini-sglang` 中，模型前向代码极其精炼。所有与当前步相关的调度状态都不通过层层函数参数透传，而是托管在**全局运行时上下文 `Context`** 中。

### 2.1 全局元数据上下文 `Context` 与核心数据结构

打开 `python/minisgl/core.py`，引擎进程持有唯一全局单例 `_GLOBAL_CTX`（由 `Engine.__init__` 调用 `set_global_ctx` 注册）：

- **`Context`**：聚合跨层共享的运行时基础设施——`page_size`、全局 `page_table`、`kv_cache`（物理 KV 池）、`attn_backend`、`moe_backend`，以及当前活跃的 `_batch`。
- **`with self.ctx.forward_batch(batch):`**：上下文管理器在进入前绑定 `self._batch = batch`，退出时在 `finally` 中安全清空并禁止嵌套调用。模型任何子层（如 `AttentionLayer`、`ParallelLMHead`、`Qwen3ForCausalLM`）只需调用 `get_global_ctx()` 即可零开销读取当前 batch 的 `input_ids`、`positions`、`out_loc` 与 `attn_metadata`。

<div markdown=1 class="intuition-box">
<p class="box-label">核心机制 · 为什么推理引擎都使用全局 Context / ForwardBatch？</p>

一个 64 层的 Transformer 涉及 Embedding、每层 RoPE、每层 KV Cache 写入、Attention 后端调度以及 LM Head 末位切片。如果将 `positions`、`out_loc`、`page_table`、`attn_metadata` 作为显式参数沿 `model -> layer -> attn -> backend` 逐层透传，不仅函数签名臃肿，而且在接入 CUDA Graph 捕获（要求固定张量缓冲区地址）和不同模型架构（Llama / Qwen3 / MoE）时会造成严重的接口耦合。

- **mini-sglang**：通过进程级 `get_global_ctx().batch` 隐式传递当前步张量视图。
- **生产级 SGLang**：将本步所有元数据封装为 `ForwardBatch` 对象（包含 `forward_mode`、`out_cache_loc`、`req_pool_indices`、`token_to_kv_pool`、`attn_backend`），显式传入 `model.forward(input_ids, positions, forward_batch)`，便于多流或更复杂的流水线并发控制。
</div>

### 2.2 `Qwen3ForCausalLM` → `Qwen3DecoderLayer` → 融合残差链路

以下是 `python/minisgl/models/qwen3.py` 的核心前向调用链：

```python
# python/minisgl/models/qwen3.py
class Qwen3ForCausalLM(BaseLLMModel):
    def forward(self) -> torch.Tensor:
        output = self.model.forward(get_global_ctx().batch.input_ids)
        logits = self.lm_head.forward(output)
        return logits

class Qwen3Model(BaseOP):
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens.forward(input_ids)
        residual: torch.Tensor | None = None
        for layer in self.layers.op_list:
            x, residual = layer.forward(x, residual)
        return self.norm.forward(x, residual)[0]

class Qwen3DecoderLayer(BaseOP):
    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x, residual = self.input_layernorm.forward(x, residual)
        x = self.self_attn.forward(x)
        x, residual = self.post_attention_layernorm.forward(x, residual)
        x = self.mlp.forward(x)
        return x, residual
```

**关键工程细节：`RMSNormFused` 的延迟残差融合（Delayed Fused Add-RMSNorm）**。
注意到 `Qwen3DecoderLayer.forward` 中没有任何显式的 `x = x + attn_out` 或 `x = x + mlp_out`。原因在于 `layers/norm.py` 中的 `RMSNormFused` 将**上一子层的残差加法**与**下一子层的 RMSNorm** 融合成了单次 FlashInfer CUDA kernel（`fused_add_rmsnorm`）：

1. **第 0 层 `input_layernorm`**：此时 `residual is None`，直接执行 `rmsnorm(x)`，并把原始未归一化的 `x` 作为 `residual` 返回；
2. **第 0 层 `post_attention_layernorm`**：输入 `x = attn_out`，`residual = x_in`。`fused_add_rmsnorm(x, residual, weight, eps)` 原地完成两件事：`residual += x`（更新残差主路）以及 `x = rmsnorm(residual)`（归一化后送入 MLP）；
3. **跨层接力**：第 $l$ 层 `mlp` 的输出 `x` 不立刻加到 `residual`，而是直接返回给第 $l+1$ 层的 `input_layernorm` 融合相加；
4. **最终封口**：第 $L-1$ 层 MLP 输出的最后一次残差加法，由 `Qwen3Model` 末尾的 `self.norm.forward(x, residual)[0]` 统一完成。

这种写法在数学上严格等价于 $h = x + \operatorname{Attn}(\operatorname{RMSNorm}(x)),\ y = h + \operatorname{MLP}(\operatorname{RMSNorm}(h))$，但每层减少 2 次独立的逐元素张量读写 kernel，在 Decode 带宽受限阶段收益显著。

### 2.3 逐模块拆解：RoPE、AttentionLayer、GatedMLP 与 ParallelLMHead

{% details 点击展开完整源码走读：AttentionLayer / RotaryEmbedding / GatedMLP / ParallelLMHead %}

**1. `RopeAttn` 与 `AttentionLayer`（`models/utils.py` & `layers/attention.py`）**

```python
# python/minisgl/models/utils.py
class RopeAttn(BaseOP):
    @nvtx_annotate("MHA")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv_proj.forward(x)
        del x  # 立即释放中间激活显存，降低长 Prefill 峰值显存
        o = self.attn.forward(qkv)
        return self.o_proj.forward(o)

# python/minisgl/layers/attention.py
class AttentionLayer(StateLessOP):
    def forward(self, qkv: torch.Tensor) -> torch.Tensor:
        ctx = get_global_ctx()
        q, k, v = qkv.split([self.qo_attn_dim, self.kv_attn_dim, self.kv_attn_dim], dim=-1)
        if self.q_norm is not None:
            self.q_norm.forward_inplace(q.view(-1, self.num_qo_heads, self.head_dim))
        if self.k_norm is not None:
            self.k_norm.forward_inplace(k.view(-1, self.num_kv_heads, self.head_dim))
        q, k = self.rotary.forward(ctx.batch.positions, q, k)
        q = q.view(-1, self.num_qo_heads, self.head_dim)
        o = ctx.attn_backend.forward(q, k, v, self.layer_id, ctx.batch)
        return o.view(-1, self.qo_attn_dim)
```

- `qkv.split(...)` 零拷贝切分出本地 TP rank 对应的 `q / k / v`。
- Qwen3 开启 `has_qk_norm=True`，调用 `RMSNorm.forward_inplace` 对每个 head 的最后一维原地归一化。
- `self.rotary.forward(ctx.batch.positions, q, k)` 底层调用 FlashInfer `apply_rope_with_cos_sin_cache_inplace`，利用预计算并缓存在 GPU 上的 `_cos_sin_cache`（支持 `default` / `llama3` / `yarn` 频域缩放），**按 `ctx.batch.positions` 原地旋转 `q` 和 `k`**。注意 `get_rope` 使用 `@functools.cache` 全局复用同一份 `_cos_sin_cache`，且因 `meta` 设备无法预计算三角函数，在 `Engine.__init__` 必须先调用 `set_rope_device(self.device)`。
- 随后将旋转后的 `q, k` 和未旋转的 `v` 交给 `ctx.attn_backend.forward(...)`，在其内部先写 KV Cache 再算 FlashAttention / FlashInfer。

**2. `GatedMLP`（`models/utils.py` & `layers/activation.py`）**

```python
# python/minisgl/models/utils.py
class GatedMLP(BaseOP):
    @nvtx_annotate("MLP")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up_proj.forward(x)  # [N, 2 * intermediate_size / tp]
        del x
        y = self.act_fn(gate_up)                # flashinfer.silu_and_mul -> [N, intermediate_size / tp]
        del gate_up
        return self.down_proj.forward(y)        # RowParallel + AllReduce -> [N, hidden_size]
```

`silu_and_mul` 将切分、`SiLU(gate)` 与 `* up` 融合在单个 FlashInfer kernel 内执行，避免写出中间激活张量。

**3. `ParallelLMHead`（`layers/embedding.py`）**

```python
# python/minisgl/layers/embedding.py
class ParallelLMHead(VocabParallelEmbedding):
    @nvtx_annotate("LMHead")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ctx = get_global_ctx()
        batch = ctx.batch
        bs = batch.size
        if batch.is_prefill:
            indices = batch.attn_metadata.get_last_indices(bs)
            x = x[indices].contiguous()
            del indices

        module = self.tied_embedding or self
        logits = F.linear(x, module.weight, self.bias)
        if self.tp_size == 1:
            return logits
        # TP > 1 时 AllGather 各卡局部词表分数并拼接还原完整词表
        ...
```

Prefill 阶段 `x` 的形状为 `[N, C]`（包含每条请求所有未缓存 prompt token），`FAMetadata.get_last_indices(bs)` 返回 `self.cu_seqlens_q[1 : 1 + bs] - 1`，精准抽取每条请求的最后一个 token，将 `x` 裁剪为 `[bs, C]` 后再做词表投影，直接输出 `[bs, vocab_size]` 的 `logits`。Decode 阶段每条请求本身只输入 1 个 token，`x` 已经是 `[padded_bs, C]`，无需裁剪。

{% enddetails %}

### 2.4 规则布局的数学验证与张量形状检查

为便于手算验证 GQA 与因果掩码，先用规则 4D 布局（非 GPU 后端打包布局）写出等价的 PyTorch 教学参考实现：

```python
# 教学参考（非 mini-sglang 后端源码）：假定 q:[B,Hq,T,D], k/v:[B,Hkv,T,D] 已完成 QK-Norm 与 RoPE
groups = q.shape[1] // k.shape[1]
k = k.repeat_interleave(groups, dim=1)
v = v.repeat_interleave(groups, dim=1)
scores = q @ k.transpose(-1, -2) / (q.shape[-1] ** 0.5)
T = q.shape[-2]
allowed = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
scores = scores.masked_fill(~allowed, float("-inf"))
weights = scores.float().softmax(dim=-1).to(q.dtype)
attention = weights @ v
```

以 $B=1, T=3, C=32, H_q=4, H_{kv}=2, D=8, V=64$ 为例核对各节点形状：

| 计算节点 | 规则教学布局形状 | mini-sglang 打包布局形状（Prefill $N=3$） |
| --- | --- | --- |
| `input_ids` / Embedding | `[1, 3]` / `[1, 3, 32]` | `[3]` / `[3, 32]` |
| `Q` / 原始 `K, V` | `[1, 4, 3, 8]` / `[1, 2, 3, 8]` | `[3, 4, 8]` / `[3, 2, 8]` |
| Attention 分数矩阵 | `[1, 4, 3, 3]` | FlashAttention SRAM 分块内在线计算，不物化到 HBM |
| 全位置 logits / 末位 logits | `[1, 3, 64]` / `[1, 64]` | `ParallelLMHead` 直接切片，仅产出 `[1, 64]` |

检验三条不变量：**因果性**（修改未来第 2 个 token 不改变位置 0、1 的输出）、**单步推进**（每步仅追加 1 个新 token）、**末位预测**（输入 `[1, 2, 3]` 时仅位置 2 的 logits 用于采样第 4 个 token）。

---

## <span class="step-badge">03</span> 从 Logits 到文本：采样策略与自回归引擎

拿到 `[bs, vocab_size]` 的 `logits` 后，推理系统通过**采样（Sampling）**选出下一个 token，将其追加到序列末尾并循环执行，直到满足停止条件。

![图 3-8：自回归生成闭环——Forward 产出 Logits，采样选出新 Token 并回填为下一步输入](assets/images/part2/3-8-自回归生成循环.png)

### 3.1 常见采样策略与数学定义

语言生成是开放概率任务，不同场景需要在**确定性**与**多样性**之间权衡：

- **Greedy（贪心解码）**：直接取 $\arg\max_i \text{logit}_i$，完全确定性，适合事实抽取与代码补全，但容易陷入局部重复循环。
- **Temperature（温度缩放）**：在 Softmax 之前将 logits 除以温度 $T > 0$，调节分布熵值：

$$
p_i = \frac{\exp(\text{logit}_i / T)}{\sum_{j=1}^{V} \exp(\text{logit}_j / T)}
$$

  - $T = 1$：原始分布；$T < 1$：拉大高分与低分差距，分布更尖锐；$T > 1$：压平差距，分布更平坦；
  - $T \to 0^+$：退化为 Greedy；$T \to \infty$：退化为词表均匀分布。
- **Top-k 截断**：仅保留概率最高的固定 $k$ 个 token，屏蔽其余长尾候选，重新归一化后采样。
- **Top-p（Nucleus）截断**：按概率降序排列，动态保留累计概率首次达到阈值 $p$ 的最小候选集合 $\mathcal{V}_p$，再重归一化采样。当分布很尖锐时 $\vert\mathcal{V}_p\vert$ 自动缩小，分布平缓时自动扩大，比固定 Top-k 更具自适应性。

| 策略 | 作用层级 | 核心机制 | 是否随机 | 等价/退化边界 |
| --- | --- | --- | --- | --- |
| **Greedy** | 最终决策 | 直接 `argmax(logits)` | 否 | 等价于 `top_k = 1` 或 $T \to 0^+$ |
| **Temperature** | 分布形状 | 缩放 logits 差异 | 间接控制熵 | $T=1$ 不变；$T \to 0^+$ 贪心；$T \to \infty$ 均匀 |
| **Top-k** | 候选截断 | 固定保留前 $k$ 高概率词 | 截断后采样 | $k=1$ 贪心；$k=V$ 不截断 |
| **Top-p** | 候选截断 | 动态保留累计概率 $\ge p$ 的最小集合 | 截断后采样 | $p=1.0$ 不截断；$p \to 0^+$ 近似贪心 |

### 3.2 自回归生成循环与停止条件

训练时全部真实 token 已知，可并行计算所有位置；推理时第 $t+1$ 个 token 必须等第 $t$ 个 token 采样完成后才能构造输入，因此必须串行推进：

![图 3-9：自回归生成循环示意——逐 Token 追加直到触发停止条件](assets/images/part2/3-9-生成循环示意.png)

常见**停止条件**包括：① 采样命中 `EOS`（End of Sequence）token；② 生成数量达到 `max_new_tokens`（在 `mini-sglang` 中对应 `SamplingParams.max_tokens` 与 `Req.remain_len == 0`）；③ 总序列长度触及模型最大上下文窗口（`max_seq_len`）；④ 命中自定义停止字符串或结构化输出语法终态。

```python
# 教学极简版（单请求、无 KV Cache）：连接概念与引擎，引出下一节重复计算问题
@torch.inference_mode()
def naive_generate(forward_all, tokens, max_new_tokens, eos_id=None):
    output = []
    for _ in range(max_new_tokens):
        logits = forward_all(tokens)[0, -1]
        token = int(logits.argmax())
        output.append(token)
        tokens = torch.cat((tokens, tokens.new_tensor([[token]])), dim=1)
        if token == eos_id:
            break
    return output
```

注意区分 `model.eval()` 与 `@torch.inference_mode()`：前者切换 Dropout / BatchNorm 等模块行为，后者彻底关闭 Autograd 计算图与版本计数器记录，性能优于 `torch.no_grad()`。

### 3.3 `mini-sglang` 引擎执行与 `Sampler` 源码走读

在真实引擎中，生成循环由调度器（Scheduler）与计算引擎（Engine）协作推进。核心入口位于 `python/minisgl/engine/engine.py` 和 `python/minisgl/engine/sample.py`：

```python
# python/minisgl/engine/engine.py: Engine.forward_batch
def forward_batch(self, batch: Batch, args: BatchSamplingArgs) -> ForwardOutput:
    assert torch.cuda.current_stream() == self.stream
    with self.ctx.forward_batch(batch):
        if self.graph_runner.can_use_cuda_graph(batch):
            logits = self.graph_runner.replay(batch)
        else:
            logits = self.model.forward()

    for req in batch.reqs:
        req.complete_one()

    next_tokens_gpu = self.sampler.sample(logits[: batch.size], args).to(torch.int32)
    next_tokens_cpu = next_tokens_gpu.to("cpu", non_blocking=True)
    copy_done_event = torch.cuda.Event()
    copy_done_event.record(self.stream)
    return ForwardOutput(next_tokens_gpu, next_tokens_cpu, copy_done_event)
```

这段 15 行代码浓缩了高性能推理引擎的 4 项关键工程技巧：

1. **CUDA Graph 自动分流**：Decode 阶段若 batch 尺寸命中已捕获的图尺寸，直接 `graph_runner.replay(batch)` 回放，规避 Python 与 CUDA kernel 启动开销；Prefill 或大 batch 走 eager `self.model.forward()`。
2. **去除 Dummy Padding**：CUDA Graph 往往会把 batch pad 到固定大小（`padded_size`），采样前通过 `logits[: batch.size]` 切掉 dummy request 的输出。
3. **非阻塞 D2H 回传 + CUDA Event**：`next_tokens_gpu.to("cpu", non_blocking=True)` 配合 `copy_done_event.record(self.stream)` 异步发起结果回传，**不在 `forward_batch` 内调用 `torch.cuda.synchronize()`**，使下一轮调度能够与 GPU 计算重叠（Overlap Scheduling）。
4. **双路径 `Sampler`（`engine/sample.py`）**：
   - `Sampler.prepare(batch)` 检查 `all(p.is_greedy for p in params)`（其中 `SamplingParams.is_greedy` 判定 `(temperature <= 0.0 or top_k == 1) and top_p == 1.0`）。全贪心 batch 直接返回 `BatchSamplingArgs(temperatures=None)`，零额外 H2D 拷贝。
   - 非贪心 batch 时，将每个请求的 `temperature`（下限钳位 `1e-6`）、`top_k`、`top_p` 打包为 pinned tensor 异步传到 GPU；`Sampler.sample` 将 `logits` 转为 `fp32` 精度（防止 `bf16/fp16` 在低温缩放下数值溢出），调用 **FlashInfer 融合采样核函数**（`softmax(..., enable_pdl=is_sm90_supported())` + `top_k_top_p_sampling_from_probs`）在 GPU 端一次完成截断与重采样，无需将巨型 `[bs, 151936]` 词表概率表传回 CPU。

### 3.4 Prefill、Decode 与核心概念速查

Prefill 与 Decode 运行的是**完全相同的模型权重**，区别仅在于**已知 token 与待生成 token 的并行度**：

- **Prefill（预填充）**：一次性并行处理完整 prompt（长度 $p$），建立全层 KV Cache 并产出第 1 个新 token。输入矩阵大、算术强度高，通常是**计算密集型（Compute-Bound）**，决定首字延迟 **TTFT（Time To First Token）**。
- **Decode（解码）**：每步仅输入 1 个新 token，必须串行迭代。虽然单步 FLOPs 很小，但每步都要把全部模型权重与历史 KV Cache 从 HBM 搬运到片上，通常是**显存带宽密集型（Memory-Bandwidth-Bound）**，决定逐字延迟 **TPOT / ITL（Time Per Output Token / Inter-Token Latency）**。

{% details 点击展开本章基础术语速查表 %}

- **Hidden State（隐藏状态）**：每层 Transformer 输出的向量表示（规则布局 `[B, T, C]`，打包布局 `[N, C]`），随层数加深从静态词向量演化为上下文动态表示。
- **Causal Mask（因果掩码）**：上三角置 $-\infty$ 的注意力屏蔽矩阵，确保位置 $t$ 只能看到 $1 \dots t$。
- **LM Head / Logits / Softmax**：LM Head 为顶部词表线性投影；Logits 为未归一化实数打分；Softmax 将其归一化为和为 1 的概率分布。
- **EOS / `max_new_tokens` / `max_seq_len`**：分别为序列结束 token、单次请求最大新增 token 上限、模型最大总上下文长度（Prompt + Output）。
- **TTFT vs TPOT / ITL**：TTFT 衡量从请求发出到收到第 1 个 token 的时间（受 Prefill 主导）；TPOT/ITL 衡量 Decode 阶段相邻输出 token 的时间间隔（受 HBM 带宽与批大小主导）。

{% enddetails %}

---

## <span class="step-badge">04</span> 无 KV Cache 的代价与复杂度推导：从 $O(n^2)/O(n^3)$ 到 $O(n)$

回到第 3.2 节的 `naive_generate` 循环：因为模型前向本身是无状态的，如果没有外部缓存，生成第 $t$ 个 token 时必须把迄今为止的完整序列 $[x_1, \dots, x_p, y_1, \dots, y_{t-1}]$ 全部重新送进网络。

![图 4-1：无 KV Cache 时的自回归生成循环——每步将不断增长的完整历史重新送入模型](assets/images/part2/4-1-无KVCache生成循环.png)

### 4.1 计算浪费根源与逐步示例

在因果掩码的约束下，**历史 token $x_1, \dots, x_p, y_1, \dots, y_{t-1}$ 看不到任何后续新生成的 token**。这意味着：一旦某个历史 token 在前一步走完前向传播，它在每一层 Transformer 中的隐藏状态、以及经 $W_K, W_V$ 投影（和 RoPE 旋转）得到的 $K, V$ 向量**在后续所有 Decode 步中都严格不变**！

没有 KV Cache 时，每一步都会对全部 $T_t$ 个历史 token 重复执行 $W_Q/W_K/W_V$ 投影与完整的 $T_t \times T_t$ 注意力矩阵计算，而最终只保留最后一行 logits，其余 $T_t - 1$ 行的计算结果全部丢弃：

![图 4-2：无 KV Cache 时，历史 token 在每一步被反复执行 K/V 投影与注意力重算](assets/images/part2/4-2-历史KV重复投影.png)

以 2-token prompt $[x_1, x_2]$ 连续生成 $[y_1, y_2, y_3]$ 为例：
- **Step 1**：输入 $[x_1, x_2]$（长 2），计算 $2 \times 2$ 注意力，得 $y_1$；
- **Step 2**：输入 $[x_1, x_2, y_1]$（长 3），**重算 $x_1, x_2$ 的 K/V**，计算 $3 \times 3$ 注意力，得 $y_2$；
- **Step 3**：输入 $[x_1, x_2, y_1, y_2]$（长 4），**第三次算 $x_1, x_2$、第二次算 $y_1$ 的 K/V**，计算 $4 \times 4$ 注意力，得 $y_3$。

![图 4-3：从序列 x1, x2 到 x1, x2, y1, y2 的重复计算过程，注意力矩阵逐轮按 T×T 膨胀](assets/images/part2/4-3-无KVCache示例.png)

### 4.2 KV Cache 缓存什么与五大常见误解

**KV Cache 的核心思想**：为每一层 Self-Attention 分配一块外部显存缓冲区，把历史 token 经 $W_K, W_V$ 投影（且 $K$ 已施加 RoPE 旋转）后的张量持久化保存。进入第 $t$ 步 Decode 时，仅输入当前 1 个新 token $h_t$，只计算它自己的 $(q_t, k_t, v_t)$，将 $(k_t, v_t)$ 追加写入缓存，再用单个向量 $q_t$ 去查询完整的历史缓存 $[k_1, \dots, k_t]$ 与 $[v_1, \dots, v_t]$。

![图 4-5：KV Cache 工作原理——仅追加写入当前 token 的 k_t 与 v_t，q_t 用完即弃不写入缓存](assets/images/part2/4-5-KVCache工作原理.png)

不同层的权重 $W_K^{(l)}, W_V^{(l)}$ 完全不同，表示空间互不兼容，因此 **KV Cache 必须按层独立维护**，单批总元素数为 $2 \times L \times B \times H_{kv} \times T \times D$：

![图 4-6：分层 KV Cache 结构——每层独立维护 K/V 缓存，GQA 通过缩小 H_kv 直接压缩显存](assets/images/part2/4-6-分层KVCache.png)

借助 KV Cache，Prefill 与 Decode 在缓存读写上形成清晰分工：Prefill 并行写满 prompt 全部 $p$ 个位置，Decode 每步只追加 1 个位置并执行 $1 \times T$ 注意力查询：

![图 4-7：Prefill 一次性写入整段 Prompt 的 K/V，Decode 每步仅追加 1 个新 Token 并查询历史缓存](assets/images/part2/4-7-Prefill与Decode流程.png)

<div markdown=1 class="intuition-box">
<p class="box-label">工程排雷 · 关于 KV Cache 的五个高频误解</p>

1. **不是缓存 Hidden State**：若只缓存每层输入 $x$，每步仍需重做 $x W_K, x W_V$ 投影；缓存投影后的 $K, V$ 才能省去投影，且 GQA 下 $2 H_{kv} D \ll C$（显存小得多）。
2. **不缓存 Query ($Q$)**：历史 token 的 $q_1, \dots, q_{t-1}$ 只用于预测过去的位置，当前第 $t$ 步永远用不到历史 Query。
3. **不缓存 Attention 权重矩阵或 Logits**：注意力分数依赖当前 $q_t$ 实时点积算出；logits 仅在最后一层产生并立即用于采样。
4. **不是全层共享，也不是只缓存最后一层**：每一层 Self-Attention 都有独立的 K/V 缓存切片。
5. **RoPE 时机**：$K$ 通常在**应用 RoPE 之后**写入 KV Cache（Position-baked），读取时无需重复旋转；$V$ 不做 RoPE。
</div>

### 4.3 严格复杂度推导：为什么同时会看到 $O(n^2)$ 与 $O(n^3)$？

![图 4-4：不同统计口径下的重复计算量级对比](assets/images/part2/4-4-重复计算复杂度.png)

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 无 KV Cache vs 有 KV Cache 的精确渐近复杂度</p>

设 prompt 长度为 $p$，连续生成 $n$ 个新 token，忽略层数 $L$、头数 $H$、维度 $D$ 等常数，第 $t$ 个 Decode 步（$1 \le t \le n$）的总序列长度为 $T_t = p + t$。假设 $p$ 固定、以生成长度 $n$ 为主变量：

**1. 无 KV Cache（每步重算完整序列 $T_t$）**
- **单步 K/V 投影**：对 $T_t$ 个 token 全部投影，复杂度 $O(T_t)$（计入维度为 $O(T_t C^2)$）；$n$ 步累计为：

$$
\sum_{t=1}^{n} T_t = \sum_{t=1}^{n} (p + t) = np + \frac{n(n+1)}{2} = O(n^2)
$$

- **单步注意力矩阵**：构造完整 $T_t \times T_t$ 分数矩阵，复杂度 $O(T_t^2)$（计入维度为 $O(T_t^2 C)$）；$n$ 步累计为：

$$
\sum_{t=1}^{n} T_t^2 = \sum_{t=1}^{n} (p + t)^2 = n p^2 + p n(n+1) + \frac{n(n+1)(2n+1)}{6} = O(n^3)
$$

**2. 有 KV Cache（历史 K/V 仅算一次，每步仅算新 token）**
- **单步 K/V 投影**：仅对当前 1 个 token 投影，复杂度 $O(1)$（计入维度为 $O(C^2)$）；$n$ 步累计为：

$$
\sum_{t=1}^{n} 1 = O(n)
$$

- **单步注意力查询**：用单个 $q_t$ 与长度为 $T_t$ 的历史 Key 缓存做点积，复杂度 $O(T_t)$（计入维度为 $O(T_t C)$）；$n$ 步累计为：

$$
\sum_{t=1}^{n} T_t = np + \frac{n(n+1)}{2} = O(n^2)
$$

**3. 计入 Prefill 的全流程总复杂度**
- **无 KV Cache**：总 K/V 投影 $O((p+n)^2)$，总注意力 $O((p+n)^3)$；
- **有 KV Cache**：Prefill 投影 $O(p)$ + 注意力 $O(p^2)$，Decode 投影 $O(n)$ + 注意力 $O(n^2)$，全流程总 K/V 投影 $O(p+n)$，总注意力 $O((p+n)^2)$。

</div>

| 统计口径 | 无 KV Cache | 有 KV Cache | 优化本质 |
| --- | --- | --- | --- |
| **单步 K/V 投影** | $O(T)$（$O(Td^2)$） | $O(1)$（$O(d^2)$） | 历史不再重算投影 |
| **$n$ 步累计 K/V 投影** | $O(n^2)$ | **$O(n)$** | 线性化（“$O(n^2) \to O(n)$”的主口径） |
| **单步注意力** | $O(T^2)$（$O(T^2 d)$） | **$O(T)$**（$O(Td)$） | 从 $T \times T$ 矩阵乘降为 $1 \times T$ 向量-矩阵乘 |
| **$n$ 步累计注意力** | $O(n^3)$ | $O(n^2)$ | 当前 $q_t$ 仍须遍历全部历史 Key |
| **缓存显存（空间复杂度）** | $0$ | **$O(T)$** | 典型**空间换时间**，随 $L, B, H_{kv}, T, D$ 线性增长 |

<p markdown=1 class="takeaway"><strong>工程法则：</strong>"KV Cache 把推理复杂度从 $O(n^2)$ 降到 $O(n)$"精准指的是<strong>累计 K/V 投影（以及 MLP/Norm 线性层）降为 $O(n)$、单步注意力从 $O(T^2)$ 降为 $O(T)$</strong>。只要仍是全量稠密注意力，生成 $n$ 个 token 的累计注意力计算量依然是 $O(n^2)$，且每步必须从 HBM 读取 $O(T)$ 的历史 KV，这正是长上下文 Decode 阶段迅速撞上显存容量与带宽墙的根本原因。</p>

通过下面的交互式计算器，你可以直观调节 Qwen3-8B 在 H100 上的输入长度 $S_{\text{in}}$、批大小 $B$ 与输出长度 $S_{\text{out}}$，观察 Prefill TTFT、Decode TPOT 与 KV Cache 显存账本的实时变化：

<div class="interactive-widget" data-widget="sgl-prefill-decode"></div>

---

## <span class="step-badge">05</span> mini-sglang KV Cache 架构：物理显存池、页表与策略解耦

明确了“缓存什么”之后，推理引擎必须回答四个具体的工程问题：**K/V 张量存在哪里？请求如何按逻辑位置定位物理地址？哪些空闲槽位可分配与回收？已算好的前缀能否跨请求复用？**

`mini-sglang` 将这四个职责彻底正交解耦为四大组件：

| 组件与文件 | 解决的核心问题 | 关键数据结构 |
| --- | --- | --- |
| `MHAKVCache` (`kvcache/mha_pool.py`) | 物理 K/V 浮点张量存在 GPU 哪里 | `_kv_buffer` 6D 张量、按层只读 view |
| `page_table` & `Batch.out_loc` (`engine/engine.py`, `core.py`) | 某请求第 $i$ 个 token 映射到哪个物理 slot | `int32` 物理 token slot 索引 |
| `BasePrefixCache` (`kvcache/naive_cache.py`, `radix_cache.py`) | 已算好的前缀能否给后续请求复用 | `BaseCacheHandle`、`cached_len`、命中索引 |
| `CacheManager` (`scheduler/cache.py`) | 物理页的分配、锁定、复用与回收 | `free_slots`、`allocate_paged`、`cache_req` |

### 5.1 `BaseKVCachePool` 与 `MHAKVCache` 6D 物理显存池

物理 KV 池对“请求”和“前缀树”完全无感知，在 `kvcache/base.py` 中仅向 Attention 暴露三个读写原语：`k_cache(layer_id)`、`v_cache(layer_id)` 和 `store_kv(k, v, out_loc, layer_id)`。

`MHAKVCache`（`python/minisgl/kvcache/mha_pool.py`）在启动时一次性预分配整块连续 GPU 显存，避免推理过程中的动态显存分配与碎片：

```python
# python/minisgl/kvcache/mha_pool.py
class MHAKVCache(BaseKVCachePool):
    def __init__(self, num_kv_heads, num_layers, head_dim, num_pages, page_size, dtype, device):
        tp_info = get_tp_info()
        local_kv_heads = div_even(num_kv_heads, tp_info.size, allow_replicate=True)
        self._kv_buffer = torch.empty(
            (2, num_layers, num_pages, page_size, local_kv_heads, head_dim),
            device=device,
            dtype=dtype,
        )
        self._k_buffer = self._kv_buffer[0]
        self._v_buffer = self._kv_buffer[1]
        self._storage_shape = (num_pages * page_size, local_kv_heads, head_dim)

    def k_cache(self, index: int) -> torch.Tensor:
        return self._k_buffer[index]  # view: [num_pages, page_size, local_kv_heads, head_dim]

    def v_cache(self, index: int) -> torch.Tensor:
        return self._v_buffer[index]
```

从外到内解读 6D 布局 `(2, num_layers, num_pages, page_size, local_kv_heads, head_dim)`：
- **第 0 维 `2`**：区分 Key（`0`）与 Value（`1`）；
- **第 1 维 `num_layers`**：按 Transformer 层切片，确保不同层的同一物理 slot 互不干扰；
- **第 2、3 维 `num_pages, page_size`**：分页物理块与页内偏移；在 `store_kv` 写入时可通过 `.view(self._storage_shape)` 零拷贝展平为 `[num_pages * page_size, local_kv_heads, head_dim]`，按 token slot 直接索引；
- **第 4、5 维 `local_kv_heads, head_dim`**：经 `div_even(..., allow_replicate=True)` 按 TP 切分后的本地 KV 头数（当 `tp_size > num_kv_heads` 时允许复制 KV 头）与单头维度。

![图 4-8：从 6D 完整 KV Buffer 按 K/V 与 layer_id 零拷贝切片出指定层 4D 视图的路径](assets/images/part2/4-8-KVBuffer读取路径.png)

### 5.2 显存预算与全局 `page_table` 初始化

`Engine.__init__`（`python/minisgl/engine/engine.py`）先加载模型权重，再通过 `_determine_num_pages` 精确测算剩余显存可容纳的最大页数：

```python
# python/minisgl/engine/engine.py
cache_per_page = (
    2                                  # Key + Value
    * config.model_config.head_dim
    * div_even(config.model_config.num_kv_heads, config.tp_info.size, allow_replicate=True)
    * config.page_size
    * self.dtype.itemsize
    * config.model_config.num_layers
)
model_memory = old_free_memory - new_free_memory
available_memory = int(config.memory_ratio * old_free_memory) - model_memory
num_pages = available_memory // cache_per_page
```

随后同时创建物理池和全局页表：

```python
self.ctx.kv_cache = create_kvcache_pool(..., num_pages=self.num_pages + 1, ...)  # +1 给 dummy page
self.max_seq_len = min(config.max_seq_len, num_tokens)
aligned_max_seq_len = _align_up_32(self.max_seq_len)  # 32 * 4B = 128 字节缓存行对齐
self.ctx.page_table = torch.zeros(
    (config.max_running_req + 1, aligned_max_seq_len),  # +1 行给 CUDA Graph dummy_req
    dtype=torch.int32, device=self.device,
)
self.page_table[self.dummy_req.table_idx].fill_(num_tokens)  # dummy 请求全部指向末尾 dummy page
```

注意三个精巧的底层设计：
1. **`num_pages + 1` 与 `dummy_req`**：CUDA Graph 固定 batch padding 出来的假请求不能覆盖正常请求的 KV 显存，因此专门在池尾留出第 `num_pages` 号 dummy page，并把 `page_table` 最后一行全部填为 `num_tokens` 指向该安全沙箱页；
2. **128-byte 对齐**：`_align_up_32` 使每行 `int32` 页表长度为 32 的倍数（128 字节），对齐 GPU 内存事务宽度；
3. **全局页表始终存 raw token slot**：`page_table[req.table_idx, pos]` 直接给出逻辑位置 `pos` 的物理 token slot（视作 `page_size=1` 的统一抽象），仅在具体 Attention 后端需要页号时才切片除以 `page_size`。

### 5.3 `NaivePrefixCache` vs `RadixPrefixCache`：存储与复用策略解耦

`kvcache/__init__.py` 通过注册表支持 `"naive"` 与 `"radix"` 两种前缀缓存策略。打开 `python/minisgl/kvcache/naive_cache.py` 可以看到，**`NaivePrefixCache` 本质上是一个空实现（Null Object Pattern）**：

```python
# python/minisgl/kvcache/naive_cache.py
class NaivePrefixCache(BasePrefixCache):
    def match_prefix(self, input_ids: torch.Tensor) -> MatchResult:
        return MatchResult(NaiveCacheHandle())  # cached_len 永远为 0

    def insert_prefix(self, input_ids: torch.Tensor, indices: torch.Tensor) -> InsertResult:
        return InsertResult(0, NaiveCacheHandle())  # 不登记任何前缀，请求结束即全部回收

    def evict(self, size: int) -> torch.Tensor:
        if size == 0:
            return self.empty_tensor
        raise NotImplementedError("NaiveCacheManager does not support eviction.")
```

无论启用 `naive` 还是 `radix`，底层物理存储都**完全共用同一个 `MHAKVCache`**，Attention 的 `store_kv / k_cache / v_cache` 一行代码都不用改：
- `naive` 模式下，每次匹配命中长度为 0，请求结束时 `cache_req` 将全部分配的物理页直接归还 `free_slots`；
- `radix` 模式下，前缀树只保存 `token_ids -> 物理 slot 索引` 的元数据映射（不复制 K/V 浮点数），实现跨请求零拷贝复用（详见 Part 2.5）。

---

## <span class="step-badge">06</span> `store_kv` 高性能 CUDA 写核与请求完整读写生命周期

### 6.1 深入 `store.cu`：Warp 级 128-bit 向量化 Scatter 写核

每一层 Attention 算出本轮 $N$ 个新增 token 的 `k, v` 后，必须按离散地址列表 `out_loc`（长度 $N$）离散写入 `MHAKVCache` 对应物理槽位。如果直接用 PyTorch 高级索引 `k_cache[out_loc] = k`，不仅会触发两次独立 kernel（K、V 分开写）、产生隐式类型转换与索引广播开销，还难以跑满 HBM 写带宽。

`mini-sglang` 在 `kernel/store.py` 与 `kernel/csrc/jit/store.cu` 中手写了一个 **TVM-FFI JIT 编译的融合 CUDA 写核**：

```python
# python/minisgl/kernel/store.py
def store_cache(k_cache, v_cache, indices, k, v) -> None:
    num_tokens = k_cache.shape[0]
    k_cache = k_cache.view(num_tokens, -1)
    v_cache = v_cache.view(num_tokens, -1)
    element_size = k_cache.shape[1] * k_cache.element_size()  # 单 token 的字节数 = H_kv * D * sizeof(dtype)
    module = _jit_store_module(element_size)                  # 按字节数做编译期模板特化并缓存
    module.launch(k_cache, v_cache, indices, k, v)
```

核心 CUDA 设备代码（`kernel/csrc/jit/store.cu` + `include/minisgl/warp.cuh`）：

```cpp
// python/minisgl/kernel/csrc/jit/store.cu
template <std::size_t kNumThreads, std::size_t kMaxOccupancy, bool kUsePDL,
          std::size_t kElementSize, std::integral T>
__global__ __launch_bounds__(kNumThreads, kMaxOccupancy) void
store_kv_cache(const __grid_constant__ StoreKernelParams params) {
  constexpr auto kWarpPerBlock = static_cast<unsigned>(kNumThreads / kWarpThreads);
  const auto warp_id = (threadIdx.x / kWarpThreads) + blockIdx.x * kWarpPerBlock;
  PDL::wait<kUsePDL>();  // Hopper SM90+ Programmatic Dependent Launch 同步点

  // 每个 Warp (32 线程) 负责搬运 1 个 Token 的整行 K 和整行 V
  if (warp_id < params.length) {
    const auto pos = static_cast<const T *>(params.indices)[warp_id];
    const auto dst_k = pointer::offset(params.k_cache, pos * params.kv_cache_stride);
    const auto src_k = pointer::offset(params.k, warp_id * params.kv_input_stride);
    warp::copy<kElementSize>(dst_k, src_k);

    const auto dst_v = pointer::offset(params.v_cache, pos * params.kv_cache_stride);
    const auto src_v = pointer::offset(params.v, warp_id * params.kv_input_stride);
    warp::copy<kElementSize>(dst_v, src_v);
  }
  PDL::launch<kUsePDL>();
}
```

解析四个决定带宽上限的 CUDA 工程技巧：
1. **Warp-per-Token 线程映射**：每个 block 启动 128 线程（4 个 Warp），1 个 Warp（32 线程）协同搬运 1 个 token 的全部 KV 字节。以 Qwen3-8B 为例（$H_{kv}=8, D=128$, `bf16`），单个 token 的 K 占 $8 \times 128 \times 2 = 2048\text{ B}$。
2. **编译期自动向量化合并访存（`warp::copy`）**：`warp.cuh` 在编译期检查 `kElementSize` 能否被 $16 \times 32 = 512\text{ B}$ 整除，自动选用 **`uint4`（16 字节 / 128-bit 向量加载存储指令 `LDG.128 / STG.128`）**，32 个 lane 并发访问连续 512 字节，`#pragma unroll` 完全展开循环（2048 B 仅需 4 轮向量拷贝），完美合并 HBM 写事务。
3. **K/V 融合单次启动**：同一 `warp_id` 只读取一次 `indices[warp_id]`，连续拷贝 `k` 和 `v`，核函数启动开销减半，并支持步长非连续输入（`kv_input_stride` 允许直接读取 `qkv.split` 后的非连续视图，无需先 `.contiguous()`！）。
4. **Hopper PDL（Programmatic Dependent Launch）与对比 Triton / 生产 SGLang**：
   - 在 SM90+ 架构上，PDL 允许当前 kernel 在末尾数据刷出前提前触发下一个依赖 kernel（如 FlashAttention），掩盖 launch 延迟。
   - **对比 Triton 实现**：若用 Triton 编写等价的 `store_kv_kernel`，思路完全一致——每个 Program（`tl.program_id(0)`）处理 1 个 token，加载 `pos = tl.load(out_loc_ptr + pid)`，用 `offs = tl.arange(0, BLOCK_SIZE)` 一次性向量化 `tl.load / tl.store` 完成 K、V 搬运；但 JIT CUDA 核在极小 batch（如 Decode $N=1\sim 8$）下启动延迟和寄存器控制更极致。
   - **生产级 SGLang**：在 `MHATokenToKVPool.set_kv_buffer` 中提供 Triton `copy_kv_cache` 与 `sgl_kernel` CUDA 后端，同时额外支持 **FP8 E4M3 在线量化写入**与 DeepSeek **MLA 单潜变量压缩缓存（`MLATokenToKVPool`）**。

### 6.2 一个请求的完整 KV 读写与回收生命周期

把 Scheduler、CacheManager 与 FlashAttentionBackend 串成闭环，一个请求 `Req`（`core.py`）通过三个游标维护自己的 KV 进度：
- **`cached_len`**：$[0, \text{cached\_len})$ 已有有效 K/V，直接读缓存；
- **`device_len`**：本轮前向覆盖的总逻辑长度；
- **`extend_len = device_len - cached_len`**：本轮真正需要计算并写入 K/V 的新增 token 数；
- **`complete_one()`**：本轮前向完成后执行 `cached_len = device_len; device_len += 1`，将刚算完的区间划入已缓存区，并为下一轮 Decode 预留 1 个槽位。

整条请求链路严格遵循 4 个阶段：

1. **阶段 A · Prefill 前缀匹配与锁定（`scheduler/cache.py` & `scheduler/prefill.py`）**
   `CacheManager.match_req` 仅匹配 `req.input_ids[: input_len - 1]`——**刻意留出最后一个 prompt token 不跳过**，因为模型必须计算末尾位置的 logits 以采样第 1 个输出 token。命中前缀后立刻调用 `cache_manager.lock(handle)` 防止被其他请求驱逐，并将命中物理 slot 写入 `page_table[table_idx][:cached_len]`。

2. **阶段 B · 按页分配与生成 `batch.out_loc`（`scheduler/scheduler.py` & `scheduler/cache.py`）**
   进入 `_prepare_batch` 时，先由 `allocate_paged` 检查 `[cached_len, device_len)` 跨越了哪些新页（`div_ceil(cached_len, page_size)` 到 `div_ceil(device_len, page_size)`），从 `free_slots` 取出空闲页起始 slot，经 `_page_to_token` 展开为逐 token slot 写入 `page_table`。随后生成本轮逻辑位置 `batch.positions` 和二维索引 `input_mapping = (table_idx, pos)`，一次查表得到 `batch.out_loc = page_table[input_mapping]`（长度严格等于 $\sum \text{extend\_len}$）。

3. **阶段 C · Attention 先写后读与页号适配（`attention/fa.py`）**
   ```python
   # python/minisgl/attention/fa.py: FlashAttentionBackend.forward
   def forward(self, q, k, v, layer_id, batch) -> torch.Tensor:
       metadata = batch.attn_metadata
       self.kvcache.store_kv(k, v, batch.out_loc, layer_id)   # ① 必须先写入本轮新 K/V
       return _fa_sgl_impl(                                   # ② 再统一读取 [0, device_len) 上下文
           q=q,
           k_cache=self.kvcache.k_cache(layer_id),
           v_cache=self.kvcache.v_cache(layer_id),
           page_table=metadata.page_table,                    # 已由 token slot 切片并 floor 除以 page_size 转为页号
           cache_seqlens=metadata.cache_seqlens,
           ...
       )
   ```
   **顺序绝不可颠倒**：只有先将本轮 $k, v$ 写入当前层缓存，随后的 `flash_attn_with_kvcache` 才能在因果掩码约束下同时看到历史缓存与本轮新增 token（包括当前 token 自己）。

4. **阶段 D · 复用登记与尾部槽位回收（`scheduler/cache.py: cache_req`）**
   Prefill 阶段结束或请求终止时，`cache_req(req, finished=...)` 将 $[0, \text{cached\_len})$ 提交给 `prefix_cache.insert_prefix` 并分三类处置物理页：
   - **原命中前缀 $[0, \text{old\_cached\_len})$**：释放 `old_handle` 锁；
   - **并发重复区间 $[\text{old\_cached\_len}, \text{cached\_len})$**：本请求运行期间已被其他请求抢先登记的重复物理页，立即回收至 `free_slots` 防止显存泄漏；
   - **新登记前缀 vs 不可登记尾部**：新登记部分保留在 KV 池供后续请求复用；若 `finished=True`，将末尾无法对齐或未登记的 `[new_handle.cached_len :]` 归还 `free_slots`（**无需清零显存**，下次分配直接覆写）。

{% details 点击展开完整源码走读：Scheduler._prepare_batch 与 CacheManager.cache_req %}

```python
# python/minisgl/scheduler/scheduler.py（节选）
def _prepare_batch(self, batch: Batch) -> ForwardInput:
    self.engine.graph_runner.pad_batch(batch)
    self.cache_manager.allocate_paged(batch.reqs)      # 1. 先补齐 page_table
    batch.positions = _make_positions(batch, self.device)
    input_mapping = _make_input_tuple(batch, self.device)
    batch.out_loc = self.engine.page_table[input_mapping]  # 2. 再提取本轮每 token 的写入 slot
    self.engine.attn_backend.prepare_metadata(batch)   # 3. 为 FA/FI 转换页号与 cu_seqlens
    ...

# python/minisgl/scheduler/cache.py（节选）
def cache_req(self, req: Req, *, finished: bool) -> None:
    insert_ids = req.input_ids[: req.cached_len]
    page_indices = self.page_table[req.table_idx, : req.cached_len]
    old_handle = req.cache_handle
    cached_len, new_handle = self.prefix_cache.insert_prefix(insert_ids, page_indices)
    self.unlock(old_handle)
    # 归还“运行期间被并发请求提前缓存”的重复物理槽位，防止内存泄漏
    self._free(page_indices[old_handle.cached_len : cached_len])
    if finished:
        self._free(page_indices[new_handle.cached_len :])
    else:
        req.cache_handle = new_handle
        self.lock(new_handle)
```

注意 `CacheManager._free` 仅将每个空闲页的起始 token slot（`indices[::self.page_size]`）拼接回 `self.free_slots`，并支持 `lazy_free_region()` 上下文管理器批量合并 `torch.cat`，减少高频小张量拼接带来的 GPU 同步开销。

{% enddetails %}

---

## <span class="step-badge">07</span> 本章核心法则与自测题

<p markdown=1 class="takeaway"><strong>工程法则：</strong>单步前向的核心优化是<strong>消零（Ragged Packing）、算子融合（RMSNormFused / silu_and_mul / QKV Merged）与裁剪冗余投影（LM Head 末位切片）</strong>；KV Cache 的核心架构是<strong>物理存储（6D MHAKVCache）、逻辑映射（page_table / out_loc）、高速写核（Warp 级 128-bit store_cache）与复用策略（Naive / Radix）四层解耦</strong>。</p>

{% details 点击展开本章综合自测题与参考解析（共 8 题） %}

**1. 为什么 `mini-sglang` 在 Prefill 阶段的 `ParallelLMHead` 不必对每个输入位置都做词表投影？**
- 推理时只有每条请求的最后一个 token 位置用于预测下一个新 token。`ParallelLMHead.forward` 通过 `batch.attn_metadata.get_last_indices(bs)`（即 `cu_seqlens_q[1:1+bs] - 1`）先将 `[N, C]` 切片为 `[bs, C]`，再与 `[V, C]` 做矩阵乘，跳过其余 $N - \text{bs}$ 个无效位置的巨额词表投影。

**2. `Qwen3DecoderLayer.forward` 中没有显式残差加法，它在哪里完成？**
- 融合在 `RMSNormFused.forward` 中。第 0 层 `input_layernorm` 保存初始 `residual`；之后每次 `post_attention_layernorm` 与下一层 `input_layernorm` 都调用 FlashInfer `fused_add_rmsnorm` 原地将上一子层输出加回 `residual` 并归一化；最后一层 MLP 的残差由 `Qwen3Model` 末尾的 `self.norm` 收口完成。

**3. 在规则布局验证表中（$B=1, T=3, C=32, H_q=4, H_{kv}=2, D=8, V=64$），若将 $H_{kv}$ 从 2 改为 1（MQA），哪些张量形状会变化？**
- 原始 `K`、`V` 从 `[1, 2, 3, 8]` 变为 `[1, 1, 3, 8]`，KV Cache 显存直接减半；`Q`（`[1, 4, 3, 8]`）、Attention 分数矩阵（`[1, 4, 3, 3]`）、隐藏状态及 logits 形状均不变。

**4. Logits 和概率分布有何本质区别？`Temperature`、`Top-k`、`Top-p` 在 `Sampler` 中的执行顺序是什么？**
- Logits 是未归一化实数打分（可负、和不为 1）；经 Softmax 后才是概率分布。在 `engine/sample.py` 中，先由 `sampling.softmax(logits.float(), temperatures)` 完成温度缩放与概率归一化，再按需依次应用 Top-k / Top-p 截断并重归一化采样；若整批均为贪心请求，直接走 `torch.argmax(logits, dim=-1)` 快速路径。

**5. "KV Cache 将复杂度从 $O(n^2)$ 降到 $O(n)$"精准指哪部分计算？为什么累计注意力仍是 $O(n^2)$？**
- 精准指生成 $n$ 个 token 时的**累计 K/V 投影（及线性层/MLP）从 $\sum_{t=1}^n T_t = O(n^2)$ 降为 $\sum_{t=1}^n 1 = O(n)$**，同时**单步注意力从 $O(T^2)$ 降为 $O(T)$**。由于稠密注意力中第 $t$ 步的 $q_t$ 仍须与全部 $T_t = p+t$ 个历史 Key 计算点积，累计 $n$ 步的注意力计算量仍为 $\sum_{t=1}^n (p+t) = O(n^2)$。

**6. `MHAKVCache._kv_buffer` 的第 0、1、2、3 维分别表示什么？为什么读写时必须传入 `layer_id`？**
- 依次表示 `K/V (2)`、`num_layers`、`num_pages`、`page_size`。因为不同 Transformer 层的 $W_K^{(l)}, W_V^{(l)}$ 参数不同，各层 K/V 处于不同表示空间，必须按 `layer_id` 定位该层专属的物理切片，不可跨层混用。

**7. 若 `page_size=4`，`free_slots` 中存在值 `8`，它代表第几页？`_page_to_token` 会将其展开为什么？**
- `free_slots` 存的是页起始 token slot，因此 `8` 代表第 `8 // 4 = 2` 号物理页（0-indexed）。`_page_to_token` 加上偏移 `[0, 1, 2, 3]` 后展开为 token slot `[8, 9, 10, 11]`。

**8. 为什么 Scheduler 必须先调用 `allocate_paged`，再用 `page_table[input_mapping]` 生成 `batch.out_loc`？如果顺序颠倒会发生什么？**
- `page_table` 初始化为全 0（或残留旧值）。只有先执行 `allocate_paged` 将新分配的物理 slot 写入 `[cached_len, device_len)` 对应的页表项，`page_table[input_mapping]` 才能读出有效目标地址。若顺序颠倒，`out_loc` 将读到 `0` 或已释放的脏 slot，`store_kv` 写核会直接把新 K/V 写到物理 slot 0 覆盖其他活跃请求的缓存，导致严重的输出乱码。

{% enddetails %}
