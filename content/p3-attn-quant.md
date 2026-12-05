---
title: "注意力后端（FlashInfer / FA3 / TRT-LLM）与低精度量化推理"
---

前序章节已经完成了单机推理引擎的调度框架、Paged KV Cache 与 RadixAttention 前缀复用。进入生产级 SGLang 后，决定单卡吞吐上限与首字延迟的两个底层支柱浮出水面：**Attention 后端（算子调度与硬件流水线）**与**低精度量化（降低访存带宽与扩容 KV Cache）**。本章结合 `mini-sglang` 真实后端源码与生产级 SGLang 基准数据，系统拆解这两个核心子系统。

<div class="guide-hero-grid">
<div markdown=1 class="guide-card accent-blue">

### 01 · 注意力后端抽象层
区分 Attention 机制、Kernel 与 Backend 三层边界；拆解 Prefill/Decode Query 形状差异与 `BaseAttnBackend` / `HybridBackend` 接口设计。

</div>
<div markdown=1 class="guide-card accent-green">

### 02 · IO-Aware 与 Split-KV
从 HBM 带宽墙推导 FlashAttention 分块与 Online Softmax 数学递推；剖析长上下文 Decode 下 Split-KV（FlashDecoding）的并行化与合并公式。

</div>
<div markdown=1 class="guide-card accent-amber">

### 03 · 主流后端与源码对比
对比 FlashInfer、FA2/3/4、Triton、TRT-LLM 与 FlashMLA 的实现层次；精读 `minisgl/attention/{base,fa,fi,trtllm}.py` 中的页表索引与 CUDA Graph 机制。

</div>
<div markdown=1 class="guide-card accent-red">

### 04 · 量化与精度防线
系统梳理 W8A8（FP8/INT8）、W4A16（AWQ/GPTQ + Marlin）、NVFP4 与 FP8 KV Cache；结合 Roofline 模型、离群值效应与 AIME/GPQA 实测建立精度验收标准。

</div>
</div>

---

## <span class="step-badge">01</span> Attention 后端抽象：从数学公式到 GPU 执行

标准 Causal Attention 的数学定义十分简洁：

$$
O = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_h}} + M\right)V
$$

其中 $Q$ 为当前步需要计算的 Query 张量，$K, V$ 包含可见历史的 Key 与 Value，$d_h$ 为单头维度，$M$ 为因果掩码（Causal Mask）或滑动窗口等约束。但在 GPU 工程实现中，数学公式并未规定显存搬运路径、线程块划分方式以及非连续 KV 页表的寻址规则。

### 1.1 区分三层核心概念

在推理引擎设计与调优中，必须严格区分以下三个层次：

| 概念 | 回答的核心问题 | 典型代表 |
|---|---|---|
| **Attention 机制（Mechanism）** | 模型采用何种数学注意力结构与 KV 压缩方式？ | MHA、GQA、MQA、MLA（Multi-head Latent Attention） |
| **Attention Kernel** | 一段具体的 GPU 程序如何执行分块矩阵乘、Softmax 与 KV 读取？ | FlashAttention 分块内核、Split-KV 解码内核、Pallas/Triton 融合内核 |
| **Attention Backend** | 推理引擎如何组织批次元数据、读写 Paged KV，并分派最优 Kernel？ | SGLang 的 `FlashInferAttnBackend`、`FlashAttentionBackend`、`TritonAttnBackend`、`FlashMLABackend` |

**Backend 是模型前向执行与底层 GPU Kernel 之间的适配层。** 对于固定的模型权重与架构，切换兼容的 Attention Backend 仅改变硬件执行路径，不会改变模型本身的注意力结构与参数语义；但由于不同 Kernel 的归约顺序（Reduction Order）或累加精度存在细微浮点差异，切换后端后仍需做数值对齐验证。

### 1.2 Backend 的三大工程职责

当 Transformer 层的 QKV 线性投影完成并施加 RoPE 之后，Attention Backend 接管剩余全部注意力计算，职责可拆解为三项：

1. **构建批次元数据（Metadata Preparation）**：同一 Batch 内各请求的历史长度与新增 Token 数各不相同（例如三个请求历史长度分别为 128、1024、4096）。Backend 需构造前缀和索引（`cu_seqlens_q`、`cu_seqlens_k`）、实际有效序列长度（`cache_seqlens`）以及页表映射（`page_table` / `paged_kv_indices`），供 Kernel 准确隔离不同请求的边界。
2. **Paged KV Cache 读写协调**：显存池分配器只负责分配物理槽位（`out_loc`）并维护全局页表；Backend 负责在执行注意力前将本轮新计算的 $K, V$ 写入指定槽位（`kvcache.store_kv`），并引导 Kernel 按页表间接读取分散在 HBM 各物理页中的历史 KV，避免数据搬移拼接。
3. **分阶段 Kernel 调度与 CUDA Graph 兼容**：Prefill（或 Chunked Extend）与 Decode 的访存/计算比截然不同，Backend 需要将请求路由至对应执行路径（甚至通过混合后端为 P/D 分别绑定不同实现），并在 Decode 阶段维护固定地址的元数据缓冲以支持 CUDA Graph 录制与回放。

![图 1. Attention backend 连接模型计算、请求元数据与 GPU kernel](assets/images/part3/1-1-Attention后端的职责.png)

在生产级 SGLang 的 `AttentionBackend` 接口（`sglang/srt/layers/attention/base_attn_backend.py`）中，上述职责对应 `init_forward_metadata`、`forward_extend` 和 `forward_decode`；而在教学精简版 `mini-sglang`（`minisgl/attention/base.py`）中，这一抽象收敛为清晰的 5 个核心方法：

```python
# upstream-minisgl/python/minisgl/attention/base.py
class BaseAttnBackend(ABC):
    @abstractmethod
    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int, batch: Batch
    ) -> torch.Tensor: ...

    @abstractmethod
    def prepare_metadata(self, batch: Batch) -> None: ...

    @abstractmethod
    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None: ...

    @abstractmethod
    def prepare_for_capture(self, batch: Batch) -> None: ...

    @abstractmethod
    def prepare_for_replay(self, batch: Batch) -> None: ...
```

### 1.3 为什么必须存在多种后端：三维排列组合问题

单一 Kernel 无法在所有负载下都逼近硬件 Roofline，根源在于推理服务面对的是 **“阶段形状 × 模型结构 × GPU 架构”** 的三维正交空间：

1. **Prefill 与 Decode 的 Query 形状差异**：

| 阶段 | 单请求本轮 Query 数量 $L_q$ | 常见 Roofline 瓶颈 | Attention Kernel 优化重心 |
|---|---|---|---|
| **Prefill / Extend** | 通常较大（或受 Chunked Prefill 限制） | **Compute-Bound（计算受限）** | 提高片上 SRAM 数据复用，利用 Tensor Core 异步流水线，避免 $O(L^2)$ 中间矩阵落盘 HBM |
| **Decode** | 普通自回归生成恒为 $1$ | **Memory-Bound（带宽受限）** | 最大化历史 KV 的 HBM 读取带宽利用率；通过 Split-KV 切分序列提升 SM 占用率；降低小任务启动开销 |

![图 2. Prefill 通常有多行 Query；普通 Decode 每个请求通常只有一行，但仍要读取可见历史](assets/images/part3/1-2-Prefill与Decode的Query形状.png)

2. **模型注意力结构与特性差异**：MHA 为每个头维护独立 KV；GQA 将 $g = H_q / H_{kv}$ 个 Query 头映射到同一组 KV 头（改变算术强度，允许 Decode 阶段将多个 Query 头打包送入 Tensor Core）；MLA 则仅缓存低维压缩 Latent 向量与位置编码 Key，彻底改变 KV 张量布局与矩阵吸收（Matrix Absorption）路径。此外，Sliding Window、Logit Softcap（如 Gemma2）、投机解码验证树 Mask 以及 FP8 KV Cache 均要求后端提供显式支持。
3. **GPU 硬件架构代际演进**：Ampere（SM80）依赖 `cp.async` 与 `mma.sync`（对应 FlashAttention-2）；Hopper（SM90）引入硬件级异步张量拷贝 **TMA（Tensor Memory Accelerator）** 与 Warp Group 级异步矩阵乘 **WGMMA**（对应 FlashAttention-3 / FlashMLA）；Blackwell（SM100）进一步升级至 **UMMA（tcgen05）** 与原生 FP4 Tensor Core（对应 FA4 与 TRT-LLM Blackwell 内核）。

<p markdown=1 class="takeaway"><strong>工程法则：</strong>选型后端的第一原则是<strong>功能与硬件兼容性矩阵优先于基准吞吐</strong>。必须先确认目标模型结构（MHA/GQA/MLA）、头维度 $d_h$、KV 数据类型以及特殊特性（Sliding Window / Speculative Mask）均受支持，再在目标负载下实测对比。</p>

---

## <span class="step-badge">02</span> IO-Aware 分块融合与 Split-KV（FlashDecoding）

所有现代高性能 Attention 后端都建立在两大核心算法基石之上：**FlashAttention（解决 Prefill 中间矩阵 HBM 读写瓶颈）**与 **Split-KV / FlashDecoding（解决长上下文 Decode 并行度不足瓶颈）**。

### 2.1 朴素 Attention 的 HBM 带宽墙

朴素实现严格按三步落盘执行：① 计算注意力得分矩阵 $S = QK^\top / \sqrt{d_h} \in \mathbb{R}^{n \times n}$ 并写回 HBM；② 从 HBM 读回 $S$ 计算 $P = \text{softmax}(S + M)$ 再写回 HBM；③ 从 HBM 读回 $P$ 与 $V$ 计算 $O = PV$。

![图 3a. 朴素实现保存并读回完整得分表 S 和权重表 P，32k 序列单层单头中间矩阵搬运达 8 GiB](assets/images/part3/1-5-1-朴素Attention矩阵计算.png)

以序列长度 $n = 32{,}768$（32k）、FP16/BF16（2 Bytes/elem）估算**单层单头**的中间矩阵开销：
- $S$ 矩阵元素数：$32{,}768^2 = 1{,}073{,}741{,}824 \approx 1.07 \times 10^9$，单份体积恰为 **2 GiB**；
- 写出 $S$（2 GiB）+ 读回 $S$（2 GiB）+ 写出 $P$（2 GiB）+ 读回 $P$（2 GiB）= **8 GiB** 纯中间态 HBM 搬运量。

相比之下，输入 $Q, K, V$ 与输出 $O$ 合计仅 $4 \times 32{,}768 \times 128 \times 2\ \text{Bytes} = 32\ \text{MiB}$。朴素实现的 HBM 访存量被中间矩阵放大了 **256 倍**，计算单元绝大部分时间都在等待显存往返。

### 2.2 FlashAttention：SRAM 分块与 Online Softmax 精确递推

FlashAttention（Dao et al., 2022）通过两项关键技术将 HBM 访问复杂度从 $O(n^2)$ 降至 $O(n^2 d_h / M_{\text{SRAM}})$，彻底消除 $S, P$ 落盘：

1. **分块计算（Tiling）**：将 $Q$ 按行切分为块大小 $B_r$，$K, V$ 按行切分为块大小 $B_c$，确保单个分块的 $Q_i, K_j, V_j$ 及局部得分块 $S_{ij} \in \mathbb{R}^{B_r \times B_c}$ 完全驻留在 GPU SM 的片上高速 SRAM（Shared Memory + Registers）中完成矩阵乘与累加。

![图 3b. 分块计算：固定 Q3、Q4 两行，依次加载 KV 分块 A、B 至片上 SRAM 完成得分与累加](assets/images/part3/1-5-2-Attention分块计算.png)

2. **边算边归一化（Online Softmax）**：标准 Softmax 需要整行全部得分才能求得全局最大值与分母和。Online Softmax 在遍历每个 KV 块时动态维护当前行最大值 $m$ 与归一化分母 $\ell$，并在新块到来时对历史累积输出执行精确重缩放。

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · Online Softmax 数值稳定递推</p>

固定单个 Query 分块 $Q_i$，设遍历至第 $j-1$ 个 KV 块后，已维护片上统计量：历史行最大值 $m^{(j-1)}$、历史归一化分母 $\ell^{(j-1)}$ 与未最终归一化（或已归一化）的累积输出 $O^{(j-1)}$。当载入第 $j$ 个 KV 块 $(K_j, V_j)$ 时：

1. 计算当前分块得分与局部行最大值：
$$
S_{ij} = \frac{Q_i K_j^\top}{\sqrt{d_h}}, \qquad \tilde{m}_{ij} = \text{rowmax}(S_{ij}), \qquad \tilde{P}_{ij} = \exp(S_{ij} - \tilde{m}_{ij})
$$

2. 更新全局行最大值与全局归一化分母：
$$
m^{(j)} = \max\left(m^{(j-1)}, \tilde{m}_{ij}\right)
$$
$$
\ell^{(j)} = e^{m^{(j-1)} - m^{(j)}} \ell^{(j-1)} + e^{\tilde{m}_{ij} - m^{(j)}} \text{rowsum}(\tilde{P}_{ij})
$$

3. 按最新全局最大值对历史输出重缩放并累加新块贡献（以未除 $\ell$ 的分子形式 $\tilde{O}^{(j)} = \ell^{(j)} O^{(j)}$ 表示最为简洁，这也是 FlashAttention-2 的优化形式）：
$$
\tilde{O}^{(j)} = e^{m^{(j-1)} - m^{(j)}} \tilde{O}^{(j-1)} + e^{\tilde{m}_{ij} - m^{(j)}} \tilde{P}_{ij} V_j
$$

遍历完所有 $T_c$ 个 KV 块后，仅在写出 HBM 前执行**一次**最终除法：
$$
O_i = \frac{\tilde{O}^{(T_c)}}{\ell^{(T_c)}}
$$

**数值验证（对应图 3c 的 $Q_4$ 示例）**：设 $V = [10, 20, 30, 40]^\top$，块 A 未归一化指数权重为 $[1, 1]$，块 B 为 $[2, 2]$（为简化演示取 $m=0$）。
- 处理完块 A：$\ell^{(1)} = 1 + 1 = 2$，$\tilde{O}^{(1)} = 1\times 10 + 1\times 20 = 30$，此时局部均值 $O^{(1)} = 30 / 2 = 15$。
- 合并块 B：$\ell^{(2)} = 2 + (2 + 2) = 6$，$\tilde{O}^{(2)} = 30 + (2\times 30 + 2\times 40) = 170$，最终输出 $O^{(2)} = 170 / 6 \approx 28.33$（等价于旧块权重占 $2/6 = 1/3$，新块占 $4/6 = 2/3$，即 $\frac{1}{3}\times 15 + \frac{2}{3}\times 35 = 28.33$），与朴素全矩阵计算数学上完全等价。

</div>

![图 3c. Online Softmax 边算边归一化：块 A 与块 B 合并得到约 28.33，与朴素计算严格等价](assets/images/part3/1-5-3-Attention边算边归一化.png)

需要注意：**FlashAttention 是 Exact Attention（精确注意力）**，并未改变完整 Prefill 的计算量——其 FLOPs 仍随序列长度呈 $O(n^2 d_h)$ 二次增长；它消除的是 $O(n^2)$ 规模的中间矩阵显存占用与 HBM 往返通信。

### 2.3 长上下文 Decode 并行度瓶颈与 Split-KV（FlashDecoding）

在标准 FlashAttention 中，外层并行维度为 `batch_size × num_qo_heads`（按 Query 块划分 Thread Block）。对于 Prefill，每个请求有大量 Query 块，很容易铺满全部 GPU SM；但进入 Decode 阶段后，每个请求仅剩 **1 行 Query**（$L_q = 1$）。

假设在 H100（132 个 SM）上运行 Qwen3-8B（TP=1，32 个 Query 头，GQA 分组 $32/8=4$），若当前只有 $B = 2$ 个长上下文（例如 64k）并发请求：
- 若按 $(B, H_{kv})$ 启动线程块，总并行任务数仅 $2 \times 8 = 16$，超过 **87% 的 SM 处于完全空闲状态**，实际可榨取的 HBM 带宽远低于硬件峰值；
- 即便按 $(B, H_q)$ 展开，总任务数也仅 $64 < 132$，仍无法跑满全卡带宽，同时还会重复读取 4 次相同 KV。

**Split-KV（又称 FlashDecoding）**通过引入第三个并行维度——沿历史 KV 序列长度切分为 $S$ 段（Splits）——彻底打破小 Batch 长上下文的 SM 闲置瓶颈：

![图 4. Split-KV 将长历史 KV 切分为多段并行计算局部注意力，再结合 LSE 归一化统计量合并](assets/images/part3/1-3-SplitKV分段计算与合并.png)

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · Split-KV 两阶段归约（FlashDecoding Combine）</p>

将长度为 $L_{kv}$ 的历史 KV 均匀切分为 $S$ 个分段（Chunk），每个 Thread Block 独立负责一个分段 $s \in \{1, \dots, S\}$：

- **Stage 1（Parallel Partial Attention）**：第 $s$ 个线程块在片上执行分块 Online Softmax，向临时 Workspace 写回局部归一化输出 $O_s \in \mathbb{R}^{d_h}$ 及该段的 LogSumExp 标量统计量：
$$
\text{LSE}_s = m_s + \ln \ell_s = \ln \sum_{t \in \text{chunk}_s} \exp\left(\frac{q k_t^\top}{\sqrt{d_h}}\right)
$$

- **Stage 2（Reduction / Combine Kernel）**：读取全部 $S$ 个分段的 $(O_s, \text{LSE}_s)$，计算全局最大值 $m_{\text{global}} = \max_s \text{LSE}_s$ 与全局归约权重：
$$
w_s = \frac{\exp(\text{LSE}_s - m_{\text{global}})}{\sum_{u=1}^{S} \exp(\text{LSE}_u - m_{\text{global}})}, \qquad O = \sum_{s=1}^{S} w_s O_s
$$

</div>

**Split-KV 的工程权衡**：拆分段数 $S$ 并非越大越好。每增加一段，Workspace 写回与 Stage 2 Reduction Kernel 的访存及启动开销就会上升。当上下文较短（如 $L_{kv} < 1024$）或 Batch 足够大（$B \times H_{kv} \ge \text{SM 数量}$）时，硬件并行度本已饱和，继续开启 Split-KV 反而会拉高延迟。因此，生产级后端（如 FlashInfer 的 Plan 阶段与 FA3 的 `num_splits` 启发式策略）会根据当前批次的实际 $(B, L_{kv}, \text{SM count})$ 动态决定每个请求是否拆分及拆分粒度。

---

## <span class="step-badge">03</span> 主流 Attention 后端深度剖析与 mini-sglang 源码拆解

图 5 展示了 SGLang 中四种核心后端从模型层调用到 GPU 执行的完整层次差异：FlashInfer 属于面向推理服务的 Kernel 库，Triton 属于 DSL 与 GPU 编译器，FA3 与 FlashMLA 则聚焦特定硬件架构与特定注意力结构的极致算子实现。

![图 5. 从模型调用到 GPU 执行的四条主要后端路径（Triton 路径包含即时编译节点）](assets/images/part3/1-4-四种后端的实现层次.png)

### 3.1 FlashInfer：面向推理服务的 Paged KV 与 Plan-Run 分离

推理服务的核心挑战不仅是单个长序列的 Attention 加速，更是**高异构度变长批次（Ragged Batch）的负载均衡**：同一批 Decode 中，请求 A 历史长度为 128，请求 B 为 8,192（相差 64 倍），且两者的 KV Cache 均以非连续物理页分散存储在 HBM 池中。

FlashInfer 将一次前向传播拆解为 **索引组织 → Plan → 逐层 Run** 三步：

1. **Ragged CSR 分页索引**：以 `indptr`（每条请求占用的页数前缀和）与 `indices`（展平后的 1D 物理页号序列）构成类似稀疏矩阵 CSR 格式的地址清单，Kernel 直接按址访存，零拷贝读取分散物理页。
2. **Plan 阶段（计算任务编排）**：在 CPU 侧根据批次中各请求的 KV 长度执行负载均衡规划（决定对长请求施加多少段 Split-KV、将哪些短请求打包给同一 CTA），并将调度表写入 Workspace。
3. **Run 阶段（跨层复用 Plan）**：对于标准的 Transformer 架构，所有 $L$ 层（例如 36 层或 80 层）共享完全相同的序列长度与页表拓扑。因此每轮前向只需执行 **1 次 Plan**，即可被全部 $L$ 层的 `wrapper.run()` 复用，显著摊薄了调度开销；仅当下一迭代步长度变化或请求进出时，再重新 Plan。

![图 6. FlashInfer 先准备本轮兼容所有层的 Plan，再逐层传入各自的 Q 与 KV Cache 执行 Run](assets/images/part3/1-6-FlashInfer的Plan与Run.png)

**`mini-sglang` 真实源码细节（`minisgl/attention/fi.py`）**：
- **Workspace 共享与复用**：`FlashInferBackend` 申请一块 128 MiB 的 `float_workspace_buffer` 供 `prefill_wrapper` 与 `decode_wrappers` 共享，并显式令两者复用同一块 `_int_workspace_buffer`，避免高并发下的重复显存占位。
- **GQA Tensor Core 自动判定**：`use_tensor_cores` 属性检查 `GQA = num_qo_heads // num_kv_heads`，当分组比 $\ge 4$ 时自动开启 Tensor Core 加速 Decode（将共享同一 KV 头的多个 Query 头拼成小矩阵送入 Tensor Core MMA 单元，突破 SIMT 向量单元吞吐上限）。
- **Host Staging Buffer 异步安全同步**：由于 FlashInfer 的 `plan(..., non_blocking=True)` 会复用内部 Pinned Host 缓冲并发起异步 H2D 拷贝，`_initialize_metadata_once()` 在调用新一次 `plan` 之前必须执行 `self.last_event.synchronize()`，并在结束后 `self.last_event.record()`，防止 CPU 过快覆写尚未拷贝完成的元数据。
- **单页语义展平**：`mini-sglang` 的 `FlashInferBackend` 当前采用 `page_size = 1`，在 `forward()` 中通过 `cache.view(-1, 1, num_kv_heads, head_dim)` 将物理 KV 池零拷贝视图化为 4D NHD 分页布局，并通过 `torch.cat([page_table[req.table_idx, :req.device_len] for req in reqs])` 组装 1D `indices`。

### 3.2 FlashAttention-2 / 3 / 4：从 Warp 切分到 Hopper 异步流水线

FlashAttention 系列围绕 NVIDIA 硬件架构迭代持续演进：
- **FlashAttention-2（Ampere SM80）**：重构内外层循环并优化 Warp 间切分策略（切分 $Q$ 而非 $K/V$，消除 Warp 间 Shared Memory 归约同步），将非矩阵乘开销压至最低。
- **FlashAttention-3（Hopper SM90）**：深度挖掘 Hopper 架构的两项原生异步硬件特性——**TMA（异步全局-共享内存张量传输）**与 **WGMMA（Warp Group 异步矩阵乘累加）**，引入 **Warp Specialization（Producer-Consumer 分工）**：一部分 Warp 专职通过 TMA 预取下一块 $K, V$，另一部分 Warp 专职执行当前块的 WGMMA 与 Softmax，通过多阶段 Ping-Pong 流水线完全掩盖数据搬运与 Softmax 指数计算延迟；同时原生支持 FP8 块级非相干处理（Block Quantization + Incoherent Processing）以压制 FP8 量化误差。
- **FlashAttention-4（Blackwell SM100）**：面向 Blackwell 架构升级 UMMA 指令与更高带宽片上存储。

![图 7. FA3 通过 TMA 与 WGMMA 异步流水线交叠数据搬运与计算，大幅压缩等待气泡](assets/images/part3/1-7-FA3搬运与计算流水线.png)

**`mini-sglang` 真实源码细节（`minisgl/attention/fa.py`）**：
- **架构自适应版本选择**：初始化时直接依据 `self.version = 4 if is_sm100_supported() else 3` 动态切换 FA3（Hopper）与 FA4（Blackwell），并底层调用 `sgl_kernel.flash_attn.flash_attn_with_kvcache`。
- **多 Token Page 映射**：`mini-sglang` 全局页表按 `page_size=1`（逐 Token 槽位）维护，而 FA3/FA4 支持更大页（如 `page_size=16/64`）以减少页表体积。`prepare_metadata` 中通过步长切片与整除完成高效换算：
  ```python
  new_page_table = torch.stack(
      [page_table[req.table_idx, : max_seqlen_k : self.page_size] for req in reqs]
  )
  if self.page_size > 1:
      new_page_table.div_(self.page_size, rounding_mode="floor")
  ```
- **统一入口**：`_fa_sgl_impl` 通过同一 `flash_attn_with_kvcache` 入口同时处理 Prefill/Extend（`max_seqlen_q > 1`）与 Decode（`max_seqlen_q == 1`），并透传 `num_splits`、`pack_gqa`、`window_size`、`softcap` 等高级控制参数。

### 3.3 Triton 与 TRT-LLM：编译器敏捷性 vs 原生硬件极致调优

<div class="compare-grid">
<div markdown=1 class="compare-card">

#### Triton 后端（`TritonAttnBackend`）
- **核心定位**：以类 Python 语法编写分块加载、融合 Softmax 与 Split-KV 归约，由 Triton 编译器自动完成共享内存分配、指令调度与 PTX 生成。
- **核心优势**：代码可读性极高、易于快速魔改（适配新型 Mask、稀疏模式、非标准 $d_h$ 或 AMD/昇腾等跨硬件平台）。
- **工程取舍**：极致性能受限于编译器自动调优边界（难以完全复现手工排布的 Hopper Warp Specialization）；首次运行存在 JIT 编译开销，性能压测前必须充分预热。

</div>
<div markdown=1 class="compare-card">

#### TRT-LLM 后端（`TensorRTLLMBackend`）
- **核心定位**：通过 `flashinfer.prefill.trtllm_batch_context_with_kv_cache` 与 `flashinfer.decode.trtllm_batch_decode_with_kv_cache` 调用 NVIDIA TensorRT-LLM 高度手调的原生 CUDA Kernel（源码见 `minisgl/attention/trtllm.py`）。
- **核心优势**：在 Hopper/Blackwell 上对 GQA、FP8 KV Cache、长上下文 Decode 具有极高硬件利用率，同时支持与 FA3 一致的 2D `block_tables`（`page_table`）元数据格式。
- **工程取舍**：强绑定 NVIDIA 最新架构、驱动与依赖版本；需要预分配 128 MiB `workspace_buffer`（与 FlashInfer 类似）。

</div>
</div>

### 3.4 FlashMLA：围绕 DeepSeek MLA 缓存布局的专用后端

对于 DeepSeek-V2/V3/R1 等采用 **MLA（Multi-head Latent Attention）** 的模型，历史缓存不再保存各注意力头展开后的完整 $K, V$，而是保存极低维的共享压缩向量 $c_t^{KV}$（例如 512 维）以及解耦的位置编码向量 $k_t^R$（64 维），缓存体积较标准 MHA 缩减超 90%。

![图 8. MHA 为各头保存完整 K、V；MLA 仅缓存压缩 Latent 向量与位置相关 Key，大幅缩减缓存体积](assets/images/part3/1-8-MHA与MLA缓存结构示意.png)

必须明确分工：**MLA 的显存压缩收益来自模型数学结构，而 FlashMLA 负责在 GPU 上高效执行这种非标准缓存布局的 Decode 计算。** 在 Decode 路径下，FlashMLA 通过矩阵吸收避免把历史 Latent 逐一解压回多头 $K, V$，并结合 Paged KV 与 Split-KV 调度最大化 HBM 带宽利用率。在生产级 SGLang 的 `FlashMLABackend` 中，Decode 走 FlashMLA Kernel，而普通 Prefill/Extend 仍可复用继承的 Prefill 实现——这再次印证：**一个 Backend 内部可以组合多种 Kernel，后端名并不意味着所有阶段都执行同一段代码。**

### 3.5 主流 Attention 后端综合对比

| 后端 | 页表索引范式 | 核心优化思路 | 优势场景 | 主要约束与取舍 |
|---|---|---|---|---|
| **FlashInfer** | 1D Ragged CSR（`indptr` + `indices`） | Plan-Run 分离、变长负载均衡、Split-KV、GQA Tensor Core | 通用推理服务、高并发异构变长 Batch、跨层 Plan 复用 | 存在 CPU Plan 与 Workspace 开销；需注意宿主缓存同步 |
| **FA2 / FA3 / FA4** | 2D Block Table（`[bs, max_pages]`） | SRAM Tiling + Online Softmax + Hopper TMA/WGMMA 异步流水线 | 高吞吐 Prefill、Hopper/Blackwell 原生计算密集路径 | 强依赖 GPU 代际（FA3 需 SM90，FA4 需 SM100）与特定 $d_h$ |
| **TRT-LLM** | 2D Block Table（`[bs, max_pages]`） | NVIDIA 手工极限调优的 Context/Decode CUDA Kernel | Hopper/Blackwell 生产级 GQA/MLA 与 FP8 低精度推理 | 硬件/软件栈绑定最紧，需预留 Workspace 显存 |
| **Triton** | 灵活自定义（通常 2D 页表或槽位表） | 高层块级 DSL + 编译器代码生成 | 快速原型开发、自定义稀疏/树状 Mask、跨芯片移植 | 首次 JIT 编译耗时；极端算力密度下常略逊于手工 SASS/CUTLASS |
| **FlashMLA** | MLA 专用 Paged Latent Table | 围绕 512+64 压缩缓存布局与矩阵吸收优化 Split-KV Decode | DeepSeek 系列 MLA 模型的高并发长上下文 Decode | 仅限 MLA 模型与兼容硬件（Hopper/Blackwell），非 MHA 通用替代 |

{% details 点击展开：mini-sglang 后端源码深度剖析（HybridBackend、页表范式与 CUDA Graph 零重录机制） %}

在 `upstream-minisgl/python/minisgl/attention/` 中，短短数百行代码清晰呈现了生产级推理引擎后端适配的三大关键模式：

**1. 工厂注册表与 P/D 混合后端（`__init__.py` & `base.py`）**
`mini-sglang` 允许通过逗号语法（如 `--attention-backend fa,fi`）为 Prefill 和 Decode 分别指定不同后端，由 `HybridBackend` 按 `batch.is_prefill` 实时分派：

```python
# upstream-minisgl/python/minisgl/attention/base.py
class HybridBackend(BaseAttnBackend):
    def __init__(self, prefill_backend: BaseAttnBackend, decode_backend: BaseAttnBackend) -> None:
        self.prefill_backend = prefill_backend
        self.decode_backend = decode_backend

    def forward(self, q, k, v, layer_id: int, batch: Batch) -> torch.Tensor:
        backend = self.prefill_backend if batch.is_prefill else self.decode_backend
        return backend.forward(q, k, v, layer_id, batch)

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        # CUDA Graph 仅用于静态形状的 Decode 阶段，因此只需代理给 decode_backend
        self.decode_backend.init_capture_graph(max_seq_len, bs_list)
```

**2. 两种 Paged KV 元数据范式对比（`fa.py` / `trtllm.py` vs `fi.py`）**
- **2D 矩形页表（FA & TRT-LLM）**：`page_table` 形状为 `[padded_size, ceil(max_seqlen_k / page_size)]`，每行存放该请求对应的物理页号，配合 `cache_seqlens` 告知每行实际有效长度。构造开销极低，但当 Batch 中仅有一条极长请求时，其余短请求行存在尾部 Padding 占位。
- **1D 展平 Ragged 索引（FlashInfer）**：`indices` 为 1D 张量，直接拼接各请求实际长度的页号（`torch.cat([page_table[req.table_idx, :req.device_len] for req in reqs])`），零尾部 Padding，再由 `cu_seqlens_k_cpu`（即 `indptr`）标定每条请求的起止偏移。

**3. CUDA Graph 录制与回放的静态内存桥接（`utils.py` & 各后端 `prepare_for_*`）**
CUDA Graph 要求每次 Replay 时内核读取的 GPU 指针地址**完全固定**。`mini-sglang` 在 `BaseCaptureData.create()` 中预先分配最大 Batch（`max_bs`）与最大序列长度对应的静态 GPU 缓冲（`seq_lens`、`cu_seqlens_k`、`cu_seqlens_q`、`page_table`）：
- **FA / TRT-LLM 回放路径（`prepare_for_replay`）**：不重新执行规划，只需将新批次的元数据原地 `copy_()` 进固定地址缓冲即可直接触发 `graph.replay()`：
  ```python
  # minisgl/attention/fa.py & trtllm.py
  table_len = metadata.page_table.size(1)
  self.capture.cu_seqlens_k[: bs + 1].copy_(metadata.cu_seqlens_k)
  self.capture.seq_lens[:bs].copy_(metadata.cache_seqlens)
  self.capture.page_table[:bs, :table_len].copy_(metadata.page_table)
  ```
- **FlashInfer 回放路径（`fi.py`）**：由于 FlashInfer 需要在 GPU 图外更新 Plan 调度表，它为每个被录制的 Batch Size 单独实例化一个 `CUDAGraphBatchDecodeWithPagedKVCacheWrapper`（绑定固定 `indptr_buffer` / `indices_buffer` / `last_page_len_buffer`）。每次 Replay 前，调用 `self._initialize_metadata_once(metadata)` 在静态缓冲区内就地重新 `plan()`，随即安全回放已录制的 CUDA Graph。

{% enddetails %}

### 3.6 生产选型、命令配置与验证方法

在生产级 SGLang 中，未显式指定 `--attention-backend` 时，引擎会依据 GPU 架构与模型类型自动选取基线后端；也可按需手动指定单一后端，或分别指定 Prefill / Decode 后端（前提是两者兼容相同的 KV 缓存布局与页大小）：

```bash
# 1. 指定统一 Attention 后端
python3 -m sglang.launch_server \
  --model-path Qwen/Qwen3-0.6B \
  --attention-backend flashinfer

# 2. P/D 分离指定兼容后端（例如 FA3 负责 Prefill，FlashInfer 负责 Decode）
python3 -m sglang.launch_server \
  --model-path Qwen/Qwen3-8B \
  --prefill-attention-backend fa3 \
  --decode-attention-backend flashinfer
```

切换后端后的性能与正确性验收，必须在**相同模型、硬件、KV 数据类型、输入/输出长度分布及并发度**下，完成预热（消除 Triton JIT 编译与 CUDA Graph 首次初始化抖动）后联合采集四个维度：
1. **TTFT**：检验长输入 Prefill 算力利用率与排队延迟变化；
2. **TPOT / ITL**：检验 Decode 带宽利用率及 Split-KV 在目标并发/长度下的真实收益；
3. **总吞吐与 Workspace 显存开销**：对比高并发稳态吞吐，同时检查 128 MiB+ Workspace 是否挤压了可用 KV Cache 容量；
4. **数值与任务正确性**：固定输入与贪心采样（`temperature=0`），比对 Logits 最大绝对误差或标准任务基准得分。

{% details 点击展开：SGLang 24 个内置 --attention-backend 名称速查表 %}

以下列出 SGLang 源码（`sglang/srt/arg_groups/choices.py`，`1d019ce` 版本）中 `ATTENTION_BACKEND_CHOICES` 的全部 24 个内置选项（线性 Attention 与多模态 Attention 采用独立配置，不在此列）：

| 参数名称 | 对应实现或架构定位 | 参数名称 | 对应实现或架构定位 |
|---|---|---|---|
| `flashinfer` | FlashInfer 推理注意力库 | `dsa` | DeepSeek Sparse Attention |
| `triton` | Triton Attention Kernels | `qsa` | Qwen Sparse Attention |
| `fa3` | FlashAttention 3（Hopper） | `dsv4` | DeepSeek V4 Attention |
| `fa4` | FlashAttention 4（Blackwell） | `minicpm_flashattn` | MiniCPM 稀疏 Attention（FA） |
| `flashmla` | FlashMLA（MLA Decode） | `minicpm_flashinfer` | MiniCPM 稀疏 Attention（FI） |
| `torch_native` | PyTorch 原生 SDPA | `aiter` | AMD AITER 后端 |
| `flex_attention` | PyTorch FlexAttention | `wave` | AMD Wave 后端 |
| `trtllm_mha` | TensorRT-LLM MHA Kernels | `ascend` | 华为昇腾 NPU Attention |
| `trtllm_mla` | TensorRT-LLM MLA Kernels | `intel_amx` | Intel CPU AMX Attention |
| `cutedsl_mla` | CuTe DSL MLA | `intel_xpu` | Intel XPU Attention |
| `tokenspeed_mla` | TokenSpeed MLA | `nsa` | `dsa` 的已弃用别名 |
| `hpc_ops` | HPC-Ops Attention | `compressed` | `dsv4` 的已弃用别名 |

{% enddetails %}

---

## <span class="step-badge">04</span> 量化数值基础：格式、缩放粒度与真实显存账本

优化 Attention 后端解决了注意力算子的访存与计算效率；但大模型 Decode 阶段的另一大访存巨兽是**稠密线性层权重与海量 KV Cache**。**量化（Quantization）**在不改变模型拓扑结构的前提下，将权重、激活或 KV Cache 从 16 位（FP16/BF16）压缩至 8 位甚至 4 位表示，同时带来**降低单步权重读取字节数**与**扩容 KV Cache 显存池**双重收益。

### 4.1 浮点与整数的位宽分配及舍入特性

不同低精度格式的表达能力取决于符号位（Sign）、指数位（Exponent，决定动态范围）与尾数位（Mantissa，决定局部精度）的分配比例：

![图 9. 常见低精度格式的位分配与数值表示范围](assets/images/part3/2-1-各格式的位分配.png)

- **浮点格式（FP16 / BF16 / FP8 / FP4）**：刻度呈对数非均匀分布——靠近 $0$ 处密集、远离 $0$ 处稀疏，天然契合神经网络权重与激活的钟形分布。
  - **FP8 E4M3**（1 符号 + 4 指数 + 3 尾数，最大值 448）：尾数精度更高，广泛用于**推理权重、前向激活与 KV Cache**；
  - **FP8 E5M2**（1 符号 + 5 指数 + 2 尾数，最大值 57,344）：动态范围广，常用于训练梯度或极端动态范围场景；
  - **FP4 E2M1**（1 符号 + 2 指数 + 1 尾数）：仅 16 个离散值（$\pm\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$），必须配合极细粒度缩放因子才能维持可用精度。
- **整数格式（INT8 / INT4）**：刻度绝对均匀（INT8 为 $[-128, 127]$，INT4 为 $[-8, 7]$），必须通过高精度缩放系数（Scale）映射回实数域。

以常数 $\pi \approx 3.14159265$ 的舍入为例，可见位宽缩减带来的刻度粗化效应：

| 格式 | 位宽 / 字节数 | 最大离散状态数 | $\pi$ 舍入结果 | 绝对舍入误差 |
|---|---|---|---|---|
| **FP32** | 32 bit（4 B） | $\approx 4.29 \times 10^9$ | `3.1415927` | $< 10^{-7}$ |
| **FP16** | 16 bit（2 B） | $65{,}536$ | `3.140625` | $\approx 0.001$ |
| **FP8（E4M3）** | 8 bit（1 B） | $256$ | `3.25` | $\approx 0.11$ |
| **FP4（E2M1）** | 4 bit（0.5 B） | $16$ | `3.0` | $\approx 0.14$ |

![图 10. 比特越少刻度越粗：在 2 到 4 区间上 FP16（1024 刻度）、FP8 E4M3（8 刻度）与 INT4（4 刻度）对 π 的舍入对比](assets/images/part3/2-2-比特越少刻度越粗.png)

### 4.2 量化数学形式与缩放粒度体系

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 对称量化与非对称量化</p>

设目标量化区间为 $[q_{\min}, q_{\max}]$（例如有符号 $b$-bit 对称整数取 $[-2^{b-1}+1, 2^{b-1}-1]$，无符号 $b$-bit 取 $[0, 2^b-1]$）：

1. **对称量化（Symmetric Quantization，无零点偏移）**：适用于分布关于 0 对称的权重或 FP8/FP4 格式。
$$
s = \frac{\max(|x|)}{q_{\max}}, \qquad q = \text{clip}\left(\text{round}\left(\frac{x}{s}\right), q_{\min}, q_{\max}\right), \qquad \hat{x} = q \cdot s
$$

2. **非对称量化（Asymmetric Quantization，带零点 Zero-Point $z$）**：适用于分布偏斜的权重组或激活（如 AWQ INT4 常开启 `zero_point: true`），以充分利用全部 $2^b$ 个离散刻度。
$$
s = \frac{x_{\max} - x_{\min}}{q_{\max} - q_{\min}}, \qquad z = \text{round}\left(q_{\min} - \frac{x_{\min}}{s}\right), \qquad \hat{x} = (q - z) \cdot s
$$

</div>

在实际推理系统中，**多少个元素共享一个 Scale（缩放粒度）**直接决定精度与硬件效率的平衡点：

| 缩放粒度 | 共享范围 | 典型应用 | 精度与硬件权衡 |
|---|---|---|---|
| **Per-Tensor** | 整个权重矩阵或激活张量共享 1 个 $s$ | 早期静态 FP8/INT8 量化、简单 KV Cache 量化 | Scale 存储与乘法开销几乎为零，但极易被单个离群值撑爆整张张量的刻度 |
| **Per-Channel（权重） / Per-Token（激活）** | 权重按输出通道 $N$ 维独立 $s_i$；激活按单个 Token 行独立 $s_t$ | 标准 W8A8-INT8、动态 FP8（`-FP8-dynamic`） | 矩阵乘 $Y_{t,i} = s_t s_i \sum_k q^A_{t,k} q^W_{k,i}$ 可将 Scale 提到累加循环之外，**零内层循环开销**且大幅隔离通道/Token 间量级差异 |
| **Group-wise（1D 分组）** | 沿内积维 $K$ 每 $G$ 个元素共享 1 组 $(s, z)$ | AWQ/GPTQ（$G=128$）、MXFP4（$G=32$）、NVFP4（$G=16$） | 4-bit 量化刚需；$G$ 越小精度越高，但附加 Scale 显存越大（如 $G=16$ 配 FP8 Scale 带来 $8/16 = 0.5$ bit/param 额外位宽） |
| **Block-wise（2D 分块）** | 权重按 $128 \times 128$ 块共享 $s$，激活按 $1 \times 128$ 块动态量化 | DeepSeek-V3/R1 原生 FP8、Qwen3-FP8（`weight_block_size: [128, 128]`） | 完美匹配 Tensor Core MMA 分块累加周期（每 128 维 K 块在 FP32 累加器中乘一次 Scale），在接近 Per-Group 精度的同时维持极高 FP8 GEMM 效率 |

此外，Scale 的获取时机还分为 **Static（静态校准）** 与 **Dynamic（在线动态计算）**：权重固定，Scale 一律离线计算；激活随输入变化，Dynamic 方案在运行时先扫描当前 Token/Block 的 `absmax` 现算 Scale，精度显著优于 Static 校准且无需校准集，但会增加一次轻量级规约读写的 Kernel 开销（通常与前置 LayerNorm/RMSNorm 融合消除）。

### 4.3 真实 Checkpoint 体积账本：为什么 8B 的 INT4 模型不是 4 GB？

按纯参数位宽粗估，一个 $8.19\text{B}$ 模型（以 `Qwen3-8B` 为例）在 BF16 / FP8 / INT4 下应分别占约 16.4 GB、8.2 GB、4.1 GB。但 Hugging Face 官方 safetensors 文件的实际体积显著高于理论值：

| 量化版本 | Hugging Face 仓库 | 纯位宽理论估算 | 实际 Safetensors 体积 | 额外溢出量 |
|---|---|---|---|---|
| **BF16** | `Qwen/Qwen3-8B` | 16.4 GB | **16.38 GB** | ~0 GB |
| **FP8** | `Qwen/Qwen3-8B-FP8` | 8.2 GB | **9.44 GB** | +1.24 GB |
| **INT4（AWQ）** | `Qwen/Qwen3-8B-AWQ` | 4.1 GB | **6.10 GB** | +2.00 GB |
| **NVFP4** | `nvidia/Qwen3-8B-NVFP4` | 4.1 GB | **6.40 GB** | +2.30 GB |

![图 11. Qwen3-8B 四个版本的真实显存体积拆分：线性层权重、未量化 Embedding/lm_head 与 Scale 元数据](assets/images/part3/2-3-8B模型的真实体积.png)

多出的显存来自两项工程刚性成本：
1. **敏感层保留 16 位高精度**：词表 Embedding 层与输出分类头 `lm_head` 对量化极其敏感，且 Qwen3 词表高达 151,936（两者未绑定时合计约 $1.24\text{B}$ 参数），保留 BF16 固定占据约 **2.49 GB**（无论线性层压到 8 位还是 4 位，这部分纹丝不动）。
2. **量化元数据（Scale / Zero-Point）开销**：AWQ 每 128 个权重附带一组高精度 Scale 与 Zero-Point，合计约 **0.14 GB**；NVFP4 粒度更细，每 16 个权重就需配 1 个 FP8 Scale（外加全局二阶 FP32 Scale），合计约 **0.43 GB**。

---

## <span class="step-badge">05</span> 主流量化方案与推理加速本质（W8A8 / W4A16 / Marlin / FP8 KV）

混合精度方案通常使用 **W（Weight 位宽）A（Activation 位宽）** 记号描述；KV Cache 精度独立于 W/A 体系，需单独配置。

| 方案 | 权重 / 激活格式 | 常见仓库后缀 / 参数 | 硬件执行路径与工程定位 |
|---|---|---|---|
| **W4A16** | INT4 / BF16（FP16） | `-AWQ`、`-GPTQ-Int4` | 仅量化权重，片上反量化回 BF16 后做 16-bit GEMM；省显存与 Decode 权重带宽，精度稳健 |
| **W8A8-FP8** | FP8 / FP8 | `-FP8`、`-FP8-dynamic` | 权重与激活双 FP8，直通 Ada/Hopper/Blackwell 原生 **FP8 Tensor Core**，Prefill 与 Decode 双加速 |
| **W8A8-INT8** | INT8 / INT8 | `-W8A8` | 双 INT8，走 **INT8 Tensor Core**，适合不支持 FP8 的旧架构（如 Ampere A100/A10） |
| **NVFP4** | FP4 / FP4 | `-NVFP4` | W4A4，Blackwell 原生 FP4 Tensor Core 加速；旧卡上 SGLang 自动回退至 W4A16 反量化计算 |
| **MXFP4** | FP4 / 视实现而定 | `mxfp4` | OCP Microscaling 4-bit 浮点格式（如 `gpt-oss` 仅对 MoE 专家权重采用 MXFP4） |
| **FP8 KV Cache** | —（独立于 W/A） | `--kv-cache-dtype fp8_e4m3` | 将历史 KV 体积与 Decode 注意力读取带宽直接减半，倍增并发请求上限 |

### 5.1 W4A16（AWQ / GPTQ）与 Marlin Kernel 工程原理

W4A16 领域最具代表性的两种离线权重压缩算法分别是 **AWQ** 与 **GPTQ**：
- **AWQ（Activation-aware Weight Quantization）**：核心观察在于并非所有权重通道同等重要——仅占 0.1%~1% 对应**高幅值激活通道**的显著权重（Salient Weights）决定大部分输出误差。AWQ 不采用硬件不友好的混合精度存储，而是引入逐通道等价缩放因子 $s$：将显著权重放大 $s$ 倍再量化（大幅降低其相对舍入误差），同时在相邻前置 LayerNorm/激活侧除以 $s$ 保持数学等价。
- **GPTQ（二阶近似逐列量化）**：基于 Optimal Brain Quantization，利用校准集计算的输入 Hessian 矩阵 $H = 2 X X^\top$ 的逆矩阵（通过 Cholesky 分解高效求得），在逐列量化权重的同时，将当前列的量化残差最优地补偿到尚未量化的剩余列权重中。

<div markdown=1 class="intuition-box">
<p class="box-label">核心机制 · 为什么 W4A16 离不开 Marlin Kernel？</p>

早期 W4A16 朴素实现虽然把权重从 HBM 读入量压至 1/4，但往往在中等 Batch 下跑得比 FP8 甚至 BF16 还慢——瓶颈卡在了**寄存器反量化指令开销**：每解包一个 INT4 权重，都需要移位、掩码、转浮点、减零点、乘缩放因子，大量 SIMT ALU 指令直接把 Tensor Core 饿死。

**Marlin Kernel**（及其扩展 `awq_marlin`、`gptq_marlin`）通过四项底层 CUDA 优化彻底打通了 W4A16 的性能上限：
1. **离线权重重排（Weight Repacking）**：在加载模型时即把 4-bit 权重按 NVIDIA Tensor Core `mma.sync` 指令所需的线程寄存器交错布局（Interleaved Layout）预先重排，运行时加载即对齐，消除一切共享内存 Bank Conflict 与运行时转置；
2. **指令级极速反量化**：利用 PTX `lop3`（三元逻辑位运算）与 `prmt`（字节重排）将 8 个打包在 `int32` 中的 INT4 直接在寄存器内按位拼装成 IEEE FP16/BF16 位模式，用极少指令周期一次性解出成对半精度数；
3. **全局内存异步多级流水线**：用 `cp.async` 构造多阶段环形缓冲，使下一块 INT4 权重的 HBM 读取与当前块的反量化及 Tensor Core MMA 严密重叠；
4. **自适应 Split-K 归约**：在小 Batch Decode 下自动沿矩阵乘内积维 $K$ 切分任务铺满 SM，在 Batch 增大前接近理论 3.8×~4× 带宽加速。

在 SGLang 中加载标准 AWQ/GPTQ 模型时，引擎会在兼容 GPU（Ampere/Ada/Hopper 等）上**自动将权重重排并切换至 `awq_marlin` / `gptq_marlin` 执行路径**。

</div>

### 5.2 W4A16 vs W8A8-FP8：从计算路径与 Roofline 解读实测基准

![图 12. W4A16（反量化 + BF16 Tensor Core）与 W8A8-FP8（动态量化激活 + FP8 Tensor Core）计算路径对比](assets/images/part3/2-4-W4A16与W8A8的计算路径.png)

观察 Qwen 官方使用 SGLang（0.4.6.post1，`mem_fraction_static=0.85`，AWQ 启用 `awq_marlin`）在单张 **NVIDIA H20（96 GB，显存带宽约 4 TB/s）** 上对 `Qwen3-8B` 执行 Batch=1、生成 2,048 tokens 的全输入长度实测速度（吞吐口径为 `(输入+输出) / 总耗时`，单位 `token/s`）：

| 输入长度（tokens） | BF16 | W8A8-FP8（相对 BF16） | AWQ-INT4（相对 BF16） |
|---|---|---|---|
| **1**（纯 Decode 主导） | `81.73` | `150.25` (**1.84×**) | `144.11` (**1.76×**) |
| **6,144** | `296.25` | `516.64` (**1.74×**) | `477.89` (**1.61×**) |
| **30,720** | `832.67` | `1,242.24` (**1.49×**) | `1,075.91` (**1.29×**) |
| **约 129,000**（长 Prefill + 长 KV） | `1,173.32` | `1,393.21` (**1.19×**) | `1,198.06` (**1.02×**) |

这组数据精确暴露了两个极其经典的推理系统规律：

**规律一：Decode 带宽下限与反量化损耗（输入长度 = 1）**
在小 Batch Decode 阶段，单步耗时的权重读取下限由 HBM 带宽决定：

$$
T_{\text{step}} \gtrsim \frac{\text{Weight Bytes}}{\text{HBM Bandwidth}}
$$

按 H20 约 `4 TB/s` 估算纯权重读取时间：BF16（16.4 GB）约 `4.1 ms`，FP8（9.4 GB）约 `2.4 ms`，AWQ-INT4（6.1 GB）约 `1.5 ms`。实测 BF16 每步总耗时约 `12.2 ms`（$1000/81.73$），差值来自实际带宽利用率、Attention、采样与内核启动等固定开销。
耐人寻味的是：**AWQ-INT4 权重比 FP8 小 35%，但实测反而略慢于 FP8（1.76× vs 1.84×）。** 原因在于图 12 所示的计算路径差异：W4A16 必须在片上完成 INT4→BF16 反量化并退回 BF16 GEMM，抵消了部分带宽优势；而 W8A8-FP8 直接走 H20 原生 FP8 Tensor Core，整体流水线延迟更低。

**规律二：长上下文下 W4A16 加速归零，W8A8-FP8 仍具红利（输入长度 = 129k）**
随着输入拉长至 129k，时间大头转移至**计算受限的 Prefill 线性层**与**长序列 Attention（$O(n^2)$ 与长 KV 读取）**，权重读取占比大幅稀释。在 Prefill 的 Compute-Bound 阶段，W4A16 的矩阵乘依然跑在 16-bit BF16 Tensor Core 上，峰值算力与 BF16 完全一致，因此 AWQ-INT4 退化至 `1.02×`（几乎无加速）；而 W8A8-FP8 将激活也量化至 FP8，线性层 GEMM 享受 **2× FP8 Tensor Core 理论算力**，即便在 129k 极端长度下仍保有 `1.19×` 端到端收益。

### 5.3 KV Cache 量化与显存容量倍增公式

在高并发在线服务中，量化真正的“核武器”往往不是单请求延迟，而是**把权重省下的显存与 KV Cache 压缩叠加，转化为数倍并发 Batch Size**。

以 `Qwen3-32B`（$L = 64$ 层、$H_{kv} = 8$ 个 KV 头、$d_h = 128$）为例，计算单个 Token 的 BF16 KV Cache 占用：

$$
\text{Bytes/Token}_{\text{BF16}} = 2_{\text{(K,V)}} \times 64 \times 8 \times 128 \times 2\ \text{Bytes} = 262{,}144\ \text{Bytes} = 256\ \text{KiB}
$$

若单个请求最大长度（输入 1,024 + 输出 512）为 1,536 tokens，则单请求需占 $1{,}536 \times 256\ \text{KiB} = 384\ \text{MiB}$。在单张 H20（96 GB × `mem_fraction_static=0.85` ≈ `81.6 GB` 静态预算）上：

![图 13. Qwen3-32B 在单张 H20 上的显存分配以及各量化方案可容纳的最大 KV Token 数与并发请求数](assets/images/part3/2-5-同一张卡上的KVCache容量.png)

- **全 BF16**：权重独占 ~65.5 GB，仅剩 16.1 GB 给 KV Cache，最多容纳 ~6.1 万 tokens（约 **39 并发**）；
- **W8A8-FP8 权重**：剩余 KV 空间跃升至 ~47 GB，容纳 ~18 万 tokens（约 **117 并发**）；
- **AWQ-INT4 权重**：剩余 KV 空间扩至 ~62 GB，容纳 ~23.8 万 tokens（约 **154 并发**）；
- **AWQ-INT4 权重 + FP8 E4M3 KV Cache**：每个 Token KV 占用腰斩至 `128 KiB`，总容量飙升至 **~47.5 万 tokens（约 309 并发，达到 BF16 的近 8 倍！）**。

此外，权重占显存比例越高，权重压缩带来的 KV 扩容倍率越夸张（同在 H20 上，Qwen3-8B 从 BF16 换 INT4 仅增容 ~16%，而 Qwen3-32B 增容接近 4 倍）。在 FP8 KV Cache 启用后，Decode 阶段读取海量历史 KV 的 HBM 带宽开销同步减半，此时需配合支持 FP8 KV 输入的 Attention 后端（如 FlashInfer、FA3 或 TRT-LLM）完成片上实时反量化或原生 FP8 注意力计算。

---

## <span class="step-badge">06</span> 精度防线与生产部署实战

### 6.1 误差根源：离群值（Outliers）如何摧毁共享 Scale

量化精度损失不仅来自普通舍入，更致命的来源是**离群值（Outlier）**。大语言模型的激活（及部分权重通道）普遍存在幅值高出均值数十倍的尖峰通道。若采用按 `absmax` 定标的共享 Scale，单个离群值会把整组的量化步长拉宽一个数量级，导致同组其余绝大多数正常权重被粗暴截断为 `0`：

![图 14. 离群值 4.0 与小权重同组共享 scale（0.571）时 5 个数归零；隔离离群值后 scale 降至 0.044，全组误差低于 0.02](assets/images/part3/2-6-离群值把刻度撑粗.png)

图 14 清晰揭示了现代量化演进的主线——**一切精细化分组（Group-wise $G=128/16$、Block-wise $128\times 128$）、通道平衡（AWQ / SmoothQuant）与旋转变换（QuaRot / SpinQuant Hadamard 旋转打散离群值），本质都是为了隔离或摊平离群值对共享 Scale 的破坏**。并且误差会在深层网络中逐层累积，而量化后的 KV Cache 会被后续数百上千个生成 Token 反复检索，长程误差放大效应尤为显著。

### 6.2 实测掉点规律与评测基准陷阱

**1. 权重低比特化：小模型更脆弱，深度推理任务最先失血**
以下摘录 Qwen 官方公布的 `Qwen3-8B` 与 `Qwen3-32B` 从 BF16 量化至 `AWQ-INT4` 的评测变化：

| 模型与推理模式 | LiveBench | GPQA | MMLU-Redux | AIME24（高难数学） |
|---|---|---|---|---|
| **Qwen3-8B（思考模式）** | 67.1 → 65.5 (`-1.6`) | 62.0 → 59.0 (`-3.0`) | 87.5 → 86.4 (`-1.1`) | 76.0 → 71.3 (**`-4.7`**) |
| **Qwen3-8B（非思考模式）** | 53.5 → 48.9 (**`-4.6`**) | 39.3 → 35.9 (`-3.4`) | 79.5 → 79.1 (`-0.4`) | — |
| **Qwen3-32B（思考模式）** | 74.9 → 73.1 (`-1.8`) | 68.4 → 69.0 (`+0.6`) | 90.9 → 90.8 (`-0.1`) | 81.4 → 79.4 (`-2.0`) |
| **Qwen3-32B（非思考模式）** | 59.8 → 59.8 (`0.0`) | 54.6 → 53.1 (`-1.5`) | 85.7 → 85.6 (`-0.1`) | — |

可见两个核心规律：① **参数冗余度效应**：32B 模型的量化掉点普遍小于 8B 模型；② **任务敏感度断层**：在 MMLU-Redux 上仅下降 0.1~1.1 分，看似“无损”，但在需要长链精确符号推理的 AIME24 上，8B 模型直接掉点 **4.7 分**。同时，单次评测存在随机噪声（如 32B GPQA 出现 `+0.6` 的统计波动），必须多次运行取均值与标准差以识别真实回归。

**2. KV Cache 量化：FP8 E4M3 基本安全，FP4 E2M1 在长思考任务直接崩盘**
SGLang 官方文档针对 `GPT-OSS-120B` 的 KV Cache 量化评测极具警示意义：

| 评测基准 | KV Cache BF16 | KV Cache FP8 E4M3 | KV Cache FP4 E2M1 |
|---|---|---|---|
| **GSM8K**（基础数学） | `0.9161` | `0.9163`（无损） | `0.9152`（看似无损！） |
| **AIME25**（竞赛长思考） | `0.7533` | `0.7667`（无损） | **`0.3533`（腰斩崩塌！）** |
| **GPQA Diamond**（博士级科学） | `0.5081` | `0.5434`（无损） | **`0.3202`（大幅掉点！）** |

**评测陷阱警示**：如果团队仅用 GSM8K 或 MMLU 验证，会误判 FP4 KV Cache “几乎零掉点”；一旦上线复杂 Agent 或长 CoT 推理业务，模型准确率会断崖式下跌（同文档中 `Qwen3-235B-A22B` 与 `DeepSeek-R1-0528` 的 AIME25 也下降约 20%）。

<p markdown=1 class="takeaway"><strong>工程法则 · 量化上线五步验收清单：</strong>
① <strong>基准分层</strong>：必须同时覆盖基础问答与高难长输出推理（AIME / LiveCodeBench / 业务真实 Bad Case）；
② <strong>严格控制变量</strong>：固定数据集版本、Prompt 模板、Few-shot 与采样参数；
③ <strong>多轮统计</strong>：对高方差小样本集（如 AIME）多次重复评估均值与波动区间；
④ <strong>长上下文专项验证</strong>：启用 KV Cache 量化时必须覆盖 Needle-in-a-Haystack 与真实长对话回归；
⑤ <strong>性能与精度成对汇报</strong>：任何吞吐加速数据必须附带同配置下的精度对比表。
</p>

### 6.3 解读模型量化配置与 SGLang 生产加载命令

Hugging Face 仓库后缀只是线索，真实执行细节以仓库内的 `config.json`（`quantization_config` 字段）或 `hf_quant_config.json` 为准：

| 代表模型 | 名称线索 | 配置文件中的关键工程参数 |
|---|---|---|
| `Qwen/Qwen3-8B-AWQ` | AWQ INT4（W4A16） | `bits: 4`、`group_size: 128`、`zero_point: true`（SGLang 自动切 `awq_marlin`） |
| `Qwen/Qwen3-8B-FP8` | FP8 权重量化 | `fmt: e4m3`、`weight_block_size: [128, 128]`、`activation_scheme: dynamic`（即 W8A8 Block-wise 动态 FP8） |
| `nvidia/Qwen3-8B-NVFP4` | Blackwell NVFP4（W4A4） | 位于 `hf_quant_config.json`：`group_size: 16`、`kv_cache_quant_algo: FP8`（含 FP8 KV Cache 缩放参数） |
| `openai/gpt-oss-120b` | 名称无量化后缀 | `quant_method: mxfp4`，仅量化 MoE 专家层权重，Attention、Router、Embedding 与 `lm_head` 保持高精度 |

**SGLang 加载与组合量化命令**：
- **预量化模型**：直接传入 `--model-path`，引擎自动解析 `quantization_config` 并选择最优 Kernel（切勿冗余叠加 `--quantization` 覆盖配置）；
- **在线量化（Online Quantization）**：直接将 BF16 Checkpoint 在加载时转换为 FP8，适合快速评估；
- **独立启用 FP8 KV Cache**：通过 `--kv-cache-dtype fp8_e4m3` 单独压缩 KV 缓存（需 Attention Backend 支持）。

```bash
# 1. 加载预量化模型（自动识别 AWQ 并于兼容 GPU 启用 awq_marlin）
python3 -m sglang.launch_server --model-path Qwen/Qwen3-8B-AWQ

# 2. 将 BF16 模型在线量化为 FP8（W8A8-FP8）
python3 -m sglang.launch_server --model-path Qwen/Qwen3-8B --quantization fp8

# 3. 保留 BF16 权重，单独将 KV Cache 量化为 FP8 E4M3（或与预量化权重组合使用）
python3 -m sglang.launch_server --model-path Qwen/Qwen3-8B --kv-cache-dtype fp8_e4m3
```

---

{% details 点击展开：本章工程思考题与核心解析要点 %}

**Part A · 注意力后端（5 题）**
1. **Attention 机制、Kernel 与 Backend 分别承担什么职责？为何切换 Backend 通常不改变模型结构？**
   - *要点*：机制定义数学结构（MHA/GQA/MLA），Kernel 实现具体 GPU 算子（分块/异步/归约），Backend 负责元数据构造、Paged KV 读写与阶段分派。切换 Backend 只改变执行与访存编排，不改权重张量与数学定义（仅需校验浮点归约精度对齐）。
2. **同一请求在 Prefill 与普通 Decode 阶段的 Query 数量有何区别？这如何影响 Kernel 设计？**
   - *要点*：Prefill 的 $L_q \gg 1$，偏向 Compute-Bound，核心优化是 SRAM Tiling 与 WGMMA/TMA 异步流水线以消除 $O(n^2)$ 中间矩阵 HBM 读写；Decode 的 $L_q = 1$，偏向 Memory-Bound 且易出现 SM 并行度不足，需依赖 Split-KV（FlashDecoding）沿历史长度切分并行，以及 GQA Tensor Core 打包。
3. **FlashAttention 为何不需要保存完整注意力矩阵？这是否意味着完整 Prefill 计算量变为线性？**
   - *要点*：通过 SRAM 分块与 Online Softmax 维护片上 $(m, \ell, \tilde{O})$ 动态重缩放，局部得分 $S_{ij}$ 用完即弃、永不落盘 HBM。它省去的是 $O(n^2)$ 的 HBM 空间与搬运，但完整因果 Attention 的矩阵乘 FLOPs 依然是 $O(n^2 d_h)$。
4. **FlashInfer、Triton、FA3 与 FlashMLA 各自聚焦解决什么问题？为何不能把 FlashMLA 用于任意 MHA 模型？**
   - *要点*：FlashInfer 解决异构变长请求负载均衡、Paged KV 与跨层 Plan 复用；Triton 提供高可读性与跨平台可调的编译器实现；FA3 挖掘 Hopper TMA/WGMMA 异步流水线；FlashMLA 针对 MLA 压缩 Latent 缓存布局（如 512+64 维）与矩阵吸收优化 Decode，普通 MHA 模型无此压缩缓存格式，无法直接套用。
5. **某后端在长输入测试中 TTFT 更低，但在高并发长输出测试中吞吐更低，应排查哪些因素？**
   - *要点*：检查该后端的 Decode 路径是否缺乏高效 Split-KV 或 GQA Tensor Core 支持、Workspace 是否挤占了 KV Cache 导致有效 Batch 缩小、CUDA Graph 是否未成功启用或存在频繁 Host 同步，以及是否可改用 `--prefill-attention-backend` 与 `--decode-attention-backend` 混合搭配。

**Part B · 量化与低精度推理（6 题）**
6. **W4A16、W8A8-FP8 与 FP8 KV Cache 分别节省什么资源、加速哪个阶段？**
   - *要点*：W4A16 压缩权重显存约 3~4×，主要加速 Memory-Bound 的小 Batch Decode 并扩大 KV 显存池；W8A8-FP8 压缩权重约 2×，同时激活走 FP8 Tensor Core（2× 算力），兼顾 Prefill 与 Decode 双阶段；FP8 KV Cache 减半 KV 显存占用与 Decode 注意力访存带宽，大幅提升高并发与长上下文吞吐。
7. **为何 8B 模型量化为 INT4 后，下载体积仍有 6.1 GB 而非 4.1 GB？**
   - *要点*：Embedding 与 `lm_head` 保留 BF16 占据约 2.49 GB 固定体积；另含每 128 权重一组的 Scale 与 Zero-Point 元数据（约 0.14 GB）。
8. **为何 W4A16 对单请求 Decode 加速明显，而对 129k 长输入 Prefill 几乎无收益？**
   - *要点*：单请求 Decode 受限于权重 HBM 读取带宽，INT4 减少搬运量（配合 Marlin 极速反量化）收益显著；长输入 Prefill 受限于矩阵乘算力与长注意力计算，W4A16 的 GEMM 仍运行在 BF16 Tensor Core 上，没有计算吞吐红利。
9. **为何对话轮次与上下文越长，KV Cache 量化收益越大？**
   - *要点*：KV Cache 体积随上下文长度线性增长并逐渐超越模型权重成为显存与 Decode 带宽主导项；FP8 KV 将单 Token 显存减半，直接倍增并发请求上限，同时减半每步 Decode 注意力的 HBM 读取字节数。
10. **GSM8K 仅下降 0.3 个百分点能否断言量化无损？还需检查什么？**
    - *要点*：不能。如 GPT-OSS-120B FP4 KV Cache 所示，GSM8K 几乎持平（-0.09%），但 AIME25 直接腰斩（-40%）。必须补充高难推理、长输出 CoT、长上下文检索（NIAH）与真实业务集，并进行多轮统计排除随机波动。
11. **识别以下四个模型的量化方案及确认路径**：
    - `Qwen/Qwen3-32B-AWQ`：W4A16 INT4（AWQ），查 `config.json` 中 `quantization_config`（`bits: 4, group_size: 128, zero_point: true`）；
    - `RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic`：W8A8-FP8 动态激活量化，查 `quantization_config` 确认权重格式（E4M3）、缩放粒度与 `dynamic: true`；
    - `nvidia/DeepSeek-R1-0528-NVFP4`：W4A4 NVFP4（可能伴随 FP8 KV Cache），查 `hf_quant_config.json` 确认 `group_size: 16`、`kv_cache_quant_algo` 及豁免层；
    - `openai/gpt-oss-20b`：名称无后缀但实际在 `config.json` 中声明 `quant_method: mxfp4`（仅 MoE 专家层量化，非专家层保持高精度）。

{% enddetails %}
