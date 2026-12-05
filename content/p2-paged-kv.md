---
title: "Paged KV Cache 与显存池页表管理"
---

KV Cache 的显存占用随并发请求数与序列长度线性增长，是大模型高并发推理的首要显存瓶颈。传统推理引擎采用按最大序列长度预分配连续显存的策略，导致严重的内部碎片、外部碎片与动态扩展开销。现代推理引擎（vLLM、SGLang、`mini-sglang`）借鉴操作系统虚拟内存的分页思想，通过 **Paged KV Cache** 将「逻辑连续」与「物理连续」彻底解耦，在不改变 Attention 数学语义的前提下，将显存利用率推向极限。

<div class="guide-hero-grid">
  <div class="guide-card accent-red">
    <div class="guide-card-title">连续分配的显存困境</div>
    <p>按 <code>max_seq_len</code> 预分配引发高达 ~90% 的内部碎片、不连续空洞造成的外部碎片 OOM，以及无法零拷贝共享前缀。</p>
  </div>
  <div class="guide-card accent-blue">
    <div class="guide-card-title">虚拟内存页表抽象</div>
    <p>通过 <code>Block/Page</code>、<code>Slot</code> 与 <code>page_table</code>（页表）解耦逻辑视图与物理显存，消除外部碎片并支持按需动态追加。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">PagedAttention 与 Online Softmax</div>
    <p>按块查表 Gather 非连续 K/V，通过单遍流式 Online Softmax 动态重标定基准，与连续标准 Attention 严格数学等价。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">mini-sglang 显存池源码</div>
    <p>拆解 <code>page_size=1</code> vs <code>16</code> 的粒度权衡、6D 物理张量布局，以及 <code>mha_pool.py</code> / <code>TableManager</code> / <code>CacheManager</code> 实现。</p>
  </div>
</div>

---

## <span class="step-badge">01</span> 连续 KV Cache 的显存困境与核心矛盾

在自回归解码的第 $t$ 步，Attention 算子需要访问前 $t-1$ 步全部历史 Token 的 Key 和 Value 向量。为避免重复投影，推理引擎将每层的 K/V 缓存驻留在 HBM 中。由于传统 GPU Attention 内核要求输入张量在显存中物理连续，早期引擎在请求到达时直接按**最大可能序列长度**预分配一块连续缓冲区，典型布局为 `[batch, num_layers, max_seq_len, num_kv_heads, head_dim]`。

![图 1：传统推理引擎按 max_seq_len 预分配连续 KV Cache 的显存布局](assets/images/part2/7-1-连续KVCache预分配.png)

在真实生产负载下，静态连续预分配会引发三类结构性显存浪费，使实际有效显存利用率往往仅停留在 **20%–40%**。

### 内部碎片（Internal Fragmentation）

由于自回归生成的终止位置（EOS）在推理前不可预知，引擎只能按最大长度（例如 `max_seq_len = 2048`）为每条请求预留连续空间。若请求实际仅生成 200 个 Token，剩余 1848 个槽位在请求整个生命周期内都处于锁死闲置状态，浪费比例高达 **90.2%**。更关键的是，**即便提前知晓确切生成长度，连续预分配依然低效**——在生成第 1 个到第 199 个 Token 期间，后续尚未生成的预留空间始终被独占，无法临时借给其他并发短请求复用。

![图 2：请求实际长度远小于预分配 max_seq_len 导致的内部碎片浪费](assets/images/part2/7-2-KVCache内部碎片.png)

### 外部碎片（External Fragmentation）

不同请求的 Prompt 长度与生成长度差异悬殊，导致每次申请和释放的连续显存块大小各不相同。当长短请求高频交替到达与完成时，HBM 中会被切割出大量离散的空闲空洞。由于连续性约束，**总空闲显存充足却无法满足单次连续分配**的情况极易触发 OOM：

> **典型外部碎片案例**：当前显存池总计剩余 **3.60 GiB** 空闲空间，但被切分为 5 个不连续片段（`512 MiB`、`256 MiB`、`1024 MiB`、`768 MiB`、`1024 MiB`）。此时第 11 条请求需要 `1.50 GiB` 连续空间——尽管总空闲量超过需求的 2 倍，但最大连续片段仅有 `1024 MiB`，分配直接失败。

![图 3：长短请求交替分配释放留下的离散显存空洞（外部碎片）](assets/images/part2/7-3-KVCache外部碎片.png)

### 动态扩展与前缀共享受阻

除了静态碎片，连续布局还破坏了两项核心推理能力：

1. **动态扩展代价高昂**：若初始仅分配较小连续区，随序列增长必须周期性执行 `Realloc + Device-to-Device Copy` 迁移全部历史 K/V，既消耗宝贵的 HBM 带宽，又可能因找不到更大的连续空洞而失败。
2. **无法零拷贝共享前缀**：在共享 System Prompt、多轮对话历史、Parallel Sampling 与 Beam Search 场景下，多条序列共用相同前缀的 K/V。连续布局下每个序列只能各自维护独立副本，必须物理拷贝前缀 KV，无法以引用方式共享。

<div markdown=1 class="intuition-box">
<p class="box-label">核心矛盾与解耦原则</p>

KV 显存管理的本质冲突在于：**高效显存管理要求按需分配与物理非连续存储，而 Attention 算子要求读取完整历史序列的逻辑连续视图**。

分页机制通过引入间接映射层将两者彻底解耦：物理显存被划分为等大的固定单元（Page / Block），按需离散分配；每条请求通过一张 **页表（Block Table / `page_table`）** 维护逻辑位置到物理单元的映射。由此同时达成三个目标：

- **外部碎片归零**：所有物理页等大且完全等价，任意空闲页可服务于任意请求；
- **内部碎片有界**：至多只发生在序列末尾最后一页，浪费严格小于 $1$ 个 Page（当 `page_size = 1` 时内部碎片亦归零）；
- **动态扩展与前缀共享原生支持**：序列增长只需追加新页号到页表；多条请求只需在页表中指向同一批物理页即可零拷贝共享前缀。

</div>

![图 4：分页 KV Cache 通过页表映射实现逻辑连续与物理离散的解耦](assets/images/part2/7-4-分页KVCache映射.png)

---

## <span class="step-badge">02</span> 虚拟内存页表抽象：Page、Slot 与 `page_table`

分页 KV Cache 的架构设计直接同构于操作系统的虚拟内存子系统（Virtual Memory）：

| 操作系统虚拟内存 | LLM 推理引擎（vLLM 术语） | LLM 推理引擎（SGLang / `mini-sglang` 术语） | 核心职责 |
| :--- | :--- | :--- | :--- |
| 进程（Process） | 请求 / 序列（Request / Sequence） | 请求（`Req`），分配槽位 `table_idx` | 拥有独立的逻辑地址空间 |
| 虚拟页（Virtual Page） | 逻辑块（Logical Block） | 逻辑位置索引 `pos` / 逻辑页 `pos // page_size` | 面向算子的连续逻辑视图 |
| 物理页帧（Physical Frame） | 物理块（Physical Block） | 物理页（Physical Page，编号 `0 .. num_pages-1`） | 显存池分配与回收的最小单元 |
| 页内偏移（Page Offset） | 块内槽位（Slot） | 页内槽位 `pos % page_size` | 定位单个 Token 的 K/V 向量 |
| 页表（Page Table） | 块表（Block Table） | `page_table` / `req_to_token_pool` | 维护逻辑索引到物理位置的映射 |

### 三级寻址链路与地址翻译

引擎启动时，根据加载权重后的剩余 HBM 容量预先划定一块全局静态 KV 显存池，并将其切分为固定数量的等大物理块（**Block / Page**）；块内存放单个 Token K/V 向量的微观单元称为 **Slot**；连接逻辑顺序与物理位置的数据结构则是 **Block Table / `page_table`**（CPU 端用于调度器的准入与分配决策，GPU 端驻留显存供 Attention Kernel 实时查表）。

任意 Token 从序列位置到真实 HBM 地址的翻译遵循严格的三级映射链路：

$$\text{Token 绝对位置 } p \longrightarrow (\text{逻辑块号}, \text{块内偏移}) \xrightarrow{\text{page\_table}} (\text{物理块号}, \text{Slot}) \longrightarrow \text{物理 KV 显存地址}$$

<div markdown=1 class="formula-card">
<p class="box-label">地址翻译公式</p>

设分页大小为 $b = \text{page\_size}$（每页容纳的 Token 数），请求 $\text{req}$ 序列中第 $p$ 个 Token（$p \ge 0$）的物理定位如下：

$$
\text{logical\_page} = \left\lfloor \frac{p}{b} \right\rfloor, \qquad \text{slot\_offset} = p \bmod b
$$

$$
\text{physical\_page} = \text{block\_table}[\text{req\_id}][\text{logical\_page}]
$$

$$
\text{physical\_slot} = \text{physical\_page} \times b + \text{slot\_offset}
$$

**示例**：设序列长度为 $50$ 个 Token、$b = 16$。该序列被划分为 $\lceil 50 / 16 \rceil = 4$ 个逻辑块：Block 0（Token 0–15）、Block 1（Token 16–31）、Block 2（Token 32–47）与 Block 3（Token 48–49，末尾仅填充 2 个有效 Slot）。调度器从空闲池依次分配离散物理块 `[12, 7, 42, 3]` 并写入页表。当内核读取第 $p = 35$ 个 Token 时：$\text{logical\_page} = \lfloor 35 / 16 \rfloor = 2$，$\text{slot\_offset} = 35 \bmod 16 = 3$，查表得 $\text{physical\_page} = 42$，最终直接定位到物理块 42 的第 3 号槽位（全局槽位 $42 \times 16 + 3 = 675$）。

</div>

![图 5：50-Token 序列按逻辑块划分并通过 Block Table 映射到离散物理块的完整过程](assets/images/part2/7-5-逻辑块到物理块映射.png)

### 交互实验：物理显存池与页表动态分配

下方交互模拟器展示了包含 16 个物理槽位（`P0`–`P15`）的 KV 显存池。点击按钮为 `Req A`、`Req B` 追加物理页，再尝试**释放 `Req A`** 并继续为 `Req B` 分配，观察两项关键性质：
1. 同一请求的页表记录的是**完全离散的物理页号**，但在 Attention 视角下拼出连续序列；
2. `Req A` 释放后留下的分散槽位（如 `P0, P3, P7`）立即可被 `Req B` 无缝接管，**彻底不存在外部碎片**。

<div class="interactive-widget" data-widget="sgl-paged-kv"></div>

---

## <span class="step-badge">03</span> 分页粒度抉择：Token 级（`page_size = 1`）vs Block 级（`page_size = 16`）

分页机制落地到不同推理框架时，最关键的架构分歧在于 **分页粒度 $b = \text{page\_size}$ 的选择**——以 vLLM 为代表的 Block 级分页（默认 `page_size = 16`），与以 SGLang / `mini-sglang` 为代表的 Token 级分页（默认 `page_size = 1`）。

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>Block 级分页（vLLM 默认 <code>page_size = 16</code>）</h4>
    <p><strong>设计取向</strong>：以 16/32/64 Token 为固定分配块，压缩页表体积与查表次数。</p>
    <p><strong>优势</strong>：块内 16 个 Token 在物理 HBM 中连续存放，利于向量化加载与硬件对齐（如 NVIDIA Blackwell TRT-LLM 后端强制要求 <code>page_size ∈ {16, 32, 64}</code>）。</p>
    <p><strong>代价</strong>：每条活跃序列末尾平均浪费 $(b-1)/2$ 个 Token（最多 $b-1$ 个）内部碎片；Prefix Caching 必须按块边界对齐，未满整块的公共前缀无法命中或复用。</p>
  </div>
  <div markdown=1 class="compare-card">
    <h4>Token 级分页（SGLang / <code>mini-sglang</code> 默认 <code>page_size = 1</code>）</h4>
    <p><strong>设计取向</strong>：物理池与页表默认按单 Token 粒度编址，将分页与前缀树管理彻底统一。</p>
    <p><strong>优势</strong>：<strong>内部碎片严格为 0</strong>；与 <strong>RadixAttention</strong> 基数树无缝契合——任意 Token 长度的公共前缀均可精确命中、原地分裂（Split）与逐 Token 精细驱逐，无需按 16-token 向下取整截断。</p>
    <p><strong>代价</strong>：页表条目数放大为块级的 $b$ 倍，且 Attention 后端需具备高效处理 <code>page_size = 1</code> 离散索引的能力（FlashInfer、FlashAttention-3 均已原生优化）。</p>
  </div>
</div>

### 页表显存开销的工程定量账本

直觉上容易担心 `page_size = 1` 会让页表占用过多显存，但实际计算表明其代价微乎其微。以 `mini-sglang` 默认并发上限 `max_running_req = 256`、上下文长度 `max_seq_len = 32768`、索引类型 `torch.int32`（4 字节）为例：

$$
\text{Mem}(\text{page\_table}) = (256 + 1) \times 32768 \times 4\text{ B} \approx 32.1\text{ MiB}
$$

在 80 GiB H100/A100 显存中，`32.1 MiB` 仅占总显存的 **$0.04\%$**。而省下的内部碎片在高并发短序列场景（例如 256 并发 × 平均 7.5 Token 浪费 × 144 KiB/Token）即可轻松达到 **270 MiB 以上**，更不用说 Token 级精确前缀命中带来的计算与显存收益。

### 生产级与 `mini-sglang` 的双模式兼容设计

SGLang 与 `mini-sglang` 并没有把系统写死为 `page_size = 1`，而是采用**「统一 Token 级逻辑页表 + 可配置物理页粒度」**的兼容架构：

| 对比维度 | `page_size = 1`（SGLang / `mini-sglang` 默认） | `page_size = 16 / 64`（vLLM / TRT-LLM 后端） |
| :--- | :--- | :--- |
| 内部碎片上限 | $0$ Token / 请求 | $b - 1$ Token / 请求 |
| Radix Tree 前缀匹配精度 | 任意单 Token 边界精确命中与分裂 | 须按 `page_size` 对齐切分与驱逐 |
| 全局 `page_table` 存储内容（`mini-sglang`） | 直接存 Token 级 raw slot 索引 | **仍存 Token 级 raw slot 索引**，送入内核前按步长 `::page_size` 切片并整除 `page_size` |
| 典型适配内核 | FlashInfer、FA3（Hopper） | vLLM PagedAttention、TRT-LLM（Blackwell SM100 默认覆盖为 `64`） |

<p markdown=1 class="takeaway"><strong>工程法则：</strong>在 <code>mini-sglang</code> 中，<code>EngineConfig.page_size</code> 默认值为 <code>1</code>；只有当自动探测到 SM100 启用 <code>trtllm</code> 后端时（见 <code>engine/engine.py:_adjust_config</code>），才会强制将其覆盖为 <code>64</code> 以满足硬件内核约束。全局 <code>page_table</code> 始终维持 Token 级统一视图，极大简化了调度器与 RadixCache 的代码复杂度。</p>

---

## <span class="step-badge">04</span> PagedAttention 与 Online Softmax：非连续显存上的精确计算

有了逻辑到物理的页表映射后，核心算子挑战随之而来：**Attention 需要对当前 Query 与全部历史 Key/Value 计算缩放点积与 Softmax 加权和，但这些 K/V 分散在不同的物理页中**。PagedAttention 通过**块级 Gather 读取 + Online Softmax 流式累积**，在不重构连续大张量的前提下，完成与标准 Attention **严格数学等价**的计算。

### 块级迭代读取流程

对第 $i$ 个查询向量 $q_i$，设其可见 KV 长度为 $L_i$（因果解码中通常 $L_i = i + 1$，或等于该请求当前已缓存总长度），分页大小为 $b$。GPU 内核按以下四步执行：

1. **确定逻辑页数**：需遍历的逻辑页数量为 $N_i = \lceil L_i / b \rceil$。
2. **逐页查表 Gather**：遍历逻辑页 $j = 0, 1, \dots, N_i - 1$，读取 `block_table[req_id][j]` 获取物理页号，将该物理页内全部有效 Slot 的 K/V 加载到片上共享内存（SRAM）。
3. **块内点积与因果掩码**：逻辑页 $j$ 内第 $t \in \{0, \dots, b-1\}$ 个槽位对应的全局位置为 $p = jb + t$（最后一页仅处理 $p < L_i$ 的有效槽位）。计算局部注意力分数并施加因果掩码：

$$
s_{i,j,t} = \frac{q_i^\top k_{j,t}}{\sqrt{d}}, \qquad
\tilde{s}_{i,j,t} =
\begin{cases}
s_{i,j,t}, & p \le i, \\
-\infty, & p > i.
\end{cases}
$$

4. **跨块 Online Softmax 累积**：维护三个运行统计量——运行最大值 $m_i$、归一化分母（指数和）$\ell_i$ 与未归一化加权输出 $O_i$，读完一页即原地更新并丢弃该页 K/V，无需回读。

### 数学等价性严格证明

数值稳定的标准 Softmax 通常需要**两遍遍历**：第一遍扫描全序列求出全局最大值 $m = \max_r \tilde{s}_{i,r}$ 防止 $\exp(\cdot)$ 上溢，第二遍再计算指数和 $\ell$ 与加权输出 $O$。而在单遍流式分块读取的 PagedAttention 中，读到第 $j$ 块时无法预知后续块是否存在更大的分数。

Online Softmax（Milakov & Gimelshein, 2018；FlashAttention 采用同一递推）通过**动态重标定基准**彻底解决了单遍精确归一化问题。

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · Online Softmax 分块合并与等价性证明</p>

对固定查询 $q_i$，维护绑定三元组 $(m_i, \ell_i, O_i)$，初始化为：

$$
m_i = -\infty, \qquad \ell_i = 0, \qquad O_i = \mathbf{0}
$$

在任意时刻，循环不变式保证 $\ell_i$ 与 $O_i$ **始终共享同一个基准 $m_i$**：

$$
\ell_i = \sum_{\text{已见有效 } r} e^{\tilde{s}_{i,r} - m_i}, \qquad O_i = \sum_{\text{已见有效 } r} e^{\tilde{s}_{i,r} - m_i} v_r
$$

当读取新逻辑块 $\mathcal{B}_j$（若块内全被因果掩码屏蔽则直接跳过）时，先计算以块内局部最大值 $m_{i,j}$ 为基准的局部统计量：

$$
m_{i,j} = \max_{t \in \mathcal{B}_j} \tilde{s}_{i,j,t}, \qquad
\ell_{i,j} = \sum_{t \in \mathcal{B}_j} e^{\tilde{s}_{i,j,t} - m_{i,j}}, \qquad
O_{i,j} = \sum_{t \in \mathcal{B}_j} e^{\tilde{s}_{i,j,t} - m_{i,j}} v_{j,t}
$$

由于旧累积量以 $m_i$ 为基准、新块以 $m_{i,j}$ 为基准，**不同基准的指数和不能直接相加**。利用恒等式 $e^{s - m_{\text{old}}} \cdot e^{m_{\text{old}} - m_{\text{new}}} = e^{s - m_{\text{new}}}$，执行三步合并：

**第一步（更新全局运行最大值）**：

$$
m_i' = \max(m_i, m_{i,j})
$$

**第二步（计算双方缩放因子，保证 $\le 1$ 绝不上溢）**：

$$
\alpha_{\text{old}} = e^{m_i - m_i'}, \qquad \alpha_{\text{new}} = e^{m_{i,j} - m_i'}
$$

**第三步（统一换算到新基准 $m_i'$ 后同步累加）**：

$$
\ell_i' = \ell_i \cdot e^{m_i - m_i'} + \ell_{i,j} \cdot e^{m_{i,j} - m_i'}
$$

$$
O_i' = O_i \cdot e^{m_i - m_i'} + O_{i,j} \cdot e^{m_{i,j} - m_i'}
$$

**代数展开验证循环不变式**：将旧定义与新块定义代入 $\ell_i'$：

$$
\ell_i' = \left(\sum_{\text{已见}} e^{\tilde{s} - m_i}\right) e^{m_i - m_i'} + \left(\sum_{t \in \mathcal{B}_j} e^{\tilde{s}_{i,j,t} - m_{i,j}}\right) e^{m_{i,j} - m_i'} = \sum_{\text{已见} \cup \mathcal{B}_j} e^{\tilde{s} - m_i'}
$$

同理可得 $O_i' = \sum_{\text{已见} \cup \mathcal{B}_j} e^{\tilde{s} - m_i'} v$。当全部逻辑块处理完毕后，$m_i$ 已收敛为全序列全局最大值，最终归一化输出为：

$$
o_i = \frac{O_i}{\ell_i} = \frac{\sum_{j,t} e^{\tilde{s}_{i,j,t} - m_i} v_{j,t}}{\sum_{j,t} e^{\tilde{s}_{i,j,t} - m_i}} = \frac{e^{-m_i} \sum_{j,t} e^{\tilde{s}_{i,j,t}} v_{j,t}}{e^{-m_i} \sum_{j,t} e^{\tilde{s}_{i,j,t}}} = \frac{\sum_{j,t} e^{\tilde{s}_{i,j,t}} v_{j,t}}{\sum_{j,t} e^{\tilde{s}_{i,j,t}}}
$$

分子分母的公因子 $e^{-m_i}$ 精确抵消。由此证明：**PagedAttention 仅改变了 K/V 的内存寻址路径，未改变 Attention 的数学定义**；实际执行时仅存在浮点加法结合律引起的极小舍入误差，绝非算法近似。

</div>

| 算子环节 | 标准连续 Attention | PagedAttention |
| :--- | :--- | :--- |
| K/V 内存寻址 | 直接按步长读取连续 K/V 张量 | 通过 `page_table` 间接寻址，逐页 Gather 离散 K/V |
| Softmax 归一化 | 一次性（或全局两遍）归一化 | 单遍流式 Online Softmax 分块递推与基准重标定 |
| 矩阵计算形态 | 整块 QK / PV 矩阵乘 | 逐页局部矩阵乘 + 运行态 $(m_i, \ell_i, O_i)$ 同步累积 |

### 非连续访存的 GPU 内核优化

尽管页表引入了一层间接寻址，现代 PagedAttention 内核（FlashInfer / FA3 / vLLM PagedAttention）通过三项 GPU 硬件级优化将额外开销压缩到可忽略水平：

1. **内存合并（Memory Coalescing）**：尽管不同物理页在 HBM 中离散分布，但单个 Token 的单个头向量（`head_dim = 128`，FP16/BF16 下恰好 `256 B`，覆盖 2 条 128 B Cache Line）在物理内存中严格连续。内核将同一 Warp 内的相邻线程映射到同一 Token 的相邻 `head_dim` 维度，确保每次全局内存事务满带宽合并读取。
2. **共享内存暂存（Shared Memory Staging）**：通过异步拷贝（如 Ampere `cp.async` 或 Hopper `TMA`）先将离散物理页的 K/V 批量预取至片上 SRAM，再在寄存器/SRAM 上完成密集点积，以计算流水线掩盖 HBM 离散寻址延迟。
3. **跨 KV 维度并行切分（SplitKV / FlashDecoding）**：Decode 阶段单请求 Query 长度仅为 1，单个 CTA 顺序遍历数千个物理页会导致 SM 利用率极低；内核将长序列的逻辑页列表切分为多个分片交由多个 CTA 并行计算局部 $(m, \ell, O)$，最后由 Reduction 核用完全相同的 Online Softmax 公式合并（详见 Part 3.1）。

---

## <span class="step-badge">05</span> `mini-sglang` 真实源码剖析：显存池、页表与分配器

理解原理后，我们直接切入 `mini-sglang` 的真实代码库，完整追踪一条请求从 **显存池初始化 → 页表槽位申请 → 分页物理分配 → K/V 写入 → Attention 查表 → 释放回收** 的全链路实现。涉及的核心文件包括：

- `python/minisgl/kvcache/base.py`：显存池与前缀缓存的抽象基类契约
- `python/minisgl/kvcache/mha_pool.py`：6D 物理 KV 张量池 `MHAKVCache`
- `python/minisgl/engine/engine.py`：HBM 容量探测、`page_table` 128B 对齐与 Dummy Page 保护
- `python/minisgl/scheduler/table.py`：请求槽位与全局 `page_table` / `token_pool` 管理器 `TableManager`
- `python/minisgl/scheduler/cache.py`：页表写入、空闲池管理与驱逐联动 `CacheManager`
- `python/minisgl/attention/fa.py`：Token 级全局页表向 Attention 内核页表的适配

### 物理 KV 张量的精确 6D 内存布局

在 `minisgl/kvcache/mha_pool.py` 中，`MHAKVCache` 用**一次连续的 `torch.empty` 调用**分配整块全局 KV 显存池，其精确张量形状为 6 维：

```text
_kv_buffer.shape = [2, num_layers, num_pages, page_size, local_kv_heads, head_dim]
                    │      │           │          │             │            │
                    │      │           │          │             │            └─ 最内层连续：单头维度 (如 128)，保障 Warp 合并访存
                    │      │           │          │             └─ 按 TP 切分后的本卡 KV 头数：div_even(num_kv_heads, tp_size)
                    │      │           │          └─ 每页 Token 数（默认 1；TRT-LLM 后端可为 16/32/64）
                    │      │           └─ 物理总页数：Engine 传入 (self.num_pages + 1)，含 1 个末尾 Dummy Page
                    │      └─ Transformer 层数：k_cache(layer_id) 直接切片返回 4D 连续视图
                    └─ 0 = Key Pool (_k_buffer), 1 = Value Pool (_v_buffer)
```

这一布局隐藏着三个精妙的工程细节：

1. **写入视图展平（Zero-Copy `.view`）**：调用 `store_kv(k, v, out_loc, layer_id)` 时，无需手动拆解 `(page_id, slot_offset)`。`MHAKVCache` 预先记录 `_storage_shape = (num_pages * page_size, local_kv_heads, head_dim)`，直接将单层 `_k_buffer[layer_id]` 零拷贝 `view` 成 Token 槽位一维扁平池，再交由 JIT 编译的 CUDA 核 `store_cache`（`minisgl/kernel/store.py`）以 `out_loc` 为目标槽位索引并行散射写入 K/V。
2. **容量自动探测与跨 TP 同步**：在 `Engine._determine_num_pages`（`minisgl/engine/engine.py`）中，系统先通过 `all_reduce(MIN)` 同步所有 TP Rank 的最小剩余显存（若各卡显存差超过 2 GiB 则直接报错终止），再严格计算单页占用字节数与可分配总页数：

$$
\text{cache\_per\_page} = 2 \times \text{num\_layers} \times \text{page\_size} \times \text{local\_kv\_heads} \times \text{head\_dim} \times \text{sizeof}(\text{dtype})
$$

$$
\text{num\_pages} = \left\lfloor \frac{\lfloor \text{memory\_ratio} \cdot M_{\text{free,init}} \rfloor - M_{\text{model}}}{\text{cache\_per\_page}} \right\rfloor
$$

3. **Dummy Page 与 128 字节页表对齐**：为了配合 **CUDA Graph** 将任意小 Batch 补齐（Pad）到预设静态 Batch Size 执行，引擎在初始化时做两处防御性设计：
   - KV 池实际申请 `num_pages + 1` 页，末尾多出的第 `num_pages` 号页（槽位起始 `num_tokens = num_pages * page_size`）专供 `dummy_req` 写入垃圾 K/V，**绝不污染有效请求数据，也不会触发 CUDA 非法显存访问（IMA）**；
   - 全局 `page_table` 形状为 `(max_running_req + 1, _align_up_32(max_seq_len))`，列数向上对齐到 32 的倍数（`32 × 4B = 128B`，严格对齐 GPU L2 Cache Line），最后一行 `page_table[max_running_req]` 全部填满 `num_tokens` 指向 Dummy Page。

### `TableManager`、`CacheManager` 与调度器协同数据流

在每一步调度（`Scheduler._prepare_batch`）中，三大组件协同完成一次分页前向的准备：

1. **请求准入分配行号（`TableManager`）**：`TableManager` 维护一个长度为 `max_running_reqs` 的空闲行栈 `_free_slots`。新请求进入时调用 `allocate()` 弹出一个行号 `table_idx`，请求结束时 `free(table_idx)` 归还。它同时持有 `page_table` 与同形状的 `token_pool`（GPU 端存放每个请求每个逻辑位置的 `token_id`，使 Overlap Scheduling 期间 GPU 可直接索引下一步输入，无需等待 CPU 同步）。
2. **增量分页分配（`CacheManager.allocate_paged`）**：对当前 Batch 中的每条请求，根据已缓存长度 `req.cached_len` 和本步目标长度 `req.device_len`，计算增量页区间 `[div_ceil(cached_len, page_size), div_ceil(device_len, page_size))`。`free_slots` 以页首槽位号对齐存放（例如 `page_size=2` 时为 `[0, 2, 4, ...]`）；若空闲页不足，自动调用 `prefix_cache.evict(...)` 从 RadixCache 驱逐未锁定前缀回收物理页。分配得到的页首经 `_page_to_token` 展开为连续槽位号，通过 `pin_memory` 异步写入 `page_table[table_idxs, offsets]`。
3. **生成写入定位 `batch.out_loc`**：在 `scheduler.py` 第 210 行，仅需一行张量高级索引 `batch.out_loc = self.engine.page_table[input_mapping]`，即可一次性取出本步所有待计算 Token 对应的物理 KV 写入槽位，传入 `MHAKVCache.store_kv`。
4. **Attention 后端页表适配（`attention/fa.py`）**：`FlashAttentionBackend.prepare_metadata` 从全局 `page_table` 切片提取当前 Batch 的活跃行；当 `page_size > 1` 时，按步长 `::self.page_size` 采样并执行 `div_(self.page_size, rounding_mode="floor")`，瞬间将 Token 级 raw location 转换为内核需要的块号。
5. **批量延迟释放与守恒自检**：`CacheManager` 提供 `lazy_free_region()` 上下文管理器，将单步结束时多条请求触发的 `_free` 收集到列表，退出上下文时合并为**单次 `torch.cat`**，避免高频小张量拼接开销；并在调度器空闲时调用 `check_integrity()` 校验显存守恒不变量：

$$
\text{len}(\text{free\_slots}) + \frac{\text{prefix\_cache.size\_info.total\_size}}{\text{page\_size}} \equiv \text{num\_pages}
$$

{% details 点击展开完整源码走读：base.py / mha_pool.py / table.py / cache.py %}

#### 1. `minisgl/kvcache/base.py`：物理池与前缀缓存接口解耦

```python
class BaseKVCachePool(ABC):
    @abstractmethod
    def k_cache(self, index: int) -> torch.Tensor: ...
    @abstractmethod
    def v_cache(self, index: int) -> torch.Tensor: ...
    @abstractmethod
    def store_kv(
        self, k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor, layer_id: int
    ) -> None: ...
    @property
    @abstractmethod
    def device(self) -> torch.device: ...
    @property
    @abstractmethod
    def dtype(self) -> torch.dtype: ...
    @property
    @abstractmethod
    def num_layers(self) -> int: ...
```

`BaseKVCachePool` 只关心**物理显存怎么存、怎么写**；前缀匹配、锁定引用计数与 LRU 驱逐策略全部隔离在 `BasePrefixCache` 接口（`match_prefix` / `insert_prefix` / `lock_handle` / `evict`）中，从而支持无痛切换 `naive` 与 `radix` 两种缓存策略。

#### 2. `minisgl/kvcache/mha_pool.py`：6D 物理 KV 显存池实现

```python
class MHAKVCache(BaseKVCachePool):
    def __init__(
        self,
        num_kv_heads: int,
        num_layers: int,
        head_dim: int,
        num_pages: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        tp_info = get_tp_info()
        # GQA 场景下若 num_kv_heads < tp_size，allow_replicate=True 允许复制 KV 头
        local_kv_heads = div_even(num_kv_heads, tp_info.size, allow_replicate=True)
        # 一次性分配 6D 物理连续显存池，避免多张量碎片
        self._kv_buffer = torch.empty(
            (2, num_layers, num_pages, page_size, local_kv_heads, head_dim),
            device=device,
            dtype=dtype,
        )
        self._num_layers = num_layers
        self._k_buffer = self._kv_buffer[0]
        self._v_buffer = self._kv_buffer[1]
        self._device = device
        # 扁平化写入视图：(total_slots, local_kv_heads, head_dim)
        self._storage_shape = (num_pages * page_size, local_kv_heads, head_dim)

    def k_cache(self, index: int) -> torch.Tensor:
        return self._k_buffer[index]  # 返回 [num_pages, page_size, local_kv_heads, head_dim]

    def v_cache(self, index: int) -> torch.Tensor:
        return self._v_buffer[index]

    def store_kv(
        self, k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor, layer_id: int
    ) -> None:
        from minisgl.kernel import store_cache
        # 通过 JIT CUDA 核按 out_loc 将本步算出的 k, v 并行写入物理槽位
        store_cache(
            k_cache=self._k_buffer[layer_id].view(self._storage_shape),
            v_cache=self._v_buffer[layer_id].view(self._storage_shape),
            indices=out_loc,
            k=k,
            v=v,
        )
```

#### 3. `minisgl/scheduler/table.py`：请求槽位与全局表管理器

```python
class TableManager:
    def __init__(self, max_running_reqs: int, page_table: torch.Tensor) -> None:
        self._max_running_reqs = max_running_reqs
        self._free_slots = list(range(max_running_reqs))  # 可分配的请求行号池
        self.page_table = page_table
        # 必须初始化为 0：CUDA Graph 的 dummy_req 也会从 token_pool 读取输入 token_id
        self.token_pool = torch.zeros_like(page_table, dtype=torch.int32)

    @property
    def available_size(self) -> int:
        return len(self._free_slots)

    def allocate(self) -> int:
        return self._free_slots.pop()

    def free(self, slot: int) -> None:
        self._free_slots.append(slot)
```

#### 4. `minisgl/scheduler/cache.py`：分页分配、驱逐与异步页表回填

```python
class CacheManager:
    def __init__(self, num_pages: int, page_size: int, page_table: torch.Tensor, type: str):
        device = page_table.device
        # free_slots 始终页对齐，如 page_size=2 时为 [0, 2, 4, ...]
        self.free_slots = torch.arange(num_pages, dtype=torch.int32, device=device) * page_size
        self.prefix_cache = create_prefix_cache(device=device, type=type)
        self.device = device
        self.num_pages = num_pages
        self.page_table = page_table
        self.page_size = page_size

    def allocate_paged(self, reqs: List[Req]) -> None:
        needed_pages = 0
        allocation_info: List[Tuple[int, int, int]] = []
        for req in reqs:
            first_page = div_ceil(req.cached_len, self.page_size)
            last_page = div_ceil(req.device_len, self.page_size)
            if last_page > first_page:
                needed_pages += last_page - first_page
                allocation_info.append((req.table_idx, first_page, last_page))
        if needed_pages > 0:
            allocated = self._page_to_token(self._allocate(needed_pages))
            _write_page_table(self.page_table, allocated, allocation_info, self.page_size)

    def _allocate(self, needed_pages: int) -> torch.Tensor:
        if needed_pages > (free_pages := len(self.free_slots)):
            # 空闲池不足时，按需触发 RadixCache LRU 驱逐并回收页首
            evicted = self.prefix_cache.evict((needed_pages - free_pages) * self.page_size)
            self.free_slots = torch.cat([self.free_slots, evicted[:: self.page_size]])
            assert len(self.free_slots) >= needed_pages, "Eviction did not free enough space."
        allocated = self.free_slots[:needed_pages]
        self.free_slots = self.free_slots[needed_pages:]
        return allocated

    def _page_to_token(self, pages: torch.Tensor) -> torch.Tensor:
        if self.page_size == 1:
            return pages
        # 将页首 [p*b] 展开为整页 Token 槽位 [p*b, p*b+1, ..., p*b+b-1]
        offsets = torch.arange(self.page_size, device=self.device, dtype=torch.int32)
        return (pages.unsqueeze(1) + offsets).flatten()
```

{% enddetails %}

### 从 `mini-sglang` 到生产级 SGLang 的演进对照

`mini-sglang` 完整保留了生产级 SGLang 显存子系统的核心骨架，便于直接映射到 SGLang 主干代码：

| 抽象层级 | `mini-sglang` 实现 | 生产级 SGLang 对应模块 | 生产级核心扩展 |
| :--- | :--- | :--- | :--- |
| 请求→槽位页表 | `TableManager`（`page_table`） | `ReqToTokenPool`（`req_to_token`） | 支持多模态/Speculative 多分支写回与更丰富的池复用统计 |
| 物理 KV 显存池 | `MHAKVCache`（`mha_pool.py`） | `MHATokenToKVPool` / `MLATokenToKVPool` | 支持 FP8 KV Cache 量化、DeepSeek **MLA** 压缩 Latent 缓存池（单向量合并存 $c_t^{KV}$ 与 $k_t^R$）、Hybrid/Mamba 状态池 |
| 空闲槽位分配器 | `CacheManager`（`free_slots`） | `TokenToKVPoolAllocator` / `PagedTokenToKVPoolAllocator` | 支持 CPU/Disk 分层卸载（**HiCache**）与 PD 分离跨机 RDMA KV 传输缓冲区注册 |

---

## <span class="step-badge">06</span> 工程总结与自测检验

### 核心工程要点

1. **逻辑与物理彻底解耦**：连续预分配引发 ~90% 内部碎片、不连续空洞导致外部碎片 OOM 以及无法前缀共享；分页机制通过 `Page / Slot / page_table` 三级映射，将外部碎片降为 $0$，内部碎片限制在至多 $b-1$ 个 Token 内。
2. **PagedAttention 数学严格等价**：通过 Online Softmax 维护共享基准的运行三元组 $(m_i, \ell_i, O_i)$，在离散物理页上单遍流式累积并动态重标定指数基准，最终约去公因子 $e^{-m_i}$，与连续标准 Attention 严格等价；性能靠 Warp 合并访存与 SRAM 预取掩盖延迟。
3. **Token 级统一页表是 RadixAttention 的基石**：`mini-sglang` 默认 `page_size = 1` 并将全局 `page_table` 统一按 Token 级 raw slot 编址，配以 `num_pages + 1` Dummy Page 与 128 B 缓存行对齐，既实现了零内部碎片与 CUDA Graph 安全执行，也为下一章基数树任意长度前缀复用铺平了道路。

### 自测思考题

1. 合上本章内容，完整画出一条请求从逻辑 Token 序列出发，经逻辑页划分、`page_table` 查表，到 `MHAKVCache` 6D 物理张量中具体 Slot 的地址翻译数据流。
2. 在分页抽象中，`Page/Block`、`Slot` 与 `page_table` 各自扮演什么角色？如果 `page_table` 中某个逻辑页对应的物理页号被错误篡改（例如指向了另一条活跃请求的物理页或越界页号），分别会引发什么后果？
3. PagedAttention 在非连续物理块上执行 Attention，为何与连续内存上的标准 Attention 严格数学等价？请从 Online Softmax 的更新公式出发，说明当新块局部最大值 $m_{i,j} > m_i$ 时，为何旧累积量 $\ell_i$ 与 $O_i$ 必须同步乘以同一个缩放因子 $e^{m_i - m_i'}$。

{% details 点击展开自测题参考解析 %}

1. **数据流链路**：Token 绝对位置 $p \to$ 逻辑页 $\lfloor p/b \rfloor$ 与块内偏移 $p \bmod b \to$ 查 `page_table[req.table_idx]` 得到物理页号 `physical_page`（在 `mini-sglang` 中当 $b=1$ 时直接得到物理槽位 `out_loc`）$\to$ 写入路径经 `_k_buffer[layer_id].view(num_pages * page_size, local_kv_heads, head_dim)[out_loc]` 由 `store_cache` CUDA 核并行写入；读取路径由 Attention 后端通过 `page_table` 定位 `[physical_page, slot_offset, :, :]` 执行逐页 Gather。
2. **角色与错误后果**：`Page/Block` 是物理显存分配与回收的最小等大单元；`Slot` 是页内单个 Token 的 K/V 向量位置；`page_table` 维护逻辑到物理的映射。若某条目被篡改为**其他活跃请求的物理页号**，读路径会混入无关上下文导致输出乱码（跨请求数据泄露），写路径更会覆盖他人 KV 缓存造成连锁污染；若被篡改为**越界页号**，GPU 内核解引用非法显存地址会直接触发 CUDA Illegal Memory Access（IMA）导致整个 Worker 进程崩溃（这也是 `mini-sglang` 专门预留 `num_pages + 1` Dummy Page 的原因）。
3. **同步重标定的必要性**：$\ell_i = \sum e^{\tilde{s} - m_i}$ 与 $O_i = \sum e^{\tilde{s} - m_i} v$ 共同依赖基准 $m_i$。当新块出现更大分数 $m_i' = \max(m_i, m_{i,j}) > m_i$ 时，将旧量乘以 $e^{m_i - m_i'} \in (0, 1)$ 可将每一旧项精确换算为 $e^{\tilde{s} - m_i'}$，而新块本身乘以 $e^{m_{i,j} - m_i'} = 1$（同样以 $m_i'$ 为基准），两者相加后循环不变式得以维持。若仅缩放 $\ell_i$ 而不缩放 $O_i$（或反之），分子与分母将处于不同指数基准，最终 $O_i / \ell_i$ 无法约去公因子 $e^{-m_i}$，导致输出尺度严重失真。

{% enddetails %}

---

### 参考资料

- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* ([arXiv:2309.06180](https://arxiv.org/abs/2309.06180))
- Milakov & Gimelshein, *Online Normalizer Calculation for Softmax* ([arXiv:1805.02867](https://arxiv.org/abs/1805.02867))
- `mini-sglang` 源码：`minisgl/kvcache/base.py`、`minisgl/kvcache/mha_pool.py`、`minisgl/scheduler/table.py`、`minisgl/scheduler/cache.py`、`minisgl/engine/engine.py`
