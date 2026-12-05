---
title: "Prefill / Decode 分离部署（PD Disaggregation）"
---

在单实例推理引擎（如 `mini-sglang`）中，Prefill 与 Decode 共享同一组 GPU 与同一个调度循环。当系统同时承载长上下文输入与高并发流式输出时，这两种截然不同的计算负载会在同一张卡上激烈争抢算力、显存带宽与调度时间片——长输入的一轮 Prefill 即可阻塞所有存量请求的 Decode，直接击穿延迟 SLO。**Prefill-Decode 分离（PD Disaggregation）**将推理的两个阶段物理拆解到独立节点池，并通过高速跨机互联搬运 KV Cache，从架构层面根除阶段间干扰。

<div class="guide-hero-grid">
  <div class="guide-card accent-red">
    <div class="guide-card-title">01 · 阶段干扰与 SLO 冲突</div>
    <p>Prefill 为算力密集型（Compute-bound），Decode 为访存密集型（Memory-bound）。同卡混部下 TTFT 与 P99 ITL 互相掣肘，Chunked Prefill 仅能折中而无法解耦。</p>
  </div>
  <div class="guide-card accent-blue">
    <div class="guide-card-title">02 · PD 池化与控制面握手</div>
    <p>Router 配对 Prefill Pool 与 Decode Pool，Bootstrap 协议提前在 D 端预留 KV 显存页表，两端各自保有完整权重并可独立配置 TP / DP / EP 甚至异构硬件。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">03 · 跨机 KV 传输引擎</div>
    <p>基于 GPUDirect RDMA、Mooncake Transfer Engine 与 NIXL 实现零拷贝页级直写；配合 Layer-wise 流水线重叠、KV 量化与前缀复用压缩搬运尾延迟。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">04 · 集群配比与收益边界</div>
    <p>基于输入/输出长度、缓存命中率与单节点吞吐推导 $N_P : N_D$ 配比，用队列水位定位瓶颈，并结合 DeepSeek-V3 96×H100 生产数据检验真实收益边界。</p>
  </div>
</div>

---

## <span class="step-badge">01</span> 同卡混部的结构性冲突：从 Roofline 错配到 Chunked Prefill 极限

### 1.1 Prefill 与 Decode 的负载特性分裂

一条 LLM 推理请求的生命周期包含两个物理特性完全相反的阶段：

- **Prefill 阶段（Compute-bound）**：一次性并行处理输入序列的全部 $S_{\mathrm{in}}$ 个 token，生成各层 KV Cache 并采样出首个输出 token。投影与 FFN 层呈现大尺寸矩阵乘（GEMM），算术强度随 $S_{\mathrm{in}}$ 迅速攀升，极易打满 GPU Tensor Core 算力。
- **Decode 阶段（Memory-bound）**：每轮迭代中，每条活跃请求仅输入 1 个新 token，计算量极小（接近 GEMV），却必须在每一步将完整的模型权重与全部历史 KV Cache 从 HBM 搬运至片上 SRAM。小 batch 下硬件瓶颈牢牢锁死在 HBM 显存带宽。

当这两种负载部署在同一组 GPU 上时，系统的两个核心服务等级目标（SLO）会产生直接冲突：

- **TTFT（Time To First Token）**：取决于新请求在 Prefill 队列的等待时间与 Prefill 计算耗时，希望尽快将大块输入打满 GPU 算力。
- **ITL（Inter-Token Latency）与 TPOT（Time Per Output Token）**：取决于存量请求相邻两个输出 token 的生成间隔，要求每一步 Decode 执行时间稳定且极短（例如 $\le 30\text{ ms}$）。

### 1.2 长 Prefill 引发的 ITL 尖峰与 TPOT 掩盖效应

假设请求 A 已经进入 Decode 阶段并稳定流式输出，此时请求 B 携带一份数万 token 的长文档到达。若同组 GPU 调度执行 B 的 Prefill，请求 A 必须挂起等待该次长计算完成，才能进入下一轮 Decode。

在客户端视角，请求 A 的前两个 token 正常吐出，第三个 token 却出现数百毫秒乃至秒级的明显停顿。需要特别注意观测指标的选择：

- **ITL（相邻 token 时间间隔）**：直接捕捉单步卡顿，P95 / P99 ITL 会立刻出现剧烈尖峰。
- **TPOT（全请求平均每 token 耗时）**：将一次长停顿均摊到整条回复的几百个输出 token 上，往往会掩盖瞬时卡顿，造成线上体验劣化但监控均值看似正常的盲区。

![同卡混部时长 Prefill 插入 Decode 轮次造成请求 A 停顿（ITL 尖峰）；PD 分离后两组设备分别承载新输入与存量生成](assets/images/part3/5-1-长Prefill与Decode等待.png)

### 1.3 `mini-sglang` 混部调度与 Chunked Prefill 的天花板

在 `mini-sglang` 的单调度器实现（`minisgl/scheduler/scheduler.py`）中，可以清晰看到同卡混部的调度约束：

```python
# minisgl/scheduler/scheduler.py (Scheduler._schedule_next_batch)
def _schedule_next_batch(self) -> ForwardInput | None:
    # 典型的 Prefill-first 策略：只要存在可调度的 Prefill，就优先抢占当前步
    batch = (
        self.prefill_manager.schedule_next_batch(self.prefill_budget)
        or self.decode_manager.schedule_next_batch()
    )
    return self._prepare_batch(batch) if batch else None
```

为了防止单条超长请求独占 GPU 过久，`minisgl/scheduler/prefill.py` 中的 `PrefillAdder._add_one_req` 引入了 **Chunked Prefill**：按 `token_budget`（对应配置 `max_extend_tokens`）将长输入截断为多个片段，尚未算完的片段封装为 `ChunkedReq`（其 `can_decode` 属性固定返回 `False`，不触发采样也不进入 `DecodeManager`），从而允许 Decode 在各 chunk 之间或混合批次（Mixed Batch）中穿插执行。

然而，Chunked Prefill 仅仅是**时间片切分**，并未改变两种负载争抢同一套硬件资源的本质，存在难以消除的工程权衡：

1. **Chunk 过小**：单步插入耗时可控、Decode 停顿变短，但长请求必须拆成更多轮次才能算完（拉长 TTFT）；更致命的是，每一轮 chunk 在计算 Attention 时都需要反复从 HBM 重读此前 chunk 已经生成的历史 KV Cache，导致额外访存放大（KV 重读复杂度达 $O(K^2)$，其中 $K$ 为分块数），同时小矩阵计算降低了 Tensor Core 利用率。
2. **Chunk 过大**：Prefill 算力效率恢复，但单轮前向延迟重新膨胀，Decode 请求的 P99 ITL 随之恶化。
3. **并行度与 Batch 策略强耦合**：Prefill 偏好适中的并行度与低通信开销，而 MoE / 大规模 Decode 往往需要极大的 Batch 配合大尺度 EP（Expert Parallelism）或 DP Attention 来摊薄权重访存成本。同卡混部迫使两阶段共享同一组并行拓扑，难以双双处于硬件甜点区。

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>同卡混部（无切分 / Prefill-first）</h4>
    <p><strong>优势</strong>：零 KV 跨机传输开销，仅需一份模型权重显存。</p>
    <p><strong>瓶颈</strong>：长输入直接阻塞全部存量 Decode，P99 ITL 随输入长度线性恶化，无法满足严苛流式 SLO。</p>
  </div>
  <div markdown=1 class="compare-card">
    <h4>同卡混部 + Chunked Prefill</h4>
    <p><strong>优势</strong>：控制单步前向时长，显著削峰 ITL，适合中小规模集群（如单机 1–8 卡）。</p>
    <p><strong>瓶颈</strong>：TTFT 与 ITL 仍受 <code>token_budget</code> 耦合牵制；长上下文多次分块引入 KV 重读；无法独立设置 P/D 并行度。</p>
  </div>
  <div markdown=1 class="compare-card">
    <h4>PD 分离部署（Disaggregation）</h4>
    <p><strong>优势</strong>：物理隔离 P/D 干扰，独立调优并行拓扑、Batch 大小乃至异构硬件，显著提升满足双 SLO 的有效吞吐（Goodput）。</p>
    <p><strong>代价</strong>：两端均需存储完整权重；引入跨节点 KV Cache 传输带宽与延迟开销；需要集群级路由与弹性配比。</p>
  </div>
</div>

---

## <span class="step-badge">02</span> PD 分离系统架构：Prefill Pool、Decode Pool 与 Bootstrap 协同

### 2.1 按推理阶段分工，而非按模型层切分

PD 分离将集群划分为两个职责单一的计算池：

- **Prefill Pool（P 端）**：专职接收新请求，高吞吐完成输入序列的 Prefill 计算并产出各层 KV Cache 及第 1 个输出 token。
- **Decode Pool（D 端）**：专职承接已完成 Prefill 的请求，在不受长输入突发打扰的前提下维持高并发、低抖动的逐 token 生成。

<div markdown=1 class="intuition-box">
<p class="box-label">核心机制辨析：PD 分离 vs Pipeline Parallelism（PP）</p>

**PP 切分的是模型层**（例如前 40 层放节点 1、后 40 层放节点 2），每条请求在 Prefill 和 Decode 阶段都要串联穿过所有节点，整个部署仅保留 1 份模型权重。

**PD 分离切分的是推理阶段**：P 端与 D 端**各自运行完整模型的所有层**，因此各自都需要持有一份完整的模型权重。模型单卡放不下时，P 池与 D 池内部可以**独立选用不同的并行策略**——例如在 DeepSeek-V3 部署中，P 端可采用较小规模的 `TP/EP` 降低跨节点 All-to-All 延迟，D 端则采用大尺度 `DP Attention + EP72` 撑大并发 Batch 以吃满 HBM 带宽。甚至可以采用**异构 PD 分离**：高算力芯片部署 P 池，大显存/高显存带宽芯片部署 D 池。
</div>

### 2.2 控制面与数据面解耦：一条请求的完整生命周期

在 SGLang 的生产级 PD 分离架构（`sglang/srt/disaggregation/`）中，一次推理请求由 **Router（网关调度器）**、**Bootstrap 控制通道** 与 **KV Transfer 数据通道** 协同完成：

1. **路由配对（Router / Load Balancer）**：请求进入集群后，Router 依据当前 P 池与 D 池的队列水位、运行负载以及前缀缓存命中信息（Cache-Aware Routing），为该请求成对选定一个目标 P 实例和一个目标 D 实例，并分配全局唯一的配对标识（`bootstrap_room`）及 D 端 Bootstrap 通信地址。
2. **异步握手与显存预留（Bootstrap Control Plane）**：在数据搬运发生前，P 端与 D 端通过轻量级控制通道建立握手。D 端的预分配队列在本地 `TokenToKVPool` 中提前为该请求申请好接收所需的物理显存页（`kv_indices`），并将目标 GPU 显存基址与页偏移元数据回报给 P 端。这一步避免了数据面传输时的临时缓冲区拷贝。
3. **Prefill 计算与首字生成（P 端）**：P 端执行前向计算，填满该输入序列对应的全层 KV Cache，并完成**第 1 个输出 token 的采样**。首 token 可直接返回给前端或随元数据交接给 D 端。
4. **KV Cache 跨节点交接（Data Plane）**：P 端通过高性能传输引擎将输入对应的 KV Cache 直接写入 D 端已预留好的物理显存槽位，并通知 D 端传输完成。交接结束后，P 端即可释放该请求的活动锁（但前缀 KV 仍可留存于 P 端 RadixCache / HiCache 供后续请求复用），立即腾出空间处理下一条输入。
5. **持续自回归生成（D 端）**：D 端确认 KV 全部就绪后，将请求移入本地运行队列，利用接收到的历史 KV 与第 1 个 token 计算出**第 2 个 token**；此后每轮 Decode 新生成的 KV 均直接追加写入 D 端本地显存池，直到触发 EOS 或达到 `max_tokens`。

![请求经由 Router 分配 P 与 D：P 计算输入 KV 与首个 token 并交接给 D，D 承接历史 KV 继续逐 token 生成；两端各自部署完整模型](assets/images/part3/5-2-请求经过P与D.png)

{% details 点击展开：SGLang PD 分离双端异步队列状态机与 mini-sglang 架构对照 %}

将单机混部的 `mini-sglang` 扩展到生产级 SGLang PD 分离，核心改动在于将原本耦合在单一 `Scheduler` 内的请求生命周期，拆分为 P 端与 D 端两个**非阻塞多阶段流水线状态机**：

| 状态阶段 | `mini-sglang`（同卡混部） | SGLang P 实例（Prefill Worker） | SGLang D 实例（Decode Worker） |
|---|---|---|---|
| **入口接收** | `PrefillManager.add_one_req` 入队 | `BootstrapQueue`：并发等待与 D 端完成房间号与显存地址握手 | `PreallocQueue`：检查本地 KV Pool 余量，预分配页表 `kv_indices` 并回传地址 |
| **前向计算** | `Scheduler._schedule_next_batch` 混部调度 | `WaitingQueue -> RunningBatch`：专注大 batch Prefill 计算并采样首个 token | `TransferQueue`：等待 P 端单边 RDMA 写完并收到完成信号（不阻塞正在跑的 Decode Batch） |
| **阶段交接** | 无需搬运，直接将 `Req` 加入 `DecodeManager` | `InflightQueue`：异步下发 KV 传输并追踪完成回调，完成后解锁/释放槽位 | `WaitingQueue -> RunningBatch`：将 KV 就绪请求并入现有 Decode Batch，生成第 2 个至最后一个 token |
| **关键工程约束** | 依赖 `overlap_loop` 掩盖 CPU 调度开销 | 必须避免传输队列反压堵死 Prefill 计算流，需合理设置 `inflight` 上限 | 必须确保 `PreallocQueue` 预留页数计入可用显存预算，防止高并发预分配引发 OOM |

在 SGLang 实现中（参见 `python/sglang/srt/disaggregation/prefill.py`），P 端在 Prefill 完成采样得到首 token 后，不需要阻塞 GPU 计算流等待网络搬运完成，而是将发送句柄挂入后台传输线程池/异步队列，立刻启动下一批请求的 Prefill，实现**请求级计算与通信重叠**。

{% enddetails %}

---

## <span class="step-badge">03</span> 跨节点 KV Cache 传输引擎：耗时建模、后端选型与流水线重叠

PD 分离消除了同卡算力-带宽争抢，但引入了全新的系统瓶颈：**跨节点 KV Cache 搬运**。如果网络带宽不足或传输调度低效，P 端算完的请求会在交接环节排起长队，不仅拉高首字后第二字的等待延迟，还会长期占住两端显存无法释放。

### 3.1 KV 传输体积与耗时量化建模

<div markdown=1 class="formula-card">
<p class="box-label">公式推导：单请求 KV Cache 体积与跨机传输耗时</p>

对于采用 MHA 或 GQA 架构的 Transformer 模型，设总层数为 $L$、每层 KV 头数为 $n_{\mathrm{kv}}$、单头维度为 $d_{\mathrm{head}}$、KV 存储精度为 $b_{\mathrm{dtype}}$ 字节（BF16/FP16 为 $2\text{ B}$，FP8/INT8 为 $1\text{ B}$），则输入长度为 $S_{\mathrm{in}}$ 的单条请求所产生的历史 KV Cache 总字节数为：

$$
S_{\mathrm{KV}} = 2 \cdot L \cdot n_{\mathrm{kv}} \cdot d_{\mathrm{head}} \cdot S_{\mathrm{in}} \cdot b_{\mathrm{dtype}}
$$

以典型的 **70B GQA-8 模型**（如 Llama-3-70B：$L = 80,\; n_{\mathrm{kv}} = 8,\; d_{\mathrm{head}} = 128,\; b_{\mathrm{dtype}} = 2\text{ B}$）为例，单 token 的 KV 体积为：

$$
s_{\mathrm{tok}} = 2 \times 80 \times 8 \times 128 \times 2 = 327{,}680\text{ B} = 320\text{ KiB}
$$

当输入长度 $S_{\mathrm{in}} = 4096$ 时，单请求需搬运 $S_{\mathrm{KV}} \approx 1.25\text{ GiB}$（约 $1.34\text{ GB}$）；若输入为 $32\text{K}$ 长文档，单请求 KV 体积即高达 $10\text{ GiB}$。

而采用 **MLA（Multi-Head Latent Attention）** 架构的模型（如 DeepSeek-V3，$L=61$，压缩潜在维度 $d_c = 512$、解耦 RoPE 维度 $d_R = 64$，不再分开存多头 K/V），单 token KV 体积大幅缩减为：

$$
s_{\mathrm{tok}}^{\mathrm{MLA}} = L \cdot (d_c + d_R) \cdot b_{\mathrm{dtype}} = 61 \times (512 + 64) \times 2 \approx 70.3\text{ KiB}
$$

相比同体量 GQA 模型直接降低数倍，这也是 DeepSeek-V3 在大规模 PD 分离下网络压力显著可控的核心结构优势之一。

给定实际需要传输的字节量 $S_{\mathrm{transfer}}$ 与链路实测有效带宽 $B_{\mathrm{effective}}$，单次搬运耗时可估算为：

$$
T_{\mathrm{transfer}} \approx \frac{S_{\mathrm{transfer}}}{B_{\mathrm{effective}}} + T_{\mathrm{ctrl}}
$$

其中 $T_{\mathrm{ctrl}}$ 为控制面握手与元数据包往返开销（局域网 RDMA 下通常 $< 1\text{ ms}$）。
</div>

代入具体数值即可感受带宽的决定性影响：传输 $1\text{ GiB}$ KV Cache 时，若链路有效带宽达到 $20\text{ GiB/s}$，搬运耗时约 $50\text{ ms}$；一旦链路带宽降为 $5\text{ GiB/s}$（或 4 条请求并发争抢同一张 $20\text{ GiB/s}$ 网卡），搬运耗时立即翻四倍至 $200\text{ ms}$。在 D 端收齐所需 KV 之前，该请求无法生成第 2 个 token。

![传输相同 1 GiB KV Cache 时，有效带宽 20 GiB/s 与 5 GiB/s 下的传输耗时对比（50 ms vs 200 ms，未计入排队开销）](assets/images/part3/5-3-KV传输量与带宽.png)

### 3.2 跨节点 KV 传输后端：GPUDirect RDMA、Mooncake 与 NIXL

传统的 TCP/IP Socket 传输必须走 `GPU HBM -> Host DRAM -> 内核协议栈 -> NIC -> 对端 NIC -> 内核协议栈 -> Host DRAM -> GPU HBM` 路径，不仅延迟高、CPU 占用大，还会打爆 PCIe 带宽，完全无法胜任高并发 PD 分离。生产级 SGLang 依赖以下三层技术栈实现微秒级、零拷贝的跨机 KV 传输：

| 传输技术 / 后端 | 架构定位 | 核心数据通路与机制 | 工程优势与适用场景 |
|---|---|---|---|
| **GPUDirect RDMA** | 底层硬件与驱动能力 | 网卡（InfiniBand / RoCEv2）经 PCIe Switch 或 NVSwitch 直接 DMA 读写 GPU HBM，彻底旁路 CPU 与 Host 内存 | 物理层零拷贝基石；单卡配 400Gbps（50 GB/s）IB 网卡时，实测有效带宽可达 40–45 GB/s |
| **Mooncake Transfer Engine** | SGLang 主力分布式 KV 传输引擎 | 基于 RDMA Verbs/UCX 封装单边 `RDMA Write/Read`，原生支持**多网卡聚合并发（Multi-Rail）**、拓扑感知路由与非连续 Paged KV 块的批量异步提交 | 专为非连续页表布局优化，在大规模集群（如 96×H100 DeepSeek-V3 生产部署）下具备极高吞吐与低尾延迟 |
| **NVIDIA NIXL** | 统一异构传输抽象层（Inference Xfer Library） | 向上提供统一的异步传输原语，向下插件化对接 UCX（RDMA/NVLink）、GDS（NVMe 显存直连）与多级存储介质 | 屏蔽 Paged KV 碎片地址、跨介质（HBM/DRAM/SSD）及异构并行拓扑（如 P 端 TP4 到 D 端 TP8）的布局映射差异 |

<p markdown=1 class="takeaway"><strong>工程法则：</strong>评估 PD 互联不能只看单向网卡标称峰值（如 400GbE = 50 GB/s），而要实测<strong>多请求并发 + Paged 非连续显存块</strong>下的聚合有效带宽。当 P 端与 D 端的 TP 切分度不同（例如 P 用 TP4、D 用 TP8）时，KV 需要在传输层按 Head 维度做重排（Scatter/Gather），必须使用支持细粒度分散聚集的 Mooncake 或 NIXL 后端，避免退化为大量小包写操作把网卡打挂。</p>

### 3.3 压缩传输等待的三大优化方向

从公式 $T_{\mathrm{transfer}} \approx S_{\mathrm{transfer}} / B_{\mathrm{effective}}$ 出发，工程上通过「重叠隐藏」「量化减量」「前缀差分」三管齐下，将 KV 传输对端到端延迟的影响压到最低。

#### 1. Full Transfer vs Layer-wise Pipeline Transfer（按层流水线重叠）

- **Full Transfer（整包集中传输）**：P 端执行完模型全部 $L$ 层的 Prefill 后，再一次性将所有层的 KV Cache 发出。此时请求在交接点的等待时间为串行累加：

  $$
  T_{\mathrm{e2e}}^{\mathrm{full}} = T_{\mathrm{prefill}} + T_{\mathrm{transfer}}
  $$

- **Layer-wise Pipeline Transfer（按层流水线传输）**：Transformer 的每一层是顺序计算的。当 P 端刚算完第 $\ell$ 层（$\ell = 1, 2, \dots, L$）的 KV Cache 并写入页池后，无需等待后续层完成，立刻在独立的传输流/异步 RDMA 队列上发起第 $\ell$ 层 KV 的发送，与 GPU 上的第 $\ell+1$ 层前向计算并行重叠。

<div markdown=1 class="formula-card">
<p class="box-label">公式推导：Layer-wise Pipeline 的隐藏收益</p>

设单层 Prefill 计算耗时为 $t_c = T_{\mathrm{prefill}} / L$，单层 KV 传输耗时为 $t_x = T_{\mathrm{transfer}} / L$。在理想按层流水线中，第 $1$ 层算完后触发传输，每一步的节拍由 $\max(t_c, t_x)$ 决定，端到端从开始 Prefill 到 D 端收齐全部 $L$ 层 KV 的总耗时为：

$$
T_{\mathrm{e2e}}^{\mathrm{pipe}} = t_c + (L - 1)\cdot \max(t_c,\; t_x) + t_x = \max\left(T_{\mathrm{prefill}},\; T_{\mathrm{transfer}}\right) + \frac{\min\left(T_{\mathrm{prefill}},\; T_{\mathrm{transfer}}\right)}{L}
$$

当链路足够快、满足 $t_x \le t_c$（即 $T_{\mathrm{transfer}} \le T_{\mathrm{prefill}}$）时，前 $L - 1$ 层的网络传输完全被后续层的 GPU 计算掩盖，暴露在关键路径上的仅剩**最后 1 层的传输耗时 $T_{\mathrm{transfer}} / L$**（对于 80 层模型，相当于将暴露的传输延迟压缩至原来的 $1/80$）。
</div>

#### 2. KV Cache 低精度量化（少传一半字节）

在 P 端与 D 端均支持低精度 Attention 后端（如 FlashInfer / FA3 FP8）的前提下，将 KV Cache 从 BF16/FP16 量化为 **FP8（E4M3/E5M2）** 或 INT8，$b_{\mathrm{dtype}}$ 直接减半，跨节点传输体积 $S_{\mathrm{transfer}}$ 与传输耗时 $T_{\mathrm{transfer}}$ 同步减半，同时两端显存池可容纳的并发上下文容量翻倍。

#### 3. 与 RadixCache / HiCache 协同：区分「少算」与「少传」

结合上一章介绍的分层前缀缓存（HiCache），PD 分离环境下的前缀复用存在两个不同层次的收益：

- **仅 P 端命中前缀（含从 HiCache Host DRAM / Disk 恢复）**：P 端免去了长文档的重复 Prefill 计算，大幅降低 P 池算力负载；但只要 D 端显存中不存在这份前缀副本，P 端**仍然需要将完整的复用前缀 KV + 新问题后缀 KV 一并搬运给 D 端**。
- **P/D 双端均有兼容前缀且协议支持差分传输**：Router 通过 Cache-Aware 路由将追问请求定向到已缓存相同前缀的 D 实例；握手阶段双方比对已命中前缀长度，传输引擎**仅搬运 D 端缺失的增量后缀 KV**，从而同时实现「P 端少算」与「链路少传」。

![前缀复用对 KV 传输的影响：仅 P 命中时省计算但仍需全量传前缀；D 端也存在兼容前缀且协议支持时，仅传增量缺失部分](assets/images/part3/5-4-前缀复用与KV传输.png)

---

## <span class="step-badge">04</span> 集群配比数学（$N_P : N_D$ 推导）与交互计算器

拆分为两个独立池后，最核心的运维决策就是：**在一个固定规模的集群里，应该分配多少节点给 P 池（$N_P$）、多少节点给 D 池（$N_D$）？**两端配比失衡会直接造成一侧严重排队、另一侧昂贵 GPU 大量空转。

### 4.1 稳态吞吐均衡与多维约束方程

<div markdown=1 class="formula-card">
<p class="box-label">公式推导：Prefill / Decode 集群配比 $N_P : N_D$</p>

设集群面临的请求到达率为 $\lambda$（req/s），业务平均输入长度为 $S_{\mathrm{in}}$，平均输出长度为 $S_{\mathrm{out}}$，P 端前缀缓存（RadixCache + HiCache）平均命中率为 $h \in [0, 1)$。则系统每秒必须完成的实际计算需求为：

- **等效输入计算需求**：$\Phi_P = \lambda \cdot (1 - h)\, S_{\mathrm{in}}$（input tokens/s）
- **输出生成需求**：$\Phi_D = \lambda \cdot S_{\mathrm{out}}$（output tokens/s）

设单个 P 节点（在满足 TTFT SLO 前提下）的实测吞吐为 $R_P$（input tokens/s），单个 D 节点（在满足 ITL SLO 前提下）的实测吞吐为 $R_D$（output tokens/s）。为保证两池均不发散排队，需满足：

$$
N_P \cdot R_P \ge \lambda \cdot (1 - h)\, S_{\mathrm{in}}, \qquad N_D \cdot R_D \ge \lambda \cdot S_{\mathrm{out}}
$$

在两池负载恰好达到均衡的临界点，取等号相除，即可消去到达率 $\lambda$，得到最优集群节点配比：

$$
\frac{N_P}{N_D} = \frac{(1 - h)\, S_{\mathrm{in}}}{S_{\mathrm{out}}} \cdot \frac{R_D}{R_P}
$$

与此同时，整个集群的配比方案还必须通过两道**硬性物理校验**：

1. **跨池聚合带宽校验**：设 D 端差分复用率为 $h_D \le h$，单 token KV 字节数为 $s_{\mathrm{tok}}$，则 P 池向 D 池的总聚合有效带宽 $B_{\mathrm{cluster}}$ 必须满足：

   $$
   B_{\mathrm{cluster}} \ge \lambda \cdot (1 - h_D)\, S_{\mathrm{in}} \cdot s_{\mathrm{tok}}
   $$

2. **模型副本与显存水位校验**：P 端和 D 端都必须先扣除完整模型权重显存 $M_{\mathrm{weight}}$，剩余显存才能用于 KV Cache；D 端还必须额外预留传输中的双份暂存与后续生成增长空间（$S_{\mathrm{in}} + S_{\mathrm{out}}$）。若现有卡数刚够勉强装下一份模型权重，则不具备做 PD 分离的物理基础。
</div>

从公式中可以一眼看出业务形态如何主导 $N_P : N_D$ 配比：

- **输入长、输出短（$S_{\mathrm{in}} \gg S_{\mathrm{out}}$，如长文档摘要/RAG 问答）**：若缓存命中率不高，分子 $(1-h)S_{\mathrm{in}}$ 极大，需要分配更多节点给 **P 池**。
- **输入短、输出长（$S_{\mathrm{out}}$ 大，如长文写作、推理模型长 CoT 生成）**：请求长期驻留 D 池逐 token 生成，分母 $S_{\mathrm{out}}$ 主导，需要将绝大多数节点配给 **D 池**。
- **高前缀缓存命中率（$h \to 1$，如多轮对话 / 共享长系统提示词）**：$(1-h)$ 急剧缩小，P 端计算量断崖式下降，所需 P 节点数量大幅减少。

### 4.2 交互计算器：探索长度、带宽与 $N_P : N_D$ 配比关系

拖动下方的平均输入长度 $S_{\mathrm{in}}$、平均输出长度 $S_{\mathrm{out}}$ 与 RDMA 互联带宽滑块，实时观察 70B GQA-8 模型（单 token 320 KiB KV）的单请求传输体积、跨机耗时以及建议的 Prefill / Decode 节点配比变化：

<div class="interactive-widget" data-widget="sgl-pd-disagg"></div>

### 4.3 线上动态调优：基于队列水位的瓶颈定位法则

静态公式提供初始配比，线上流量分布会随时间漂移。工程实践中可直接观测三个关键队列的积压位置来判断扩容方向：

| 观测现象（排队位置） | 根因定位 | 调优动作 |
|---|---|---|
| **P 池入口队列积压**，D 池计算与显存有明显空余 | 输入 Prefill 算力不足 | 增加 P 节点数量（调大 $N_P / N_D$）；开启或扩大 HiCache 提高命中率 $h$ |
| **P 池很快算完且空闲**，D 池并发跑满、ITL 上升或预分配阻塞 | Decode 显存容量或生成吞吐不足 | 增加 D 节点数量（调小 $N_P / N_D$）；对 D 端启用 FP8 KV 量化或更大规模 DP/EP |
| **P 已算完、D 有空余**，但大量请求滞留 `Inflight / Transfer` 队列 | 跨节点 KV 传输成为瓶颈 | 检查 RDMA 网卡拥塞、PCIe 拓扑（GPU-NIC 亲和性）、开启多轨并发与 Layer-wise 传输 |

---

## <span class="step-badge">05</span> 适用场景边界与 DeepSeek-V3 生产基准拆解

### 5.1 什么场景值得启用 PD 分离？

PD 分离并非在所有规模和流量下都优于同卡混部。下表归纳了三类典型业务场景的决策边界：

| 业务场景 | 核心矛盾 | PD 分离的收益与风险评估 |
|---|---|---|
| **高并发长文档问答 / RAG** | 新文档 Prefill 持续打断存量用户的流式输出 | **高度适用**：彻底消除 ITL 尖峰；需重点保障 RDMA 带宽并配合 HiCache / 差分传输控制长文档 KV 搬运耗时 |
| **长回答 / 长思维链（CoT）推理** | 请求长时间停留在 Decode，D 端显存与吞吐成为瓶颈 | **高度适用**：可将大部分集群配给 D 池（配合大 Batch + DP/EP），用少量 P 节点专职处理输入 |
| **低并发短问短答 / 小集群（单机 1–4 卡）** | 单组 GPU 利用率本就不高，模型副本冗余成本高 | **不建议分离**：一侧空闲一侧偶发排队会拉低整体利用率，平白增加双份权重显存与一次跨机 KV 传输延迟，优先用 Chunked Prefill |

### 5.2 DeepSeek-V3 生产实测解析（96×H100 + InfiniBand）

SGLang 团队在 2025 年 5 月发布的 DeepSeek-V3 大规模部署报告中，在单节点 8×H100、节点间 InfiniBand 互联的集群上给出了 PD 分离结合大尺度专家并行（EP）的实测吞吐：

| 推理阶段 | 节点与并行配置 | 测试输入长度 | 每节点有效吞吐 |
|---|---|---|---|
| **Prefill Pool** | 4 个节点（32×H100），EP32 | 2K tokens | **54,543 input token/s** |
| **Decode Pool** | 9 个节点（72×H100），EP72 | 2K tokens | **22,282 output token/s** |

我们可以立刻用第 4 节推导的配比公式对这组真实生产数据做一次**反向校验**：

$$
\frac{(1 - h)\, S_{\mathrm{in}}}{S_{\mathrm{out}}} = \frac{N_P}{N_D} \cdot \frac{R_P}{R_D} = \frac{4}{9} \times \frac{54{,}543}{22{,}282} \approx 1.09
$$

这意味着这套 `4P : 9D` 集群在无前缀缓存命中（$h = 0$）、输入 $2\text{K}$ 时，恰好可以无积压地支撑平均输出约 $1.84\text{K}$ tokens 的重度长生成业务；若真实线上存在 $50\%$ 的前缀缓存命中率（$h = 0.5$），则只需不到一半的 P 节点即可匹配同等 D 池吞吐，或支撑长达 $3.6\text{K}$ 输入 / $1.8\text{K}$ 输出的混合负载。同时，得益于 DeepSeek-V3 的 MLA 紧凑 KV 结构与 400Gbps InfiniBand RDMA，单节点级跨池 KV 传输得以保持在低延迟区间。

<div markdown=1 class="intuition-box">
<p class="box-label">实验归因警示：不要把整套系统的 5.2× 全部归功于 PD 分离</p>

原报告指出，上述 Decode 端每节点吞吐相对传统 TP16 基线最高提升约 **5.2 倍**。从性能工程视角必须清醒地认识到：这一结果同时叠加了 **PD 分离**、**EP72（消除 MoE 权重重复读取、大幅降低单卡权重显存）** 以及**因此释放出的超大 Decode Batch** 等多项系统优化，且两阶段是假设对端资源充足分别测得的峰值。

如果要严格孤立评估 **PD 分离本身** 的净收益，必须控制变量：
1. **固定总 GPU 数量与硬件拓扑**（例如同为 16 卡或 32 卡集群）；
2. **固定单实例并行策略、量化精度与 Attention 后端**（如统一 FP8 与 FA3）；
3. **固定真实请求到达分布（输入/输出长度分布 + 泊松到达率）**，对比「混部 + Chunked Prefill」与「PD 分离」在**同时满足相同 TTFT 与 P99 ITL 双 SLO 约束**下的最大有效吞吐（Goodput）。
</div>

---

## <span class="step-badge">06</span> 工程自测题与参考解析

尝试先独立推导以下 6 道问题，再展开参考解析核对思路与数值结果：

1. 一条长文档请求到来后，已有对话出现一次明显停顿，但整条请求的平均 TPOT 变化不大。应该查看什么指标？Chunked Prefill 与 PD 分离分别怎样缓解这个问题？
2. 描述一条请求从进入 P 到在 D 上生成第 2 个 token 的完整过程。第 1 个 token 在哪里产生？P 与 D 是否分别负责模型的一半层？
3. 某请求需要传输 $2\text{ GiB}$ KV Cache，有效带宽为 $10\text{ GiB/s}$。忽略其他开销，传输约需多久？若有效带宽因多请求并发竞争降为一半，会发生什么？
4. 分别判断以下三个场景是否值得优先尝试 PD 分离，并说明还需要确认哪些工程条件：
   - 长文档问答请求持续到达，已有用户的流式输出经常停顿；
   - 少量短问短答，单组 GPU 大部分时间空闲；
   - 服务持续生成长回答，D 已经排满，P 仍有大量空闲。
5. 公开 benchmark 结果同时使用了 PD、EP 和更大的 batch。能否把相对 TP 基线的全部加速归因于 PD？如果要单独评测 PD 的净收益，应固定哪些实验条件？
6. P 从 HiCache 恢复了某份文档的前缀 KV，而 D 没有该前缀。省下了什么，哪些数据仍需搬运？若想进一步少传 KV，还需要什么系统支持？

{% details 点击展开：6 道工程自测题完整参考解析 %}

1. **观测指标与缓解机制对比**：
   - 应优先监控 **ITL（特别是 P95 / P99 ITL）** 而非平均 TPOT，因为单次长停顿会被整条回复的总输出 token 数摊薄。
   - **Chunked Prefill** 将长输入按 `token_budget` 切分为多块，允许存量 Decode 穿插执行，削平单次 ITL 尖峰；但仍共卡争抢资源，切块过小会拉长 TTFT 并放大 KV 重读开销。
   - **PD 分离** 将长输入物理隔离到独立的 P 池执行，D 池完全不受新请求 Prefill 抢占，从根本上解耦 TTFT 与 ITL。

2. **请求端到端流转与权重部署**：
   - 流程：Router 选定配对的 P 与 D 实例 $\rightarrow$ Bootstrap 控制面握手，D 端预分配本地 KV 物理页槽位并回传地址 $\rightarrow$ P 端执行完整 Prefill 并采样生成 **第 1 个 token** $\rightarrow$ P 端经 RDMA 传输引擎将输入对应的全层 KV Cache、首 token 与请求元数据写入 D 端预留槽位 $\rightarrow$ D 端确认就绪后，利用收到的历史 KV 与第 1 个 token 执行首次 Decode，生成 **第 2 个 token**。
   - 第 1 个 token 产生于 **P 端**。
   - 两端**不是**各负责一半模型层（那是 PP）；P 与 D 各自承载完整的模型所有层，并持有完整权重副本。

3. **KV 传输耗时与带宽竞争计算**：
   - 忽略控制面开销时：$T_{\mathrm{transfer}} \approx \frac{2\text{ GiB}}{10\text{ GiB/s}} = 0.2\text{ s} = 200\text{ ms}$。
   - 若因多请求共享网卡导致单请求有效带宽减半至 $5\text{ GiB/s}$，传输耗时直接翻倍至 **$400\text{ ms}$**。如果 P 端持续以高于网络消化速率的速度产出 KV，请求会在交接队列积压，同时占用 P/D 双端显存，导致首字到第二字的延迟飙升甚至触发显存背压。

4. **三类场景的适用性判定**：
   - **持续长文档问答且流式输出常停顿**：**值得优先尝试**。需进一步确认集群规模是否足够拆出两份完整模型权重、节点间是否具备 RDMA 高速互联、以及长文档 KV 体积（是否可结合 MLA/FP8 KV 量化或 Layer-wise 传输控制搬运耗时）。
   - **少量短问短答且单组 GPU 空闲**：**不值得分离**。混部时 GPU 尚未打满，拆分不仅无法换取显著延迟收益，还会造成资源割裂（闲置率更高）、额外消耗一份权重显存并凭空增加 KV 跨机传输延迟。
   - **持续长回答且 D 已排满、P 大量空闲**：**适用 PD 分离，但当前 $N_P : N_D$ 配比失衡**。应缩减 P 池比例、将更多节点划拨给 D 池（提高 $N_D / N_P$），并确认 D 端瓶颈究竟是显存容量（可开 FP8 KV/多机扩容）还是单卡生成带宽（可引入更大规模 DP Attention / EP）。

5. **性能归因与控制变量方法**：
   - **不能**将 5.2× 全部归因于 PD 分离，因为大尺度 EP 与更大 Decode Batch 同样贡献了巨大的权重访存摊薄与算力利用率提升。
   - 单独评估 PD 净收益时，必须固定：**总 GPU 数量与互联拓扑、模型与量化精度、单实例并行策略/Attention 后端、以及相同的请求长度分布与到达流量**，在统一的 TTFT + P99 ITL 双 SLO 门限下，比较混部（调优后的 Chunked Prefill）与 PD 分离的最高 Goodput。

6. **PD 分离与 HiCache 协同机制**：
   - P 端从 HiCache 恢复前缀后，省下了该文档前缀的 **Prefill 重算耗时与 GPU 算力**。
   - 因为 D 端没有该前缀副本，P 端**仍需将完整的文档前缀 KV + 新提问的增量 KV 全部传输给 D 端**。
   - 若要进一步“少传”，需要三项协同支持：**Cache-Aware Router**（将请求路由到已缓存相同前缀的 D 实例）、**D 端本地 RadixCache / HiCache 持久化保留该前缀**，以及 **Bootstrap 与传输协议支持前缀匹配后的差分增量传输**（仅搬运 D 端缺失的后缀 KV）。

{% enddetails %}

---

## 参考资料

- [SGLang 官方文档：Prefill-Decode Disaggregation](https://docs.sglang.io/docs/advanced_features/pd_disaggregation)
- [SGLang 源码参考：`sglang/srt/disaggregation/prefill.py`（首 token 与 KV 异步交接）](https://github.com/sgl-project/sglang/blob/0c2e211930c10117beb4c52591bffe237525afdf/python/sglang/srt/disaggregation/prefill.py)
- [SGLang 团队技术博客：Deploying DeepSeek with PD Disaggregation and Large-Scale Expert Parallelism on 96 H100 GPUs (2025-05-05)](https://www.lmsys.org/blog/2025-05-05-large-scale-ep/)
- [SGLang 官方文档：Quantized KV Cache](https://docs.sglang.io/docs/advanced_features/quantized_kv_cache)
- [SGLang 官方文档：Benchmark and Profiling](https://docs.sglang.io/docs/developer_guide/benchmark_and_profiling)
- `mini-sglang` 混部调度对照源码：`minisgl/scheduler/scheduler.py`、`minisgl/scheduler/prefill.py`
