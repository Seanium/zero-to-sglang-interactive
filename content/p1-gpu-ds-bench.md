---
title: "GPU 硬件、核心数据结构与 Benchmark"
---

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · GPU 架构与 SIMT 执行模型</div>
    <p>从 A100（GA100）的 GPC→TPC→SM 物理拓扑、Tensor Core 矩阵乘加与 2:4 稀疏，到 Warp 调度、分支发散与 HBM/SRAM 四级存储层次。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · Roofline、CUDA Stream 与 Graph</div>
    <p>用算术强度拐点量化 Prefill（GEMM）与 Decode（GEMV）硬件瓶颈，结合 <code>mini-sglang</code> 源码剖析双流异步重叠与 CUDA Graph 消除 Launch 开销。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · KV Cache 与引擎核心数据结构</div>
    <p>推导 KV Cache 数学来源与显存账本，直击多请求碎片痛点，全景拆解 <code>Req</code>、<code>Batch</code>、<code>MHAKVCache</code>、<code>RadixPrefixCache</code> 与 ZMQ 队列。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · Serving Benchmark 与压测方法论</div>
    <p>构建 TTFT / TPOT / ITL / Goodput 与 P99 尾延迟指标体系，掌握 Poisson 到达建模、<code>sglang.bench_serving</code> 四层工具链及 9 大压测误区。</p>
  </div>
</div>

要从零构建并优化高性能 LLM 推理引擎，必须同时打通三个底层维度：**硬件执行底座（GPU）**、**内存与请求组织（数据结构）**以及**量化观测体系（Benchmark）**。任何调度策略或内核优化的收益，最终都取决于它是否对齐了 GPU 的计算/访存边界、是否消除了 KV Cache 的碎片与冗余，以及能否在受控的压测基准上被复现验证。

---

## <span class="step-badge">01</span> GPU 架构基础：从图形管线到 A100 计算底座

### 1.1 GPU 的演进与 CPU / GPU 设计哲学差异

在通用计算（GPGPU）兴起之前，GPU 的核心任务是实时 3D 图形光栅化渲染。三维模型由海量三角形图元构成，显存中仅存储三角形顶点坐标，而边线插值与内部像素着色需要针对数百万个像素执行相互独立且结构一致的乘加运算。

![图 1. 3D 模型由大量三角形图元构成，顶点与像素插值天然具备大规模数据并行特征](assets/images/part1/3-1-3D模型和三角形的计算.png)

这一负载特征驱动了 GPU 硬件架构从固定图形管线向通用并行计算平台的演进：

| 演进阶段 | 时间 | 关键里程碑与架构特性 | 代表硬件 |
| :--- | :--- | :--- | :--- |
| **纯显示与固定加速** | 1980s–1998 | IBM CGA/VGA 仅负责帧缓冲输出；1992 ATi Mach32、1994 3DLabs Glint300SX、1996 3dfx Voodoo 开启专用 3D 加速卡时代，各厂商接口割裂 | ATi Mach32 / Voodoo |
| **GPU 正式定义** | 1999 | NVIDIA 发布 GeForce 256，首次提出 **GPU** 概念，集成硬件 T&L（坐标变换与光照），单芯片接管 80% 以上 3D 计算 | GeForce 256 |
| **可编程与统一渲染** | 2001–2012 | 2001 DirectX 8 引入可编程着色器；2006 G80（Tesla 架构）合并顶点/像素着色器为**统一渲染架构**并发布 **CUDA**，开启 GPGPU 时代；随后 Fermi（FP64/ECC）、Kepler（高能效）持续演进 | GeForce 8800 GTX / GTX 280 / GTX 480 / GTX 680 |
| **深度学习与 AI 引擎** | 2012–至今 | 2012 AlexNet 验证 GPU 训练深度神经网络的压倒性算力优势；Volta 起引入专用 **Tensor Core**，围绕 CUDA/cuDNN 构建起现代 LLM 训练与推理底座 | V100 / A100 / H100 / B200 |

![图 2. CPU 与 GPU 晶体管预算分配对比：控制与缓存主导 vs 计算单元（ALU）主导](assets/images/part1/3-2-GPU和CPU的结构.png)

CPU 与 GPU 在架构上没有绝对优劣，而是针对**单任务低延迟**与**大批量高吞吐**两种截然不同的目标分配芯片面积（晶体管预算）：

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>CPU：延迟优化（Latency-Oriented）</h4>
    <ul>
      <li><strong>芯片面积分配</strong>：大量晶体管投入复杂的控制逻辑（分支预测、乱序执行、推测执行）与多级大容量缓存（L1/L2/L3）。</li>
      <li><strong>核心规模</strong>：通常 4–64 个重型核心，单核单线程时钟频率与 IPC 极高。</li>
      <li><strong>擅长负载</strong>：强依赖复杂条件分支、串行控制流与低延迟响应的任务（如推理引擎中的 HTTP 路由、分词、Scheduler 调度决策）。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>GPU：吞吐优化（Throughput-Oriented）</h4>
    <ul>
      <li><strong>芯片面积分配</strong>：仅保留极简控制单元，将绝大多数面积铺设给数千个算术逻辑单元（ALU）与专用矩阵乘法单元（Tensor Core）。</li>
      <li><strong>核心规模</strong>：如 A100 拥有 6,912 个 FP32 CUDA 核心与 432 个 Tensor Core，以<strong>流式多处理器（SM）</strong>为基本扩展单元。</li>
      <li><strong>擅长负载</strong>：深度学习中的密集矩阵乘加（GEMM/GEMV）；通过海量硬件线程零开销切换隐藏访存延迟，追求整批任务的总完成时间最短。</li>
    </ul>
  </div>
</div>

### 1.2 A100（GA100）物理形态与芯片拓扑

以数据中心主力卡 **NVIDIA A100 PCIe 80GB** 为例（双槽全高长 267 mm、300 W TDP、被动散热、无视频输出接口），拆解从板卡到芯片内部的物理组织：

![图 3. A100 80GB PCIe 拆除散热器后的 PCB 正面，标注 GA100 GPU 裸片、HBM2e 显存堆栈、PCIe 4.0 x16 金手指与 NVLink 桥接接口（摄影：Stas Bekman，2022）](assets/images/part1/3-3-A100-80GB-PCB.svg)

- **封装与互连**：中央 GA100 裸片采用 7 nm 工艺、集成 542 亿晶体管、面积 826 $\text{mm}^2$，周围紧邻的 **HBM2e 显存堆栈**通过同一封装内的硅中介层（Silicon Interposer）高密度互连；下沿通过 **PCIe 4.0 x16** 与主机 CPU 通信，上沿提供三组 **NVLink** 桥接接口用于多卡高速张量并行（TP）通信。
- **芯片分拣（Chip Binning）**：完整 GA100 设计包含 **8 个 GPC、64 个 TPC、128 个 SM** 与 6 个 HBM2 堆栈。由于 542 亿晶体管芯片难以保证 100% 良率，量产 A100 80GB 屏蔽了 1 个 GPC 及另外 2 个 TPC（共屏蔽 20 个 SM）和 1 个 HBM 堆栈，实际启用 **7 个 GPC、54 个 TPC、108 个 SM** 与 5 个活跃 HBM2e 堆栈。

![图 4. 完整 GA100 芯片架构拓扑（8 GPC / 128 SM）；量产 A100 启用 108 个 SM](assets/images/part1/3-4-GPU核心的架构.png)

自顶向下，A100 80GB 的四级物理层级为：
1. **GPC（Graphics Processing Cluster）**：7 个；
2. **TPC（Texture Processing Cluster）**：每个 GPC 含 7 或 8 个，共 54 个；
3. **SM（Streaming Multiprocessor，流式多处理器）**：每个 TPC 含 2 个，共 **108 个**；
4. **计算核心**：每个 SM 含 64 个 FP32 CUDA 核心（+ 64 个 INT32 核心、32 个 FP64 核心）和 4 个第三代 Tensor Core，全卡合计 **6,912 个 FP32 CUDA 核心**与 **432 个 Tensor Core**。

![图 5. A100 单个 SM（流式多处理器）内部微架构：4 个处理分区、4 个 Warp 调度器、CUDA Core、Tensor Core、256 KB 寄存器文件与 192 KB L1/共享内存](assets/images/part1/3-5-SM的架构.png)

SM 是 GPU 中将逻辑线程块映射到物理硬件并独立执行调度的原子单元。A100 每个 SM 内部划分为 **4 个对称分区**，每个分区配备 1 个 Warp 调度器、1 个指令分发单元、16 个 FP32 + 16 个 INT32 + 8 个 FP64 CUDA 核心以及 1 个第三代 Tensor Core，每时钟周期可并行发射 4 条独立指令给不同 Warp；4 个分区共享 SM 内 **192 KB 的 L1 缓存 / 共享内存（Shared Memory）**，并拥有 **256 KB 寄存器文件**。

### 1.3 Tensor Core：矩阵乘加与 2:4 结构化稀疏

通用 CUDA 核心一次指令执行标量乘加（FMA），而 **Tensor Core** 是专为深度学习矩阵乘加（MMA，Matrix Multiply-Accumulate，即 $D = A \times B + C$）设计的专用电路。它采用 **Warp-Level** 协同编程模型：单个 Warp 内的 32 个线程共同将数据从显存/共享内存加载至寄存器，由 Tensor Core 在极少时钟周期内完成整块子矩阵乘加。

A100 第三代 Tensor Core 引入了 **TF32**（8 位指数 + 10 位尾数，兼具 FP32 动态范围与 FP16 尾数精度，FP32 累加）以及 **2:4 结构化稀疏（Structured Sparsity）**——要求权重矩阵每连续 4 个元素中至少有 2 个为 0。硬件加载时自动按压缩格式仅读取非零值与 2-bit 索引，直接跳过零值乘加，使等效吞吐翻倍：

| 数值精度 | 稠密（Dense）峰值算力 | 2:4 结构化稀疏峰值算力 | 典型用途与说明 |
| :--- | :--- | :--- | :--- |
| **INT8** | 624 TOPS | 1,248 TOPS | 8 位整型低精度推理量化 |
| **FP16 / BF16** | **312 TFLOPS** | **624 TFLOPS** | LLM 训练与推理主力半精度（BF16 动态范围更稳） |
| **TF32** | 156 TFLOPS | 312 TFLOPS | FP32 输入自动加速，FP32 累加 |
| **FP64** | 19.5 TFLOPS | 19.5 TFLOPS（不支持稀疏） | 高精度科学计算（消费级显卡通常阉割此单元） |

---

## <span class="step-badge">02</span> SIMT 执行模型、多级内存层次与 CUDA Stream / Graph

### 2.1 Block / Warp / Thread 三级调度与 SIMT 模型

当 CPU 启动一个 GPU Kernel 时，任务网格（Grid）按 **Block → Warp → Thread** 三级粒度逐层映射到硬件上执行：

![图 6. SM 的执行模型：Grid 中的 Block 静态分配至各个 SM，SM 内部按 32 线程的 Warp 为单位由 SIMT 调度器分发执行](assets/images/part1/3-6-SM的执行.png)

- **Block（线程块）**：程序员定义的线程组织单位。**一个 Block 必须完整驻留在同一个 SM 上执行，不可跨 SM 拆分**；Block 内所有线程共享分配给该 Block 的共享内存，并可通过 `__syncthreads()` 同步。
- **Warp（线程束）**：SM 硬件调度的**最小执行单位**，固定由 **32 个连续编号的线程**组成。A100 每个 SM 最多同时驻留 **64 个活跃 Warp**（2,048 个线程），由 4 个 Warp 调度器各自管理 16 个 Warp。
- **Thread（线程）**：最细粒度的执行单元，拥有**私有寄存器**（A100 每线程最多 255 个 32-bit 寄存器），通过 `threadIdx` 与 `blockIdx` 计算自身负责的数据索引。

![图 7. 执行模型的内存可见性视图：Thread 独占寄存器，Block 内共享 Shared Memory，跨 Block 通信必须经由 Global Memory](assets/images/part1/3-7-内存模型.png)

NVIDIA GPU 采用 **SIMT（Single Instruction, Multiple Threads，单指令多线程）** 执行模型：Warp 调度器取回一条指令并广播给 Warp 内 32 个线程，各线程在独立寄存器上操作各自数据。它与 CPU 的向量指令 **SIMD（如 AVX-512）** 存在本质差异：

| 对比维度 | SIMT（GPU） | SIMD（CPU AVX 等） |
| :--- | :--- | :--- |
| **执行粒度** | 32 个逻辑独立线程，各自维护程序计数器（PC，Volta+ 独立线程调度）与私有寄存器状态 | 单条向量指令驱动固定宽度的向量通道，共享同一 PC |
| **条件分支** | **原生支持线程级分支**（`if/else`、循环），由硬件掩码管理 | 需显式向量掩码或标量化处理，复杂分支编写困难 |
| **硬件调度** | 硬件 Warp 调度器在零上下文切换开销下轮换活跃 Warp，掩盖访存延迟 | 依赖编译器向量化与 CPU 乱序执行窗口 |

<div markdown=1 class="intuition-box">
<p class="box-label">核心机制 · Warp Divergence（线程束发散）与延迟隐藏</p>

1. **Warp Divergence**：当同一 Warp 内的 32 个线程遇到条件分支（如 `if (tid % 2 == 0)`）并走向不同路径时，SM 无法在同一周期让两条指令同时执行，只能通过 **Active Mask** 先屏蔽不满足条件的线程执行 `if` 分支，再翻转掩码串行执行 `else` 分支。严重发散会使有效算力直接腰斩，因此高性能 CUDA/Triton Kernel 必须尽量保证同一 Warp 内控制流一致。
2. **零开销 Warp 切换（Latency Hiding）**：由于所有驻留 Warp 的寄存器上下文常驻 SM 片上寄存器文件，不需要像 CPU 那样压栈/出栈保存上下文。当 Warp A 发起 HBM 访存进入 stall 等待时，Warp 调度器在**下一个时钟周期**立刻切换发射就绪的 Warp B 指令，只要 SM 占用率（Occupancy）足够高，数百周期的显存延迟即可被完全隐藏。
</div>

### 2.2 四级内存层次：HBM 与片上 SRAM 的带宽延迟鸿沟

受限于物理布线距离与芯片面积，GPU 内部构建了“越近越快但越贵越小、越远越大但越慢”的四级存储层次：

![图 8. GPU 四级存储层次的访问周期对比与 GA100 裸片物理布局（绿色为 SM、蓝色为片上 L2 缓存、边缘为 HBM2e PHY 物理接口电路）](assets/images/part1/3-8-GPU的内存模型.png)

| 存储层级 | 物理位置 | A100 80GB 容量 | 典型带宽 | 访问延迟（参考 CS336） | 管理方式与可见性 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Register File（寄存器文件）** | SM 内紧邻计算核心 | 256 KB / SM | 片上最高（>100 TB/s 级） | ~0–1 周期 | 编译器自动分配；**线程私有**；单线程寄存器用量直接限制 SM 最大驻留 Warp 数 |
| **L1 Cache / Shared Memory（片上 SRAM）** | SM 内部 | 合计 192 KB / SM（Shared Memory 最高可配 164 KB） | ~19 TB/s 级（全卡聚合） | L1 约 33 周期；Shared Memory 读/写 23 / 19 周期 | L1 硬件自动管理；Shared Memory 显式编程（`__shared__`），**Block 内共享** |
| **L2 Cache（二级缓存）** | GPU 裸片中央 | 40 MB（全卡共享） | ~5 TB/s（约为 V100 的 2.3×） | ~200 周期 | 硬件自动管理；**所有 SM 共享的数据总枢纽**，所有 HBM 访存必经 L2 |
| **Global Memory（全局显存 HBM2e）** | GPU 裸片外、同封装硅中介层互连 | 80 GB | **~2 TB/s**（PCIe 80GB 约 1.94–2.0 TB/s） | **~290 周期** | 显式分配（`cudaMalloc`）；**全卡所有线程可见**，存放模型权重、KV Cache 与激活 |

GPU 内存系统的设计同样服从吞吐优先原则，与 CPU 内存层次形成鲜明对比：

| 特性 | GPU（A100 80GB） | CPU（Xeon 级服务器处理器） |
| :--- | :--- | :--- |
| **主存带宽** | ~2 TB/s（HBM2e） | 数百 GB/s（DDR5 多通道） |
| **片上缓存控制** | **Shared Memory 手动管理**（显式 Tiling 与合并访存） | L1/L2/L3 缓存对软件完全透明自动管理 |
| **每线程寄存器数** | 最多 **255 个**（支持深度流水线与大 tile 累加） | x86-64 通用寄存器仅 16 个 |
| **延迟处理策略** | 通过海量 Warp 切换**隐藏延迟** | 通过巨型多级缓存与硬件预取**降低延迟** |
| **一致性模型** | Block 内共享内存显式同步，跨 Block 弱一致性 | 硬件维护严格的全局缓存一致性协议（MESI 等） |

<p markdown=1 class="takeaway"><strong>工程法则：</strong>HBM 访存（~290 周期）比片上 Shared Memory（~20 周期）慢一个数量级以上，而带宽更是相差近 10 倍。FlashAttention、算子融合（Kernel Fusion）与矩阵分块（Tiling）的本质完全一致：<strong>把数据从慢速 HBM 一次性搬进片上 SRAM/寄存器，在片上把乘加、Softmax、归一化全部算完再写回 HBM，最大化数据复用、最小化 HBM 读写字节数</strong>。</p>

### 2.3 Roofline 模型与 LLM 推理在 GPU 上的执行流程

**Roofline 模型**用**算术强度（Arithmetic Intensity, $I$）**把硬件峰值算力与显存带宽统一到同一张双对数坐标中，直接判定任意算子是受限于算力还是受限于带宽：

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 算术强度与 Roofline 拐点（Ridge Point）</p>

设某算子执行的总浮点运算量为 $\text{FLOPs}$，需要从 HBM 读写的总字节数为 $\text{Bytes}$，则其算术强度定义为：

$$
I = \frac{\text{FLOPs}}{\text{Bytes}} \quad (\text{单位：FLOPs/Byte})
$$

在峰值算力为 $P_{\text{peak}}$、HBM 带宽为 $\text{BW}_{\text{HBM}}$ 的 GPU 上，实际可达性能上限与硬件拐点 $I_{\text{ridge}}$ 为：

$$
P_{\text{achievable}} = \min\!\left(P_{\text{peak}},\; I \times \text{BW}_{\text{HBM}}\right), \qquad I_{\text{ridge}} = \frac{P_{\text{peak}}}{\text{BW}_{\text{HBM}}}
$$

代入 **A100 PCIe 80GB（FP16/BF16 稠密）** 参数：$P_{\text{peak}} = 312\text{ TFLOPS}$，$\text{BW}_{\text{HBM}} \approx 2.0\text{ TB/s}$：

$$
I_{\text{ridge}}^{\text{A100-FP16}} = \frac{312 \times 10^{12}}{2.0 \times 10^{12}} = 156\text{ FLOPs/Byte}
$$

- 当 $I < 156$ 时，算子处于斜坡区，性能被 HBM 带宽锁死（**Memory-Bound**）；
- 当 $I \ge 156$ 时，算子处于平顶区，性能达到 Tensor Core 算力上限（**Compute-Bound**）。
</div>

考虑一层线性投影 $Y = X W$（$X \in \mathbb{R}^{M \times K}$，$W \in \mathbb{R}^{K \times N}$，FP16 每元素 2 字节，权重参数量远大于小批量激活）：
- 计算量 $\text{FLOPs} = 2 M K N$；
- 权重搬运量 $\text{Bytes} \approx 2 K N$（读取一次权重矩阵）；
- 算术强度 $I \approx \frac{2 M K N}{2 K N} = M$（即参与该次矩阵乘法的 **Token 总数**！）。

这一简单推导直接解释了 LLM 推理在 GPU 上的两阶段撕裂以及为何 LLM 推理离不开 GPU：
1. **CPU-GPU 协作链路**：模型加载时权重常驻 GPU HBM；请求到达后，CPU 完成分词并通过 PCIe 4.0 x16 发送 `token_ids`，随后发起 Kernel Launch 指定 Grid/Block 规模；GPU 调度器将输出矩阵分块（Tiling）派发至各 SM，SM 按 **HBM → Shared Memory → 寄存器 → Tensor Core → 写回 HBM** 完成全层前向，中间激活始终留在显存中。
2. **Prefill vs Decode 的本质分野**：

| 阶段 | 核心计算形式 | 有效矩阵行数 $M$ | 算术强度 vs 拐点 | 硬件瓶颈 | 典型优化方向 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Prefill（预填充）** | 批量矩阵乘法（**GEMM**） | 整段 Prompt 长度（如 $M = 1024$） | $I \gg I_{\text{ridge}}$（**Compute-Bound**） | **Tensor Core 算力** | FlashAttention、Chunked Prefill、Prefix/Radix Caching、FP8 矩阵乘 |
| **Decode（解码）** | 矩阵-向量乘法（**GEMV**）或极瘦 GEMM | 当前并发批大小 $B$（单请求 $M=1$） | $I \approx B \ll I_{\text{ridge}}$（**Memory-Bound**） | **HBM 显存带宽**（每步搬运全部权重 + 历史 KV Cache） | Continuous Batching 增大 $B$、KV Cache、W4/FP8 权重量化、投机解码、CUDA Graph |

### 2.4 CUDA Stream 与 CUDA Graph：消除 Decode 的 CPU 气泡

在 Decode 阶段，当 Batch Size 较小（如 $B \le 32$）或模型层数较多（32–80 层）时，单个 GPU Kernel 的执行时间往往只有 **5–20 $\mu\text{s}$**，而 Python 侧通过 PyTorch 调度一次 CUDA Kernel Launch 的开销也在 **5–15 $\mu\text{s}$** 量级。此时会出现严重的 **CPU-Bound Launch 气泡**：GPU 算完一个 Kernel 后空转等待 CPU 下发下一个 Kernel。现代推理引擎（包括 `mini-sglang` 与生产级 SGLang）通过 **CUDA Stream** 与 **CUDA Graph** 双管齐下彻底消除这一开销：

1. **CUDA Stream（异步执行流与多流重叠）**：
   - CUDA Stream 是 GPU 上按 FIFO 顺序执行的异步命令队列；不同 Stream 中的操作（如 H2D/D2H 数据拷贝与前向计算）可由硬件引擎并发重叠执行。
   - 在 `mini-sglang` 中，系统显式维护**两条独立 CUDA Stream**：
     - `Engine.stream`（`minisgl/engine/engine.py`）：专职执行模型前向传播、采样与 `next_tokens_gpu.to("cpu", non_blocking=True)` 异步回传，并打点 `copy_done_event = torch.cuda.Event(); copy_done_event.record(self.stream)`；
     - `Scheduler.stream`（`minisgl/scheduler/scheduler.py`）：专职准备下一轮 Batch 的页表写入、输入索引搬运等元数据操作，通过 `self.engine.stream.wait_stream(self.stream)` 建立轻量级流间依赖，从而实现 **Overlap Scheduling**（GPU 计算第 $t$ 步的同时，CPU 异步准备第 $t+1$ 步元数据并处理第 $t-1$ 步输出）。

2. **CUDA Graph（静态计算图录制与单次重放）**：
   - **核心原理**：在服务启动预热阶段，将整个 Decode 前向步骤中数百个细碎 Kernel（RMSNorm、RoPE、QKV 投影、Attention、FFN、AllReduce）的启动序列与依赖关系录制（Capture）为一个不可变的 `torch.cuda.CUDAGraph` 对象；线上推理时 CPU 只需将新一批输入拷贝进固定的静态显存缓冲区，调用一次 `graph.replay()` 即可由 GPU 硬件调度器自主连续执行整张计算图，将数百次 CPU Launch 开销压缩为 **1 次**。
   - **工程约束与对策**：CUDA Graph 要求输入张量形状与显存地址完全静态不变，且不能包含动态 CPU-GPU 同步控制流。因此 `mini-sglang` 的 `GraphRunner`（`minisgl/engine/graph.py`）仅针对 **Decode 阶段**启用 CUDA Graph（Prefill 因序列总长高度动态变化而走 Eager 模式），并预录离散档位 `cuda_graph_bs = [1, 2, 4, 8, 16, ..., max_bs]`，运行时用 `dummy_req` 将任意真实 batch 向上补齐（Pad）到最近档位，同时通过 `pool = graph.pool()` 让所有档位共享同一块 CUDA Graph 内存池以节省显存。

{% details 点击展开：mini-sglang GraphRunner 与双流异步执行核心源码（engine/graph.py & engine/engine.py） %}
```python
# 节选自 minisgl/engine/graph.py：静态缓冲区与离散档位 CUDA Graph 录制/重放
@dataclass
class GraphCaptureBuffer:
    input_ids: torch.Tensor   # [max_graph_bs], 固定显存地址
    out_loc: torch.Tensor     # [max_graph_bs], KV Cache 写入槽位
    positions: torch.Tensor   # [max_graph_bs], RoPE 位置索引
    logits: torch.Tensor      # [max_graph_bs, vocab_size]

    def copy_from(self, batch: Batch) -> None:
        _slice = slice(batch.padded_size)
        self.input_ids[_slice] = batch.input_ids
        self.out_loc[_slice] = batch.out_loc
        self.positions[_slice] = batch.positions

class GraphRunner:
    def _capture_graphs(self, max_seq_len: int, vocab_size: int, model: BaseLLMModel):
        pool = None
        # 从大到小录制（如 160, 152, ..., 8, 4, 2, 1），复用同一个 memory pool
        for bs in sorted(self.graph_bs_list, reverse=True):
            graph = torch.cuda.CUDAGraph()
            batch = Batch(reqs=[self.dummy_req] * bs, phase="decode")
            batch.padded_reqs = batch.reqs
            self.attn_backend.prepare_for_capture(batch)
            self.buffer.set_batch(batch)
            with get_global_ctx().forward_batch(batch):
                self.buffer.logits[:bs] = model.forward()  # 先 warmup 一次
                with torch.cuda.graph(graph, pool=pool, stream=self.stream):
                    self.buffer.logits[:bs] = model.forward()
            if pool is None:
                pool = graph.pool()  # 共享内存池，避免多图重复占显存
            self.graph_map[bs] = graph

    def replay(self, batch: Batch) -> torch.Tensor:
        self.buffer.copy_from(batch)                   # 仅原地拷贝输入元数据
        g = self.graph_map[batch.padded_size]
        self.attn_backend.prepare_for_replay(batch)    # 更新 Attention 静态 metadata
        g.replay()                                     # 单次 CPU 调用触发全层 GPU 计算
        return self.buffer.logits[: batch.size]        # 切出有效请求（丢弃 dummy padding）
```

```python
# 节选自 minisgl/engine/engine.py：Engine.forward_batch 的流执行与异步 D2H 拷贝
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
    next_tokens_cpu = next_tokens_gpu.to("cpu", non_blocking=True)  # 异步 D2H 拷贝
    copy_done_event = torch.cuda.Event()
    copy_done_event.record(self.stream)                             # 记录完成事件，无阻塞同步
    return ForwardOutput(next_tokens_gpu, next_tokens_cpu, copy_done_event)
```
{% enddetails %}

---

## <span class="step-badge">03</span> 推理的核心数据结构：KV Cache 原理与显存账本

明确了 GPU 硬件的算力与显存边界后，下一步是审视 LLM 推理中最核心、最消耗显存的动态状态——**KV Cache**。在长上下文（32K–1M tokens）与高并发 Agent 场景下，KV Cache 往往迅速超越模型权重，成为制约最大并发与系统吞吐的首要瓶颈。

### 3.1 Attention 机制中的 KV Cache 来源与作用

在 Transformer 每一层的自注意力计算中，位置 $t$ 的隐藏状态 $h_t$ 经线性投影得到三个向量：

$$
q_t = h_t W_q, \quad k_t = h_t W_k, \quad v_t = h_t W_v
$$

- **Query ($q_t$)**：当前 token 向历史上下文发起检索的查询向量，仅用于本步注意力打分，后续生成不再复用，因此**无需缓存**。
- **Key ($k_t$)** 与 **Value ($v_t$)**：分别编码每个 token 的索引特征与内容语义；在因果注意力（Causal Attention）下，后续所有位置 $t' > t$ 的生成都要反复读取此前全部历史 token 的 $K_{1:t}$ 与 $V_{1:t}$。

![图 9. Prefill 阶段：一次性并行计算整个 Prompt 序列的 Q、K、V，并将每层的初始 K、V 写入 KV Cache](assets/images/part1/4-1-KVCache的来源Prefill.png)

![图 10. Decode 阶段：每步仅计算新生成 token 的 q、k、v，将新 k、v 追加到历史缓存，再与全部历史 K、V 执行因果注意力](assets/images/part1/4-2-KVCache的来源Decode.png)

由于 Transformer 共 $L$ 层且每层投影矩阵 $(W_k^{(\ell)}, W_v^{(\ell)})$ 独立，KV Cache 必须按层分别保存：

$$
\text{KV Cache} = \left[\left(K^{(1)}, V^{(1)}\right),\; \left(K^{(2)}, V^{(2)}\right),\; \dots,\; \left(K^{(L)}, V^{(L)}\right)\right]
$$

当解码推进到第 $t+1$ 步时，引擎仅对新 token 执行一次 embedding 与线性投影，将 $k_{t+1}, v_{t+1}$ 追加至缓存并完成注意力计算：

$$
K_{1:t+1} = \text{concat}(K_{1:t}, k_{t+1}), \quad V_{1:t+1} = \text{concat}(V_{1:t}, v_{t+1})
$$

$$
o_{t+1} = \text{softmax}\!\left(\frac{q_{t+1} K_{1:t+1}^\top}{\sqrt{d_h}}\right) V_{1:t+1}
$$

若不缓存历史 $(K, V)$，每生成一个新 token 都必须把长度为 $t$ 的全部历史重新过一遍所有层的 $W_k, W_v$ 投影与前序 FFN，单步计算复杂度从 $O(t)$ 恶化为 $O(t^2)$，整句生成复杂度从 $O(N^2)$ 恶化为 $O(N^3)$。KV Cache 用**空间换时间**，把历史 token 的状态计算复用率提升至 100%。

### 3.2 KV Cache 完整生命周期与数值手算推演

一次推理请求中，KV Cache 经历完整的四阶段生命周期：

$$
\text{显存槽位分配} \longrightarrow \text{Prefill 批量写入（命中前缀则跳过计算）} \longrightarrow \text{Decode 逐字读取与追加} \longrightarrow \text{释放归还空闲池或保留供后续复用}
$$

- **请求结束与回收**：当生成 EOS、触发 `max_tokens` 或客户端取消时，引擎递减该请求所引用物理页/块（Page/Block）的引用计数；若未启用前缀缓存，引用归零的物理页立即归还全局空闲池；若启用 Prefix Caching / RadixAttention，则该批物理页继续驻留在缓存树中等待后续请求复用，直至显存紧张时按 LRU 策略淘汰。

{% details 点击展开：极简 1 层单头模型数值手算——从 "I love AI" 到生成 "very" 的完整 KV Cache 生命周期 %}
设定词表大小 $V=10$，隐藏维度 $d_h=4$，1 层单头注意力，为凸显数据流设 $W_Q = W_K = W_V = I_4$ 并省略 RoPE/RMSNorm/FFN。

**1. Prefill 阶段（输入 Prompt：`"I love AI"`，3 个 token）**

输入嵌入矩阵 $X \in \mathbb{R}^{3 \times 4}$ 为：

$$
X = Q_{1:3} = K_{1:3} = V_{1:3} =
\begin{bmatrix}
1 & 0 & 1 & 0 \\
0 & 1 & 1 & 0 \\
1 & 1 & 0 & 1
\end{bmatrix}
$$

引擎将 $K_{1:3}, V_{1:3}$ 写入初始 KV Cache，随后施加因果掩码 $M$（上三角为 $-\infty$）并除以 $\sqrt{d_h} = 2$：

$$
S = \frac{Q K^\top}{\sqrt{4}} + M =
\begin{bmatrix}
1 & -\infty & -\infty \\
0.5 & 1 & -\infty \\
0.5 & 0.5 & 1.5
\end{bmatrix}
$$

逐行 Softmax 得到注意力权重矩阵 $A$，再乘以 $V$ 得到注意力输出 $O$：

$$
A = \text{softmax}(S) =
\begin{bmatrix}
1 & 0 & 0 \\
0.378 & 0.622 & 0 \\
0.212 & 0.212 & 0.576
\end{bmatrix}, \qquad
O = A V =
\begin{bmatrix}
1 & 0 & 1 & 0 \\
0.378 & 0.622 & 1 & 0 \\
0.788 & 0.788 & 0.424 & 0.576
\end{bmatrix}
$$

预测第一个输出 token **仅使用最后一个位置**的隐藏状态 $h_3$，经 LM Head $z = W_{\mathrm{LM}} h_3 + b \in \mathbb{R}^{10}$ 与 Softmax 后得到候选概率（如 `very`: 0.63、`models`: 0.12、`great`: 0.08、`are`: 0.05），贪心解码输出第 4 个 token `"very"`。

**2. Decode 阶段（第 1 步解码）**

将离散 token id `"very"` 重新查表 embedding（**注意：输入是 token id 的新 embedding，而非上一步的 $h_3$**），假设得到 $x_4 = [0.82,\; 0.726,\; 0.548,\; 0]$。计算 $q_4 = k_4 = v_4 = x_4$ 后追加到历史 KV Cache：

$$
K_{1:4} = V_{1:4} =
\begin{bmatrix}
1 & 0 & 1 & 0 \\
0 & 1 & 1 & 0 \\
1 & 1 & 0 & 1 \\
0.82 & 0.726 & 0.548 & 0
\end{bmatrix}
$$

单行 Query $q_4$ 与 $K_{1:4}$ 计算注意力（Decode 单步只有 1 个当前位置，自然可见所有历史与自身，**无需因果掩码**）：

$$
a_4 = \text{softmax}\!\left(\frac{q_4 K_{1:4}^\top}{\sqrt{4}}\right), \qquad o_4 = a_4 V_{1:4}
$$

此后每步循环 $\text{新 token id} \to \text{embedding} \to q_t,k_t,v_t \to \text{追加 } k_t,v_t \to q_t \text{ 读取历史 KV} \to \text{采样下一 token}$，直至 EOS 或达到最大长度。
{% enddetails %}

### 3.3 KV Cache 显存占用公式与真实模型测算

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · KV Cache 理论稠密显存账本</p>

定义模型与负载符号：$B$ 为并发请求数（Batch Size）、$T_b$ 为第 $b$ 个请求的输入长度、$l_b$ 为其 Decode 生成长度、$L$ 为 Transformer 层数、$n_{\mathrm{kv}}$ 为每层 KV 头数（GQA/MQA 下显著小于 Query 头数）、$d_h$ 为单头维度、$s$ 为元素字节数（FP16/BF16 为 2 B，FP8 为 1 B）。

单个 Token 在全模型各层占用的 KV 字节数为（因子 $2$ 对应 K 和 V 两份张量）：

$$
\text{Bytes}_{\text{per-token}} = 2 \times L \times n_{\mathrm{kv}} \times d_h \times s
$$

- **Prefill 结束时总占用**（等长 $T$ 与变长 $T_b$）：

$$
\text{KV}_{\text{prefill}} = B \cdot T \cdot (2 L n_{\mathrm{kv}} d_h s) \quad \Longleftrightarrow \quad \text{KV}_{\text{prefill}}^{\text{var}} = (2 L n_{\mathrm{kv}} d_h s) \sum_{b=1}^{B} T_b
$$

- **Decode 阶段新增与生成结束总占用**（生成长度 $l_b$）：

$$
\text{KV}_{\text{decode\_add}} = (2 L n_{\mathrm{kv}} d_h s) \sum_{b=1}^{B} l_b, \qquad \text{KV}_{\text{total}} = (2 L n_{\mathrm{kv}} d_h s) \sum_{b=1}^{B} (T_b + l_b)
$$
</div>

以真实模型 **Qwen3-4B-Thinking-2507**（$L=36$、$n_{\mathrm{kv}}=8$、$d_h=128$、BF16 $s=2$ B）为例进行精确账本核算：
- **单 token 增量**：$2 \times 36 \times 8 \times 128 \times 2 = 147{,}456\text{ B} = 144\text{ KiB} \approx 0.141\text{ MiB/token}$。
- **短请求示例（$B=1, T=100, l=200$）**：
  - Prefill 结束：$100 \times 147{,}456\text{ B} = 14{,}745{,}600\text{ B} \approx 14.06\text{ MiB}$；
  - Decode 第 1 步后：$101 \times 147{,}456\text{ B} \approx 14.20\text{ MiB}$；
  - Decode 200 步结束：$300 \times 147{,}456\text{ B} \approx 42.19\text{ MiB}$。
- **长上下文与并发冲击**：当单请求上下文拉长至 4K 时 KV 占用约 **$0.56\text{ GiB}$**；拉长至 32K 时飙升至 **$4.50\text{ GiB}$**；若同时并发 8 条 32K 请求，仅 KV Cache 就消耗 **$36.0\text{ GiB}$**，是该模型 BF16 权重体积（$2 \times 4 \times 10^9\text{ B} \approx 7.45\text{ GiB}$）的近 **5 倍**！

![图 11. 单请求（B=1）下 Qwen3-4B-Thinking-2507 在不同上下文长度时的 KV Cache 与权重显存占比演变](assets/images/part1/4-2-单请求中不同Prompt中KVCache占比.png)

> **为何 KV Cache 比中间激活值（Activations）更具显存杀伤力？**
> 推理前向中的中间激活值是**层内临时工作区**，在算子融合与 FlashAttention 优化下，算完当前层即可复用或释放，驻留量与层数 $L$ 无关；而 KV Cache 是**跨所有层、跨全部 Decode 步持久驻留的历史状态**，随并发数 $B$ 与总序列长度 $(T+l)$ 严格线性膨胀。

### 3.4 多请求并发下 Naive 连续显存管理的四大瓶颈

若在多请求服务中仍沿用“为每个请求单独 `malloc` 一块连续显存张量”的朴素方案，系统会立即撞上四面高墙：
1. **内部预留浪费与外部显存碎片**：请求最终生成长度在到达时未知。若按 `max_seq_len` 预分配连续块，绝大多数未生成的槽位长期空置（内部碎片高达 60%–80%）；若按需动态扩容，不同生命周期请求释放后留下的非连续空洞无法拼合（外部碎片），且扩容还会触发昂贵的显存重分配与整段拷贝。
2. **无法跨请求共享公共前缀**：高并发服务中大量请求共享相同的 System Prompt、Few-Shot 示例或长文档上下文；独立连续张量迫使每个请求重复计算并重复存储完全相同的历史 KV。
3. **调度、抢占与回收复杂度失控**：请求动态到达、退出、显存不足时的抢占换出（Preemption）与恢复需要精细追踪每段分散显存的地址与长度，搬移开销极高。
4. **与 Continuous Batching 格格不入**：连续批处理要求每步 Decode 动态插入新请求、剔除已完成请求；若注意力 Kernel 依赖规则矩形张量，则必须按批内最长序列做 Padding（浪费算力与显存），若强行紧凑重排又会引入额外的 Gather/Scatter 数据搬移。

---

## <span class="step-badge">04</span> 从抽象到引擎：mini-sglang 五大核心数据结构全景

为彻底解决上述痛点，现代 LLM 推理引擎将“请求元数据”、“物理 KV 显存池”、“虚拟-物理映射页表”、“前缀索引树”和“跨进程消息队列”完全解耦。下面直接对照 **`mini-sglang` 真实源码**（并标注生产级 SGLang 的对应组件），拆解推理引擎的五大核心数据结构。

### 4.1 `Req` 与 `Batch`：请求状态机与 Ragged Batch（`minisgl/core.py`）

- **`Req`（单个请求的状态描述符）**：保存 CPU 侧的 `input_ids`、采样配置 `SamplingParams`（`temperature`、`top_k`、`top_p`、`ignore_eos`、`max_tokens`）、该请求在全局页表中的行号 `table_idx`、前缀缓存句柄 `cache_handle`，以及三个核心长度指针：
  - `cached_len`：已完成计算并写入 KV Cache 的前缀长度；
  - `device_len`：当前待计算推进到的目标长度（Prefill 时为 Prompt 长度或 Chunk 边界，每完成一步 `complete_one()` 后更新为 `cached_len = device_len; device_len += 1`）；
  - `max_device_len`：最大允许总长度（`len(input_ids) + output_len`）。
  - 始终维持严格不变量：$0 \le \text{cached\_len} < \text{device\_len} \le \text{max\_device\_len}$，由此派生出本步需计算的未命中长度 `extend_len = device_len - cached_len` 与剩余生成预算 `remain_len = max_device_len - device_len`。
- **`Batch` 与 `Context`（无 Padding 的扁平批次抽象）**：`Batch` 封装当前步的 `reqs` 列表与阶段标识 `phase: Literal["prefill", "decode"]`。为消除变长请求间的 Padding 浪费，`input_ids`、`positions` 与 KV 写入物理槽位 `out_loc` 全部压平为 **1D Ragged Tensor**（所有请求的有效 token 首尾拼接）；同时保留 `padded_reqs` 用于 Decode CUDA Graph 的静态档位对齐，并挂载注意力后端生成的 `attn_metadata`。全局单例 `Context` 持有 `page_table`、`kv_cache` 与后端实例，通过上下文管理器 `ctx.forward_batch(batch)` 向每一层透明暴露当前批次。

### 4.2 Token Pool、Paged KV Pool 与 Page Table（`mha_pool.py` / `table.py` / `cache.py`）

推理引擎借鉴操作系统的**虚拟内存分页机制**，将连续逻辑序列与离散物理显存彻底分离：

1. **物理 KV 显存池 `MHAKVCache`（`minisgl/kvcache/mha_pool.py`）**：
   引擎启动时由 `Engine._determine_num_pages()` 根据剩余显存比例（`memory_ratio`）扣除模型权重后，一次性预分配一整块大张量作为物理 KV 池，彻底避免运行时 `cudaMalloc` 碎片：
   ```python
   # shape: (2[K/V], num_layers, num_pages, page_size, local_kv_heads, head_dim)
   self._kv_buffer = torch.empty(
       (2, num_layers, num_pages, page_size, local_kv_heads, head_dim),
       device=device, dtype=dtype,
   )
   ```
   写入时通过 `store_kv()` 调用融合 CUDA Kernel `store_cache`，按 1D 物理索引 `out_loc` 将新算出的 $K, V$ 散列写入对应物理槽位。
2. **请求槽位与 Token Pool `TableManager`（`minisgl/scheduler/table.py`）**：
   - `page_table`：形状为 `(max_running_req + 1, aligned_max_seq_len)` 的 GPU `int32` 二维张量（列数向上对齐至 32 个 int32 即 128 字节以利显存合并访存；额外 `+1` 行专供 CUDA Graph 的 `dummy_req` 指向安全哑页）。`page_table[req.table_idx, pos]` 直接记录该请求第 `pos` 个逻辑 token 对应的物理 KV 槽位号。
   - `token_pool`：与 `page_table` 同形的 GPU `int32` 张量，用于在 GPU 端直接维护各运行中请求的全部 `token_ids`，支持 Overlap Scheduling 下无需等待 CPU 同步即可在 GPU 侧原地读取最新采样出的 token 投入下一步 Decode。
3. **分页分配器 `CacheManager`（`minisgl/scheduler/cache.py`）**：
   维护页对齐的 GPU 空闲槽位向量 `free_slots`；每当请求需要扩展新页时，`allocate_paged()` 先从 `free_slots` 分配，不足时触发前缀缓存 `evict()` 回收空闲叶子页，再通过 Pinned Memory + `non_blocking=True` 异步写入 `page_table`（`_write_page_table`），并通过 `lazy_free_region()` 批量合并归还槽位以减少 `torch.cat` 次数。

### 4.3 Radix Tree：零拷贝前缀缓存与 LRU 驱逐（`minisgl/kvcache/radix_cache.py`）

为解决跨请求共享 System Prompt 与多轮对话历史的问题，SGLang 核心创新在于用**基数树（Radix Tree，即压缩前缀树）**管理全局可复用的 KV 物理槽位映射：

- **`RadixTreeNode`**：每个节点存储一段连续 token 序列 `_key` 及对应物理 KV 槽位数组 `_value`（两者等长）、子节点字典 `children`、引用计数 `ref_count` 和最后访问纳秒时间戳 `timestamp`。
- **最长前缀匹配与零拷贝分裂（`match_prefix` / `split_at`）**：新请求到来时沿树下探（`_tree_walk`），用高速 C++/Kernel 对比函数 `fast_compare_key` 找到最长公共前缀。若仅匹配到某节点内部位置 `pos`（页对齐），原地调用 `node.split_at(pos)` 将原节点拆分为“公共前缀父节点 + 旧后缀子节点”，**完全无需拷贝或重算任何 GPU KV 显存**。
- **引用计数锁定与堆排序 LRU 驱逐（`lock_handle` / `evict`）**：
  - 正在执行的请求通过 `lock_handle(handle, unlock=False)` 将从匹配节点到根路径上所有节点的 `ref_count += 1`，将其从 `evictable_size` 移入 `protected_size`，确保运行中请求的 KV 绝不会被误删；
  - 显存不足时，`evict(size)` 收集所有 `ref_count == 0` 的叶子节点构建最小堆（`heapq`，按 `timestamp` 升序），优先淘汰最久未访问的叶子并回收其物理页索引，若父节点因此退化为 `ref_count == 0` 的新叶子则继续压入堆中，直至腾出足够空间（根节点 `ref_count` 恒为 1 永不淘汰）。

### 4.4 ZMQ 跨进程零拷贝消息队列（`minisgl/utils/mp.py` & `scheduler/io.py`）

为彻底隔离 Python GIL 竞争（防止 HTTP 解析、分词与反分词阻塞 GPU 调度主循环），`mini-sglang` 将前端 API Server、Tokenizer/Detokenizer 与 GPU Scheduler 拆分为独立 OS 进程，并通过 **ZeroMQ（ZMQ） + `msgpack` + `copy=False` 零拷贝传输**构建无锁异步流水线：

- **单播流水线（`ZmqPushQueue` / `ZmqPullQueue` 及 `Async` 变体）**：API Server / Tokenizer 通过 `PUSH` 端将 `UserMsg` 推入，Scheduler 主 Rank（TP Rank 0）通过 `PULL` 端非阻塞批量拉取（`while not queue.empty()`）；推理生成的 `DetokenizeMsg` 再经反向 `PUSH/PULL` 通道回传 Detokenizer 流式输出 SSE。
- **多卡张量并行广播（`ZmqPubQueue` / `ZmqSubQueue`）**：当开启多卡 TP（`tp_size > 1`）时，仅 Rank 0 直接对接 Tokenizer，收到原始字节流 `raw` 后先经 `tp_cpu_group.broadcast` 同步本轮消息条数，再经 `ZmqPubQueue.put_raw(raw)` 广播给所有非主 Rank 的 `ZmqSubQueue`，保证所有 TP Rank 在每一步看到完全一致的请求队列与调度决策。

### 4.5 `mini-sglang` 与生产级 SGLang 数据结构对照

| 抽象角色 | `mini-sglang` 类与源码路径 | 生产级 SGLang 对应组件 | 工程差异与生产扩展 |
| :--- | :--- | :--- | :--- |
| **单请求状态** | `Req` (`minisgl/core.py`) | `Req` (`srt/managers/schedule_batch.py`) | 生产版扩展了约束解码 FSM 状态、LoRA ID、多模态图像特征哈希、优先级与 QoS 字段 |
| **执行批次** | `Batch` (`minisgl/core.py`) | `ScheduleBatch` / `ForwardBatch` | 生产版支持 Mixed Chunked Prefill + Decode 混合批、DP Attention 同步与投机解码草稿批 |
| **物理 KV 池** | `MHAKVCache` (`kvcache/mha_pool.py`) | `MHATokenToKVPool` / `MLATokenToKVPool` | 生产版增加 DeepSeek MLA 压缩潜变量缓存池、FP8 KV Cache 与 HiCache L2 DRAM / L3 Disk 分层池 |
| **页表与槽位** | `TableManager` (`scheduler/table.py`) | `ReqToTokenPool` (`srt/mem_cache/memory_pool.py`) | 概念一一对应；生产版额外支持页表动态缩容与分段显存池 |
| **前缀缓存树** | `RadixPrefixCache` (`kvcache/radix_cache.py`) | `RadixCache` / `HiRadixCache` | 生产版扩展了异步主机端持久化缓存（HiCache）、多机感知路由（Cache-Aware Router）与页面级锁 |
| **进程通信队列** | `ZmqPush/Pull/Pub/SubQueue` (`utils/mp.py`) | `TokenizerManager` ↔ `Scheduler` ↔ `DetokenizerManager` ZMQ 拓扑 | 同宗同源的零拷贝多进程解耦范式，生产版额外集成 PD 分离的 RDMA/Mooncake/NIXL 元数据通道 |

{% details 点击展开：mini-sglang 核心数据结构关键定义速览（core.py & radix_cache.py） %}
```python
# 节选自 minisgl/core.py：Req 与 Batch 的核心字段与不变量
@dataclass(eq=False)
class Req:
    input_ids: torch.Tensor        # CPU token ids
    table_idx: int                 # 在 page_table / token_pool 中的行索引
    cached_len: int                # 已写入 KV Cache 的历史长度
    output_len: int                # 最大允许生成长度
    uid: int
    sampling_params: SamplingParams
    cache_handle: BaseCacheHandle  # 指向 RadixTreeNode 的前缀锁句柄

    def __post_init__(self) -> None:
        self.device_len = len(self.input_ids)
        self.max_device_len = len(self.input_ids) + self.output_len
        assert 0 <= self.cached_len < self.device_len <= self.max_device_len

    @property
    def extend_len(self) -> int:
        return self.device_len - self.cached_len

    def complete_one(self) -> None:
        self.cached_len = self.device_len
        self.device_len += 1
```

```python
# 节选自 minisgl/kvcache/radix_cache.py：零拷贝节点分裂与最小堆 LRU 驱逐
def split_at(self, pos: int) -> RadixTreeNode:
    assert 0 < pos < self.length
    parent = self.parent
    new_node = RadixTreeNode(self.key_fn, self.timestamp)
    new_node.set_key_value(self._key[:pos], self._value[:pos])  # 切片共享视图，无 KV 显存拷贝
    new_node.set_parent(parent)
    new_node.ref_count = self.ref_count
    self.set_key_value(self._key[pos:], self._value[pos:])
    self.set_parent(new_node)
    return new_node

def evict(self, size: int) -> torch.Tensor:
    leave_nodes = self._collect_leave_nodes_for_evict()  # 仅收集 ref_count == 0 的叶子
    heapq.heapify(leave_nodes)                           # 按 timestamp 升序构成最小堆
    evicted_indices, evicted_size = [], 0
    while evicted_size < size:
        node = heapq.heappop(leave_nodes)
        evicted_size += node.length
        evicted_indices.append(node.value)
        self.evictable_size -= node.length
        parent = node.parent
        del parent.children[self.key_fn(node._key)]
        if parent.is_leaf() and parent.ref_count == 0:
            heapq.heappush(leave_nodes, parent)          # 父节点退化为可淘汰叶子时级联入堆
    return torch.cat(evicted_indices)
```
{% enddetails %}

---

## <span class="step-badge">05</span> LLM Serving Benchmark 指标体系与流量建模

定性地知道“Prefill 是 Compute-Bound、Decode 是 Memory-Bound、RadixCache 可复用前缀”远远不够。任何推理引擎的优化迭代、硬件选型与生产容量规划，都必须依靠**可复现、可对比的量化基准测试（Benchmark）**来裁决。

### 5.1 区分两类 Benchmark 与工程价值

在讨论评测数据前，必须严格区分评测对象截然不同的两类基准测试：

- **模型能力 Benchmark（Model Capability Benchmark）**：在 MMLU、GSM8K、HumanEval、SWE-bench 等标准化任务集上衡量模型输出质量——回答“**模型答得好不好**”。例如 DeepSeek-R1 发布报告中展示的数学、代码与推理得分。
- **推理负载 Benchmark（Inference Workload / AI Infra Benchmark）**：向已部署的推理服务施加受控并发请求，测量延迟、吞吐与显存资源效率——回答“**系统跑得快不快、稳不稳、省不省钱**”。

![图 12. 模型能力 Benchmark 示例：DeepSeek-R1 在数学、代码与综合推理榜单上的准确率对比](assets/images/part1/5-1-Deepseek-R1的基准性能.png)

在实际选型中，业界常如 [Artificial Analysis](https://artificialanalysis.ai/) 所示，将智能得分、生成速率与每百万 Token 价格联合考察，绘制 **质量-成本/速度的帕累托前沿（Pareto Frontier）**：

![图 13. Artificial Analysis 上前沿模型在智能、速度与价格多维度的综合对比](assets/images/part1/5-2-前沿模型在Artificial_Analysis上的性能对比.png)

![图 14. 智能得分 vs 推理成本的帕累托前沿（Pareto Frontier）：工程部署往往追求特定预算下的最优权衡](assets/images/part1/5-3-前沿模型在Artificial_Analysis上的Pareto性能对比.png)

在推理系统工程中，**Serving Benchmark（下文统称 Benchmark）** 承担三项核心职责：
1. **定位性能边界与瓶颈特征**：在优化改动前后以同一份负载各测一次，用量化差值确认收益是否真实存在。
2. **公平横向对比**：统一负载、精度与硬件口径，裁决不同引擎（如 SGLang vs vLLM）、不同量化方案或不同芯片平台的优劣。
3. **生产容量规划（Capacity Planning）**：上线前测出单卡/集群在满足 SLA 约束下的最大安全并发数（QPS），避免线上雪崩。

### 5.2 延迟类与吞吐类核心指标体系

推理服务性能指标严格划分为**延迟（单请求体验）**与**吞吐（系统总产出）**两大维度，二者互斥且不可相互替代。

![图 15. 单次流式推理请求的时间轴拆解：Queueing + Prefill 决定 TTFT，逐字 Decode 决定 ITL 与 TPOT，总和构成 E2E 延迟](assets/images/part1/5-4-request-timeline.png)

#### 延迟类四指标

- **TTFT（Time to First Token，首字延迟）**：从客户端发出请求到收到第 1 个生成 token 的耗时，包含**网络传输 + 调度排队 + Prefill 前向计算**。直接决定交互式对话的“响应跟手度”。
- **TPOT（Time Per Output Token，单字平均生成时间）**：除去首个 token 后，平均每生成一个输出 token 所需的耗时，主要由 Decode 阶段决定：

$$
\text{TPOT} = \frac{\text{E2E Latency} - \text{TTFT}}{S_{\text{out}} - 1}
$$

- **ITL（Inter-Token Latency，逐字间隔延迟）**：相邻两个输出 token 到达客户端的时间差 $\Delta t_i = t_{i} - t_{i-1}\;(i \ge 2)$。TPOT 只是所有 ITL 的算术均值，而**逐次观测 ITL 可以直接暴露长 Prefill 抢占 Decode、GC 停顿或显存换出引起的卡顿抖动**。
- **E2E Latency（端到端总延迟）**：从发出请求到接收最后一个 token 的总时长：

$$
\text{E2E Latency} = \text{TTFT} + \text{TPOT} \times (S_{\text{out}} - 1)
$$

<div markdown=1 class="formula-card">
<p class="box-label">算例分析 · 为什么长输出盯 TPOT，长输入短输出盯 TTFT</p>

设某请求输入 $S_{\text{in}} = 1000$ tokens、输出 $S_{\text{out}} = 200$ tokens，实测 $\text{TTFT} = 250\text{ ms}$、$\text{TPOT} = 25\text{ ms}$（对应单流生成速率 $1000/25 = 40\text{ token/s}$）：

$$
\text{剩余 199 个 token 生成耗时} = 25 \times (200 - 1) = 4{,}975\text{ ms}
$$

$$
\text{E2E Latency} = 250 + 4{,}975 = 5{,}225\text{ ms} \approx 5.23\text{ s}
$$

在总耗时 5.23 s 中，Decode 占据了 **95.2%**。行业通常以 $\text{TPOT} \le 100\text{ ms}$（即 $\ge 10\text{ token/s}$，约 450 英文词/分钟）作为人类流畅阅读的速率下限。
- **长输出场景（写作、深度思考 CoT、代码生成）**：优化 TPOT（降低显存带宽压力）收益远大于优化 TTFT；
- **长输入短输出场景（RAG 文档摘要、分类、路由判断）**：TTFT 占据大头，优化 Prefill（Chunked Prefill、Radix Caching、FP8 GEMM）才是主要矛盾。
</div>

#### 吞吐类双指标与延迟-吞吐权衡

- **Throughput（总吞吐）**：系统单位时间产出的总 Token 数（Output Token Throughput 或 Total Token Throughput，单位 `token/s`）或完成请求数（`req/s`，即 QPS）。
- **Goodput（有效吞吐）**：**仅统计同时满足预设延迟 SLA（如 $\text{TTFT} \le 500\text{ ms}$ 且 $\text{TPOT} \le 50\text{ ms}$）的请求所贡献的吞吐**。无限制拉高并发虽然能把原始 Throughput 推到 GPU 物理极限，但一旦排队导致延迟全面击穿 SLA，这些超时产出毫无业务价值。现代 Serving 系统优化的核心目标是**在既定 SLA 边界内最大化 Goodput**。

![图 16. 吞吐与 TTFT 随并发数变化的典型权衡曲线：存在“吞吐趋近饱和且延迟尚未失控”的黄金拐点区间](assets/images/part1/5-5-latency-throughput.jpg)

不同业务场景的指标优先级如下表所示：

| 业务场景 | 核心敏感指标 | 原因简析 |
| :--- | :--- | :--- |
| **实时对话 / 聊天助手** | TTFT（主）、TPOT（次） | 用户最敏感首字等待时间，同时需保证输出速度超过阅读速度 |
| **长文写作 / 推理模型（CoT）** | TPOT / ITL | 输出动辄数千 token，Decode 总耗时占 E2E 绝大部分 |
| **离线批处理 / 数据标注 / 评测** | Output/Total Throughput | 无实时交互约束，追求单位 GPU 小时成本最低 |
| **实时语音交互 / 多步 Agent** | TTFT 与 **P99 尾延迟** | 多轮串行工具调用会放大单步尾延迟，任一步卡顿即破坏端到端 SLA |

### 5.3 百分位数与尾延迟（Tail Latency）

延迟分布具有强烈的右偏长尾特征，**算术平均值极易掩盖极端卡顿请求**。工程评估必须以分位数（P50 / P90 / P95 / P99）为准：

![图 17. 一批请求的 TTFT 延迟分布直方图：中位数 P50 为 202 ms，均值被长尾拉高至 246 ms，而 P99 高达 862 ms（超过中位数的 4 倍）](assets/images/part1/5-8-percentiles.png)

如图 17 所示，尽管 50% 的请求在 202 ms 内返回（P50），但排在最慢 1% 的请求等待高达 **862 ms**（P99）。对于一个包含 10 次串行 LLM 调用的 Agent 工作流，只要单次调用 P99 超标，整条链路踩中至少一次长尾的概率高达 $1 - 0.99^{10} \approx 9.6\%$。因此，生产级服务稳定性必须盯紧 P95 与 P99 尾延迟（SGLang 基准工具默认完整输出 Mean、Median/P50、P90、P95、P99）。

### 5.4 交互实验：硬件 Roofline、KV 显存与 TTFT / TPOT 联动测算

通过下方交互计算器拖动输入长度 $S_{\text{in}}$、并发批大小 $B$ 与输出长度 $S_{\text{out}}$，直观观察 H100 上 Qwen3-8B 的 **TTFT、TPOT、系统输出吞吐与 KV 显存上限**如何相互牵制：

<div class="interactive-widget" data-widget="sgl-prefill-decode"></div>

### 5.5 流量到达建模：闭环并发、开环 QPS 与 Poisson 到达

在压测中，客户端如何向服务端发包决定了能否复现线上真实的排队动力学：

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>闭环压测（Closed-Loop：<code>--max-concurrency</code>）</h4>
    <p>客户端维持固定数量 $C$ 个在途（In-flight）请求，每完成 1 个才立刻补发 1 个。</p>
    <ul>
      <li><strong>优点</strong>：不会发生无界排队崩溃，适合探测单机最大稳态吞吐与显存上限。</li>
      <li><strong>局限</strong>：存在“协调遗漏（Coordinated Omission）”效应——当服务端变慢时，客户端自动降速，掩盖了真实线上突发流量下的排队雪崩。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>开环压测（Open-Loop：<code>--request-rate</code> / QPS）</h4>
    <p>客户端按独立于服务端处理速度的目标速率 $\lambda$（请求/秒，即 QPS）持续注入流量。</p>
    <ul>
      <li><strong>Poisson 到达过程</strong>：真实用户请求相互独立，相邻请求到达间隔服从指数分布：
        $\Delta t \sim \text{Exp}(\lambda)$，即 $P(\Delta t \le x) = 1 - e^{-\lambda x}$，均值 $\mathbb{E}[\Delta t] = 1/\lambda$。
      </li>
      <li><strong>工程意义</strong>：指数分布天然带有随机突发簇（Bursts），配合 Little's Law（$L = \lambda W$，稳态平均在途请求数 = 到达率 × 平均延迟），能精准测出排队拐点与真实 P99 TTFT。</li>
    </ul>
  </div>
</div>

除合成的 Poisson 流量外，评估 Prefix Caching 与多轮 Agent 性能时，还需采用**真实时间戳 Trace 回放**——例如 `mini-sglang` 在 `minisgl/benchmark/client.py` 中直接提供了 `read_qwen_trace()`、`read_mooncake_trace()` 与 `scale_traces()`，支持按真实生产请求的时间间隔与输入输出长度分布异步回放（`benchmark_trace()`）。

---

## <span class="step-badge">06</span> 压测设计、SGLang 四层工具链与结果解读避坑

### 6.1 评测分类与 SGLang 四层 Benchmark 工具链

开展评测的第一步是确认评测对象与数据集完全匹配，严禁跨领域混用（例如不能用通用对话数据集衡量代码或长前缀缓存收益）：

![图 18. LLM 基准测试全景分类：区分模型能力评测与推理系统工程评测](assets/images/part1/5-6-llm_benchmarks_taxonomy.png)

针对推理引擎从底层 CUDA Kernel 到完整在线 HTTP 服务的不同层次，SGLang 官方提供了四套覆盖范围逐级扩大的基准工具：

![图 19. SGLang 引擎分层与四个官方 Benchmark 工具的覆盖边界](assets/images/part1/5-7-benchmark-tools.png)

| 工具模块 | 经过 HTTP 层 | 经过 Scheduler | 核心用途与适用阶段 |
| :--- | :---: | :---: | :--- |
| **`sglang.bench_serving`** | 是 | 是 | **最贴近真实生产线上场景**；支持 Poisson QPS / 最大并发控制，完整输出 TTFT / TPOT / ITL / 吞吐及 P50–P99 分位数 |
| **`sglang.bench_one_batch_server`** | 是 | 是 | 测量单个固定 Batch 经由完整 HTTP 与调度器的端到端延迟，用于拆解服务层固定开销 |
| **`sglang.bench_offline_throughput`** | 否 | 是 | 剥离 HTTP 与网络序列化开销，直接压测调度器 + 引擎的离线极限吞吐 |
| **`sglang.bench_one_batch`** | 否 | 否 | 绕过 HTTP 与调度器，直接驱动模型前向与底层算子，用于 **Kernel / Attention 后端级微观性能分析** |

其中日常最常用的 `sglang.bench_serving` 内置四类典型负载集：
- **`sharegpt`**：真实多轮用户对话分布，贴近在线 Chat 服务；
- **`random`**：指定长度区间的随机 Token 请求，用于受控扫描 Roofline 理论上限（无真实前缀复用）；
- **`generated-shared-prefix`**：构造可控比例的共享 System Prompt / 文档前缀，专门量化 RadixAttention 前缀命中收益；
- **`agentic-trace`**：带多轮工具调用与变长上下文演进的轨迹数据，专测 Agent 复杂负载。

### 6.2 `sglang.bench_serving` 实战与控制变量规范

一次标准的在线开环 Poisson 压测命令示例如下：

```bash
# 1. 启动 SGLang（或 mini-sglang）兼容 OpenAI API 的推理服务
python3 -m sglang.launch_server \
  --model-path Qwen/Qwen3-8B \
  --port 30000

# 2. 使用 sglang.bench_serving 发起受控 Poisson 压测（指定 QPS、随机长度与固定种子）
python3 -m sglang.bench_serving \
  --backend sglang \
  --host 127.0.0.1 --port 30000 \
  --dataset-name random \
  --num-prompts 500 \
  --random-input-len 2048 \
  --random-output-len 512 \
  --request-rate 8 \
  --seed 42
```

要使不同版本或不同引擎的测试结果具备科学可比性，必须严格固定以下控制变量：
1. **固定流量模式**：明确采用闭环并发（`--max-concurrency`）还是开环 Poisson 速率（`--request-rate`）；
2. **固定硬件、模型与量化精度**：FP16/BF16 与 FP8/INT8 吞吐差距可达 2× 以上，且不同 GPU 互连拓扑（PCIe vs NVLink）不可混比；
3. **强制充分预热（Warmup）**：发送足量 dummy 请求，待 CUDA 上下文初始化、CUDA Graph 录制/预热、KV Cache 显存分配器与 Triton JIT 编译全部进入稳态后再开始计时；
4. **固定长度分布与采样设置**：对比不同方案时保持输入/输出长度一致，压测常显式开启 `ignore_eos=True`（防止模型提前生成 EOS 导致实际 Decode 长度漂移）并固定 `--seed`。

{% details 点击展开：mini-sglang 压测客户端与 CUDA 微基准源码精读（benchmark/client.py & benchmark/perf.py） %}
`mini-sglang` 在 `minisgl/benchmark/` 中内置了轻量的在线压测与微基准工具，其实现精准体现了上述工程规范：

1. **流式打点与分位数统计（`minisgl/benchmark/client.py`）**：
   - `benchmark_one()` 通过 `AsyncOpenAI` 发起 `stream=True` 请求，强制设置 `ignore_eos=True`、`top_k=1`、`temperature=0.0`，并在收到每个 SSE chunk 时记录高精度单调时钟 `tics.append(time.perf_counter())`；
   - `process_benchmark_results()` 将首段间隔 `tics[1] - tics[0]` 记为 **TTFT**，将后续逐个 chunk 间隔 `tics[i+1] - tics[i]` 汇总计算 **ITL / TPOT** 的 `avg / p50 / p90 / p99 / max`，再按全局 `[min_time, max_time]` 计算总吞吐 `token/s` 与 `req/s`。
2. **Kernel 级微基准与 CUDA Event 精确计时（`minisgl/benchmark/perf.py`）**：
   - 严禁使用 Python `time.time()` 直接包裹异步 GPU Kernel（那只会测出 CPU Launch 时间而非真实 GPU 执行时间）；
   - `perf_cuda()` 先在独立 `torch.cuda.Stream` 上预热并用 `torch.cuda.CUDAGraph` 录制循环执行 $N$ 次的图以彻底消除 Python Launch 噪声，再用一对 `torch.cuda.Event(enable_timing=True)` 在 GPU 侧硬件打点并 `toc.synchronize()`，最终由 `compare_memory_kernel_perf()` 按 `memory_footprint / (dur * 1e6)` 换算实测显存有效带宽（GB/s）。
{% enddetails %}

### 6.3 结果解读原则与九大常见误区

拿到压测报表后，严格遵循 **“先看延迟（SLA），再看吞吐（Goodput）；先看分位数（P95/P99），再看均值；逐项核对实验条件”** 三步法，规避以下 9 个高频工程误区：

| 序号 | 常见误区 | 工程危害与正确做法 |
| :---: | :--- | :--- |
| **1** | **只看吞吐，不看延迟** | 并发 64 吞吐虽高于并发 16，但 P99 TTFT 可能已从 300 ms 恶化至 3 s，线上不可用。必须始终给出延迟-吞吐配对曲线 |
| **2** | **只看均值，忽略尾延迟** | 99 个请求 200 ms + 1 个请求 2 s 时均值仅 218 ms，却已破坏在线 SLA。必须报告 P50 / P90 / P95 / P99 |
| **3** | **未预热或请求数过少** | 冷启动混入 CUDA 初始化、JIT 编译与首次显存分配开销，且小样本无法稳定估计 P99（测 P99 建议 $\ge 500$–$1000$ 请求） |
| **4** | **把 `bench_one_batch` 当线上性能** | 该工具绕过 HTTP、Tokenizer 与调度器排队，指标虚高；仅用于 Kernel 剖析，上线评估必须以 `bench_serving` 为准 |
| **5** | **用不同长度负载直接对比吞吐** | 500in/100out 与 4000in/500out 的 Prefill/Decode 占比与 KV 访存量迥异，其 `token/s` 毫无直接可比性 |
| **6** | **跨模型比较 `token/s` 忽略分词器差异** | 不同模型 Tokenizer 压缩率不同（如 1000 汉字在模型 A 为 1000 tokens、模型 B 为 1500 tokens），跨模型对比应换算为**字符/词每秒**或任务完成速率 |
| **7** | **只看原始 `token/s` 而非 Goodput** | 若 30% 请求已超 TTFT SLA 上限，这部分产出在业务上属于无效吞吐，应以达标请求的 Goodput 决策 |
| **8** | **单卡结果直接线性外推至多卡/多机** | 多卡张量并行（TP）引入 NVLink AllReduce 通信延迟，多机还涉及 RDMA 拓扑与网络抖动；单卡最优并发直接照搬到 8 卡常引发延迟劣化 |
| **9** | **未固定随机种子与 `ignore_eos`** | 采样 Kernel 的随机分支与早停 EOS 长度波动可引入 5% 以上噪声，导致无法分辨真实优化与统计抖动 |

---

## <span class="step-badge">07</span> 本章小结与综合自测题

本章自底向上打通了推理系统的三块基石：
- **硬件层**：理解了 GPU 为吞吐而生的 SIMT/Warp 架构、A100 的 SM/Tensor Core 与 HBM-SRAM 存储鸿沟，用 Roofline 算术强度定量解释了 Prefill（Compute-Bound）与 Decode（Memory-Bound），并看清了 CUDA Stream 异步重叠与 CUDA Graph 静态重放如何消除 Decode 的 CPU Launch 气泡；
- **数据结构层**：从 Attention 公式推导出 KV Cache 的生命周期与显存账本，定位了连续显存分配的碎片与共享缺陷，并落地到 `mini-sglang` 的 `Req`/`Batch`、`MHAKVCache`/`TableManager`、`RadixPrefixCache` 与 ZMQ 跨进程队列五大核心组件；
- **评测层**：建立了 TTFT / TPOT / ITL / Goodput 与 P99 尾延迟指标体系，掌握了闭环并发 vs 开环 Poisson QPS 流量建模及 SGLang 四层 Benchmark 工具链的规范用法与避坑准则。

带着这套硬件视角、数据结构蓝图与量化标尺，我们将在 Part 2 正式进入 **`mini-sglang` 完整源码剖析与从零实现**。

---

### 综合自测题

**1. 硬件与执行瓶颈**：简述 CPU 与 GPU 在架构设计上的本质区别，并结合 Roofline 拐点说明为何 LLM 推理的 Prefill 与 Decode 阶段面临完全不同的硬件瓶颈，以及 CUDA Graph 为何主要加速 Decode 而非 Prefill？

{% details 点击展开参考解析 %}
1. **CPU vs GPU 本质区别**：CPU 以**单任务低延迟**为目标，将大量晶体管分配给分支预测、乱序执行控制逻辑与多级自动缓存；GPU 以**大批量高吞吐**为目标，控制逻辑极简，将绝大多数面积分配给数千个 CUDA Core 与专用 Tensor Core，通过海量 Warp 的零开销硬件切换隐藏数百周期的 HBM 访存延迟。
2. **Roofline 与两阶段瓶颈**：A100 FP16 稠密拐点为 $I_{\text{ridge}} = 312\text{ TFLOPS} / 2\text{ TB/s} = 156\text{ FLOPs/Byte}$。在线性层中，算术强度 $I \approx M$（批内参与计算的 Token 总数）。Prefill 一次性处理整段 Prompt（$M$ 通常达数百至数万），$I \gg 156$，为 **Compute-Bound**，受限于 Tensor Core 算力；Decode 每步每请求仅算 1 个 token（$M = B$），小批量时 $I \ll 156$，为 **Memory-Bound**，每步必须把全部权重和历史 KV Cache 从 HBM 搬运一遍，受限于 HBM 带宽。
3. **为何 CUDA Graph 主攻 Decode**：Decode 单步计算量极小，单 Kernel 执行时间仅数微秒，Python/CUDA CPU Launch 开销占比极高，且 Decode 输入形状规则（仅随 batch size 变化），便于按离散档位 `[1, 2, 4, 8, ...]` 预录重放；而 Prefill 单步计算耗时远大于 Launch 开销，且输入总 token 数变化范围极大、难以枚举固定档位，因此走 Eager 执行。
{% enddetails %}

**2. KV Cache 显存精算**：假设使用 **Qwen2.5-1.5B**（$L=28$ 层、$n_{\mathrm{kv}}=2$、$d_h=128$、BF16 $s=2\text{ B}$）处理单条请求（$B=1$），输入长度 $T=200$，生成长度 $l=100$。请分别计算：Prefill 结束时的 KV 占用、Decode 每生成 1 个 token 的新增占用、以及生成结束后的总占用。

{% details 点击展开参考解析 %}
首先计算单 token 在全模型所有层的 KV 字节数：

$$
\text{Bytes}_{\text{per-token}} = 2 \times L \times n_{\mathrm{kv}} \times d_h \times s = 2 \times 28 \times 2 \times 128 \times 2 = 28{,}672\text{ B} = 28\text{ KiB}
$$

- **Prefill 结束（$T=200$）**：$200 \times 28\text{ KiB} = 5{,}600\text{ KiB} \approx \mathbf{5.47\text{ MiB}}$（十进制约 $5.73\text{ MB}$）；
- **Decode 每新增 1 token（$l=1$）**：$\mathbf{28\text{ KiB}} \approx 0.0273\text{ MiB}$；
- **生成结束总占用（$T+l=300$）**：$300 \times 28\text{ KiB} = 8{,}400\text{ KiB} \approx \mathbf{8.20\text{ MiB}}$（十进制约 $8.60\text{ MB}$）。

对比可见：得益于 Qwen2.5-1.5B 极度激进的 GQA（仅 2 个 KV Head），单 token KV 仅 28 KiB（不到 Qwen3-4B 的 1/5），能够以极低显存代价支撑极高并发或超长上下文。
{% enddetails %}

**3. 架构权衡思考**：如果将部分或全部 KV Cache 卸载（Offload）到主机 CPU DRAM 内存中，会带来哪些收益与代价？应如何设计才能尽量规避其代价？

{% details 点击展开参考解析 %}
- **潜在收益**：突破单卡 HBM 容量墙（主机 DRAM 通常可达 512 GB–2 TB，比单卡 80 GB HBM 大一个数量级且成本低得多），可长期缓存海量历史多轮对话前缀、支撑更高并发而不触发重算。
- **核心代价**：PCIe 4.0 x16 双向单边带宽仅约 25–32 GB/s（PCIe 5.0 约 50–64 GB/s），比 A100/H100 HBM 带宽（2–3.35 TB/s）慢 **50–100 倍**。若在 Decode 阶段每步都经 PCIe 同步读取历史 KV，TPOT 会瞬间暴涨几十倍，彻底摧毁吞吐。
- **工程化解方案（对应 SGLang HiCache 思路）**：将 CPU DRAM 定位为 **L2 前缀缓存层**而非 Decode 实时读取层——仅在冷前缀命中或请求被抢占时通过独立 CUDA Stream 异步预取/换出整块 KV Page，并与 GPU 侧计算重叠；真正处于活跃 Decode 中的工作集 KV 仍驻留在 GPU HBM。
{% enddetails %}

**4. 压测诊断与避坑**：某在线聊天业务中，用户反馈“发送消息后常常要等 4–5 秒才蹦出第一个字，但一旦开始输出，打字速度非常流畅”。（a）该现象对应哪项核心指标异常？（b）均值 TTFT 正常但部分用户反馈极慢说明了什么？（c）列出至少 3 个针对性工程优化方向。

{% details 点击展开参考解析 %}
- **（a）指标定位**：**TTFT（首字延迟）严重偏高**，而 **TPOT / ITL 表现良好**。说明单步 Decode 的 HBM 访存压力可控，瓶颈出在请求的**排队等待时间**或 **Prefill 计算耗时**。
- **（b）分布诊断**：均值掩盖了严重的**右偏尾延迟（P95/P99 TTFT 失控）**，常见诱因包括突发到达流量（Poisson Burst）引起的队列堆积、长 Prompt 请求阻塞了后续短请求的调度（Head-of-Line Blocking），或周期性显存换出/重算。
- **（c）工程优化方向**：
  1. 开启 **Chunked Prefill**，将超长 Prompt 切块分步执行，避免单个长请求长时间垄断计算资源导致后续短请求排队；
  2. 启用 **RadixAttention / Prefix Caching**，复用公共 System Prompt 与多轮历史 KV，直接跳过冗余 Prefill 计算；
  3. 排查流量是否超过单机拐点 QPS，必要时横向扩容或引入 **Prefill / Decode 分离部署（PD Disaggregation）**，并结合 FP8 量化加速 Prefill GEMM。
{% enddetails %}

---

## 参考资料

- [NVIDIA A100 Tensor Core GPU Architecture Whitepaper](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf) & [NVIDIA Ampere Tuning Guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/)
- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/)
- [Stas Bekman: A100 80GB PCIe 拆机记录（图 3 来源）](https://stasosphere.com/entrepreneur-being/262-getting-nvidia-a100-80gb-pcie-to-work-on-a-consumer-motherboard-with-custom-water-cooling/)
- [SGLang Documentation: Benchmark and Profiling](https://docs.sglang.io/docs/developer_guide/benchmark_and_profiling#benchmark)
- [LMSYS Blog: HiCache](https://www.lmsys.org/blog/2025-09-10-sglang-hicache) & [sgl-project/mini-sglang 源码仓库](https://github.com/sgl-project/mini-sglang)
- [DeepSeek-R1 Technical Report (arXiv:2501.12948)](https://arxiv.org/abs/2501.12948) & [Artificial Analysis](https://artificialanalysis.ai/)
