---
title: "分层缓存（HiCache）与集群横向扩展"
---

当单机单卡或基础张量并行（TP）已通过 Paged KV Cache 与 RadixAttention 榨干显存利用率后，生产级 LLM 推理系统会立刻撞上两堵物理墙：**第一堵墙是 HBM 容量墙**——长上下文与高并发下，刚算好的热门前缀被迫频繁驱逐重算；**第二堵墙是单层 TP 扩展墙**——继续堆 GPU 会让层内 All-Reduce 通信吞噬计算收益，且 GQA/MLA 的 KV Cache 无法继续按 head 均分。

本章系统拆解 SGLang 突破这两堵墙的核心生产架构：前半部分剖析 **分层缓存（HiCache）** 如何将前缀树延伸至 Host DRAM 与外部存储并掩盖搬运延迟；后半部分剖析 **横向扩展（Scale-Out）** 如何通过 SGLang Router 缓存感知路由、DP Attention、EP（DeepEP）与 PP 组合，将千亿参数 MoE 模型的服务能力扩展到多机集群。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">HiCache 三级存储层次</div>
    <p>L1 GPU HBM → L2 Host DRAM → L3 SSD/分布式存储，跨层前缀树统一索引，用可控搬运换取避免长前缀重算。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">写策略与异步流水线</div>
    <p>Write-Through / Selective / Write-Back 权衡写放大，排队期 L3 预取与按层 H2D/计算重叠隐藏 PCIe 延迟。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">Router 与 DP Attention</div>
    <p>SGLang Router 实现缓存感知负载均衡；DP Attention 按请求切分 MLA/GQA 缓存，彻底消除多卡 KV 重复拷贝。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">EP（DeepEP）与混合并行</div>
    <p>按专家切分 MoE 并用 DeepEP All-to-All 加速分发/合并，结合 PP 流水线与动态角色复用构建大规模集群拓扑。</p>
  </div>
</div>

---

## <span class="step-badge">01</span> 分层缓存动机与 HiCache 三层架构

### 为什么 Paged KV Cache 与 L1 前缀缓存仍不够？

在多轮长文档问答场景中，用户先提交“长文档 + 问题甲”，间隔一段时间后提交“同一长文档 + 问题乙”。由于两次输入共享相同的文档前缀，RadixAttention 理论上只需计算“问题乙”对应的增量 token。

然而，GPU HBM 容量严格受限。在两次提问之间，服务可能涌入大量并发请求；为了给活跃请求腾出 KV 槽位，缓存管理器必须触发 LRU 驱逐，淘汰暂未被锁定的历史前缀。若 KV Cache 仅驻留于 GPU 显存，一旦被驱逐，前缀复用机会便永久丢失，后续请求只能重新执行昂贵的 Prefill。

- **Paged KV Cache** 解决的是显存的细粒度分配与外部碎片问题；
- **L1 RadixAttention** 解决的是显存驻留前缀的零重复计算问题；
- **HiCache（Hierarchical KV Cache）** 解决的是更深一层的容量矛盾：**GPU 暂时放不下的历史 KV 状态，能否下沉至更大容量的存储介质，在再次命中时按需恢复？**

### L1、L2 与 L3 三层职责划分

SGLang HiCache 按数据物理位置构建三级缓存层次，自上而下容量递增、访问带宽递减、恢复延迟递增：

| 层级 | 物理存储位置 | 核心职责 | 命中后的执行路径 |
|---|---|---|---|
| **L1** | GPU HBM 显存 | 保存活跃请求与最高频复用的热前缀状态 | 数据已在 GPU，直接参与 Attention 计算 |
| **L2** | 本机 Host DRAM（锁页内存） | 承接从 L1 驱逐的温前缀，利用大内存池大幅拉长缓存留存窗口 | 分配 GPU 槽位，经 PCIe DMA（H2D）搬回 GPU |
| **L3** | 可选外部存储（本地 NVMe SSD / 分布式共享存储如 Mooncake Store、3FS、Redis） | 承载超大规模历史前缀；若为共享存储，支持**跨推理实例复用** | 先经存储/网络读入本机 Host DRAM，再由 Host 搬回 GPU |

![图 1. HiCache 缓存层级与恢复路径：下层保存更大规模历史状态，执行前所需 KV 沿 L3 → Host → GPU 路径恢复](assets/images/part3/3-1-HiCache缓存层级与恢复路径.png)

### 跨层前缀匹配与连续性约束

新请求到达时，同一段可复用前缀的 KV 可能分散在不同层级（前段仍在 GPU，中段已被驱逐到 Host，后段仅存于 L3）。因此，跨层前缀匹配必须同时确定两个信息：**连续匹配的长度到哪里**，以及**每一段 KV 从哪一层获取**。完整匹配流程分为三步：

1. **本地 L1/L2 树查找（纯元数据索引）**：沿本地 RadixTree 从根节点逐段比对 token ID。树节点同时维护该段前缀在 GPU（L1）与 Host（L2）上的槽位句柄。此阶段仅查表定位，不触发实际的 H2D 数据搬运。
2. **按需查询 L3（前缀指纹哈希）**：若启用了 L3，针对本地未命中的后续前缀，系统按固定页大小（例如每页 256 tokens）生成链式哈希 Key 向存储后端查询。该 Key 结合**此前累积前缀的哈希值与当前页 token 序列**共同计算，确保相同文本在不同上下文中不会发生语义冲突。由于采用按需查询，引擎无需在内存中维护全集群 L3 的全局位置表（参见 SGLang `python/sglang/srt/managers/cache_controller.py` 中的 `HiCacheController`）。
3. **确定连续可复用前缀边界**：跨层命中的片段必须从第 1 个 token 起严密首尾相接，**绝不允许中间缺失一段却跳到后半段复用**（因为后段 KV 的计算严格依赖前段历史状态）。此外，匹配到副本只代表“存在可读源”，L2/L3 片段必须完成向 GPU 的恢复才能参与计算。

假设一份 1,024 tokens 的文档前缀按 256 tokens/页切分，各页分布如下：

| 文档前缀位置 | 命中层级 | 参与 GPU 计算前的必要动作 |
|---|---|---|
| 第 1–512 tokens（Page 0–1） | **L1 (GPU)** | 无需搬运，直接读取 |
| 第 513–768 tokens（Page 2） | **L2 (Host)** | 分配 GPU 槽位，从 Host H2D 恢复至 GPU |
| 第 769–1,024 tokens（Page 3） | **L3 (Storage)** | 先从 L3 读入 Host 缓冲区，再恢复至 GPU |

只有当三段全部就绪时，才可完整复用 1,024 tokens；若 Page 3 读取失败或缺失，实际可复用前缀将截断为前 768 tokens，剩余 256 tokens 与新问题一起执行 Prefill。

<div markdown=1 class="intuition-box">
<p class="box-label">核心机制 · 精确匹配与混合模型状态完整性</p>
前缀匹配严格比对 token ID 序列的逐位一致性，而非语义相似度——即便文档正文完全一致，只要前置 System Prompt 或 Chat Template 改动了一个 token，整条前缀链路就会在分叉点失效。对于包含滑动窗口注意力（SWA）或线性递归层（Mamba / Gated DeltaNet）的混合架构模型，除常规全注意力 KV 外，还必须校验窗口 KV 与递归状态的完整性才能判定命中，对应实现可参考 SGLang `python/sglang/srt/mem_cache/unified_radix_cache.py` 中的 `UnifiedRadixCache`。
</div>

### RadixTree 多层状态同步：从 `mini-sglang` 到生产级 SGLang

在 Part 2.5 中，我们剖析了 `mini-sglang` 的单层基数树实现（`minisgl/kvcache/radix_cache.py`）。生产级 HiCache 并非另起炉灶维护三棵树，而是在同一棵 RadixTree 上扩展**多层槽位句柄与独立引用计数**，从而在一次树遍历中完成 L1/L2 同步管理与驱逐联动。

{% details 点击展开：mini-sglang 单层 RadixTree vs SGLang HiRadixCache 多层同步结构对比 %}

在 `minisgl/kvcache/radix_cache.py` 中，每个 `RadixTreeNode` 仅绑定 GPU L1 物理索引，节点被 `evict()` 驱逐后会直接从父节点的 `children` 字典中删除：

```python
# minisgl/kvcache/radix_cache.py (L1-only RadixTreeNode)
class RadixTreeNode:
    def __init__(self, key_fn: KEY_FN, tic: int | None = None) -> None:
        self.children: Dict[Any, RadixTreeNode] = {}
        self._parent: RadixTreeNode | None = None
        self.ref_count: int = 0          # 仅保护 GPU L1 槽位不被驱逐
        self.timestamp = tic or time.monotonic_ns()
        self._key: torch.Tensor          # token IDs
        self._value: torch.Tensor        # 仅记录 L1 GPU KV Pool 物理槽位索引
```

在生产级 SGLang（`HiRadixCache` / `UnifiedRadixCache`）中，节点状态扩展为**双层索引 + 双锁计数**，保证 L1 与 L2 在节点分裂（Split）、淘汰（Evict）和异步搬运期间严格一致：

| 状态字段 / 行为 | `mini-sglang` (`RadixPrefixCache`) | 生产级 SGLang (`HiRadixCache`) |
|---|---|---|
| **物理槽位指针** | 仅 `_value`（GPU 索引） | `value`（GPU 索引，驱逐后置 `None`）+ `host_value`（Host 内存页索引） |
| **引用计数保护** | 单一 `ref_count` | `lock_ref`（锁定 GPU 槽位）+ `host_ref_counter`（锁定 Host 槽位，防止 H2D/D2H 传输中途被覆盖） |
| **L1 显存驱逐行为** | 直接释放显存并从树中删除节点 | 仅释放 `value` 并将其置 `None`；**节点骨架保留在树中**以索引 `host_value` |
| **L2 内存驱逐行为** | 无 | 仅当叶子节点 `value is None` 且 `host_ref_counter == 0` 时，按 LRU 释放 `host_value` 并真正删节点 |
| **树节点分裂（Split）** | 仅切分 `_key` 与 `_value` | 同步切分 `key`、`value` 与 `host_value`（若存在），继承两层引用计数 |

这种“**L1 驱逐只摘数据不摘节点，L2 驱逐才彻底剪枝**”的设计，使跨层前缀查找只需单次树遍历，同时保证了异步 DMA 拷贝期间的并发内存安全。

{% enddetails %}

---

## <span class="step-badge">02</span> HiCache 生命周期、写策略与异步流水线优化

### 一次文档缓存的完整生命周期

继续沿用“同一份长文档 + 两个问题”的请求序列，一次典型的 L2 复用经历以下四个阶段：

1. **首次请求（计算与下沉备份）**：输入“文档 + 问题甲”，无可用缓存，GPU 执行完整 Prefill 生成文档 KV 并完成 Decode。依据配置的写策略，HiCache 将符合条件的文档前缀 KV 异步拷贝到 Host DRAM（L2），若启用 L3 则继续持久化到存储后端。备份是增加下层副本，GPU 原始数据继续保留供即时复用。
2. **显存压力驱逐**：两次提问之间其他请求涌入，GPU HBM 吃紧。缓存管理器驱逐文档前缀的 L1 GPU 槽位以释放显存，但 L2（及 L3）副本仍完好留存。
3. **二次请求（跨层命中与恢复）**：输入“同一文档 + 问题乙”。跨层匹配发现文档前缀命中 L2（或 L3），系统先在 GPU KV Pool 分配目标槽位，触发数据恢复：
   - **L1 命中**：直接使用 GPU 现有槽位；
   - **L2 命中**：Host → GPU（PCIe H2D）；
   - **L3 命中**：Storage → Host → GPU；
   - **未命中**：对缺失区间执行 Prefill 重算并写入新 KV。
4. **增量执行**：文档前缀 KV 恢复就绪后，系统仅对“问题乙”的新增 token 执行 Prefill 与 Decode。注意：**新增 token 在 Attention 阶段依然必须读取完整文档前缀的 KV**，缓存省去的是文档前缀本身的重复前向计算，而非跳过文档注意力读取。

![图 2. 文档缓存的备份、驱逐与恢复生命周期：备份增加下层副本，驱逐回收 GPU 显存，二次请求时从 L2 恢复复用](assets/images/part3/3-2-文档缓存的备份驱逐与恢复.png)

在 SGLang 源码 `HiCacheController`（`python/sglang/srt/managers/cache_controller.py`）中，Host、GPU 与 L3 之间的数据编排可归纳为三类核心操作原语：
- **`write`**：将 GPU L1 的 KV 页经 D2H 拷贝写入 Pinned Host Memory（L2），并异步刷入 L3 后端；
- **`load`**：将 Host（L2）上已就绪的 KV 页经 H2D 拷贝加载至预先分配好的 GPU（L1）物理槽位；
- **`prefetch`**：在请求排队阶段，提前将 L3 外部存储中的 KV 页异步拉取到 Host（L2）缓冲区。

### 写策略权衡：Write-Through vs Selective vs Write-Back

备份本身消耗 PCIe D2H 带宽、Host 内存容量与 L3 写入吞吐。如果把所有只出现一次的冷前缀无脑写入下层，不仅浪费带宽，还会挤占真正高频前缀的 Host 空间。SGLang 提供三种主流写策略：

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>Write-Through（直写）</h4>
    新前缀进入 L1 后立刻异步备份到 L2/L3。<strong>优势</strong>：未来复用概率最高，L1 驱逐时零额外拷贝等待；<strong>代价</strong>：写放大最严重，一次性冷流量会持续占用 PCIe 带宽与下层容量。
  </div>
  <div markdown=1 class="compare-card">
    <h4>Write-Through-Selective（选择性直写）</h4>
    为每个前缀节点维护命中计数器，仅当被访问次数达到阈值（如 $\ge 2$ 次）后才触发向 L2/L3 备份。<strong>优势</strong>：天然过滤一次性请求，大幅降低写放大；<strong>代价</strong>：首轮被驱逐后第二次请求仍需重算一次才能晋升。
  </div>
  <div markdown=1 class="compare-card">
    <h4>Write-Back（回写）</h4>
    前缀留在 L1 期间不备份，仅在被 L1 LRU 驱逐的瞬间才写回 L2。<strong>优势</strong>：彻底消除热点常驻 L1 期间的冗余写；<strong>代价</strong>：L1 突发显存告急时，释放槽位必须等待 D2H 回写完成，可能引入驱逐停顿。
  </div>
</div>

### 性能取舍：读回成本 vs 重算成本

开启 HiCache 并不自动带来更低的 TTFT——缓存命中率高，但若数据恢复耗时超过直接重算，首 token 延迟反而会恶化。

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 缓存恢复与 Prefill 重算的盈亏平衡条件</p>

对于长度为 $L_p$ tokens 的可复用前缀，不计流水线重叠时，端到端恢复时间由存储读取与 PCIe 传输两段构成：

$$
T_{\mathrm{restore}} \approx T_{\mathrm{storage}\to\mathrm{Host}} + T_{\mathrm{Host}\to\mathrm{GPU}} = \frac{V_{\mathrm{KV}}(L_p)}{B_{\mathrm{L3}}} + \frac{V_{\mathrm{KV}}(L_p)}{B_{\mathrm{PCIe}}}
$$

其中 L2 命中时第一项为 $0$；$V_{\mathrm{KV}}(L_p) = L_p \cdot 2 N_{\mathrm{layer}} N_{\mathrm{kv}} d_{\mathrm{head}} \cdot b_{\mathrm{dtype}}$ 为该前缀的 KV 总字节数（MLA 模型则替换为压缩 latent 维度 $d_c + d_R$）。另一方面，在计算受限的 Prefill 阶段，重算该前缀的时间近似为线性投影项与注意力二次项之和：

$$
T_{\mathrm{recompute}}(L_p) \approx \frac{2 N_{\mathrm{active}} L_p + 4 N_{\mathrm{layer}} d_{\mathrm{model}} L_p^2}{\mathrm{MFU} \cdot F_{\mathrm{GPU}}}
$$

其中 $N_{\mathrm{active}}$ 为单 token 激活参数量，$F_{\mathrm{GPU}}$ 为 GPU 峰值算力。只有当恢复耗时严格小于重算耗时，即：

$$
T_{\mathrm{restore}} < T_{\mathrm{recompute}}(L_p)
$$

下层命中才产生直接的 TTFT 收益。注意 $V_{\mathrm{KV}}(L_p)$ 随 $L_p$ 线性增长，而 $T_{\mathrm{recompute}}$ 包含 $O(L_p^2)$ 注意力项——**前缀越长、模型激活参数越大、KV 压缩比越高（如 GQA/MLA），HiCache 相对重算的优势就越悬殊。**

</div>

以下图中的教学假设为例：假设某段前缀重算需 200 ms，从 Host 经 PCIe 恢复仅需 40 ms，则 L2 命中净赚 160 ms；但若慢速 L3 存储读取 + Host 搬运总计耗费 250 ms，在不做预取的情况下，强行从 L3 读回反而不如直接重算。

![图 3. 恢复缓存与重新计算的成本对比（教学假设数字，不含共同后缀计算，非实测基准）](assets/images/part3/3-3-恢复缓存与重新计算的成本.png)

### 优化一：异步预取（Async Prefetch）

为了消除 L3 存储读取暴露在关键路径上的等待延迟，HiCache 利用请求排队窗口执行**异步预取（Prefetch）**。当 GPU 正在执行请求 A 时，排在等待队列中的请求 B 若被检测到前缀命中 L3，调度器会立刻通过后台线程池将 B 的 L3 KV 页拉取至本机 Host DRAM，使慢速存储 I/O 与请求 A 的 GPU 计算并发重叠。

![图 4. 异步预取时间线：在请求 B 排队期间将其 L3 KV 预取至 Host，与请求 A 的 GPU 计算交叠（时长为教学假设）](assets/images/part3/3-4-预取与请求排队时间线.png)

当调度器轮到执行请求 B 时，若 L3 预取尚未全部完成，SGLang 提供三种终止策略以权衡等待时间与重算开销：

| 预取策略 | 轮到执行但尚未读完时的行为 | 工程取舍与适用场景 |
|---|---|---|
| `best_effort` | 不额外阻塞，立刻截断并复用已就绪前缀，剩余部分直接重算 | 最小化排队等待，适合短前缀或存储链路偶发抖动场景 |
| `wait_complete` | 阻塞等待全部目标页读完后再启动 GPU 计算 | 最大化前缀复用率，适合超长上下文重算极度昂贵的场景 |
| `timeout` | 在设定的最大等待时限内继续拉取，超时后使用已就绪部分 | 在额外等待延迟与重算算力消耗之间做可控折中 |

### 优化二：按层恢复与 PCIe/计算重叠（Layer-wise Overlap）

即使数据已就位 Host DRAM，一次性把全部 $N_{\mathrm{layer}}$ 层的 KV 搬完再启动计算仍会让 GPU Tensor Core 出现明显空闲。由于 Transformer 严格逐层前向执行，计算第 $l$ 层时仅依赖第 $l$ 层的历史 KV，完全不必等待第 $l+1 \dots N_{\mathrm{layer}}-1$ 层到达 GPU。

借助 Pinned Host Memory（锁页内存）与独立的 CUDA H2D Copy Stream，HiCache 实现了**按层流水线恢复**：
- 第 0 层 KV 到达 GPU 后，计算流（Compute Stream）立刻启动新增 token 的第 0 层前向计算；
- 与此同时，搬运流（Copy Stream）经 PCIe 异步传输第 1 层 KV；
- 每层计算开始前仅通过轻量级 `cudaStreamWaitEvent` 确认本层 KV 已落盘 GPU。

![图 5. 按层恢复与计算重叠对比：逐层搬运使 H2D 通信隐藏在当前层计算之下，但每层仍严格遵守自身数据就绪依赖（时长为教学假设）](assets/images/part3/3-5-按层恢复与计算重叠.png)

只要单层计算耗时覆盖单层 H2D 传输耗时（$T_{\mathrm{compute}}^{(l)} \ge T_{\mathrm{H2D}}^{(l)}$），PCIe 搬运延迟几乎可以被完全隐藏；反之若新增后缀极短导致计算过快，计算流仍需在层边界等待搬运完成。

### 场景适配检查与生产验证方法

判断业务是否应启用 HiCache，需依次检验两个条件：
1. **存在显著的长前缀复用**：如多轮长对话、固定长文档反复 QA、Agent 共享系统指令与工具上下文。若请求高度离散或输入极短，分层缓存无法产生有效命中。
2. **存在明显的 L1 显存驱逐压力**：如果热点前缀已能长期常驻 GPU HBM，下沉至 L2/L3 边际收益极低；只有当活跃历史总量远超单机 HBM、复用时间间隔跨越多轮驱逐周期时，L2/L3 才能把流失的命中率拉回来。同时需明确：**HiCache 主要优化重复 Prefill 的 TTFT 与输入吞吐，既不会直接加速 Decode 阶段，也不会扩大模型的最大上下文窗口。**

在单机环境验证 L1 + L2 两级缓存时，可通过如下命令启动（不会自动挂载共享 L3；Host 池比例、写策略及外部存储接入需按实际部署版本配置）：

```bash
python3 -m sglang.launch_server \
  --model-path Qwen/Qwen3-0.6B \
  --enable-hierarchical-cache \
  --hicache-ratio 2.0 \
  --hicache-write-policy write_through_selective
```

压测验证应构造“长前缀复用 + 中间穿插高并发驱逐流量”的对照负载，在保持模型、并发度与请求分布一致的前提下，对比开关 HiCache 时的 **TTFT 中位数与 P99 尾延迟、输入吞吐、L1/L2/L3 各层实际复用 token 数、Host 内存占用及 PCIe 带宽利用率**。

<p markdown=1 class="takeaway"><strong>工程法则：</strong>评估分层缓存切忌只盯“缓存命中率”——必须同时盯紧 TTFT P99 与系统吞吐。当 L2/L3 恢复带宽饱和导致拖慢尾延迟时，应优先收紧写策略（切换至 <code>write_through_selective</code>）、调小预取超时阈值或启用按层 H2D 重叠。</p>

---

## <span class="step-badge">03</span> 张量并行（TP）的扩展极限：通信墙与 KV 切分天花板

在 Part 2.6 中，我们通过张量并行（Tensor Parallelism, TP）将单层权重矩阵按列/行切分到多张 GPU 上，解决了单卡显存放不下模型权重的问题。然而在生产环境中，试图通过把 TP 无限扩到 16 路、32 路来换取更低延迟或更大吞吐，很快会遭遇两重硬限制。

### 限制一：层内高频 All-Reduce 通信墙

标准 Transformer 每一层内部至少包含两次跨卡归约（All-Reduce）：一次在 Attention 输出投影（$W_O$）之后，一次在 FFN / MoE 输出投影（$W_{\text{down}}$）之后。以 64 层模型为例，每生成一个 token 就必须执行 128 次全卡同步通信。

![图 6. TP 层内通信示意：单层 Transformer 内 Attention 与 FFN 分片各自触发一次 All-Reduce 归约同步](assets/images/part3/4-1-TP层内通信.png)

在 `mini-sglang` 中，这一同步边界直接体现在 `minisgl/distributed/impl.py` 的 `PyNCCLDistributedImpl.all_reduce`（底层调用 PyNCCL）以及 `minisgl/layers/moe.py` 的 `MoELayer.forward` 末尾的 `self._comm.all_reduce(final_hidden_states)`。

当 TP 从 4 卡扩到 8 卡乃至跨机 16 卡时，每张卡分摊到的 GEMM 计算量减半，但 All-Reduce 的核函数启动延迟、NVLink/RDMA 传输耗时与多卡同步栅栏开销却不降反增。尤其在小 batch Decode 阶段（原本就是内存受限、单卡计算微秒级），省下的计算时间往往不足以抵消新增的通信耗时；一旦跨出单机 NVLink 域落到机间以太网/IB 网络，TP 延迟甚至会发生倒退。

### 限制二：GQA 与 MLA 的 KV Cache 切分天花板

标准 MHA 可以沿 head 维度线性切分 KV Cache，每张 GPU 只存 $N_{\mathrm{kv}} / \mathrm{TP}$ 个 head。但现代主流大模型普遍采用 GQA（Grouped-Query Attention）或 MLA（Multi-Head Latent Attention）以压缩单 token KV 体积，这在增大 TP 时带来了截然不同的切分极限：

- **GQA 的 head 数量下限**：多个 Query head 共享 1 个 KV head。以常见的 $N_{\mathrm{kv}} = 8$ 为例，8 路 TP 时每张卡恰好存 1 个 KV head；当 TP 扩到 16 路时，已无完整 KV head 可分，系统被迫在多张卡上**复制相同的 KV head**，单卡 KV 显存占用不再下降。
- **MLA 的全局共享压缩缓存**：DeepSeek-V2/V3 采用的 MLA 将所有 Query head 依赖的历史信息压缩为一个共享低秩潜向量 $\mathbf{c}_t^{KV} \in \mathbb{R}^{d_c}$（加上解耦 RoPE 键向量 $\mathbf{k}_t^R$）。它不再按 head 拆分存储；在常规 TP 实现中，每张 GPU 都必须**完整复制一份该请求的压缩缓存**，导致 $\mathrm{TP}$ 路并行产生 $\mathrm{TP}\times$ 的总显存冗余！

![图 7. GQA 与 MLA 的缓存共享及 TP 切分极限：当 TP 超过可分 head 维度或面对共享压缩缓存时，增加 GPU 不再降低单卡 KV 占用](assets/images/part3/4-2-GQA与MLA缓存共享及TP切分.png)

这一现象在 `mini-sglang` 源码中有最直白的印证：`minisgl/kvcache/mha_pool.py` 在初始化物理显存池时，通过 `div_even(..., allow_replicate=True)` 显式处理了 `tp_size > num_kv_heads` 时的被动复制逻辑：

```python
# minisgl/kvcache/mha_pool.py
tp_info = get_tp_info()
local_kv_heads = div_even(num_kv_heads, tp_info.size, allow_replicate=True)
self._kv_buffer = torch.empty(
    (2, num_layers, num_pages, page_size, local_kv_heads, head_dim), ...
)

# minisgl/utils/misc.py
def div_even(a: int, b: int, allow_replicate: bool = False) -> int:
    if allow_replicate and b > a:
        assert b % a == 0, f"{b = } must be divisible by {a = } for KV head replication"
        return 1  # 每卡被迫保留 1 个完整副本，单卡 KV 显存不再随 TP 减小！
    assert a % b == 0
    return a // b
```

既然继续切细单层矩阵既撞通信墙又撞 KV 复制墙，横向扩展就必须改变分工维度：**按请求切分（Router + DP Attention）、按专家切分（EP）、按模型层切分（PP）**。

---

## <span class="step-badge">04</span> SGLang Router 缓存感知路由与 DP Attention

### 集群入口：SGLang Router 与缓存感知负载均衡

当集群部署了多个独立推理副本（Standard DP）或多个 DP Attention 工作组时，前端负载均衡器的调度策略直接决定 RadixAttention 的生死。

若沿用传统微服务架构的 **Round-Robin（轮询）** 或 **Random（随机）** 策略，同一多轮对话或共享长 System Prompt 的连续请求会被打散到不同 Worker 上——结果每个 Worker 都经历冷缓存未命中，不仅重复执行 Prefill，还在集群内制造大量重复的 KV 副本。

**SGLang Router**（Rust 编写的高性能路由层 `sglang-router`）通过**缓存感知负载均衡（Cache-Aware Load Balancing）**打破了这一困局：

<div markdown=1 class="algorithm">
<strong>SGLang Router 缓存感知路由核心决策机制：</strong>
<ol>
  <li><strong>轻量级近似前缀树</strong>：Router 在控制面为每个 Worker 维护一棵近似 RadixTree（仅记录字符/token 前缀与 Worker 映射，无需与 GPU 显存实时强同步，并按周期根据 Worker 容量做衰减驱逐）。</li>
  <li><strong>负载状态判定</strong>：实时追踪各 Worker 当前活跃与排队请求数 $L_i$，计算集群最大负载 $L_{\max}$ 与最小负载 $L_{\min}$。</li>
  <li><strong>双模式自适应路由</strong>：
    <ul>
      <li><strong>负载相对均衡时</strong>（$L_{\max} - L_{\min} \le \tau_{\text{abs}}$ 或 $L_{\max} / \max(L_{\min}, 1) \le \tau_{\text{rel}}$）：走<strong>缓存亲和模式（Cache-Aware）</strong>，遍历近似前缀树找出最长匹配前缀对应的 Worker；若命中率超过阈值直接定向派发，最大化 RadixCache 命中率。</li>
      <li><strong>出现负载倾斜时</strong>（超过上述阈值）：立刻切换为<strong>最短队列模式（Shortest-Queue）</strong>，将新请求导向 $L_{\min}$ 对应的空闲 Worker，防止单一热门前缀把某张卡打爆造成长尾排队，同时把该前缀注册到新 Worker 的树中以自然分摊后续流量。</li>
    </ul>
  </li>
</ol>
</div>

### DP Attention：按请求切分 Attention 与 KV Cache

针对 MLA（如 DeepSeek-V3）和超大 TP 下 GQA 的 KV 复制浪费，SGLang（v0.4 起）引入了 **Data Parallel Attention（DP Attention）**。其物理直觉极为直接：**不同请求在 Attention 阶段互不依赖**——生成请求 A 的下一个 token 只需读取 A 自身的历史 KV，完全不需要访问 B、C、D 的缓存。

假设有 4 张 GPU 处理请求 A、B、C、D。在复制 MLA 缓存的 4 路 TP 方案下，每张卡都要存 4 份完整 KV；改用 4 路 DP Attention 后，各卡只处理各自认领请求的 Attention 并独享其 KV：

| GPU | 原先复制 KV 的 TP 方案 | 改用 DP Attention 方案 |
|---|---|---|
| **GPU 0** | 保存 A、B、C、D 的完整 KV | 仅负责 A 的 Attention，仅保存 A 的 KV |
| **GPU 1** | 保存 A、B、C、D 的完整 KV | 仅负责 B 的 Attention，仅保存 B 的 KV |
| **GPU 2** | 保存 A、B、C、D 的完整 KV | 仅负责 C 的 Attention，仅保存 C 的 KV |
| **GPU 3** | 保存 A、B、C、D 的完整 KV | 仅负责 D 的 Attention，仅保存 D 的 KV |

![图 8. DP Attention 的请求与 KV 分工：消除四重 KV 复制后，4 个各占 1 GB 的请求总 KV 显存从 16 GB 降至 4 GB](assets/images/part3/4-3-DPAttention请求与KV分工.png)

### 容量释放收益与工程边界

延续上图数值：设每请求 KV 占 1 GB，每张卡划出 4 GB 显存用于 KV Cache。
- **复制型 4 路 TP**：A、B、C、D 4 个请求就填满每张卡的 4 GB（全机 16 GB 仅容纳 4 个请求）。
- **4 路 DP Attention**：每张卡独存 4 个不同请求，4 张卡合计容纳 **16 个并发请求**——理论有效 KV 容量扩大为原来的 $D = 4$ 倍，使 Decode 阶段得以采用更大的全局 Batch Size，从而把算术强度拉向 Compute-Bound 区域以大幅提升集群总吞吐。

需要注意两项工程约束：
1. **实际容量提升略低于理论 $D$ 倍**：每张卡需额外保留一份完整的 Attention 权重副本（相比 TP 切分权重会多占一部分显存）及临时激活缓冲区，且需防范各 DP rank 间请求长度严重不均导致的单卡 OOM；若原模型是 KV head 充足的 GQA 且尚未触发复制，DP Attention 并没有额外的“去重”红利。
2. **吞吐量并非自动线性翻 $D$ 倍**：能装下 4 倍请求不代表计算与通信时间归零，实际吞吐仍受后续 FFN/MoE 计算量及跨卡通信带宽制约。

### Attention 独立，不代表整层零通信

DP Attention 与传统整模型数据并行（Standard DP）的本质区别在于**分工粒度仅限定于 Attention 模块**：
- **Standard DP**：每组 GPU 独立运行完整模型副本，组间零层内通信，仅靠前端 SGLang Router 分发请求。
- **DP Attention**：Attention 阶段按请求并行（甚至可叠加小规模 TP 形成 `DP × TP_attn`）；算完 Attention 后，各卡产生的**当前步 token 隐藏状态激活**会立刻汇入共享的 FFN/MoE 并行域——若 FFN 采用 TP，需经 All-Gather / Reduce-Scatter 整理布局；若 MoE 采用 EP，则经 All-to-All 分发给对应专家所在的卡，计算完毕再送回原 Attention 所属 GPU。

**关键在于：跨卡流动的仅仅是当前步的薄激活张量，庞大的历史 KV Cache 始终原地钉死在负责该请求的 GPU 显存中，全程零搬迁。**

---

## <span class="step-badge">05</span> 专家并行（EP）与 DeepEP All-to-All 通信优化

### MoE 权重显存墙与 TP vs EP 切分差异

Mixture of Experts（MoE）模型将传统稠密 FFN 替换为 $E$ 套独立的前馈专家网络（如 DeepSeek-V3 每层包含 256 个路由专家 + 1 个共享专家），由轻量化 Router 门控为每个 token 动态选出得分最高的 $\text{top-}k$ 个专家加权求和。

虽然单个 token 仅激活极少数专家，但同一批次内的不同 token 会命中全量专家，因此**全部 $E$ 套专家权重必须常驻 GPU 显存**。对比两种多卡切分方式：
- **MoE 走 TP**（如 `mini-sglang` 的 `minisgl/layers/moe.py` 中 `MoELayer` 所实现）：每张卡仍保存全部 `num_experts` 个专家，只是把每个专家的 `intermediate_size` 切成 $1/\mathrm{TP}$ 窄条，算完后再做一次 `all_reduce`。当专家本身中间维度较小（细粒度 MoE）且卡数较多时，窄矩阵 GEMM 导致 Tensor Core 利用率暴跌，且层内 All-Reduce 开销极高。
- **MoE 走 EP（Expert Parallelism）**：保持单个专家权重矩阵完整，将 $E$ 个专家均匀分摊到 $\mathrm{EP}$ 张 GPU 上，每张卡仅存放并计算 $E / \mathrm{EP}$ 个完整专家。

### EP 三阶段执行流：Dispatch → Compute → Combine

假设 8 个专家均匀部署在 4 张 GPU 上（每卡 2 个专家）：

| GPU 编号 | 驻留专家 |
|---|---|
| **GPU 0** | E0、E1 |
| **GPU 1** | E2、E3 |
| **GPU 2** | E4、E5 |
| **GPU 3** | E6、E7 |

若 GPU 0 上完成 Attention 的某个 token 被 Router 路由至 E2（在 GPU 1）和 E7（在 GPU 3），系统执行三步标准流程：
1. **分发（Dispatch）**：通过 **All-to-All** 集合通信，将 token 激活向量精准发送到目标专家所在的 GPU 1 与 GPU 3（仅发往选中的专家卡，绝不全量广播）。
2. **专家计算（Expert Compute）**：各 GPU 对本地汇总到的所有 token 执行融合分组矩阵乘（Fused Grouped GEMM，如 GPU 1 运行 E2，GPU 3 运行 E7）。
3. **合并（Combine）**：再次通过 **All-to-All** 将各专家的输出结果回传至源卡 GPU 0，按 Router 门控权重加权求和，得到该 token 的 MoE 层输出。

![图 9. EP 分发、专家计算与合并流程：GPU 0 的 token 激活经 All-to-All 发往 E2 与 E7 所在卡，算完回传并加权合并](assets/images/part3/4-4-EP分发计算与合并.png)

### 生产级 DeepEP All-to-All、TBO 与负载不均治理

在大规模跨机 EP 部署（如 SGLang 在 96 张 H100 上部署 DeepSeek-V3/R1，采用 DP Attention + 大规模 EP）中，朴素 NCCL All-to-All 很快会沦为瓶颈。SGLang 深度集成了 **DeepEP** 专用通信库与系统级调度优化：

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>DeepEP 双模式通信核函数</h4>
    <ul>
      <li><strong>Prefill 高吞吐核（Normal Kernel）</strong>：面向大批量 token，利用 NVLink 与 RDMA 非对称域转发——机内先经高带宽 NVLink 汇聚，跨机 RDMA 仅转发一次到目标节点后再经目标节点 NVLink 扇出，大幅压缩跨机带宽消耗。</li>
      <li><strong>Decode 低延迟核（Low-Latency Kernel）</strong>：面向小批量延迟敏感场景，基于 NVSHMEM / IBGDA 实现<strong>纯 GPU 发起的 RDMA 单边读写</strong>，彻底绕过 CPU 调度代理，将跨机 Dispatch/Combine 延迟压至数十微秒级。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>Two-Batch Overlap（TBO）与 EPLB</h4>
    <ul>
      <li><strong>双微批次重叠（TBO）</strong>：把同一层内的输入拆为两个微批次，让 Micro-Batch 0 执行 Attention/MoE 算子时，Micro-Batch 1 后台挂钩异步执行 DeepEP Dispatch/Combine，彻底隐藏跨机 All-to-All 通信。</li>
      <li><strong>专家负载不均与 EPLB</strong>：即便每卡静态放相同数量的专家，线上流量也可能扎堆命中某几个“热点专家”（如 E2），导致其他 GPU 算完后被迫空等慢卡（Straggler）。生产环境通过统计各专家实际接收 token 分布，启用 <strong>EPLB（Expert Parallel Load Balancer）</strong> 为热点专家部署多个冗余副本并动态重排映射，削平长尾拖尾。</li>
    </ul>
  </div>
</div>

---

## <span class="step-badge">06</span> 流水线并行（PP）与生产级混合并行拓扑

### 按模型层划分 Stage

当模型规模庞大且多节点间缺乏超高带宽互联（例如只有普通 100/200 Gbps 以太网，无法支撑跨机 TP 或高频跨机 EP）时，可以采用 **流水线并行（Pipeline Parallelism, PP）**：将连续的模型层切分为若干个 **Stage（阶段）**，例如把 24 层模型依次划分为第 1–8 层（Stage 0）、第 9–16 层（Stage 1）和第 17–24 层（Stage 2）。

每个 Stage 仅存放对应层的权重与 KV Cache，计算完毕后只需通过极轻量的点对点（P2P）通信将单层边界的隐藏状态激活发送给下一个 Stage。因此，PP 非常适合跨机部署，并在每个 Stage 内部自由嵌套 TP、DP Attention 或 EP。

### 流水线气泡（Bubble）与 Micro-Batch 定量推导

若仅将一整批数据串行送入 3 阶段流水线，任意时刻只有 1 张 GPU 在干活，其余 2 张处于空转等待——这些无效算力空洞称为**流水线气泡（Bubble）**。为填满流水线，调度器将一批独立请求拆分为 $M$ 个 **micro-batch（微批次）** 交错注入：当 Stage 0 把 micro-batch A 移交 Stage 1 后，立刻开工处理 B。

![图 10. 24 层模型三阶段 PP 与四微批次交错时间线：A/B/C/D 交错推进显著压缩总耗时，但首尾填满与排空期仍存在灰色气泡](assets/images/part3/4-5-PP层划分与流水线气泡.png)

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 推理流水线加速比与气泡占比</p>

设流水线共有 $P$ 个耗时均衡的 Stage（每阶段处理一个 micro-batch 耗时均为 $t_s$，暂忽略 P2P 传输开销），共切分 $M$ 个独立 micro-batch：

1. **总完成时间片**：首个微批次需经过 $P$ 个时间片抵达终点，后续 $M - 1$ 个微批次每隔 $1$ 个时间片依次输出，故总耗时为 $(M + P - 1) t_s$（对比无切分串行执行所需的 $P \cdot M \cdot t_s$）。
2. **有效计算与气泡占比**：所有 Stage 合计有效工作槽位为 $P \cdot M$，总占用的 GPU 时间槽位为 $P(M + P - 1)$，由此得到理论气泡占比：

$$
\text{Bubble Ratio} = \frac{P(M + P - 1) - P \cdot M}{P(M + P - 1)} = \frac{P - 1}{M + P - 1}
$$

代入图 10 参数（$P = 3, M = 4$）：总耗时从串行 $12$ 个时间片压缩至 $4 + 3 - 1 = 6$ 个时间片，气泡占比为 $\frac{3-1}{4+3-1} = \frac{2}{6} = 33.3\%$。当微批次数量 $M \gg P$ 时，稳态气泡趋近于 $0$。

</div>

### Micro-Batch 的工程约束与自回归限制

- **粒度不能无限缩小**：micro-batch 过小会导致单次矩阵乘无法吃满 GPU Tensor Core，且成倍增加 P2P 通信次数与 Python/CUDA 调度开销；同时各 Stage 的层数与计算量必须均衡（考虑首层 Embedding 与末层 LM Head 开销），否则最快 Stage 仍要阻塞等待最慢 Stage。
- **自回归生成的硬依赖**：同一请求必须先吐出第 $t$ 个 token，才能构造第 $t+1$ 步的输入。因此图 10 中的 A、B、C、D **必须来自不同请求**，绝不能用同一请求尚未生成的未来 token 填补流水线。当线上并发极低（例如仅有 1 个请求逐 token Decode）时，该请求依然要串行穿过所有 Stage，增加 PP 阶段数无法降低单请求延迟，反而会叠加跨阶段传输开销。

### 四大并行范式对比与生产级混合拓扑法则

生产级大模型集群几乎从不依赖单一并行维度，而是根据显存瓶颈（权重 vs KV）、网络拓扑（NVLink vs RDMA）与模型结构（Dense vs MoE、GQA vs MLA）组合编排：

| 并行方式 | 分工对象 | 核心解决的问题 | 主要工程代价 |
|---|---|---|---|
| **TP（张量并行）** | 单层权重矩阵与计算维度 | 分摊超大单层权重、降低单请求延迟 | 每层 2 次 All-Reduce；切过细拉低算力效率；GQA/MLA 存在 KV 复制天花板 |
| **DP Attention** | 不同请求的 Attention 与 KV | 消除 MLA/GQA 多卡 KV 复制，成倍扩大有效并发 Batch | 需保存 Attention 权重副本；依赖 SGLang Router 防负载倾斜；与后续 FFN/MoE 需布局转换 |
| **EP（专家并行）** | MoE 层的不同专家网络 | 分摊海量 MoE 专家权重并保持完整单专家 GEMM 效率 | 高频 All-to-All 分发/回收通信；热点专家导致负载不均（需 DeepEP + TBO + EPLB） |
| **PP（流水线并行）** | 连续的模型层（Stage） | 跨低带宽节点横向容纳超深模型、扩大总吞吐 | 跨阶段 P2P 传输、首尾流水线气泡、对低并发单请求无加速 |

<div markdown=1 class="intuition-box">
<p class="box-label">实战案例 · DeepSeek-V3 与 SGLang 混合并行卡数陷阱</p>
以 DeepSeek-V3 技术报告（第 3.4 节）及 SGLang 生产级部署为例：在跨机多卡集群上，<strong>Attention 阶段配置为 DP Attention（按需叠加小路 TP），而 MoE 阶段复用同一批物理 GPU 切换为大规模 EP</strong>（例如 Decode 节点在 32–96 张 H100 上采用 <code>DP_attn = 32, EP = 32</code> 甚至更大规模 EP，配合 DeepEP 低延迟核与 EPLB 冗余专家）。<br><br>
计算集群总卡数时切忌盲目把所有并行度连乘——必须明确<strong>哪些并行维度共用同一组物理 GPU（分时切换角色）</strong>，哪些维度是正交展开（如 <code>PP × (同一 Stage 内卡数)</code>）。选型起点永远是 Profiling 瓶颈归因：显存被 KV 打满优先考虑 DP Attention / HiCache；显存被 MoE 权重打满优先上 EP；跨机网络带宽受限优先用 PP 切阶段。
</div>

---

## <span class="step-badge">07</span> 本章核心要点与自测题

### 核心要点速览

1. **HiCache 延伸前缀缓存边界**：通过 L1（GPU HBM）→ L2（Host DRAM）→ L3（SSD/共享存储）扩展历史留存空间，依赖统一 RadixTree 同步多层索引与引用计数，并用 Write-Through-Selective / Write-Back、排队期异步预取和按层 H2D/计算重叠化解搬运延迟。
2. **TP 存在通信与 KV 双天花板**：层内 $2L$ 次 All-Reduce 限制了小 batch 扩展性，GQA（$\mathrm{TP} > N_{\mathrm{kv}}$）与 MLA 共享潜向量决定了单靠增大 TP 无法继续压缩单卡 KV 占用。
3. **三维协同实现集群横向扩展**：前端用 SGLang Router 做缓存感知负载均衡，Attention 层用 DP Attention 消除 KV 复制，MoE 层用 EP + DeepEP All-to-All + TBO + EPLB 摊薄权重与通信，跨低速节点用 PP + Micro-Batch 分段扩展。

### 章节工程自测题

**Part A · 分层缓存（HiCache）**

1. 已有 Paged KV Cache 和 L1 前缀缓存，为什么生产环境仍可能需要 HiCache？三者分别解决什么问题？
2. 同一段前缀分别命中 L1、L2 和 L3 时，参与 GPU 计算前需要执行哪些步骤？L3 是否必然是跨机共享存储？
3. 某段前缀重算需要 150 ms，从 Host 恢复需要 30 ms，从外部存储读取额外需要 200 ms。在不考虑重叠时，L2 命中与 L3 命中是否都具有延迟收益？
4. 请求排队期执行预取（Prefetch）的作用是什么？轮到执行时尚未读完，`best_effort`、`wait_complete` 和 `timeout` 各自如何取舍？
5. 为什么第 0 层 KV 就绪即可启动计算，而不必等待全部层恢复完毕？这种按层重叠依然必须遵守什么数据依赖？
6. 开启 HiCache 后前缀命中率上升，但 TTFT P99 尾延迟反而恶化，应从哪些维度排查根因？

**Part B · 横向扩展（Scale-Out）**

7. **并行选型匹配**：为以下四种诉求分别匹配最直接的并行方式（TP / DP Attention / EP / PP），并指出其引入的一项核心代价：
   - （a）由多张 GPU 共同承担某个超大稠密线性层的权重与计算；
   - （b）MLA 模型的请求缓存在多卡间被重复拷贝，显存无法容纳更多并发请求；
   - （c）MoE 专家总参数量过大，希望每张卡仅存放其中一部分专家；
   - （d）将连续模型层部署到不同物理机器上，让多批请求依次流过。
8. 某 GQA 模型有 8 个 KV head。为什么从 8 路 TP 扩展到 16 路 TP 时，不能认为每张卡的 KV Cache 会减半？（提示：结合 `minisgl/kvcache/mha_pool.py` 回答）
9. 消除四重 KV 复制后，理论可容纳的等长请求数扩大为 4 倍。为什么实测系统吞吐量不一定同步翻 4 倍？
10. GPU 0 上的 token 完成 Attention 后，路由选中了 GPU 1 与 GPU 3 上的专家。描述其完成 MoE 计算的通信步骤，并说明该 token 对应的历史 KV 是否需要一并迁移。
11. EP 部署中每张卡放置相同数量的专家，能否保证各卡计算负载均衡？还需观测什么指标并采取什么手段？
12. 参照图 10（3 阶段 PP），若只有 A、B 两个 micro-batch，计算总耗时时间片与气泡占比；并解释为什么不能把同一请求尚未生成的未来 token 当作独立 micro-batch 注入流水线。

{% details 点击展开全部 12 题参考工程解析 %}

**Part A · HiCache 解析**

1. **三者分工**：Paged KV Cache 解决显存碎片与动态按页分配；L1 RadixAttention 解决显存内既有前缀的零重算复用；HiCache 解决 GPU HBM 物理容量有限导致热门前缀被频繁驱逐的问题，把历史状态延伸到 Host DRAM（L2）和外部存储（L3）。
2. **三层恢复路径与 L3 属性**：L1 命中直接在 GPU 读取；L2 命中需分配 GPU 槽位并经 PCIe H2D 恢复；L3 命中需先由存储读入本机 Host，再由 Host 恢复至 GPU。L3 不一定是跨机共享存储——既可以是单机本地 NVMe SSD（仅扩充单实例容量），也可以是分布式共享存储（额外支持跨实例前缀复用）。
3. **收益判定**：L2 恢复耗时 $30\text{ ms} < 150\text{ ms}$，净节省 $120\text{ ms}$，有显著延迟收益；L3 完整恢复耗时 $200 + 30 = 230\text{ ms} > 150\text{ ms}$，在无预取重叠条件下反而慢了 $80\text{ ms}$，无延迟收益（不如直接重算）。
4. **预取与三策略**：预取利用排队空档把 L3→Host 慢速读取与当前 GPU 请求的计算并发重叠，避免读取暴露在关键路径上。未读完时：`best_effort` 不等待、用已就绪前缀并重算剩余部分（保响应速度）；`wait_complete` 等到全部读完（保最高复用率，适合重算极贵的长前缀）；`timeout` 设定等待上限，折中排队延迟与重算成本。
5. **按层重叠与依赖**：Transformer 严格逐层计算，第 $l$ 层只消费第 $l$ 层的 KV，因此可在执行第 $l$ 层时异步搬运第 $l+1$ 层 KV。但它不破坏逐层数据依赖——第 $l$ 层启动前必须通过 CUDA Event 确认第 $l$ 层自身 KV 已完整抵达 GPU，否则计算流必须等待。
6. **命中升但 P99 恶化排查方向**：（1）L2/L3 恢复耗时高于短前缀重算耗时（$T_{\mathrm{restore}} > T_{\mathrm{recompute}}$）；（2）写策略过于激进（如 `write_through`）导致大量一次性冷流量打满 PCIe D2H 带宽，反向挤占 H2D 恢复带宽；（3）预取采用 `wait_complete` 在存储抖动时拉爆长尾等待；（4）L1 驱逐时 `write_back` 同步阻塞新请求槽位分配。

**Part B · Scale-Out 解析**

7. **并行匹配**：
   - （a）**TP** — 代价：每层需执行两次 All-Reduce 跨卡通信，切分过细会拉低算力效率；
   - （b）**DP Attention** — 代价：各卡需保留 Attention 权重副本、需处理请求负载均衡，且与后续 FFN/MoE 存在激活交换；
   - （c）**EP** — 代价：高频 All-to-All 分发与合并通信，以及热点专家引发的负载倾斜；
   - （d）**PP** — 代价：流水线气泡、阶段间 P2P 传输及阶段耗时不均引发的等待。
8. **GQA 切分下限**：按完整 KV head 切分最多只能支持 8 路（每卡 1 个 KV head）。扩展到 16 路时已无更多 head 可分，系统必须令多张卡复制相同的 KV head（正如 `minisgl/utils/misc.py` 中 `div_even(8, 16, allow_replicate=True)` 返回 `1`），因此单卡仍存 1 个完整 KV head，显存不会减半。
9. **容量 4 倍不等于吞吐 4 倍**：（1）每卡需多存 Attention 权重副本和更大的临时激活缓冲，实际可用 KV 槽位略小于 4 倍；（2）请求长短不均会导致 DP rank 间负载倾斜；（3）容纳 4 倍并发后，Attention/FFN 计算时间、跨卡通信量与调度开销都会随之上升，系统可能撞上计算或带宽上限。
10. **EP 路由步骤与 KV 位置**：经 All-to-All Dispatch 把该 token 的当前步激活分别发给 GPU 1（E2）和 GPU 3（E7）→ 两卡并行执行专家 GEMM → 经 All-to-All Combine 将两份输出传回 GPU 0 并按路由权重加权合并。**完整历史 KV 完全不需要搬迁**，始终留在负责该请求 Attention 的 GPU 0 上。
11. **EP 负载均衡**：不能保证——输入语料可能高度集中路由到少数热点专家，造成部分卡严重过载而其余卡空等。需要观测**每个专家在统计窗口内实际接收的 token 计数分布**，并借助 EPLB 为热点专家部署冗余副本并动态重分配到不同卡。
12. **2-Micro-Batch 三阶段流水线与自回归限制**：$P=3, M=2$ 时，时间片排布为：T1（S0:A）、T2（S0:B, S1:A）、T3（S1:B, S2:A）、T4（S2:B），共需 $M + P - 1 = 4$ 个时间片。总 GPU 槽位 $3 \times 4 = 12$，有效槽位 $3 \times 2 = 6$，灰色气泡槽位 $6$ 个，气泡占比 $= \frac{3-1}{2+3-1} = \frac{2}{4} = 50\%$。由于自回归生成严格串行——必须等当前 token 走完所有 Stage 并采样出来，才能知道下一个 token 是什么——所以不可能提前构造同一请求的未来 token 填入流水线。

{% enddetails %}

---

## 参考资料

- [SGLang 文档：HiCache 系统设计、缓存范围与读写策略](https://github.com/sgl-project/sglang/blob/1d019ce1c85e11ff2f425344e66f446b106f6074/docs/docs/advanced_features/hicache_design.mdx)
- [SGLang 文档：HiCache 最佳实践与配置参数](https://github.com/sgl-project/sglang/blob/1d019ce1c85e11ff2f425344e66f446b106f6074/docs/docs/advanced_features/hicache_best_practices.mdx)
- [SGLang 源码：HiCacheController 数据搬运实现（`cache_controller.py`）](https://github.com/sgl-project/sglang/blob/1d019ce1c85e11ff2f425344e66f446b106f6074/python/sglang/srt/managers/cache_controller.py)
- [SGLang 源码：Unified Radix Cache 状态管理（`unified_radix_cache.py`）](https://github.com/sgl-project/sglang/blob/1d019ce1c85e11ff2f425344e66f446b106f6074/python/sglang/srt/mem_cache/unified_radix_cache.py)
- [SGLang 文档：DP、DP Attention 与 SGLang Router（SMG）指南](https://docs.sglang.io/docs/advanced_features/dp_dpa_smg_guide)
- [SGLang v0.4 博客：Data Parallelism Attention For DeepSeek Models](https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/)
- [SGLang 大规模部署博客：PD Disaggregation & Large-Scale EP on 96 H100 GPUs](https://www.lmsys.org/blog/2025-05-05-large-scale-ep/)
- [SGLang 文档：Expert Parallelism](https://docs.sglang.io/docs/advanced_features/expert_parallelism) 与 [Pipeline Parallelism](https://docs.sglang.io/docs/advanced_features/pipeline_parallelism)
- [DeepSeek-V3 Technical Report，第 3.4 节 Inference and Deployment](https://arxiv.org/html/2412.19437v2#S3.SS4)
- [AI Infra Visualized：HiCache 可视化课程](https://yichizhang.dev/AI-Infra-Visualized/lessons/hicache/)
