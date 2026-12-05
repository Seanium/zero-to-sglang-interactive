---
title: "多进程张量并行（TP）与投机解码"
---

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · SPMD 多进程控制面</div>
    <p>通过 <code>spawn</code> 拉起 <code>tp_size</code> 个独立 Scheduler 进程；Rank 0 独占对外 IO，经 Gloo 广播消息计数、ZMQ Pub/Sub 广播原始请求，保证全组批次顺序与 KV 状态严格一致。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · 权重切分与 PyNCCL 数据面</div>
    <p>按列/行/词表维度切分矩阵（<code>LinearColParallelMerged</code> / <code>LinearRowParallel</code> / <code>VocabParallelEmbedding</code>），借助 TVM FFI 与 NCCL 对称内存缓冲完成低延迟 <code>AllReduce</code> 与 <code>AllGather</code>。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · 投机解码与无损拒绝采样</div>
    <p>草稿模型低成本起草 $\gamma$ 个候选，目标模型单次因果前向并行验证；通过贪心比对与正残差拒绝采样，在打破单请求串行瓶颈的同时严格保持输出分布等价。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · 生产演进：EAGLE 与 MTP</div>
    <p>净加速比由 $\frac{1-\alpha^{\gamma+1}}{(1-\alpha)(\gamma c+1)}$ 主导；生产 SGLang 通过特征级 EAGLE、动态树 EAGLE-2、多层融合 EAGLE-3 与 DeepSeek-V3 原生 MTP 持续压低 $c$、拉高 $\alpha$。</p>
  </div>
</div>

前面几章解决了单卡推理的 KV Cache 复用、连续批处理、分页显存管理与前缀共享问题。本章攻克推理引擎迈向生产级的最后两道系统墙：**第一道是显存与算力墙**——当单卡装不下权重或无法支撑目标并发与上下文长度时，如何通过多进程与张量并行（Tensor Parallelism, TP）将同一层计算拆分到多张 GPU；**第二道是单请求串行延迟墙**——即便引入 Continuous Batching 与 TP，自回归 Decode 每前向一次仍只推进一个 token，如何通过投机解码（Speculative Decoding）在低并发带宽受限区间内实现单步多 token 产出。

---

## <span class="step-badge">01</span> 多卡部署动机与 SPMD 多进程控制面

### 1.1 权重装得下，为什么仍需多卡？

以 Qwen2.5-32B（约 $3.2 \times 10^{10}$ 参数）在 BF16（每参数 2 字节）下部署为例，仅模型权重就占用：

$$
3.2 \times 10^{10} \times 2 \approx 64\ \mathrm{GB}
$$

单张 A100 80GB 虽然能放下权重，但剩余约 $16\ \mathrm{GB}$ 显存必须同时承担以下运行时开销：

- **KV Cache 显存池**：在模型层数、KV 头数与精度固定时，显存占用随当前缓存的总 token 数线性增长（等长序列下正比于 $\text{batch size} \times \text{seq len}$）。
- **前向激活值、算子工作区（Workspace）与通信缓冲区**。
- **CUDA Graph 捕获与重放所需的静态张量缓冲区**。

因此，**“权重装得下”不等于“目标负载下能稳定提供服务”**。若参数规模进一步扩大到 $1.6 \times 10^{12}$，仅 BF16 权重即达 $3.2\ \mathrm{TB}$，必须跨卡切分。但多卡并行并非免费午餐：TP 会在每层引入跨卡集合通信与同步等待，实际加速比取决于计算密度、batch size 以及 NVLink / PCIe 互联带宽。

### 1.2 Multi-process 与 Tensor Parallelism 的职责边界

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>Multi-process（系统组织与控制面）</h4>
    <p>为绕过 Python GIL 并隔离 CUDA 上下文，推理引擎采用多进程 SPMD（Single Program, Multiple Data）架构：</p>
    <ul>
      <li><strong>API Server / Tokenizer / Detokenizer</strong>：处理 HTTP 接入、分词与反分词。</li>
      <li><strong>Scheduler 进程（共 <code>tp_size</code> 个）</strong>：每个进程对应一个 <code>rank</code> 并绑定单张 GPU，负责排队、连续批处理、KV Cache 分配并驱动本地 <code>Engine</code>。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>Tensor Parallelism（计算切分与数据面）</h4>
    <p>将模型中<strong>同一层</strong>的权重矩阵与词表按列或按行切分到多个 <code>rank</code>，协同完成<strong>同一批输入</strong>的前向计算：</p>
    <ul>
      <li>每个 token 都由整个 TP 组共同算出，所有 <code>rank</code> 始终处理完全相同的 Batch。</li>
      <li><code>mini-sglang</code> 聚焦纯 TP 路径；生产级 SGLang 在此基础上进一步支持 DP（数据并行）、PP（流水线并行）与 EP（专家并行）。</li>
    </ul>
  </div>
</div>

### 1.3 控制面一致性：Rank 0 代理 + Gloo 计数 + ZMQ 广播

将模型切分到多张 GPU 上必须同时满足两个不变式：**控制面一致**（所有 rank 在同一轮执行完全相同的请求集合与顺序）和**数据面等价**（局部矩阵计算经集合通信归约后，数学上等价于单卡完整计算）。

若让所有 rank 各自直连 Tokenizer，网络抖动与进程调度差异会导致不同 rank 在同一迭代轮次收到不同数量的请求，从而立刻在 NCCL 集合通信处死锁。`mini-sglang`（`scheduler/io.py`）采用严格的主从控制面设计：

1. **Rank 0 独占对外 IO**：仅 `tp_info.is_primary()`（即 `rank == 0`）建立与 Tokenizer 的 `ZmqPullQueue` 和与 Detokenizer 的 `ZmqPushQueue`；非主 rank 的 `_reply_tokenizer_rank1` 直接为空操作。
2. **Gloo CPU 进程组同步控制元数据**：通过 `torch.distributed` 建立 `tp_cpu_group`，承担四类控制同步：
   - 启动阶段 `sync_all_ranks()` 的全局 `barrier()`；
   - `_sync_get_memory()` 跨 rank 归约最小/最大空闲显存（若各卡显存差超过 $2\ \mathrm{GB}$ 直接抛出异常，防止 KV 池页数不一致）；
   - PyNCCL 初始化时 `broadcast_object_list` 广播 NCCL Unique ID；
   - 每轮非阻塞收包时，由 Rank 0 广播本轮拉取到的原始消息条数 `len(pending_raw_msgs)`。
3. **ZMQ Pub/Sub 广播原始消息**：Rank 0 将收到的字节流经 `ZmqPubQueue` 发往所有非主 rank 的 `ZmqSubQueue`，各 rank 严格按相同条数拉取、反序列化，并独立更新本地的 Prefill / Decode / RadixCache 状态机。

<div markdown=1 class="intuition-box">
  <p class="box-label">核心机制 · 为什么不直接广播 Batch 对象？</p>
  <p>只要各 rank 在每一轮收到<strong>完全相同的消息集合与顺序</strong>，且本地调度逻辑是确定性的（例如 <code>scheduler/decode.py</code> 中按 <code>uid</code> 排序构造 Decode Batch，各卡 KV 池总页数一致），所有 rank 就会独立推演出完全一致的 <code>Batch</code>、页表分配与 RadixTree 驱逐结果。这避免了每轮序列化并广播大型 <code>Batch</code> 对象的 CPU 通信开销，也是多卡 RadixAttention 正确协同的前提。</p>
</div>

### 1.4 从命令行启动到进入服务循环

执行 `python -m minisgl --model "Qwen/Qwen3-32B" --tp-size 4` 后，系统按三步完成拉起：

1. **创建子进程（`server/launch.py`）**：`launch_server` 解析参数后将 `start_subprocess` 回调传入 `run_api_server`。`start_subprocess` 强制设置 `mp.set_start_method("spawn", force=True)`，使用 `dataclasses.replace` 为每个 rank 写入各自的 `DistributedInfo(i, world_size)`，依次拉起 `world_size` 个 `minisgl-TP{i}-scheduler` 进程、1 个 `minisgl-detokenizer-0` 进程和 `num_tokenizer` 个分词进程。
2. **Engine 初始化与全局对齐（`engine/engine.py`）**：每个 Scheduler 进程在 `torch.inference_mode()` 下创建 `Engine`，严格按照 `set_tp_info` $\to$ 绑定 `cuda:{rank}` 与独立 `CUDA Stream` $\to$ 初始化通信组 $\to$ 在 `meta` 设备构建模型骨架 $\to$ 流式加载切分权重 $\to$ 分配 KV Cache 与 Page Table $\to$ 捕获 CUDA Graph 的顺序完成准备，随后执行 `scheduler.sync_all_ranks()`。
3. **就绪确认与开放监听**：只有 `rank == 0` 的 Scheduler、Detokenizer 与各 Tokenizer 会向 `ack_queue` 写入就绪信号；主进程收齐 `num_tokenizers + 2` 条确认后才启动 `uvicorn.run` 接收外部 HTTP 请求。

{% details 点击展开 mini-sglang 进程启动与控制面广播源码剖析 %}

**1. 子进程拉起与就绪屏障（`python/minisgl/server/launch.py`）**

```python
def _run_scheduler(args: ServerArgs, ack_queue: mp.Queue[str]) -> None:
    import torch
    from minisgl.scheduler import Scheduler

    with torch.inference_mode():
        scheduler = Scheduler(args)
        scheduler.sync_all_ranks()          # Gloo barrier：确保全部 TP rank 初始化完毕

        if args.tp_info.is_primary():       # 仅 rank 0 发送 Scheduler 就绪确认
            ack_queue.put("Scheduler is ready")
        scheduler.run_forever()

# start_subprocess() 核心片段
mp.set_start_method("spawn", force=True)
world_size = server_args.tp_info.size
ack_queue: mp.Queue[str] = mp.Queue()

for i in range(world_size):
    new_args = replace(server_args, tp_info=DistributedInfo(i, world_size))
    mp.Process(
        target=_run_scheduler,
        args=(new_args, ack_queue),
        daemon=False,
        name=f"minisgl-TP{i}-scheduler",
    ).start()

# 共等待：1 (rank 0 scheduler) + 1 (detokenizer) + num_tokenizers
for _ in range(num_tokenizers + 2):
    logger.info(ack_queue.get())
```

**2. Rank 0 与非主 Rank 的消息同步（`python/minisgl/scheduler/io.py`）**

```python
def _recv_msg_multi_rank0(self, blocking: bool = False) -> List[BaseBackendMsg]:
    pending_msgs: List[BaseBackendMsg] = []
    if blocking:
        self.run_when_idle()
        raw = self._recv_from_tokenizer.get_raw()
        self._send_into_ranks.put_raw(raw)
        pending_msgs.append(self._recv_from_tokenizer.decode(raw))

    pending_raw_msgs: List[bytes] = []
    while not self._recv_from_tokenizer.empty():
        pending_raw_msgs.append(self._recv_from_tokenizer.get_raw())

    # 仅用 Gloo CPU 组广播本轮非阻塞拉取到的消息数量
    src_tensor = torch.tensor(len(pending_raw_msgs))
    self.tp_cpu_group.broadcast(src_tensor, root=0).wait()

    for raw in pending_raw_msgs:
        self._send_into_ranks.put_raw(raw)
        pending_msgs.append(self._recv_from_tokenizer.decode(raw))
    return pending_msgs

def _recv_msg_multi_rank1(self, blocking: bool = False) -> List[BaseBackendMsg]:
    pending_msgs: List[BaseBackendMsg] = []
    if blocking:
        self.run_when_idle()
        pending_msgs.append(self._recv_from_rank0.get())

    dst_tensor = torch.tensor(-1)
    self.tp_cpu_group.broadcast(dst_tensor, root=0).wait()
    for _ in range(int(dst_tensor.item())):
        pending_msgs.append(self._recv_from_rank0.get())
    return pending_msgs
```

注意 `blocking=True` 时（调度器空闲等待首个新请求），Rank 0 阻塞在 `_recv_from_tokenizer.get_raw()`，非主 rank 阻塞在 `_recv_from_rank0.get()`；一旦首条消息到达并唤醒全部 rank，紧接着通过 Gloo 同步随后排队的非阻塞批量条数，保证本轮消化完全相同的请求队列。

{% enddetails %}

---

## <span class="step-badge">02</span> 张量并行切分规则与 PyNCCL 数据面实现

### 2.1 Column Parallel 与 Row Parallel 的数学等价性

Megatron-LM 风格的张量并行利用分块矩阵乘法，在 Transformer 的 Attention 块与 MLP 块中配对使用 **Column Parallel（按输出维度切分）** 与 **Row Parallel（按输入维度切分）**，将每一层的跨卡同步压缩到最小。

<div markdown=1 class="formula-card">
  <p class="box-label">公式推导 · Column + Row 配对消除中间通信</p>
  <p>设输入激活 $X \in \mathbb{R}^{B \times H}$，第一层权重 $W \in \mathbb{R}^{H \times D}$ 按列（输出维）均分为 $p$ 份 $[W_0, W_1, \dots, W_{p-1}]$，第二层权重 $U \in \mathbb{R}^{D \times H}$ 按行（输入维）均分为 $p$ 份 $[U_0^\top, U_1^\top, \dots, U_{p-1}^\top]^\top$，中间非线性函数 $\sigma(\cdot)$ 为逐元素操作（如 SwiGLU）或按头独立操作（如 Multi-Head Attention）：</p>

$$
\begin{aligned}
Z &= \sigma(XW) = \sigma\!\left(\big[XW_0,\ XW_1,\ \dots,\ XW_{p-1}\big]\right) = \big[\underbrace{\sigma(XW_0)}_{Z_0},\ \underbrace{\sigma(XW_1)}_{Z_1},\ \dots,\ \underbrace{\sigma(XW_{p-1})}_{Z_{p-1}}\big] \\[6pt]
Y &= ZU = \big[Z_0,\ Z_1,\ \dots,\ Z_{p-1}\big]
\begin{bmatrix} U_0 \\ U_1 \\ \vdots \\ U_{p-1} \end{bmatrix}
= \sum_{r=0}^{p-1} Z_r U_r
\end{aligned}
$$

  <p>由于 $\sigma$ 不跨越切分维度，Rank $r$ 独立计算 $Z_r = \sigma(XW_r)$ <strong>无需任何通信</strong>；进入第二层后，各 Rank 仅需持有自己的 $Z_r$ 与 $U_r$ 算出局部结果 $Y_r = Z_r U_r$，最后执行一次 <code>All-Reduce (SUM)</code> 即可精确还原完整输出 $Y$。</p>
</div>

![TP=8 张量并行数据交换示意图：Row Parallel 线性层后经 All-Reduce 求和，词表并行 LM Head 后经 All-Gather 拼接 logits](assets/images/part2/9-1-TP=8的数据交换例子.png)

由此，每个标准 Transformer Block 在前向推理中仅需 **2 次 `All-Reduce`**（分别位于 Attention 的 `o_proj` 之后和 MLP 的 `down_proj` 之后）；整个模型首尾再附加 Embedding 层的 1 次 `All-Reduce` 与 LM Head 层的 1 次 `All-Gather`。

### 2.2 全模型各层切分规则与边界条件

在 PyTorch 权重布局中，线性层权重形状为 `[out_features, in_features]`（计算 `F.linear(x, W) = x @ W.T`），因此：
- **Column Parallel（按输出维度切）** 对应切分 `W` 的 **`dim=0`**；
- **Row Parallel（按输入维度切）** 对应切分 `W` 的 **`dim=1`**。

![Transformer 各组件张量并行切分与流式加载方法示意图](assets/images/part2/9-2-切分加载方法.png)

结合 `mini-sglang` 的真实源码（`layers/linear.py`、`layers/embedding.py`、`models/weight.py`），各类模块的分片规则如下表所示：

| 层类型 | `mini-sglang` 对应实现 | 切分维度 / 规则 | 通信原语 | 工程边界与约束 |
| --- | --- | --- | --- | --- |
| 归一化 / 路由门控等小层 | `RMSNorm`、`LinearReplicated` | 完整复制（不切分） | 无 | 参数量极小，复制成本远低于通信 |
| FFN 升维投影 | `LinearColParallelMerged`（`gate_up_proj`） | `dim=0`（输出维）均分 | 无 | 要求每个子输出维度能被 `tp_size` 整除（`div_even`） |
| 注意力 QKV 投影 | `LinearQKVMerged`（`qkv_proj`） | Q 按头均分；KV 视 `num_kv_heads` 与 `tp_size` 关系切分或复制 | 无 | 要求 `num_qo_heads % tp_size == 0`；GQA 下若 `num_kv_heads < tp_size` 则复制 KV head |
| 注意力输出 / FFN 降维 | `LinearOProj`（`o_proj`）、`LinearRowParallel`（`down_proj`） | `dim=1`（输入维）均分 | `All-Reduce (SUM)` | 输入已是局部切分结果；若存在 bias 需注意跨卡归约语义 |
| 词嵌入层 | `VocabParallelEmbedding` | 词表 `dim=0` 按 `div_ceil(V, tp_size)` 切分 | `All-Reduce (SUM)` | 各 rank 仅查命中 `vocab_range` 的 token，越界置零后求和 |
| 输出分类头 | `ParallelLMHead` | 词表 `dim=0` 切分（支持 `tie_word_embeddings`） | `All-Gather` | Prefill 仅取每序列末 token；`All-Gather` 后需 `permute` 并截断至真实 `num_embeddings` |

需要特别注意两个工程边界：

1. **GQA 场景下的 KV Head 与 KV Cache 切分**：当 `num_kv_heads >= tp_size` 时，每张卡持有 `num_kv_heads // tp_size` 个 KV head，KV Cache 显存随 `tp_size` 线性下降；但当 `num_kv_heads < tp_size`（例如 Qwen2.5-7B 仅有 4 个 KV head 却部署在 `tp_size=8` 上），单个 head 无法继续切分，必须让多个 rank 复制同一份 KV head（`models/weight.py` 中 `head_idx = r * num_kv_heads // n`，`engine/engine.py` 中 `div_even(num_kv_heads, tp_size, allow_replicate=True)`）。此时继续增大 `tp_size` 不会再减少单卡 KV Cache 显存。
2. **流式加载的“先 Shard、再 Merge”原则**：`models/weight.py` 中的 `load_weight()` 采用 `safetensors.safe_open` 逐个 tensor 流式读取。**必须先对单个投影（`q_proj`、`k_proj`、`v_proj` 或 `gate_proj`、`up_proj`）按本 rank 切分并立刻 `del raw`，再把本 rank 的局部片段拼接成 `qkv_proj` 或 `gate_up_proj`**；若先全局拼接再均分，会打乱局部 Q/K/V 与 Gate/Up 的配对布局。对于 MoE 模型，所有 expert 完成 shard+merge 后再按专家索引 `torch.stack` 打包。这种流式设计将加载峰值内存压低至“单张原始权重 + 极小合并缓冲区”。

### 2.3 PyNCCL 与 Torch Distributed 双路径通信架构

在 GPU 数据面通信上，`mini-sglang`（`distributed/impl.py`、`kernel/pynccl.py`、`kernel/csrc/src/pynccl.cu`）设计了可插拔的 `DistributedCommunicator`，默认在 `tp_size > 1` 时启用基于 TVM FFI 封装的 **PyNCCL**，也支持通过 `--disable-pynccl` 回退到 PyTorch 原生 NCCL 后端：

| 运行配置 | PyTorch 默认进程组 | GPU 张量集合通信 | CPU 控制通信 |
| --- | --- | --- | --- |
| `tp_size = 1` | Gloo | 无（直通返回） | Gloo `WORLD` |
| `tp_size > 1`（默认） | Gloo | 独立 `PyNCCLCommunicator`（TVM FFI 直调 NCCL） | Gloo `WORLD` |
| `tp_size > 1 --disable-pynccl` | NCCL | `torch.distributed` NCCL | 另建 Gloo `new_group` |

**为什么推理引擎要绕开 `torch.distributed.all_reduce` 自建 PyNCCL？** 观察 `kernel/csrc/src/pynccl.cu` 的真实实现可以看到三个关键优化：
- **极简调度路径**：模型层通过 `DistributedCommunicator.plugins[-1]` 直接经 TVM FFI 调用 C++ `NCCLWrapper`，在当前 CUDA stream 上异步提交 `ncclAllReduce` / `ncclAllGather`，消除了 PyTorch ProcessGroup 的 Python/C++ 封装与调度开销。
- **NCCL 对称内存缓冲（Symmetric Memory Window）**：`NCCLWrapper` 初始化时调用 `ncclMemAlloc` 分配固定大小的内部缓冲区 `m_sym_mem`，并通过 `ncclCommWindowRegister(..., NCCL_WIN_COLL_SYMMETRIC)` 注册对称窗口；当小中尺寸激活张量（`size_bytes <= max_bytes`）执行 `all_reduce` 时，先异步拷入对称缓冲再调用 `ncclAllReduce`，显著降低小包通信延迟。
- **CUDA Graph 友好**：通信完全绑定在固定 `self.stream` 与稳定显存地址上，可在 `GraphRunner` 捕获 Decode 阶段的 CUDA Graph 时无缝纳入计算图，消除 Python 循环的 launch latency。

### 2.4 `mini-sglang` 与生产级 SGLang 模块映射

| 核心能力 | `mini-sglang`（`python/minisgl/`） | 生产级 SGLang（`python/sglang/srt/`） |
| --- | --- | --- |
| 多进程启动与编排 | `server/launch.py` | `entrypoints/engine.py` |
| 调度器与模型执行器 | `scheduler/scheduler.py`、`engine/engine.py` | `managers/scheduler.py`、`managers/tp_worker.py`、`model_executor/model_runner.py` |
| 请求广播与同步 | `scheduler/io.py` | `managers/scheduler.py` |
| 通信组与集合通信 | `distributed/impl.py`、`kernel/pynccl.py` | `distributed/parallel_state.py`、`distributed/device_communicators/` |
| Column / Row / QKV 并行层 | `layers/linear.py`、`models/weight.py` | `layers/linear.py` |
| 词表并行与权重共享 | `layers/embedding.py`、`models/weight.py` | `layers/vocab_parallel_embedding.py` |

<p markdown=1 class="takeaway"><strong>工程法则：</strong>TP 规模翻倍并不意味着显存减半与速度翻倍。复制层（RMSNorm / 路由层）、GQA 下的 KV head 复制上限、CUDA Graph 静态缓冲以及每层两次 <code>All-Reduce</code> 的通信同步开销，都会让 TP 扩展收益随卡数增加递减。多卡选型应优先保证“权重 + 目标并发 KV Cache 刚好充裕”，在 NVLink 域内选择最小可行的 <code>tp_size</code>。</p>

{% details 点击展开分布式线性层、词表层与 PyNCCL 源码分析 %}

**1. 线性层 TP 实现（`python/minisgl/layers/linear.py`）**

```python
class LinearColParallelMerged(_LinearTPImpl):
    def __init__(self, input_size: int, output_sizes: List[int], has_bias: bool):
        tp_info = get_tp_info()
        tp_output_sizes = [div_even(size, tp_info.size) for size in output_sizes]
        super().__init__(input_size, sum(output_sizes), input_size, sum(tp_output_sizes), has_bias)

class LinearQKVMerged(_LinearTPImpl):
    def __init__(self, hidden_size: int, head_dim: int, num_qo_heads: int, num_kv_heads: int, has_bias: bool):
        tp_info = get_tp_info()
        local_num_qo = div_even(num_qo_heads, tp_info.size)
        local_num_kv = div_even(num_kv_heads, tp_info.size, allow_replicate=True)
        full_osize = (num_qo_heads + 2 * num_kv_heads) * head_dim
        local_osize = (local_num_qo + 2 * local_num_kv) * head_dim
        super().__init__(hidden_size, full_osize, hidden_size, local_osize, has_bias)

class LinearRowParallel(_LinearTPImpl):
    def __init__(self, input_size: int, output_size: int, has_bias: bool):
        tp_info = get_tp_info()
        local_input_size = div_even(input_size, tp_info.size)
        self._comm = DistributedCommunicator()
        self._tp_size = tp_info.size
        super().__init__(input_size, output_size, local_input_size, output_size, has_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight, self.bias)
        if self._tp_size > 1:
            y = self._comm.all_reduce(y)
        return y
```

**2. 词表并行 Embedding 与 LM Head（`python/minisgl/layers/embedding.py`）**

```python
class VocabParallelEmbedding(BaseOP):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        tp_info = get_tp_info()
        self.tp_size = tp_info.size
        self.num_embeddings = num_embeddings
        self.num_embeddings_tp = div_ceil(num_embeddings, self.tp_size)
        start_idx = self.num_embeddings_tp * tp_info.rank
        finish_idx = min(start_idx + self.num_embeddings_tp, num_embeddings)
        self.vocab_range = (start_idx, finish_idx - start_idx)
        self.weight = torch.empty(self.num_embeddings_tp, embedding_dim)
        self._comm = DistributedCommunicator()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = indexing(weights=self.weight, indices=x,
                     vocab_range=self.vocab_range if self.tp_size > 1 else None)
        return self._comm.all_reduce(y) if self.tp_size > 1 else y

class ParallelLMHead(VocabParallelEmbedding):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = get_global_ctx().batch
        bs = batch.size
        if batch.is_prefill:
            x = x[batch.attn_metadata.get_last_indices(bs)].contiguous()
        module = self.tied_embedding or self
        logits = F.linear(x, module.weight, self.bias)
        if self.tp_size == 1:
            return logits
        input_shape = logits.shape
        output_tensor = self._comm.all_gather(logits)          # shape: [tp_size * bs, V_tp]
        if bs == 1:
            return output_tensor.view(1, -1)[:, : self.num_embeddings]
        output_tensor = output_tensor.view((self.tp_size,) + input_shape)
        output_tensor = output_tensor.permute(1, 0, 2).contiguous()
        output_tensor = output_tensor.reshape(input_shape[:1] + (self.tp_size * input_shape[1],))
        return output_tensor[:, : self.num_embeddings]         # 截断 padding 词表位
```

**3. 统一通信插件与 PyNCCL 初始化（`distributed/impl.py` & `kernel/pynccl.py`）**

```python
# distributed/impl.py
class DistributedCommunicator:
    plugins: List[DistributedImpl] = [TorchDistributedImpl()]

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        return self.plugins[-1].all_reduce(x)

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        return self.plugins[-1].all_gather(x)

def enable_pynccl_distributed(tp_info, tp_cpu_group, max_bytes: int) -> None:
    if tp_info.size == 1:
        return
    comm = init_pynccl(tp_rank=tp_info.rank, tp_size=tp_info.size,
                       tp_cpu_group=tp_cpu_group, max_size_bytes=max_bytes)
    DistributedCommunicator.plugins.append(PyNCCLDistributedImpl(comm))

# kernel/pynccl.py
def init_pynccl(*, tp_rank, tp_size, tp_cpu_group, max_size_bytes=0):
    module = _load_nccl_module()       # AOT 加载 pynccl.cu (-lnccl)
    cls = _get_pynccl_wrapper_cls()    # 注册 tvm_ffi 对象 minisgl.NCCLWrapper
    id_list = [module.create_nccl_uid()] if tp_rank == 0 else [None]
    torch.distributed.broadcast_object_list(id_list, src=0, group=tp_cpu_group)
    return cls(tp_rank, tp_size, min(max_size_bytes, ENV.PYNCCL_MAX_BUFFER_SIZE.value), id_list[0])
```

{% enddetails %}

---

## <span class="step-badge">03</span> 投机解码：打破自回归串行依赖

### 3.1 自回归 Decode 的串行壁垒与带宽瓶颈

设已确认前缀为 $x$，接下来需要连续生成 $y_1, y_2, y_3$。标准自回归解码必须严格按顺序评估条件分布：

$$
p(y_1 \mid x), \qquad p(y_2 \mid x, y_1), \qquad p(y_3 \mid x, y_1, y_2)
$$

在确定 $y_1$ 之前，系统无从得知第二步的输入；KV Cache 仅避免了重算历史前缀的 Key/Value，Continuous Batching 提升了多请求并发，TP 把单步矩阵乘拆到多张 GPU——**三者均未解除单个请求内部相邻 token 的时间依赖**。

从 GPU Roofline 视角看，低并发 Decode 阶段每步只处理极少量新 token（算术强度极低），前向耗时几乎全部耗费在从 HBM 搬运数十 GB 模型权重到 SRAM 的显存带宽上，Tensor Core 算力严重闲置。**如果能在同一次权重读取中并行评估 $\gamma + 1$ 个位置，就能把昂贵的 HBM 带宽成本均摊到多个 token 上**（注意：当线上并发极高、GPU 已进入计算受限区时，投机解码的额外验证计算反而可能拖慢整体吞吐）。

### 3.2 “起草—验证—提交”单轮闭环

投机解码（Speculative Decoding）引入两个角色：
- **目标模型（Target Model）**：决定最终输出分布与质量的大模型。
- **草稿模型（Draft Model）**：单步计算开销极低、输出分布尽量贴近目标模型的小模型或轻量级预测头。

每轮从已确认前缀 $x$ 出发，执行三步闭环：

| 阶段 | 执行主体与操作 | 产出结果 |
| --- | --- | --- |
| **1. 起草（Draft）** | 草稿模型自回归地基于 $x$ 逐步生成 $\gamma$ 个候选 $y_1, \dots, y_\gamma$（若中途采出 EOS 可提前终止起草） | 暂存的 $\gamma$ 个草稿 token 及对应草稿分布 $q_1, \dots, q_\gamma$ |
| **2. 验证（Verify）** | 目标模型将 $\gamma$ 个候选拼接到已知前缀后，利用因果掩码执行**单次并行前向**，按接受准则逐位判定 | 连续接受长度 $a \in \{0, \dots, \gamma\}$，以及纠正 token 或 bonus token |
| **3. 提交（Commit）** | 将连续通过的 $a$ 个草稿 + 1 个纠正/bonus token 正式写入输出，并回滚被拒草稿的 KV 状态 | 推进 $a+1$ 个 token 的新确认前缀，进入下一轮 |

![投机解码单轮执行闭环：已确认前缀进入草稿模型逐步起草，再由目标模型单次因果前向并行计算多个位置，验证提交后更新前缀并衔接下一轮](assets/images/part2/10-1-投机解码流程.png)

### 3.3 为什么目标模型可以单次前向验证 $\gamma + 1$ 个位置？

与 Prefill 阶段同理：一旦候选序列 $y_1, \dots, y_\gamma$ 已经给出，因果注意力掩码（Causal Mask）保证位置 $i$ 只能看到 $0 \dots i$ 的上下文。设已确认前缀长度为 $L$，输入 $[x_0, \dots, x_{L-1}, y_1, \dots, y_\gamma]$ 后，目标模型单次前向输出的末尾 $\gamma + 1$ 行 logits 恰好一一对齐：

| Target Logits 行号（0-indexed） | 条件前缀 | 验证用途 |
| --- | --- | --- |
| $L - 1$ | $p(\cdot \mid x)$ | 验证第 1 个草稿 $y_1$ |
| $L$ | $p(\cdot \mid x, y_1)$ | 验证第 2 个草稿 $y_2$ |
| $\vdots$ | $\vdots$ | $\vdots$ |
| $L + \gamma - 2$ | $p(\cdot \mid x, y_1, \dots, y_{\gamma-1})$ | 验证第 $\gamma$ 个草稿 $y_\gamma$ |
| $L + \gamma - 1$ | $p(\cdot \mid x, y_1, \dots, y_\gamma)$ | 若全部 $\gamma$ 个草稿均被接受，额外产出 1 个 **bonus token** |

**关键约束**：虽然所有 $\gamma + 1$ 行的分布都被提前并行算出来了，但第 $i$ 行是否有效严格依赖于前 $i-1$ 个草稿全部被接受。**只要在某一步出现首次拒绝，后续所有预测行都基于已经失效的错误前缀，必须立即丢弃。**

### 3.4 贪心验证（Greedy Verification）与停止条件

当目标模型采用贪心解码（`temperature = 0`）时，每一步目标选择唯一确定为 $\arg\max_v p(v \mid \cdot)$。验证从 $i=1$ 开始顺序比对：若 $y_i = \arg\max p_i$ 则接受并继续；一旦首次不等，立即拒绝 $y_i$ 及其后续全部草稿，直接提交目标模型的选择 $\arg\max p_i$ 并结束本轮。若全部 $\gamma$ 个草稿均匹配，再利用第 $L + \gamma - 1$ 行再取一个 bonus token。

例如前缀为 `I`，草稿提出 `like → green → tea`：
- **首次拒绝分支**：位置 1 目标选 `like`（接受），位置 2 目标选 `black` $\ne$ `green`（拒绝并纠正为 `black`，丢弃 `tea` 及其 logits），本轮提交 `like black`，下一轮从 `I like black` 重新起草。
- **全部接受分支**：目标依次选 `like`、`green`、`tea`，再由第 4 行选出 `.` 作为 bonus token，本轮一次提交 4 个 token。

![贪心验证的两种分支：上图首次拒绝 green 并纠正为 black 且丢弃后续 tea；下图全部接受后额外追加 bonus token](assets/images/part2/10-2-贪心验证与拒绝处理.png)

**停止条件必须以正式提交结果为准**：
- 草稿起草出 EOS 仅停止本轮继续起草，该 EOS 仍需经过目标模型验证；**被目标拒绝的 EOS 不会结束请求**。
- 只要正式提交序列中出现 EOS 或达到剩余输出额度 `remaining`，立即截断并结束生成，即使还有未检查的草稿或 bonus token 也不得追加。

---

## <span class="step-badge">04</span> 随机拒绝采样与无损分布数学证明

当目标模型启用随机采样（Temperature、Top-k、Top-p）时，不能要求候选等于最大概率 token，否则会破坏输出多样性。投机解码通过**修正拒绝采样（Modified Rejection Sampling）**，保证每一步最终产出的 token 严格服从目标模型原分布 $p$（注意：这保证的是**概率分布完全一致**，并不保证相同随机种子下与普通逐步采样产出逐 token 相同的序列）。

### 4.1 接受概率与正残差校正

在相同已确认前缀及相同词表映射下，设目标模型经 Temperature / Top-k / Top-p 处理并归一化后的采样分布为 $p$，草稿模型实际采样分布为 $q$。草稿从 $q$ 中采出候选 $y$ 后：

1. **接受判定**：以概率 $\alpha(y)$ 接受 $y$：

$$
\alpha(y) = \min\!\left(1,\ \frac{p(y)}{q(y)}\right)
$$

2. **首次拒绝后的正残差重采样**：若均匀随机数 $u \sim \mathrm{Uniform}(0, 1)$ 满足 $u \ge \alpha(y)$，则拒绝 $y$ 及之后全部草稿，从归一化的**正残差分布** $r$ 中抽取纠正 token 并结束本轮：

$$
r(v) = \frac{\max\!\big(p(v) - q(v),\ 0\big)}{\sum_{u \in \mathcal{V}} \max\!\big(p(u) - q(u),\ 0\big)}
$$

3. **全接受分支**：若全部 $\gamma$ 个草稿均通过拒绝采样，则直接从目标分布 $p(\cdot \mid x, y_1, \dots, y_\gamma)$ 中采样 1 个 bonus token。

<div markdown=1 class="formula-card">
  <p class="box-label">公式推导 · 无损分布等价性证明（Leviathan et al., 2023）</p>
  <p>设单步总接受概率为 $\beta$，先化简 $\beta$ 与总拒绝概率 $1 - \beta$：</p>

$$
\beta = \sum_{u \in \mathcal{V}} q(u)\min\!\left(1,\ \frac{p(u)}{q(u)}\right) = \sum_{u \in \mathcal{V}} \min\!\big(p(u),\ q(u)\big)
$$

  <p>因为 $\sum_{u \in \mathcal{V}} p(u) = 1$，且对任意实数满足 $p(u) - \min(p(u), q(u)) = \max(p(u) - q(u), 0)$，于是总拒绝概率恰好等于正残差分布的归一化分母：</p>

$$
1 - \beta = \sum_{u \in \mathcal{V}} \Big(p(u) - \min\!\big(p(u), q(u)\big)\Big) = \sum_{u \in \mathcal{V}} \max\!\big(p(u) - q(u),\ 0\big)
$$

  <p>现在计算任意词表 token $v \in \mathcal{V}$ 在这一步最终被输出的边缘概率 $P(\text{out} = v)$（由“直接被提出并接受”与“发生拒绝后从 $r$ 补采到 $v$”两个互斥事件组成）：</p>

$$
\begin{aligned}
P(\text{out} = v) &= P(\text{draft} = v,\ \text{accept}) + P(\text{reject}) \cdot r(v) \\[4pt]
&= q(v)\min\!\left(1,\ \frac{p(v)}{q(v)}\right) + (1 - \beta) \cdot \frac{\max\!\big(p(v) - q(v),\ 0\big)}{1 - \beta} \\[4pt]
&= \min\!\big(p(v),\ q(v)\big) + \max\!\big(p(v) - q(v),\ 0\big) \\[4pt]
&= p(v)
\end{aligned}
$$

  <p>逐情况验证一目了然：当 $p(v) \le q(v)$ 时，$\min = p(v),\ \max = 0$，和为 $p(v)$；当 $p(v) > q(v)$ 时，$\min = q(v),\ \max = p(v) - q(v)$，和仍为 $p(v)$。由链式法则，每一步条件分布均精确等于目标分布，故整条生成序列的联合分布 <strong>100% 无损</strong>。</p>
</div>

### 4.2 数值验证：为什么拒绝后不能直接从 $p$ 重抽？

设词表仅含两个 token `{A, B}`，目标分布 $p = [0.4,\ 0.6]$，草稿分布 $q = [0.8,\ 0.2]$：

- 草稿以 $0.8$ 提出 A，接受概率 $\min(1, 0.4/0.8) = 0.5$，直接接受贡献 $0.8 \times 0.5 = 0.4$；其余 $0.4$ 进入拒绝分支。
- 草稿以 $0.2$ 提出 B，接受概率 $\min(1, 0.6/0.2) = 1.0$，直接接受贡献 $0.2$。
- 正残差为 $\max(p - q, 0) = [0,\ 0.4]$，归一化后 $r = [0,\ 1]$。拒绝分支的 $0.4$ 概率全部补给 B，最终输出分布为 $[0.4,\ 0.2 + 0.4] = [0.4,\ 0.6] = p$。
- **反例**：若拒绝后错误地直接从 $p$ 重抽，则 A 会额外获得 $0.4 \times 0.4 = 0.16$ 的概率，最终输出变为 $[0.56,\ 0.44] \ne p$，严重偏向草稿高估的 token。

![随机验证概率校正示意图：草稿以 0.8 提出 A 时半数接受、半数拒绝并由正残差补正为 B，最终精确恢复目标分布 (0.4, 0.6)](assets/images/part2/10-3-随机采样概率校正.png)

### 4.3 贪心验证与随机验证对比

| 比较维度 | 贪心验证（Greedy） | 随机采样验证（Stochastic） |
| --- | --- | --- |
| 适用场景 | 目标采用贪心解码（`temperature=0`），如回归测试、确定性代码补全 | 目标启用温度 / Top-k / Top-p 采样，需保留输出多样性 |
| 温度 / Top-k / Top-p 位置 | 不适用（直接取 logits 最大值） | 先作用于 $p$ 与 $q$ 得到归一化采样分布，再执行拒绝采样 |
| 接受判定 | $y_i = \arg\max p_i$ | 以 $\min(1, p_i(y_i) / q_i(y_i))$ 概率接受 |
| 首次拒绝纠正 | 直接提交 $\arg\max p_i$ | 从正残差分布 $r \propto \max(p_i - q_i, 0)$ 采样 |
| 正确性保证 | 数值算子一致时产出与目标完全相同的 token 序列 | 严格保持目标概率分布（不保证同 seed 逐 token 相同） |

---

## <span class="step-badge">05</span> 理论加速比建模与交互仿真

投机解码减少了目标模型调用次数，却引入了草稿前向、多位置验证与缓存管理开销。判断是否划算，核心看**每产出 1 个有效 token 的摊薄耗时**：

$$
T_{\mathrm{token,spec}} \approx \frac{T_{\mathrm{round}}}{\mathbb{E}[M]}
$$

例如：普通 Decode 每步耗时 $10\ \mathrm{ms}$；若一轮投机耗时 $16\ \mathrm{ms}$ 且平均提交 $3.2$ 个 token，则单 token 耗时降至 $5\ \mathrm{ms}$（净加速 $2.0\times$）；若平均仅提交 $1.2$ 个 token，单 token 耗时反升至 $13.3\ \mathrm{ms}$（负优化）。

<div markdown=1 class="formula-card">
  <p class="box-label">公式推导 · 期望产出长度与理论净加速比</p>
  <p>设每轮起草步数为 $\gamma$，各草稿位置独立同分布地以平均接受率 $\alpha \in (0, 1)$ 通过验证，且单个草稿步相对目标单步 Decode 的耗时比为 $c = T_{\mathrm{draft}} / T_{\mathrm{target}}$。在低并发带宽受限区间，目标模型并行验证 $\gamma + 1$ 个位置的耗时近似仍为 $1 \cdot T_{\mathrm{target}}$。</p>
  <p>每轮正式提交的 token 数 $M \in \{1, 2, \dots, \gamma + 1\}$ 满足截断几何分布：</p>

$$
P(M = k) =
\begin{cases}
\alpha^{k-1}(1 - \alpha), & 1 \le k \le \gamma \quad (\text{第 } k \text{ 个草稿首次拒绝，提交 } k-1 \text{ 接受} + 1 \text{ 纠正}) \\
\alpha^{\gamma}, & k = \gamma + 1 \quad (\text{全部 } \gamma \text{ 个草稿接受} + 1 \text{ 个 bonus token})
\end{cases}
$$

  <p>利用非负整数期望的尾和公式 $\mathbb{E}[M] = \sum_{k=1}^{\gamma+1} P(M \ge k)$，注意到 $P(M \ge k) = \alpha^{k-1}$：</p>

$$
\mathbb{E}[M] = \sum_{k=1}^{\gamma+1} \alpha^{k-1} = \sum_{j=0}^{\gamma} \alpha^{j} = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha} \qquad (\alpha = 1 \text{ 时为 } \gamma + 1)
$$

  <p>单轮相对总耗时为 $T_{\mathrm{round}} / T_{\mathrm{target}} = \gamma c + 1$，因此理论净加速比为：</p>

$$
\mathrm{Speedup}(\gamma, \alpha, c) = \frac{\mathbb{E}[M]}{\gamma c + 1} = \frac{1 - \alpha^{\gamma+1}}{(1 - \alpha)(\gamma c + 1)}
$$
</div>

拖动下方交互计算器的滑块，观察起草步数 $\gamma$、单 token 接受率 $\alpha$ 与草稿相对开销 $c$ 如何共同决定最优工作点：

<div class="interactive-widget" data-widget="sgl-spec-decode"></div>

从公式与仿真曲线可以直接读出三条关键系统权衡：

1. **$\gamma$ 存在明确的最优拐点**：分子 $1 - \alpha^{\gamma+1}$ 随 $\gamma$ 呈指数衰减式饱和（第 $k$ 个草稿只有在前面全部接受时才会被用到），而分母 $\gamma c + 1$ 随 $\gamma$ 线性增长。当 $\alpha = 0.7$ 时，把 $\gamma$ 从 $5$ 拉大到 $10$ 几乎不再增加 $\mathbb{E}[M]$，反而显著拖垮净加速比。
2. **必须同时优化 $\alpha$ 与 $c$**：换用更大的独立草稿模型虽然能略微拉高 $\alpha$，但如果 $c$ 同步翻倍且抢占了本可用于 KV Cache 的显存，整体服务吞吐反而下降。
3. **端到端收益受负载结构与 Amdahl 定律制约**：在极高并发下目标验证不再约等于 $1 \cdot T_{\mathrm{target}}$（验证开销随 batch size 线性膨胀）；在超长 Prompt、极短输出场景中，端到端延迟由 Prefill 主导，Decode 加速对总时延的改善同样受限。

---

## <span class="step-badge">06</span> 投机解码执行链路与生产级演进（EAGLE / EAGLE-2 / EAGLE-3 / DeepSeek-V3 MTP）

### 6.1 SGLang 源码执行链路与 KV Cache 回滚边界

`mini-sglang` 基础主线聚焦核心推理引擎，未内置投机解码模块；在生产级 SGLang（`python/sglang/srt/speculative/`）中，独立草稿与 EAGLE / MTP 统一复用同一套调度与验证基础设施：

- **`standalone_worker_v2.py`（`StandaloneDraftWorker` / `StandaloneWorkerV2`）**：管理独立草稿模型，并强制校验词表与 tokenizer 映射兼容性（不仅要求 `vocab_size` 相同，还必须保证每个 token ID 语义完全一致）。
- **`eagle_worker_v2.py`（`EAGLEWorkerV2.forward_batch_generation`）**：编排单轮核心闭环 `draft(batch)` $\to$ `verify(batch)` $\to$ `_draft_extend_for_decode(batch, batch_output)`。
- **`eagle_info.py`（`EagleVerifyInput`）**：封装验证期所需的 `draft_token`、`positions`、`custom_mask`（支持链式或树状因果可见性）、`retrieve_*` 索引映射以及随机验证所需的 `draft_probs`。

**KV Cache 恢复与状态同步边界**：真实引擎中目标模型在验证前向时会为全部候选写入临时 KV Cache。若第 $j$ 位发生首次拒绝：
1. **释放失效 KV**：第 $j$ 位及之后全部被拒候选占用的 KV 物理页必须立刻回收或覆写，将序列长度回滚至已确认前缀。
2. **纠正/Bonus Token 尚未拥有 KV**：新采出的纠正 token 或 bonus token 是在目标前向**结束之后**才通过采样得到的，它们自身尚未经过模型各层计算 K、V，**绝不能复用被拒绝草稿的 KV**，必须在下一轮的 `_draft_extend_for_decode` 与目标前向中完成 KV 补算。

{% details 点击展开投机解码核心算法与 SGLang 源码调用链 %}

**1. SGLang 投机解码主循环（`python/sglang/srt/speculative/eagle_worker_v2.py` 简化）**

```python
# EAGLEWorkerV2.forward_batch_generation (simplified)
verify_input = self.draft_worker.draft(batch)            # 1. 起草候选与树/链验证元数据
batch.spec_info = verify_input
batch_output = self.verify(batch)                        # 2. 目标模型单次前向 + run_eagle_verify 判定接受长度
self.draft_worker._draft_extend_for_decode(batch, batch_output)  # 3. 回滚/更新草稿侧状态与新确认 token 特征
```

**2. 线性贪心验证与首次拒绝截断（教学实现，清晰呈现行号对齐与停止边界）**

```python
# tokens 为长度 L 的已确认前缀；proposals 为长度 k 的草稿候选
# target(tokens + proposals) 返回 [L+k, V]，切片 [L-1:] 得到 [k+1, V]
verification = target(tokens + proposals)[len(tokens) - 1 :]

def greedy_commit(proposals, verification, remaining, eos_id=None):
    if remaining == 0:
        return []
    output = []
    for i, proposed in enumerate(proposals):
        token = int(verification[i].argmax())
        output.append(token)
        if token == eos_id or len(output) == remaining:
            return output                 # 正式输出触及 EOS 或长度上限，立即停止
        if token != proposed:
            return output                 # 首次拒绝：提交纠正 token，丢弃后续全部草稿
    output.append(int(verification[len(proposals)].argmax()))  # 全接受：追加 bonus token
    return output
```

**3. 随机拒绝采样与正残差校正（`p`、`q` 为经过 Temperature / Top-k / Top-p 归一化后的概率分布）**

```python
acceptance = min(1.0, float(p[y] / q[y]))
if torch.rand(()).item() < acceptance:
    token = y
else:
    residual = (p - q).clamp_min(0)
    token = int(torch.multinomial(residual / residual.sum(), 1))
```

工程实现中需对有限精度下的极小值或 `residual.sum() <= 0` 做数值保护（例如回退至 `argmax` 或重新归一化），同时在 GPU 端使用融合 CUDA Kernel（`tree_speculative_sampling_target_only`）批量并行完成整批请求的采样与接受长度统计，避免把大词表概率张量拷回 CPU。

{% enddetails %}

### 6.2 生产级 SGLang 的四代演进：从独立草稿到 EAGLE-3 与 DeepSeek-V3 MTP

基础的独立小模型（Standalone Draft）在工业部署中面临两大硬伤：**特征信息丢失**（草稿只能看到离散 token，不知道大模型内部丰富的语义隐状态，导致 $\alpha$ 天花板较低）以及**显存与运维负担**（需额外维护一套独立词表对齐的草稿模型权重与 KV 池）。生产级 SGLang 主力采用特征级投机解码与原生多头预测，演进脉络清晰围绕**“压低 $c$、拉高 $\alpha$、扩大单轮并行验证树”**展开：

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>EAGLE &amp; EAGLE-2：特征级起草 + 动态草稿树</h4>
    <ul>
      <li><strong>EAGLE（Feature-Level Auto-regression）</strong>：不再让独立小模型从头预测 token，而是用仅 <strong>1 层轻量级 Decoder</strong>，将目标模型倒数第二层隐藏状态 $f_t$ 与下一步 token 嵌入 $e_{t+1}$ 拼接，直接外推下一步特征 $f_{t+1}$，并<strong>共享目标模型的 Embedding 与 LM Head</strong>。单步开销 $c$ 骤降至 $0.02\text{--}0.05$，且因直接继承大模型隐状态，接受率 $\alpha$ 大幅跃升。</li>
      <li><strong>EAGLE-2（Context-Aware Dynamic Tree）</strong>：将固定链式/静态树升级为<strong>上下文感知动态草稿树</strong>——草稿起草时依据置信度分数动态展开高概率分支（Beam/Top-k 扩展）并剪枝低概率路径；验证时将整棵树展平为数十个节点，通过 <code>EagleVerifyInput.custom_mask</code>（树形因果掩码）与 <code>retrieve_index</code> 在目标模型单次前向中并行验证所有候选路径，显著提高单轮期望接受长度。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>EAGLE-3 &amp; DeepSeek-V3 MTP：多层融合与原生训练</h4>
    <ul>
      <li><strong>EAGLE-3（Multi-Layer Fusion + Training-Time Test）</strong>：突破 EAGLE-1/2 仅靠单层特征回归的瓶颈——(1) <strong>多层特征融合</strong>：同时融合目标模型浅、中、深三层隐藏特征，提供更完整的局部与全局语义；(2) <strong>直接预测 Token + 训练期自回归回卷（Training-Time Test）</strong>：训练草稿头时喂入草稿自身前一步输出的特征而非真值特征，彻底消除训练/推理分布偏移（Exposure Bias），在代码与长推理链任务上将平均接受长度推升至 $4\text{--}6+$ token。</li>
      <li><strong>DeepSeek-V3 MTP（Multi-Token Prediction）</strong>：在 671B MoE 预训练阶段即原生联合训练 MTP 模块——每个 MTP 模块由共享的 Embedding、RMSNorm、线性投影层与单个轻量 Transformer Block 组成，接收主模型隐状态与偏移后的 token 嵌入，直接预测后续多个位置。在 SGLang 中通过 <code>--speculative-algorithm NEXTN</code> 即可零额外训练直接挂入 EAGLE 验证框架运行，相对 671B 权重几乎零显存增量。</li>
    </ul>
  </div>
</div>

| 投机方案 | SGLang 启动参数 | 起草输入特征 | 验证拓扑 | 草稿开销 $c$ | 典型特点与适用场景 |
| --- | --- | --- | --- | --- | --- |
| **Standalone Draft** | `--speculative-algorithm STANDALONE` | 离散 token ID | 线性链 | 较高（需完整小模型） | 无需训练草稿头，但需严格同词表且额外占显存 |
| **EAGLE** | `--speculative-algorithm EAGLE` | 目标倒数第二层特征 + token 嵌入 | 静态树 / 链 | 极低（单层 Decoder + 共享 LM Head） | 显著降低 $c$ 与显存开销，通用性强 |
| **EAGLE-2** | `--speculative-algorithm EAGLE`（启用动态树） | 同 EAGLE + 置信度打分 | 上下文感知动态树（`custom_mask`） | 极低 | 同等验证预算下接受长度高于静态树 |
| **EAGLE-3** | `--speculative-algorithm EAGLE3` | 浅/中/深多层融合特征 + Training-Time Test | 动态树 | 极低 | 消除特征回归与暴露偏差，长推理/代码加速比最高（常达 $2.5\times\text{--}3.5\times$） |
| **DeepSeek-V3 MTP** | `--speculative-algorithm NEXTN` | 原生预训练 MTP 模块（隐状态 + 偏移嵌入） | 链 / 多步动态树 | 极低（原生共享词表与头） | 671B 超大 MoE 零额外训练开箱即用，生产标配 |

<p markdown=1 class="takeaway"><strong>工程法则：</strong>生产部署 SGLang 开启投机解码（如 <code>--speculative-algorithm EAGLE3 --speculative-num-steps 5 --speculative-eagle-topk 8 --speculative-num-draft-tokens 32</code>）时，需确保草稿起草与目标验证均纳入 CUDA Graph 捕获，并基于线上真实并发压测找到关闭/收缩投机步数的并发阈值——低并发追求极致 TPOT 延迟，高并发则以集群总吞吐优先。</p>

---

## <span class="step-badge">07</span> 本章核心要点与思考题

1. **多进程与 TP 协同**：Multi-process 控制面（Rank 0 独占对外 IO + Gloo 计数同步 + ZMQ 原始消息广播）确保各 rank 调度状态与 RadixTree 完全一致；TP 数据面（Column/Row/Vocab 切分 + PyNCCL 对称内存 `AllReduce`/`AllGather`）确保局部矩阵算出的结果与单卡数学等价。
2. **投机解码与无损保证**：利用低并发 Decode 的闲置算力，将串行生成转化为“低成本起草 + 目标单次因果并行验证”；贪心比对保持确定性序列一致，正残差拒绝采样严格保持目标分布 $p$ 无损。
3. **收益边界与生产演进**：净加速比受 $\frac{1-\alpha^{\gamma+1}}{(1-\alpha)(\gamma c+1)}$ 及系统并发度约束；生产 SGLang 借助 EAGLE / EAGLE-2 / EAGLE-3 与 DeepSeek-V3 MTP 将单层特征外推、动态树验证与预训练原生预测头深度结合，成为低延迟推理服务的标配加速器。

{% details 点击展开思考题与参考解析 %}

**1. 为什么 TP 规模翻倍，不代表单卡显存占用减半且推理速度翻倍？**

- **复制开销**：RMSNorm、MoE 路由门控等小层以及部分运行时元数据在每张卡完整复制，不随 `tp_size` 缩减。
- **GQA KV 头数上限**：一旦 `tp_size > num_kv_heads`，单个 KV head 无法继续切分，只能多卡复制同一份 KV head，此时单卡 KV Cache 占用不再下降。
- **通信与同步成本**：每个 Transformer Block 固定包含 2 次 `All-Reduce`（Attention `o_proj` 后与 MLP `down_proj` 后），卡数越多、单卡计算块越小，通信延迟与同步栅栏占比越高。

**2. 为什么 `models/weight.py` 必须“先流式 Shard、再 Merge”，而不是先全局 Merge 再切分？**

- **数学布局正确性**：`qkv_proj` 在本地计算时必须由本 rank 对应的 $(Q_r, K_r, V_r)$ 拼接而成，`gate_up_proj` 必须由 $(G_r, U_r)$ 拼接而成。若先沿 `dim=0` 全局拼接 $[Q, K, V]$ 再按 `tp_size` 均分，会导致 Rank 0 拿到大部分 $Q$ 而拿不到对应的 $K, V$，破坏本地 Attention 与 SwiGLU 配对。
- **峰值内存控制**：逐 tensor 从 safetensors 读取后立即切片并 `del raw`，峰值内存仅为一个原始权重加极小合并缓冲区，避免超大模型加载期 Host/GPU OOM。

**3. 设目标分布 $p = [0.3,\ 0.7]$，草稿分布 $q = [0.6,\ 0.4]$。计算两候选的接受概率、拒绝后正残差分布与最终输出概率；若拒绝后错误地直接从 $p$ 重抽，最终分布会变成多少？**

- **接受概率**：$\alpha(0) = \min(1, 0.3 / 0.6) = 0.5$，$\alpha(1) = \min(1, 0.7 / 0.4) = 1.0$。
- **总拒绝概率与正残差**：总拒绝概率 $1 - \beta = 0.6 \times (1 - 0.5) + 0.4 \times 0 = 0.3$；正残差 $\max(p - q, 0) = [0,\ 0.3]$，归一化后 $r = [0,\ 1]$。
- **正确最终输出概率**：$P(\text{out}=0) = 0.6 \times 0.5 = 0.3$，$P(\text{out}=1) = 0.4 \times 1.0 + 0.3 \times 1 = 0.7$，精确还原 $p$。
- **错误直接从 $p$ 重抽**：拒绝分支的 $0.3$ 按 $[0.3, 0.7]$ 分配，导致 $P(\text{out}=0) = 0.3 + 0.3 \times 0.3 = 0.39$，$P(\text{out}=1) = 0.4 + 0.3 \times 0.7 = 0.61$，分布失真。

**4. 已确认前缀长 $L = 5$、草稿长 $k = 3$，目标前向输出中验证三个草稿和选取 bonus token 分别对应哪几行？为什么纠正 token 不能复用被拒草稿的 KV Cache？**

- **行号对齐（0-indexed）**：第 1、2、3 个草稿分别由第 `4`、`5`、`6` 行验证（即 $L-1$ 到 $L+k-2$）；若全部接受，第 `7` 行（$L+k-1$）用于选择 bonus token。
- **KV 不可复用**：被拒草稿 $y_j$ 写入 KV Cache 的是 token $y_j$ 自身的 $K(y_j), V(y_j)$；而纠正 token $y_j' \ne y_j$ 是在目标前向结束并采样后才确定的，尚未经过各层投影，必须丢弃 $y_j$ 及后续草稿的 KV，并在下一轮为 $y_j'$ 计算其自身的 KV。

**5. 普通 Decode 每步耗时 $8\ \mathrm{ms}$，一轮投机总耗时 $20\ \mathrm{ms}$。平均提交 $2$ 个 token 与 $4$ 个 token 时分别是否加速？**

- 平均提交 $2$ 个 token：单 token 耗时 $20 / 2 = 10\ \mathrm{ms} > 8\ \mathrm{ms}$，**反而变慢（$0.8\times$）**。
- 平均提交 $4$ 个 token：单 token 耗时 $20 / 4 = 5\ \mathrm{ms} < 8\ \mathrm{ms}$，**Decode 阶段净加速 $1.6\times$**。
- 该数字仅代表 Decode 阶段单请求延迟收益，不能直接等同于端到端请求延迟或集群吞吐——需结合 Prefill 耗时占比以及高并发下草稿显存占用与验证计算膨胀综合评估。

{% enddetails %}
