---
title: "mini-sglang 总体架构与请求旅程"
---

<div class="guide-hero-grid">
  <div markdown=1 class="guide-card accent-blue">
    <p class="card-tag">01 · 核心抽象</p>
    <h4>四层职责与核心对象</h4>
    <p>区分“模型前向”与“推理引擎”，用 <code>SamplingParams</code>、<code>Req</code>、<code>Batch</code>、<code>Context</code> 串联请求状态与运行环境。</p>
  </div>
  <div markdown=1 class="guide-card accent-green">
    <p class="card-tag">02 · 进程隔离</p>
    <h4>多进程协同与扩展</h4>
    <p>将 API Server、Tokenizer、Scheduler/Engine、Detokenizer 拆入独立进程，重叠 I/O、CPU 与 GPU 负载并支持 TP 扩展。</p>
  </div>
  <div markdown=1 class="guide-card accent-amber">
    <p class="card-tag">03 · 站间通信</p>
    <h4>ZMQ + MsgPack 协议</h4>
    <p>基于 <code>PUSH/PULL</code> 与 <code>PUB/SUB</code> 构建零拷贝 IPC 通道，配合自定义 1D Tensor 序列化与 <code>uid</code> 全链路追踪。</p>
  </div>
  <div markdown=1 class="guide-card accent-red">
    <p class="card-tag">04 · 端到端链路</p>
    <h4>完整请求生命周期</h4>
    <p>沿真实源码走通 HTTP SSE 接入、分词、调度计算、采样、增量反分词与客户端断开后的 <code>Abort</code> 资源回收。</p>
  </div>
</div>

Part I 从模型和硬件视角阐明了 LLM 推理的计算本质：自回归生成、Prefill 与 Decode 的算力/带宽分化、KV Cache 复用以及 TTFT/TPOT/吞吐等性能指标。然而，能够调用 `model(input_ids)` 距离一个可用的生产推理服务仍有本质差距——高并发请求如何排队与组批、显存缓存如何分配与回收、生成的 token 如何无乱码地流式回传，都是推理引擎必须解决的系统工程问题。

本章先建立 **mini-sglang**（对应官方仓库 `python/minisgl/`）的总体架构视图与进程拓扑，再沿着一条真实 HTTP 请求走读从入口到响应的完整源码链路，并对照生产级 **SGLang** 说明架构演进方向。

---

## <span class="step-badge">01</span> 从模型调用到推理引擎

### 1.1 最小自回归循环的系统短板

概念上最简单的自回归生成只需要不到十行代码：

```python
input_ids = tokenizer.encode(prompt)

for _ in range(max_new_tokens):
    logits = model(input_ids)
    next_token = sample(logits[:, -1, :])
    input_ids = append(input_ids, next_token)

output = tokenizer.decode(input_ids)
```

这段脚本仅完成了神经网络的单请求前向计算，在工程落地时立即暴露出两类根本局限：

1. **计算冗余**：每一步 Decode 都将完整历史 `input_ids` 重新输入模型，导致计算量随生成长度呈 $O(L^2)$ 增长，缺乏 KV Cache 复用机制。
2. **缺乏多租户并发编排**：面对同时到达的异构长度请求，系统必须回答六个工程问题——如何排队、哪些请求拼入同一 batch、何时触及停止条件、历史 KV 存在显存何处、请求完成或取消后如何回收显存、增量 token 如何实时转为流式文本。

<div markdown=1 class="intuition-box">
<p class="box-label">核心边界</p>

**模型负责完成神经网络前向计算，推理引擎负责组织这些计算。** 推理引擎决定“为谁算、何时算、算哪些 token，以及算完之后如何保存与释放状态”。

</div>

### 1.2 推理引擎的四项核心职责

现代 LLM 推理引擎（如 SGLang、vLLM、mini-sglang）的核心职责可严格归纳为四个维度：

| 职责维度 | 核心任务 | 典型模块（mini-sglang） |
|---|---|---|
| **输入输出管理** | 接收 HTTP/RPC 请求、应用 Chat Template、文本与 token ID 双向转换、SSE 流式吐字 | `server/api_server.py`、`tokenizer/` |
| **请求编排** | 分配唯一 `uid`、维护序列进度/已缓存长度/停止条件、处理完成与中途取消清理 | `core.py` (`Req`)、`scheduler/` |
| **计算调度** | 在延迟与吞吐间权衡，决定每轮执行 Prefill 还是 Decode、动态组批与预算控制 | `scheduler/scheduler.py`、`prefill.py`、`decode.py` |
| **状态与内存管理** | 管理 GPU KV Cache 池的页表分配、前缀复用、驱逐回收与多卡显存一致性 | `kvcache/`、`scheduler/cache.py`、`table.py` |

### 1.3 Part II 的问题驱动演进路线

直接阅读包含多卡通信、分页缓存与 CUDA Graph 的全量代码容易迷失在细节中。Part II 采用**由瓶颈驱动的增量演进路线**——每一章先定位当前版本的性能或功能短板，再引入针对性机制，并以正确性测试或 Benchmark 验证收益：

```text
先读懂端到端请求流转（第 2 章 · 本节）
        ↓
保证单请求前向与采样正确（第 3 章）
        ↓
消除 Decode 历史重复计算 → KV Cache（第 4 章）
        ↓
突破单进程函数调用限制 → HTTP / 异步流式服务（第 5 章）
        ↓
消除静态批处理队头阻塞 → Continuous Batching & Overlap 调度（第 6 章）
        ↓
消除连续预分配显存碎片 → Paged KV Cache（第 7 章）
        ↓
消除多请求共享前缀重复计算 → RadixAttention（第 8 章）
        ↓
突破单卡显存与算力上限 → 多进程 Tensor Parallelism（第 9 章）
        ↓
突破逐 token 访存带宽瓶颈 → Speculative Decoding（第 10 章）
```

| Part II 章节 | 当前版本主要瓶颈 | 引入机制 | 核心验证指标 |
|---|---|---|---|
| **Part 2.1（本章）** | 未看清源码中请求流转与进程协作边界 | 多进程架构、ZMQ 通信与全链路源码走读 | 画出完整链路并定位关键类 |
| **Part 2.2** | 无法前向生成；Decode 重复计算历史 KV | Transformer 前向、采样器与 KV Cache Pool | 数值正确性、计算量、TPOT |
| **Part 2.3** | 仅支持离线调用；批处理存在队头等待 | FastAPI SSE、Continuous Batching、Overlap 调度 | 端到端吞吐、TTFT、GPU 利用率 |
| **Part 2.4** | 连续 KV 预分配造成严重内外碎片 | Paged KV Cache 与虚拟页表映射 | 显存利用率、最大并发请求数 |
| **Part 2.5** | 相同 System Prompt / 多轮历史重复 Prefill | RadixAttention 前缀树缓存与 LRU 驱逐 | 前缀命中率、TTFT 降幅 |
| **Part 2.6** | 单卡容量受限；Decode 仍受限于访存带宽 | 多进程 TP（PyNCCL）与投机解码 | 多卡加速比、Draft 接受率 |

<p markdown=1 class="takeaway"><strong>工程法则：</strong>学习或设计任何推理引擎优化机制时，始终围绕四个问题展开：① 当前瓶颈在算力、访存还是调度？② 新机制改写了哪条控制流或数据流？③ 引入了哪些核心数据结构与接口？④ 用什么可复现的指标（TTFT / TPOT / 吞吐 / 显存占用）证明其收益？</p>

---

## <span class="step-badge">02</span> 逻辑分层、数据流与核心对象模型

### 2.1 逻辑职责分层 vs 运行时进程视图

分析复杂系统时，必须区分**逻辑分层（模块做什么）**与**物理进程划分（代码在哪个进程运行）**——模块边界并不一定等于进程边界。

![图 1.1 mini-sglang 的四层逻辑职责划分：接口层、编排层、执行层与状态/内存层](assets/images/part2/1-1-mini_sglang的总体架构.png)

从逻辑职责上看，mini-sglang 分为四层：
- **接口层**：处理外部协议接入（OpenAI 兼容 HTTP API / Python `LLM` 接口）与文本编解码；
- **编排层**：维护请求生命周期、等待队列与运行队列，决定每一轮的计算批次；
- **执行层**：封装模型结构、Attention 后端、CUDA Graph 重放与采样算子；
- **状态与内存层**：管理 Token 池、页表（Page Table）与 GPU KV Cache 物理块。

当映射到运行时进程时，mini-sglang 的在线服务（Online Serving）将上述四层组织为协作的多进程拓扑：

![图 1.2 mini-sglang 的运行时进程视图：API Server、Tokenizer/Detokenizer Worker 与内置 Engine 的 Scheduler Worker](assets/images/part2/1-2-mini_sglang进程视图.png)

注意图中最关键的架构决策：**Scheduler 与 Engine 位于同一个进程（`minisgl-TP{i}-scheduler`）**。这是因为调度器每轮都需要直接读写 GPU 页表、Token 池并同步驱动前向计算，将二者置于同一地址空间可通过普通函数调用实现零序列化开销的紧密配合；而 API Server、Tokenizer 与 Detokenizer 则拆分到独立进程，避免网络 I/O 和 CPU 字符串处理阻塞 GPU 调度循环。

### 2.2 控制路径、数据路径与请求状态机

请求进入系统后，会在模块间同时驱动**控制路径**与**数据路径**：

![图 1.3 mini-sglang 的控制路径与数据路径：控制流决定算谁，数据流传递张量与 KV Cache](assets/images/part2/1-3-数据流.png)

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>控制路径（Control Path）</h4>
    <p>决定<strong>“这一轮算谁、何时结束、如何回收”</strong>。流经 API Server、Tokenizer、Scheduler 与 CacheManager，传递 <code>uid</code>、采样参数、请求排队状态、批次划分决策及中断信号（<code>AbortMsg</code>）。</p>
  </div>
  <div markdown=1 class="compare-card">
    <h4>数据路径（Data Path）</h4>
    <p>决定<strong>“这一轮拿什么张量计算”</strong>。流经 <code>TokenPool</code>、<code>Batch</code>、<code>ModelRunner</code>、<code>Attention Backend</code> 与 <code>Sampler</code>，传递 <code>input_ids</code>、位置编码索引 <code>positions</code>、物理写入地址 <code>out_loc</code>、<code>logits</code> 与 GPU KV Cache。</p>
  </div>
</div>

从控制路径的视角，一条请求在引擎内部经历五个抽象生命周期状态：

![图 1.4 请求的简化生命周期状态机：WAITING → PREFILL → DECODE → FINISHED / ABORTED](assets/images/part2/1-4-简化状态机.png)

- **`WAITING`**：请求已通过长度校验进入 `PrefillManager` 等待队列，尚未分配计算槽位；
- **`PREFILL`**：一次性（或分块 Chunked Prefill）处理 prompt 中尚未缓存的 token，建立初始 KV Cache 并输出首个生成 token；
- **`DECODE`**：进入 `DecodeManager` 运行集合，每步仅前向 1 个最新 token 并追加对应 KV Cache；
- **`FINISHED`**：达到 `max_tokens`（`remain_len == 0`）或采样到 `eos_token_id`（且 `ignore_eos=False`），释放页表槽位并将有效 KV 前缀保留至前缀缓存树；
- **`ABORTED`**：客户端中途断开连接、超时或异常，触发跨进程取消并立即回收显存与槽位。

### 2.3 源码目录地图与按问题定位索引

官方 mini-sglang 源码位于 `python/minisgl/`，按职责划分为清晰的子包（参考 `upstream-minisgl/python/minisgl/`）：

```text
python/minisgl/
├── core.py          # 跨模块共享数据结构：SamplingParams, Req, Batch, Context
├── __main__.py      # python -m minisgl 启动入口
├── server/          # API Server (api_server.py)、参数解析 (args.py)、多进程拉起 (launch.py)
├── llm/             # 面向离线 Python 批处理的单进程 LLM 类 (llm.py)
├── message/         # 进程间可序列化消息：frontend.py, tokenizer.py, backend.py, utils.py
├── tokenizer/       # 统一 Worker 入口 (server.py)、分词 (tokenize.py)、有状态反分词 (detokenize.py)
├── scheduler/       # 调度主循环 (scheduler.py)、ZMQ/TP I/O (io.py)、prefill/decode/cache/table 管理
├── engine/          # 单卡执行引擎 (engine.py)、采样器 (sample.py)、CUDA Graph 封装 (graph.py)
├── models/          # 模型定义（Llama, Qwen2, Qwen3, Qwen3-MoE, Mistral）与权重加载 (weight.py)
├── layers/          # 支持 TP 切分的线性层、RMSNorm、RoPE、Attention 封装
├── attention/       # Attention 后端抽象与 FlashAttention / FlashInfer / TRT-LLM 实现
├── kvcache/         # KV Cache 物理显存池（MHA Pool）与 Radix/Naive 缓存管理器
├── moe/             # MoE 融合计算后端
├── distributed/     # PyNCCL / Gloo 通信组与 TP Rank 元信息
├── kernel/          # 底层 CUDA / Triton / C++ Kernel
└── utils/           # ZMQ 队列封装 (mp.py)、日志、HF 权重工具
```

### 2.4 核心共享对象深度剖析：`core.py`

整个 mini-sglang 的模块接口通过 `python/minisgl/core.py` 中定义的四个核心类紧耦合协作：

```text
Context（全局执行单例 _GLOBAL_CTX）
  ├── kv_cache: BaseKVCachePool        # 物理显存 KV 池
  ├── page_table: torch.Tensor         # [max_running_req + 1, aligned_max_seq_len] 逻辑→物理索引表
  ├── attn_backend / moe_backend       # 注意力与 MoE 计算后端
  └── _batch: Batch                    # 当前正在前向的批次（通过 forward_batch 上下文绑定）
          └── reqs: List[Req]          # 批次内所有请求
                  ├── SamplingParams   # 温度、top_k、top_p、max_tokens、ignore_eos
                  └── cache_handle     # Radix/Naive 前缀缓存句柄
```

这四个对象的关键字段与设计细节如下（源自真实 `minisgl/core.py`）：

1. **`SamplingParams`**：统一封装采样超参，并通过只读属性判断整条请求是否可走贪心快路径：
   ```python
   @property
   def is_greedy(self) -> bool:
       return (self.temperature <= 0.0 or self.top_k == 1) and self.top_p == 1.0
   ```
2. **`Req`**：单条请求在后端的完整状态载体，重点区分三个长度指针：
   - `cached_len`：前缀已有多少 token 的 KV Cache 处于有效可复用状态（前缀命中时可 $>0$）；
   - `device_len`：当前请求在设备侧已推进到的总序列长度（初始化为 `len(input_ids)`）；
   - `max_device_len`：`len(input_ids) + output_len`，决定生成上限。
   
   由此派生出调度与 Attention 最核心的两个动态长度：
   $$
   \text{extend\_len} = \text{device\_len} - \text{cached\_len}, \qquad \text{remain\_len} = \text{max\_device\_len} - \text{device\_len}
   $$
   - `extend_len` 表示本轮前向**真正需要计算的 token 数**（Prefill 时为未命中前缀长度，Decode 时恒为 $1$）；
   - `remain_len > 0` 即 `req.can_decode`，控制是否继续生成；
   - 每次前向完成后调用 `req.complete_one()`，原子更新 `cached_len = device_len` 且 `device_len += 1`；拿到新采样 token 后调用 `req.append_host(next_token)` 拼接至 CPU 侧 `input_ids`。
   - `table_idx` 指向该请求在 `page_table` 和 `token_pool` 中独占的行号。

3. **`Batch`**：承接 Scheduler 调度结果并送入 Engine 的数据载体：
   - `phase: Literal["prefill", "decode"]`：明确区分两阶段（二者在输入拼接方式、Attention Metadata 与 CUDA Graph 复用策略上完全不同）；
   - `input_ids`、`positions`、`out_loc`（写入物理 KV 池的槽位坐标）由 Scheduler 在 `_prepare_batch` 中一次性构造；
   - `padded_reqs`：当启用 CUDA Graph 重放时，用 `Engine.dummy_req`（指向额外预留的 dummy 页）将 batch 补齐至已捕获的静态 batch size；
   - `attn_metadata`：由具体 Attention 后端（FlashAttention / FlashInfer / TRT-LLM）填充的核函数元数据。

4. **`Context`**：通过 `@contextmanager def forward_batch(self, batch: Batch)` 绑定当前活跃批次，并暴露 `get_global_ctx()` 单例。这样模型各层（如 `Attention`、`Linear`）在 `model.forward()` 时无需层层透传 `kv_cache`、`page_table` 和 `attn_metadata`，保持模型定义干净简洁。

<div markdown=1 class="intuition-box">
<p class="box-label">在线服务 vs 离线推理的架构复用：<code>llm/llm.py</code></p>

`minisgl/llm/llm.py` 中的 `LLM` 类直接继承自 `Scheduler`，并在构造时传入 `offline_mode=True`。查看 `scheduler/io.py` 可发现，当 `offline_mode=True` 时，`SchedulerIOMixin` 跳过所有 ZMQ Socket 初始化，将 `receive_msg` / `send_result` 重定向到 `LLM.offline_receive_msg` 和 `LLM.offline_send_result`。离线脚本由此得以在**单进程内零 IPC 开销**复用完全相同的调度循环、Paged KV Cache、RadixAttention 与 CUDA Graph 引擎，仅通过抛出 `RequestAllFinished` 异常退出 `run_forever()`。

</div>

---

## <span class="step-badge">03</span> 多进程隔离与 ZMQ IPC 通信拓扑

### 3.1 为什么必须拆分为多进程？

在线推理服务同时承受三种性质截然不同的计算负载：HTTP 收发属于**网络 I/O 密集型**，Tokenizer / Detokenizer 属于**CPU 字符串计算密集型**，模型前向属于**GPU 算力/显存带宽密集型**。若全部塞进单个 Python 进程（受 GIL 制约），任何一次长 Prompt 分词或 JSON 序列化都会直接造成 GPU 调度循环停顿（Bubble）。

将系统拆分为多进程带来四项工程收益，同时也引入明确的架构权衡：

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>多进程的核心收益</h4>
    <ul>
      <li><strong>异构阶段流水线重叠</strong>：当请求 A 在 GPU 执行 Decode 时，Tokenizer 进程可并行对新到达的长文本请求 B 分词，Detokenizer 并行将上一步 token 转为文本，消除 CPU 对 GPU 的阻塞。</li>
      <li><strong>多卡张量并行（TP）协同</strong>：每张 GPU 独占一个 <code>minisgl-TP{i}-scheduler</code> 进程（绑定 <code>cuda:{i}</code>），通过集体通信同步前向张量。</li>
      <li><strong>按瓶颈独立水平扩容</strong>：长上下文场景下若 CPU 分词成为瓶颈，可直接调大 <code>--num-tokenizer N</code> 增配 CPU Worker，无需复制昂贵的 GPU 模型权重。</li>
      <li><strong>清晰的故障与日志边界</strong>：所有跨进程控制流均携带 <code>uid</code>，通过分进程日志可快速定位延迟或异常发生在接入层、分词层还是调度执行层。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>架构权衡与代价（Tradeoffs）</h4>
    <ul>
      <li><strong>序列化与 IPC 延迟</strong>：原本的内存引用传递变为 MsgPack 编码 + Unix Domain Socket 拷贝。</li>
      <li><strong>多卡调度强一致性约束</strong>：TP 的多个 Scheduler Worker 必须看到完全相同的请求顺序与数量，否则会在 NCCL AllReduce 处发生死锁。</li>
      <li><strong>进程生命周期与容错</strong>：多进程隔离不等于自动容错。任意 Worker 异常退出会导致其持有的解码状态或显存句柄丢失，必须协调优雅退出与清理。</li>
      <li><strong>跨机扩展边界</strong>：单机多进程无法直接解决跨节点 PD 分离（Prefill/Decode Disaggregation），后者还需引入跨机 RDMA KV Cache 传输与全局路由。</li>
    </ul>
  </div>
</div>

### 3.2 启动编排与进程就绪同步（`server/launch.py`）

执行 `python -m minisgl --model "Qwen/Qwen3-0.6B"` 后，`server/launch.py` 采用 `mp.set_start_method("spawn", force=True)` 拉起全部子进程（CUDA 环境下禁止 `fork`，否则会破坏驱动上下文），并通过 `mp.Queue` 收集所有子进程的就绪握手：

- 启动 `world_size` 个 `minisgl-TP{i}-scheduler` 进程（内部调用 `Scheduler(args)` 初始化 `Engine`、加载权重、预分配 KV Cache、捕获 CUDA Graph；所有 TP Rank 通过 `scheduler.sync_all_ranks()` 完成 CPU Gloo Barrier 后，仅 Rank 0 向 `ack_queue` 写入 `"Scheduler is ready"`）；
- 启动 1 个 `minisgl-detokenizer-0` 进程；
- 启动 `num_tokenizer` 个 `minisgl-tokenizer-{i}` 进程（注意：在 `server/args.py` 中 `num_tokenizer` 默认为 `0`，此时 `share_tokenizer=True`，单个 `minisgl-detokenizer-0` 进程同时兼任分词与反分词；若指定 `--num-tokenizer 4`，则额外拉起 4 个独立分词进程，实现读写解耦）；
- 主进程循环等待 `num_tokenizers + 2` 条 ACK 确认所有模型与词表加载完毕后，再启动 FastAPI + Uvicorn 对外提供 HTTP 服务。

### 3.3 ZMQ IPC 通道拓扑与自定义 MsgPack 协议

mini-sglang 进程间所有控制消息均通过 `utils/mp.py` 封装的 ZeroMQ Unix Domain Socket（`ipc:///tmp/minisgl_*`）传输，后缀拼接主进程 PID（`.pid=<os.getpid()>`）以支持单机多实例并存。

| ZMQ 通道属性 | 默认 IPC 地址 | Socket 模式 | 发送方 → 接收方 | 承载消息类型 |
|---|---|---|---|---|
| `zmq_tokenizer_addr` | `ipc:///tmp/minisgl_4.pid=…`（共享时复用 `_1`） | `ZmqAsyncPushQueue` → `ZmqPullQueue` | API Server → Tokenizer Worker(s) | `TokenizeMsg`、`AbortMsg` |
| `zmq_backend_addr` | `ipc:///tmp/minisgl_0.pid=…` | `ZmqPushQueue` → `ZmqPullQueue` | Tokenizer Worker(s) → Scheduler Rank 0 | `UserMsg`、`AbortBackendMsg`、`ExitMsg` |
| `zmq_scheduler_broadcast_addr` | `ipc:///tmp/minisgl_2.pid=…` | `ZmqPubQueue` → `ZmqSubQueue` | Scheduler Rank 0 → Scheduler Rank 1..TP-1 | 原始字节广播（保证全 Rank 消息完全一致） |
| `zmq_detokenizer_addr` | `ipc:///tmp/minisgl_1.pid=…` | `ZmqPushQueue` → `ZmqPullQueue` | Scheduler Rank 0 → Detokenizer Worker | `DetokenizeMsg` / `BatchTokenizerMsg` |
| `zmq_frontend_addr` | `ipc:///tmp/minisgl_3.pid=…` | `ZmqPushQueue` → `ZmqAsyncPullQueue` | Detokenizer Worker → API Server | `UserReply` / `BatchFrontendMsg` |

#### 三个值得借鉴的 IPC 工程细节

1. **为什么使用 `PUSH/PULL` 负载均衡而非手动路由？**
   当 `--num-tokenizer N > 0` 时，API Server 的 `ZmqAsyncPushQueue` 绑定 `zmq_tokenizer_addr`（`create=True`），多个 Tokenizer 进程以 `PULL` 模式连接该地址。ZeroMQ 底层自动以轮询（Round-Robin）方式将 `TokenizeMsg` 均匀分发给空闲的分词进程，无需在应用层手写负载均衡器。
2. **TP 多卡如何保证消息完全同步？（`scheduler/io.py`）**
   当 `tp_info.size > 1` 时，仅 Rank 0 从 `zmq_backend_addr` 拉取原始字节（`get_raw()`）。为避免其他 Rank 漏读或多读导致各卡批次不一致，Rank 0 先把本轮积压的原始消息数量 `len(pending_raw_msgs)` 通过 `self.tp_cpu_group.broadcast(src_tensor, root=0)` 同步给所有非主 Rank，再用 `ZmqPubQueue.put_raw(raw)` 零反序列化直接广播原始字节，其余 Rank 严格按接收到的数量循环 `self._recv_from_rank0.get()`。
3. **MsgPack + 1D Tensor 二进制序列化（`message/utils.py`）**
   `ZmqPushQueue.put()` 不使用存在安全与性能隐患的 `pickle`，而是用 `msgpack.packb(..., use_bin_type=True)` 配合 `socket.send(event, copy=False)` 零拷贝发送。遇到 `UserMsg.input_ids` 这类 1D `torch.Tensor` 时，`serialize_type()` 将其编码为 `{"__type__": "Tensor", "buffer": tensor.numpy().tobytes(), "dtype": str(tensor.dtype)}`，接收端直接 `np.frombuffer` 还原为 `torch.Tensor`，兼顾跨进程安全与高吞吐。

---

## <span class="step-badge">04</span> 一个请求的完整旅程：端到端链路与源码走读

当客户端向 `/v1/chat/completions` 发送一条流式对话请求（例如“什么是 KV Cache？”）时，数据在各进程间经历完整的闭环流转：

![图 2.1 请求在 API Server、Tokenizer、Scheduler/Engine 与 Detokenizer 间的完整流转与三次表示转换](assets/images/part2/2-1-请求流转.png)

整条链路完成**三次核心数据表示转换**，并由同一个全局唯一整数 **`uid`** 贯穿始终：
1. **文本 / 对话消息 $\rightarrow$ `int32` Token IDs**（Tokenizer）；
2. **上下文 Token IDs + KV Cache $\rightarrow$ Logits $\rightarrow$ Next Token ID**（Scheduler + Engine 循环执行）；
3. **Token ID 序列 $\rightarrow$ 增量无损 UTF-8 字符串**（Detokenizer）。

在深入逐文件源码之前，你可以先通过下方交互模拟器单步观察请求在各进程与 ZMQ 队列间的流转、批次调度循环以及流式 SSE 输出过程：

<div class="interactive-widget" data-widget="sgl-request-flow"></div>

### 4.1 动手启动与观察运行进程

在本地或 GPU 容器中，可用四条命令快速复现完整的在线服务与观测链路：

```bash
# 1. 启动 mini-sglang 服务（默认监听 127.0.0.1:1919，--num-tokenizer 设为 4 可观察独立分词进程）
python -m minisgl --model "Qwen/Qwen3-0.6B" --num-tokenizer 1

# 2. 发送 OpenAI 兼容流式请求，观察 SSE 增量输出与末尾 data: [DONE]
curl http://localhost:1919/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "什么是 KV Cache？"}],
    "max_tokens": 128,
    "stream": true
  }'

# 3. 观察进程树（API Server 主进程 + TP0 Scheduler + Tokenizer + Detokenizer）
ps aux | grep '[m]inisgl'

# 4. 在源码中按消息类型追踪跨进程通信边界
rg -n 'TokenizeMsg|UserMsg|DetokenizeMsg|UserReply|AbortMsg|AbortBackendMsg' python/minisgl
```

### 4.2 逐站源码解剖（六大核心站点）

#### 站点 1：前台接入与事件唤醒（`server/api_server.py`）

请求到达 FastAPI 路由 `/v1/chat/completions` 后，`FrontendManager` 执行四步非阻塞操作：
1. **发号与建档**：`uid = state.new_user()` 生成单调递增整数 `uid`，并在 `ack_map[uid] = []` 和 `event_map[uid] = asyncio.Event()` 注册等待槽位；
2. **入队异步发送**：将 `messages`（或 `prompt`）与 `SamplingParams` 封装为 `TokenizeMsg`，通过 `ZmqAsyncPushQueue` 投递给 Tokenizer；
3. **立即返回流句柄**：当 `req.stream=True` 时立即返回 `StreamingResponse(state.stream_with_cancellation(state.stream_chat_completions(uid), request, uid))`，保持 HTTP 长连接并让出事件循环继续接入其他并发请求；
4. **后台统一收件箱**：全局仅启动一个常驻协程 `listen()`，持续 `await self.recv_tokenizer.get()` 接收来自 Detokenizer 的 `UserReply`（或批量 `BatchFrontendMsg`），按 `msg.uid` 追加到 `ack_map[uid]` 并触发 `event_map[uid].set()`，唤醒对应请求的 `wait_for_ack(uid)` 协程输出 SSE 块。

#### 站点 2：统一分词 Worker 与 Chat Template（`tokenizer/server.py` & `tokenize.py`）

`minisgl-tokenizer-{i}` 与 `minisgl-detokenizer-0` 共用同一个入口函数 `tokenize_worker()`。它在一个无限循环中通过 `recv_listener.get()` 拉取消息（最多聚合 `local_bs` 条），再按消息类型分流：
- 收到 `TokenizeMsg` → 交给 `TokenizeManager.tokenize()`：若 `msg.text` 为多轮对话列表，先调用 `tokenizer.apply_chat_template(msg.text, tokenize=False, add_generation_prompt=True)` 拼接模型角色模板，再编码为 1D `int32` CPU Tensor，装入 `UserMsg(uid, input_ids, sampling_params)` 推送给 `zmq_backend_addr`；
- 收到 `DetokenizeMsg` → 交给 `DetokenizeManager.detokenize()`，输出 `UserReply` 推回 `zmq_frontend_addr`；
- 收到 `AbortMsg` → 直接转换为 `AbortBackendMsg(uid)` 转发给 Scheduler。

#### 站点 3：调度主循环与 Overlap 隐藏延迟（`scheduler/scheduler.py`）

Scheduler 收到 `UserMsg` 后，先在 `_process_one_msg()` 中检查 `max_output_len = self.engine.max_seq_len - len(msg.input_ids)`：若输入已超模型最大上下文则丢弃该请求；若 `sampling_params.max_tokens > max_output_len` 则自动截断，随后调用 `self.prefill_manager.add_one_req(msg)` 放入等待队列。

在主循环中，mini-sglang 提供了**普通循环（`normal_loop`）**与默认启用的**重叠调度循环（`overlap_loop`）**两种模式：

```python
# scheduler/scheduler.py（核心对比）
def normal_loop(self) -> None:
    blocking = not (self.prefill_manager.runnable or self.decode_manager.runnable)
    for msg in self.receive_msg(blocking=blocking):        # ① 收消息（空闲时阻塞，有任务时不阻塞）
        self._process_one_msg(msg)
    forward_input = self._schedule_next_batch()            # ② Prefill 优先组批 + 准备页表/元数据
    ongoing = (forward_input, self._forward(forward_input)) if forward_input else None  # ③ GPU 执行
    self._process_last_data(ongoing)                       # ④ 同步拷贝、判定结束、发送 DetokenizeMsg

def overlap_loop(self, last_data: ForwardData | None) -> ForwardData | None:
    blocking = not (last_data is not None or self.prefill_manager.runnable or self.decode_manager.runnable)
    for msg in self.receive_msg(blocking=blocking):
        self._process_one_msg(msg)
    forward_input = self._schedule_next_batch()
    ongoing_data = None
    if forward_input is not None:
        with self.engine_stream_ctx:                       # 在 Engine 专用 CUDA Stream 启动第 N 轮计算
            self.engine.stream.wait_stream(self.stream)
            ongoing_data = (forward_input, self._forward(forward_input))
    self._process_last_data(last_data)                     # CPU 并行处理第 N-1 轮结果并回传 ZMQ！
    return ongoing_data
```

<div markdown=1 class="intuition-box">
<p class="box-label">工程亮点：双 Stream Overlap 如何消除 GPU 空泡</p>

在 `normal_loop` 中，GPU 完成第 $N$ 轮计算后必须空闲等待 CPU 完成 `copy_done.synchronize()`、结束判定、ZMQ 发送以及第 $N+1$ 轮的组批；而在 `overlap_loop` 中，Scheduler 使用独立元数据流 `self.stream` 准备下一轮张量索引，在 `self.engine.stream` 异步发射第 $N$ 轮 GPU 算子后**不等待其结束**，立即在 CPU 上处理第 $N-1$ 轮的采样输出并发送 `DetokenizeMsg`。这使得 CPU 调度与 IPC 延迟几乎完全被 GPU 前向计算掩盖。

</div>

在 `_schedule_next_batch()` 中，mini-sglang 采用 **Prefill 优先**策略：先调用 `prefill_manager.schedule_next_batch(self.prefill_budget)` 结合显存容量、前缀命中与 token 预算（默认 `max_extend_tokens=8192`）尝试组 Prefill 批次；若无可执行 Prefill 请求，再调用 `decode_manager.schedule_next_batch()` 组织 Decode 批次。选出 `batch` 后，`_prepare_batch()` 依次完成 CUDA Graph Padding、分页 KV 分配、构建 `positions`/`input_mapping`/`write_mapping`/`out_loc` 以及 Attention Metadata 初始化。

#### 站点 4：模型前向与采样双路径（`engine/engine.py` & `engine/sample.py`）

`_forward()` 通过零开销同进程函数调用驱动 `self.engine.forward_batch(batch, sample_args)`：
1. 根据 `input_mapping` 从 GPU 常驻的 `self.token_pool` 中索引本轮 `batch.input_ids`；
2. 进入 `with self.ctx.forward_batch(batch):`，若满足 CUDA Graph 条件则调用 `self.graph_runner.replay(batch)`，否则执行 `self.model.forward()` 得到词表维度的未归一化打分 `logits`（形状 `[batch_size, vocab_size]`）；
3. 为批次中每条请求调用 `req.complete_one()` 推进 `cached_len` 与 `device_len`；
4. 调用 `self.sampler.sample(logits[:batch.size], args)` 选出下一个 token，并写回 `self.token_pool[output_mapping]`（供下一轮 Decode 在 GPU 侧直接读取，无需回传再拷入！）；
5. 将结果以 `non_blocking=True` 异步拷回 CPU，并在 `self.stream` 上打点 `copy_done_event` 返回给 Scheduler。

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · Logits 到采样概率分布</p>

模型 LM Head 输出的向量 $z = (z_1, z_2, \dots, z_V) \in \mathbb{R}^V$ 是未归一化的原始分数（Logits），并非概率分布。采样器分两条路径将其映射为下一个 token $y \in \{1, \dots, V\}$：

1. **贪心路径（Greedy，$T \le 0$ 或 $\text{top\_k}=1$ 且 $\text{top\_p}=1.0$）**：由于 $\exp(z_i / T)$ 严格单调递增，Softmax 不改变最大值下标，直接跳过 Softmax 计算：

$$
y = \arg\max_{1 \le i \le V} z_i
$$

2. **温度随机采样路径（Stochastic Sampling）**：先对 Logits 做温度缩放 $z_i / T$，再经数值稳定的 Softmax（减去最大值 $z_{\max} = \max_j z_j$ 防止指数溢出）转换为概率分布，最后结合 `top_k` / `top_p` 截断并按多项分布抽取：

$$
p_i = \frac{\exp\bigl((z_i - z_{\max}) / T\bigr)}{\sum_{j=1}^{V} \exp\bigl((z_j - z_{\max}) / T\bigr)}, \qquad y \sim \operatorname{Categorical}\!\bigl(\operatorname{Filter}_{\text{top-}k,\text{top-}p}(p)\bigr)
$$

温度 $T \to 0^+$ 时概率质量集中到最大分量（退化为 Greedy）；$T > 1$ 时分布趋于平坦、随机性增强。

</div>

![图 2.2 Logits 经 Greedy 直接取最大值，或经温度缩放 + Softmax 后按概率采样生成 Next Token](assets/images/part2/2-2-logits与采样.png)

在真实源码 `engine/sample.py` 中，`Sampler.prepare(batch)` 会检查整批请求是否全部满足 `is_greedy`：若是则令 `temperatures=None` 走 `torch.argmax(logits, dim=-1)`；若存在任意随机采样请求，则将各请求的温度（最小钳位至 `1e-6`）、`top_k`、`top_p` 拼成 GPU 向量，在 `sample_impl` 中调用 `flashinfer.sampling.softmax`（在 Hopper SM90+ 上开启 `enable_pdl=True`）及对应的 `top_k`/`top_p` 融合采样核函数。

#### 站点 5：有状态增量反分词（`tokenizer/detokenize.py`）

流式返回时**不能**对每个新生成的 `next_token` 独立调用 `tokenizer.decode([next_token])` 后直接拼接。原因在于字节级 BPE（Byte-Level BPE）词表会将一个多字节 UTF-8 字符（如常见汉字占 3 字节、Emoji 占 4 字节）切分到多个相邻 token 中；单独解码不完整的字节片段会产生 Unicode 替换字符 &#xFFFD;（`U+FFFD`），且词间空格（如 SentencePiece 的前导空格）也依赖上下文。

`DetokenizeManager` 为每个活跃 `uid` 维护一份 `DecodeStatus(decoded_ids, decoded_str, read_offset, surr_offset, sent_offset)`，通过**滑动双窗口差分解码**解决该问题：
- 每次收到新 token（若非终结 EOS）追加至 `s.decoded_ids`；
- 批量解码两个切片：`read_ids = decoded_ids[surr_offset:]`（含最新 token）与 `surr_ids = decoded_ids[surr_offset:read_offset]`（旧上下文），取差值 `new_text = read_str[len(surr_str):]`；
- 若 `new_text` 非空且不以 `U+FFFD`（`"\ufffd"`）结尾，说明多字节字符已完整闭合，立即提交至 `s.decoded_str` 并前推 `surr_offset` / `read_offset`；
- 若末尾出现 `U+FFFD`（字节尚不完整），调用 `find_printable_text(new_text)` 仅放出已确认安全的完整前缀（遇到换行符、CJK 字符或最后一个空格之前的部分），剩余残缺字节暂留缓冲区等待下一轮 token 拼合；
- 最终仅返回增量切片 `output_str[s.sent_offset:]` 并更新 `s.sent_offset`；当 `msg.finished=True` 时立即 `del self.decode_map[msg.uid]` 释放状态内存。

#### 站点 6：SSE 流式吐字与客户端中断清理（`Abort` 链路）

Detokenizer 将增量文本封装为 `UserReply(uid, incremental_output, finished)` 推回 API Server。`stream_chat_completions(uid)` 按 OpenAI SSE 规范组装 JSON chunk（首个 chunk 附带 `"role": "assistant"`，后续携带 `"content": ack.incremental_output`），以 `data: <json>\n\n` 格式实时刷出；收到 `ack.finished=True` 后发送 `"finish_reason": "stop"` 与终结帧 `data: [DONE]\n\n`，并删除 `ack_map[uid]` 与 `event_map[uid]`。

若用户在生成中途按下 `Ctrl+C` 或关闭浏览器连接，**必须立即阻断无意义的 GPU 计算并回收显存**。mini-sglang 的取消清理跨越全部四个进程：

1. **API Server 检测断开**：`stream_with_cancellation()` 每产出一个 chunk 均检查 `await request.is_disconnected()`，断开时主动抛出 `asyncio.CancelledError`，触发后台任务 `abort_user(uid)`——删除本地 `ack_map`/`event_map` 并向 Tokenizer 投递 `AbortMsg(uid)`；
2. **Tokenizer 透传转换**：`tokenize_worker` 捕获 `AbortMsg(uid)`，转为 `AbortBackendMsg(uid)` 发往 `zmq_backend_addr`；
3. **Scheduler 精确回收**：`_process_one_msg()` 依次在 `prefill_manager.abort_req(uid)` 和 `decode_manager.abort_req(uid)` 中查找并摘除目标 `Req`；一旦命中，立即调用 `_free_req_resources(req)`——向 `table_manager.free(req.table_idx)` 归还行槽位，并调用 `cache_manager.cache_req(req, finished=True)` 释放请求对物理 KV Cache 页的引用锁（允许后续被 LRU 驱逐或前缀复用）。

{% details 点击展开端到端关键源码对照（6 个核心文件节选） %}

**1. 进程拉起与就绪同步（`python/minisgl/server/launch.py`）**
```python
mp.set_start_method("spawn", force=True)
ack_queue: mp.Queue[str] = mp.Queue()

for i in range(world_size):
    new_args = replace(server_args, tp_info=DistributedInfo(i, world_size))
    mp.Process(target=_run_scheduler, args=(new_args, ack_queue),
               daemon=False, name=f"minisgl-TP{i}-scheduler").start()

mp.Process(target=tokenize_worker, kwargs={..., "addr": server_args.zmq_detokenizer_addr,
           "tokenizer_id": num_tokenizers, "ack_queue": ack_queue},
           daemon=False, name="minisgl-detokenizer-0").start()

for i in range(num_tokenizers):
    mp.Process(target=tokenize_worker, kwargs={..., "addr": server_args.zmq_tokenizer_addr,
               "tokenizer_id": i, "ack_queue": ack_queue},
               daemon=False, name=f"minisgl-tokenizer-{i}").start()

# 等待 1 (Rank0 Scheduler) + num_tokenizers + 1 (Detokenizer) 条就绪确认
for _ in range(num_tokenizers + 2):
    logger.info(ack_queue.get())
```

**2. 前台发号、事件唤醒与断连取消（`python/minisgl/server/api_server.py`）**
```python
class FrontendManager:
    def new_user(self) -> int:
        uid = self.uid_counter
        self.uid_counter += 1
        self.ack_map[uid] = []
        self.event_map[uid] = asyncio.Event()
        return uid

    async def listen(self):
        while True:
            msg = await self.recv_tokenizer.get()
            for msg in _unwrap_msg(msg):
                if msg.uid not in self.ack_map:
                    continue
                self.ack_map[msg.uid].append(msg)
                self.event_map[msg.uid].set()

    async def stream_with_cancellation(self, generator, request: Request, uid: int):
        try:
            async for chunk in generator:
                if await request.is_disconnected():
                    raise asyncio.CancelledError
                yield chunk
        except asyncio.CancelledError:
            asyncio.create_task(self.abort_user(uid))
            raise
```

**3. 调度器结果后处理与资源释放（`python/minisgl/scheduler/scheduler.py`）**
```python
def _process_last_data(self, last_data: ForwardData | None) -> None:
    if last_data is None:
        return
    batch, (_, next_tokens_cpu, copy_done) = last_data[0].batch, last_data[1]
    copy_done.synchronize()
    reply: List[DetokenizeMsg] = []
    new_finished_reqs: Set[Req] = set()
    with self.cache_manager.lazy_free_region():
        for i, req in enumerate(batch.reqs):
            if isinstance(req, ChunkedReq):
                continue
            next_token = next_tokens_cpu[i]
            req.append_host(next_token.unsqueeze(0))
            next_token = int(next_token.item())
            finished = not req.can_decode
            if not req.sampling_params.ignore_eos:
                finished |= next_token == self.eos_token_id
            reply.append(DetokenizeMsg(uid=req.uid, next_token=next_token, finished=finished))

            if finished and req not in self.finished_reqs:
                self.decode_manager.remove_req(req)
                self._free_req_resources(req)
                new_finished_reqs.add(req)
            elif batch.is_prefill:
                self.cache_manager.cache_req(req, finished=False)

    self.finished_reqs = new_finished_reqs
    self.send_result(reply)
```

**4. Engine 前向、采样与异步事件打点（`python/minisgl/engine/engine.py`）**
```python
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

**5. 有状态增量反分词（`python/minisgl/tokenizer/detokenize.py`）**
```python
new_text = read_str[len(surr_str) :]
if len(new_text) > 0 and not new_text.endswith("\ufffd"):  # U+FFFD 替换符
    output_str = s.decoded_str + new_text
    s.decoded_str = output_str
    s.surr_offset = s.read_offset
    s.read_offset = len(s.decoded_ids)
else:
    new_text = find_printable_text(new_text)
    output_str = s.decoded_str + new_text

incremental_output = output_str[s.sent_offset :]
s.sent_offset = len(output_str)
if msg.finished:
    del self.decode_map[msg.uid]
```

{% enddetails %}

---

## <span class="step-badge">05</span> 从 mini-sglang 到生产级 SGLang 的架构映射

mini-sglang 刻意精简了工程复杂度，保留了与生产级 **SGLang** 高度一致的骨架设计。掌握本章的源码链路后，阅读 SGLang（`python/sglang/srt/`）时可以直接按以下对照表定位模块：

| 链路站点 | mini-sglang (`python/minisgl/`) | 生产级 SGLang (`python/sglang/srt/`) |
|---|---|---|
| **HTTP 前台与状态管理** | `server/api_server.py` (`FrontendManager`) | `entrypoints/http_server.py` + `managers/tokenizer_manager.py` |
| **分词与输入预处理** | `tokenizer/server.py` + `tokenize.py` | `managers/tokenizer_manager.py`（默认与 HTTP 同进程；多 Tokenizer 模式经路由拆分） |
| **调度主循环** | `scheduler/scheduler.py` (`normal_loop` / `overlap_loop`) | `managers/scheduler.py` (`event_loop_normal` / `event_loop_overlap`) |
| **单卡执行引擎** | `engine/engine.py` (`Engine`) | `managers/tp_worker.py` (`TpModelWorker`) + `model_executor/model_runner.py` |
| **有状态反分词** | `tokenizer/detokenize.py` (`DetokenizeManager`) | `managers/detokenizer_manager.py` (`DetokenizerManager`) |
| **多进程启动入口** | `server/launch.py` | `entrypoints/engine.py` (`_launch_subprocesses`) |
| **跨进程控制通信** | ZeroMQ (`PUSH/PULL` + `PUB/SUB`, MsgPack) | ZeroMQ (`PUSH/PULL` + `PUB/SUB`) |

### 生产级 SGLang 在此骨架上的关键扩展

在真实大规模集群部署中，SGLang 沿着相同的控制/数据分离思想扩展了五类生产能力（将在 Part III 逐一剖析）：

1. **进程形态细化**：常规单 Tokenizer 模式下，SGLang 将 `HTTP Server` 与 `TokenizerManager` 合并在同一进程减少一次 IPC 跳数，同时将 `Scheduler` 和 `DetokenizerManager` 拆入子进程；高并发长上下文场景下则启用多 Tokenizer 路由模式。
2. **多模态与结构化输出管线**：在 Tokenizer/Scheduler 侧接入视觉/音频编码管线与 FSM / XGrammar 约束采样（Constrained Decoding），通过零开销 Jump-Forward 加速 JSON/正则生成。
3. **动态权重管理**：支持运行时动态挂载多租户 LoRA 适配器（S-LoRA / Punica），以及面向 RLHF/强化学习训练后推理的在线权重热更新接口（`update_weights_from_tensor` / `distributed`）。
4. **分层 KV 缓存（HiCache）**：在 GPU HBM 之外扩展 Host DRAM 与 NVMe SSD 三级前缀缓存池，配合异步预取与写回，大幅扩展多轮对话与 Agent 场景的缓存容量。
5. **集群级横向扩展与 PD 分离**：引入 Data Parallel Attention（DP Attention）、Expert Parallelism（EP）、SGLang Router（前缀感知负载均衡）以及 Prefill / Decode 节点分离架构（通过 Mooncake / NIXL RDMA 引擎跨节点直传 KV Cache）。

<p markdown=1 class="takeaway"><strong>阅读 SGLang 源码的切入策略：</strong>面对生产仓库数十万行代码时，优先追踪一条普通纯文本流式请求（跳过 LoRA、多模态、量化与 DP 分支），顺着 <code>uid</code> / <code>rid</code> 和 ZMQ 消息类型走通 <code>http_server → tokenizer_manager → scheduler → model_runner → detokenizer_manager</code>，即可在半小时内建立全局代码地图。</p>

---

{% details 点击展开自测题与源码定位练习 %}

### 概念与架构自测

1. 为什么一段能够执行 `model(input_ids)` 的自回归循环代码还不能称为完整的推理引擎？推理引擎与模型本身各自承担哪些核心职责？
2. 在 `minisgl/core.py` 中，`Req.device_len`、`Req.cached_len` 与 `Req.extend_len` 三者有何数学关系？为什么区分“当前序列长度”与“已缓存长度”对 Prefill 和前缀复用至关重要？
3. 控制路径与数据路径分别传递哪些信息？为什么 Scheduler 与 Engine 放在同一个进程，而 Tokenizer / Detokenizer 拆到独立进程？
4. 在 `server/args.py` 中，当 `--num-tokenizer 0`（默认值）与 `--num-tokenizer 4` 时，进程数量与 ZMQ 地址拓扑有何变化？
5. 在 TP 多卡场景下，`scheduler/io.py` 为什么在 Rank 0 用 `ZmqPubQueue` 广播原始消息前，还要额外执行一次 `tp_cpu_group.broadcast` 传递消息数量？
6. 为什么 `DetokenizeManager` 不能对每个新生成的 token 单独调用 `tokenizer.decode` 再拼接？`surr_offset`、`read_offset` 和 `sent_offset` 分别记录什么边界？

### 源码实战定位练习

1. **追踪 `uid` 全链路**：在 `python/minisgl/` 中依次定位分配 `uid`、封装 `TokenizeMsg`、转换为 `UserMsg`、打包 `DetokenizeMsg` 以及回收 `UserReply` 的具体文件与函数名。
2. **区分调度与执行**：对照 `scheduler/scheduler.py` 中的 `_schedule_next_batch()` 与 `_forward()`，指出哪些代码负责“决定算谁”，哪些代码负责“驱动 GPU 前向”，并说明 `token_pool[output_mapping] = forward_output.next_tokens_gpu` 为下一轮 Decode 省去了哪次设备间拷贝。
3. **验证断连清理（Abort）路径**：在流式生成尚未结束时按 `Ctrl+C` 中断 `curl`，顺着 `api_server.py → tokenizer/server.py → scheduler/scheduler.py` 找到 `AbortMsg` 转 `AbortBackendMsg` 以及最终释放 `table_idx` 与 KV Cache 句柄的完整调用栈。
4. **定位停止条件与 SSE 终结帧**：找到判定 `max_tokens` 与 `eos_token_id`（含 `ignore_eos` 开关）的代码位置，以及前台将 `finished=True` 转为 `data: [DONE]` 的实现行。

{% enddetails %}
