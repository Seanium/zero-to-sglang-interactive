---
title: "HTTP 并发服务、Continuous Batching 与 Overlap 调度"
---

前两节完成了单次前向计算、采样循环与 KV Cache 复用，但那仍是一个本地单请求程序。要让多路外部应用同时调用模型并压榨 GPU 算力，推理引擎必须打通四层核心系统能力：**异步 HTTP/SSE 并发服务**、**迭代级连续批处理（Continuous Batching）**、**CPU/GPU 零气泡重叠调度（Overlap Scheduling）** 以及 **CUDA Graph 静态图重放**。本节对照 `mini-sglang` 真实源码（`server/api_server.py`、`scheduler/` 与 `engine/graph.py`），逐层拆解从网络入口到 GPU Kernel 发射的完整调度链路。

<div class="guide-hero-grid">
  <div markdown=1 class="guide-card accent-blue">
    <h4>01 · 异步 HTTP 与 SSE 流式并发</h4>
    <p>基于 FastAPI + ZMQ 隔离网络 I/O 与 GPU 计算；通过 <code>uid</code>、<code>ack_map</code> 与 <code>asyncio.Event</code> 实现单通道结果分发与协作式取消。</p>
  </div>
  <div markdown=1 class="guide-card accent-green">
    <h4>02 · Continuous Batching 与分块 Prefill</h4>
    <p>在每个前向迭代边界动态增删请求；以请求槽位、KV 保守预留和 <code>max_extend_tokens</code> 预算协同约束准入。</p>
  </div>
  <div markdown=1 class="guide-card accent-amber">
    <h4>03 · Overlap Scheduling（零气泡调度）</h4>
    <p>双 CUDA Stream + 设备端 <code>token_pool</code> 闭环，让第 $t+1$ 步 CPU 调度与第 $t$ 步 GPU 前向完全重叠。</p>
  </div>
  <div markdown=1 class="guide-card accent-red">
    <h4>04 · CUDA Graph 捕获与重放</h4>
    <p>预捕获离散 <code>bs</code> 档位的 Decode 静态计算图，配合 <code>dummy_req</code> 填充与共享内存池，将百余次 Kernel Launch 压缩为单次调用。</p>
  </div>
</div>

---

## <span class="step-badge">01</span> 异步 HTTP 服务、并发隔离与 SSE 流式响应

### 1.1 服务边界与 OpenAI 风格协议契约

在本地 Python 脚本中调用 `generate()` 时，调用方与模型对象位于同一进程空间；而在生产部署中，前端网页、移动客户端或上游业务服务通常与 GPU 推理节点跨进程、跨机器隔离。将推理引擎封装为常驻 **HTTP 服务端** 后，权重只需在 GPU 节点加载一次，多个客户端通过标准应用层协议共享同一实例。

以 `mini-sglang` 暴露的 `POST /v1/chat/completions` 为例，外部 HTTP 请求体由 Pydantic 模型 `OpenAICompletionRequest`（位于 `python/minisgl/server/api_server.py`）校验并解析为强类型对象：

```http
POST /v1/chat/completions HTTP/1.1
Host: localhost:1919
Content-Type: application/json

{
  "model": "Qwen/Qwen3-0.6B",
  "messages": [
    {"role": "user", "content": "什么是 KV Cache？"}
  ],
  "max_tokens": 128,
  "stream": false
}
```

| 请求体字段 | 类型与默认值 | 系统层语义与教学版边界说明 |
| --- | --- | --- |
| `model` | `str` | 客户端声明的目标模型名称；当前 `mini-sglang` 不会据此动态切换已加载权重 |
| `messages` / `prompt` | `list[Message]` / `str` | 对话列表（含 `system`/`user`/`assistant` 的 `role` 与 `content`）或原始文本；多轮对话需由客户端携带完整历史 |
| `max_tokens` | `int = 16` | 本次允许生成的最大 **token 数量**上限（非字符数），调度器还会按模型最大上下文长度对其进行截断 |
| `stream` | `bool = False` | 仅决定响应传输模式（单次 JSON 返回 vs SSE 逐段推送），**不改变模型前向计算次数** |
| `temperature` / `top_k` / `top_p` / `ignore_eos` | 采样参数 | 直接封装进内部 `SamplingParams`；`n`、`stop`、惩罚项等字段在教学版中仅作接口占位，尚未接入后端 |

一条 HTTP 请求从进入系统到返回文本，在 `mini-sglang` 中横跨 7 个明确分工的逻辑阶段：

| 阶段 | 负责组件 | 核心职责 |
| --- | --- | --- |
| 1. 发出请求 | Client | 组装对话历史与采样参数，发起 HTTP POST 请求 |
| 2. 接收与校验 | API Server (`server/api_server.py`) | Pydantic 校验、分配进程内 `uid`、初始化结果缓冲区与唤醒事件 |
| 3. 文本编码 | Tokenizer Worker (`tokenizer/server.py`) | 应用 Chat Template 并将文本编码为 `input_ids` |
| 4. 排队与调度 | Scheduler (`scheduler/scheduler.py`) | 准入控制、动态组批（Prefill / Decode）、页表与 KV 生命周期管理 |
| 5. 模型执行 | Engine (`engine/engine.py`) | 执行模型前向计算与 GPU 采样，输出下一 token |
| 6. 增量解码 | Detokenizer | 将离散 token ID 增量还原为合法 UTF-8 文本片段，返回 `UserReply` |
| 7. 响应交付 | API Server -> Client | 按 `uid` 唤醒对应 HTTP 协程，拼接 JSON 或推送 SSE chunk |

### 1.2 并发、并行与批处理的本质区分

在系统分析中，必须严格区分 **HTTP 并发**、**硬件并行** 与 **后端批处理** 三个正交维度：

| 概念 | 关注的系统问题 | 在推理引擎中的典型表现 |
| --- | --- | --- |
| **并发（Concurrency）** | 单个入口能否同时管理多个未完成任务的生命周期 | 请求 A 等待 GPU 生成期间，API Server 事件循环继续接收并解析请求 B |
| **并行（Parallelism）** | 多个计算任务是否在同一物理时刻同时执行 | API Server、Tokenizer 与 Scheduler 运行在不同 CPU 进程；多张 GPU 通过 TP 同时算同一层 |
| **批处理（Batching）** | 能否将多条独立请求打包进同一次矩阵前向计算 | Scheduler 将 A、B 的有效 token 拼接为单个张量送入 Engine，分摊权重访存开销 |

<div markdown=1 class="intuition-box">
<p class="box-label">核心机制：<code>async def</code> 不会自动消除阻塞</p>
将同步阻塞的推理函数直接放进 FastAPI 的 `async def` 路由中，由于函数体内没有任何 `await` 挂起点，CPU 线程会被长耗时计算独占，导致整个事件循环卡死、新连接无法建立。`mini-sglang` 的解耦策略是：API Server 仅负责轻量级协议解析，通过异步 ZMQ 通道（`ZmqAsyncPushQueue` / `ZmqAsyncPullQueue`）将 `TokenizeMsg` 发往独立后端进程；请求协程随后在 `await` 上挂起并让出事件循环，由多进程架构真正隔离网络 I/O 与 GPU 计算。
</div>

### 1.3 基于 `uid` 的共享通道分发与请求隔离

多个并发客户端共享同一条来自 Detokenizer 的 ZMQ 接收通道。由于各请求生成速率不同，返回给 API Server 的 `UserReply`（包含 `uid`、`incremental_output` 与 `finished`）在时间上是交错到达的（例如 `A1 → B1 → B2 → A2`）。

为保证请求严格隔离且避免多线程抢锁，`FrontendManager` 采用 **“单共享生产者协程 + 多请求消费者协程”** 模型，按进程内递增 `uid` 维护两张映射表：

- `ack_map: Dict[int, List[UserReply]]`：存放已到达但尚未被对应请求取走的增量回复（数据缓冲区）。
- `event_map: Dict[int, asyncio.Event]`：用于在有新回复写入时唤醒挂起中的请求协程（异步通知标志）。

两者职责互补，缺一不可：`asyncio.Event` 本身不携带数据载荷，且连续多次 `set()` 会合并为一次唤醒；`list` 负责无损暂存全部到达的消息，但无法主动唤醒睡眠中的协程。

![图 5.1 共享结果通道、请求缓冲与事件唤醒（蓝色实线为 ZMQ/进程内数据传递，橙色虚线为 asyncio.Event 唤醒通知）](assets/images/part2/5-1-请求缓冲与事件唤醒.svg)

在消费者方法 `wait_for_ack(uid)` 中，读取序列严格遵循 **`wait → clear → 原子替换列表 → 逐条 yield`**：

1. `await event.wait()`：无数据时挂起，让出事件循环给其他并发连接。
2. `event.clear()`：重置通知标志，准备接收后续到达的新唤醒。
3. `pending = self.ack_map[uid]; self.ack_map[uid] = []`：接管当前缓冲列表并立即换入新空列表。由于第 2 步到第 3 步之间**不存在任何 `await`**，单线程事件循环保证了 `listen` 协程绝不会在这几行之间插入执行，因此零竞态、不丢消息。
4. `for ack in pending: yield ack`：逐条交付数据；即使交付过程中因网络写缓冲触发 `await` 让出执行权，新到达的回复也会安全写入新列表并重新 `set()` 事件，供下一轮循环消费。

### 1.4 流式（SSE）与非流式响应对比

后端逐 token 产生 `UserReply` 后，API Server 根据 `req.stream` 走不同交付分支：

- **非流式（`stream=false`）**：在 `v1_completions` 中通过 `async for ack in state.wait_for_ack(uid)` 持续拼接 `full_content`，收到 `finished=True` 后一次性返回完整 JSON。等待期间协程仍处于异步挂起状态，**不会阻塞其他请求**。
- **流式（`stream=true`）**：返回 `StreamingResponse(..., media_type="text/event-stream")`，基于 **SSE（Server-Sent Events）** 保持长连接单向推送增量事件。每条事件以 `data:` 开头、空行 `\n\n` 分隔；首个数据块附带 `delta.role = "assistant"`，末尾依次发送 `finish_reason = "stop"` 与约定终止符 `data: [DONE]\n\n`。

![图 5.2 非流式响应与流式（SSE）响应的时间线对比：流式显著缩短用户看到首段文本的等待时间，但不减少总生成轮次](assets/images/part2/5-2-流式与非流式响应时间线.png)

> **工程细节**：一条 SSE 事件既不一定严格对应一个 token（多字节 UTF-8 字符或 BPE 片段需在 Detokenizer 缓冲对齐），也不一定对应单个 TCP 数据包。客户端必须按 SSE 事件分隔符（空行）解析，而不能假设单次 `recv()` 恰好读到一条完整事件。

### 1.5 协作式取消、清理缺口与背压

当用户中途关闭网页或点击停止时，仅断开 TCP 连接并不会让后端 GPU 自动停止推理——若不通知调度器，该请求将继续占用请求槽位与 KV Cache 直到生成 `max_tokens`。

`mini-sglang` 在流式路径实现了 **协作式取消（Cooperative Cancellation）** 链路：

```text
客户端断开 / 连接取消
  → stream_with_cancellation 检测到 request.is_disconnected() 或捕获 asyncio.CancelledError
  → 派生后台任务 abort_user(uid)：等待 0.1s，删除 ack_map/event_map 表项，发送 AbortMsg(uid)
  → Tokenizer Worker 将 AbortMsg 转换为 AbortBackendMsg(uid) 转发至 Scheduler
  → Scheduler._process_one_msg 依次在 prefill_manager / decode_manager 中移除该请求并调用 _free_req_resources
```

由于取消消息需跨越 ZMQ 队列与调度周期，且已发射至 GPU 的 CUDA Kernel 无法在执行中途硬中断，“用户点击停止”与“后端资源回收完成”之间必然存在延迟。对于取消后仍滞后抵达 API Server 的 `UserReply`，`listen` 协程检查到 `msg.uid not in self.ack_map` 会直接安全丢弃。

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>教学版 <code>mini-sglang</code> 现存清理缺口</h4>
    <ul>
      <li><strong>生成器尾部清理跳过</strong>：<code>wait_for_ack</code> 将 <code>del ack_map[uid]</code> 写在 <code>while</code> 循环之后，但调用方收到 <code>ack.finished</code> 后立即 <code>break</code>，异步生成器停在 <code>yield</code> 处未执行尾部语句（生产代码应使用 <code>try/finally</code>）。</li>
      <li><strong>非流式未监听断连</strong>：非流式分支未包装 <code>stream_with_cancellation</code>，客户端提前断开时后端会继续算完。</li>
      <li><strong>Detokenizer 状态残留</strong>：Tokenizer 仅向 Scheduler 转发 <code>AbortBackendMsg</code>，未同步清理 <code>DetokenizeManager</code> 内的增量解码状态。</li>
      <li><strong>异常路径静默挂起</strong>：当输入超过 <code>max_seq_len</code> 时，Scheduler 仅打日志丢弃请求而不回传错误包，导致前端 HTTP 协程永久等待。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>慢客户端与背压（Backpressure）问题</h4>
    <ul>
      <li>当后端生成速率长期高于客户端读取速率时，<code>StreamingResponse</code> 的网络写入会变慢，但独立的 <code>listen</code> 协程仍持续从 ZMQ 拉取结果追加进 <code>ack_map[uid]</code>。</li>
      <li>当前实现未将前端消费阻塞反馈给 Scheduler（缺少端到端背压）。在高并发长输出场景下，未消费缓冲可能引起 API Server 内存膨胀。</li>
      <li>生产级推理网关通常需叠加：单连接有界队列、写超时断连触发 <code>AbortMsg</code>、以及统一的错误码回报协议。</li>
    </ul>
  </div>
</div>

{% details 点击展开完整源码分析：server/api_server.py 并发状态、SSE 编码与取消主路径 %}
```python
# python/minisgl/server/api_server.py (核心逻辑节选)
@dataclass
class FrontendManager:
    config: ServerArgs
    send_tokenizer: ZmqAsyncPushQueue[BaseTokenizerMsg]
    recv_tokenizer: ZmqAsyncPullQueue[BaseFrontendMsg]
    uid_counter: int = 0
    initialized: bool = False
    ack_map: Dict[int, List[UserReply]] = field(default_factory=dict)
    event_map: Dict[int, asyncio.Event] = field(default_factory=dict)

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
                if msg.uid not in self.ack_map:  # 丢弃已取消请求的迟到回复
                    continue
                self.ack_map[msg.uid].append(msg)
                self.event_map[msg.uid].set()

    async def wait_for_ack(self, uid: int):
        event = self.event_map[uid]
        while True:
            await event.wait()
            event.clear()
            pending = self.ack_map[uid]
            self.ack_map[uid] = []  # 无 await 原子切换，避免与 listen 竞态
            ack = None
            for ack in pending:
                yield ack
            if ack and ack.finished:
                break
        # 注意：调用方若在收到 finished 后提前 break，以下两行不会被执行！
        del self.ack_map[uid]
        del self.event_map[uid]

    async def stream_with_cancellation(self, generator, request: Request, uid: int):
        try:
            async for chunk in generator:
                if await request.is_disconnected():
                    raise asyncio.CancelledError
                yield chunk
        except asyncio.CancelledError:
            asyncio.create_task(self.abort_user(uid))
            raise

    async def abort_user(self, uid: int):
        await asyncio.sleep(0.1)
        self.ack_map.pop(uid, None)
        self.event_map.pop(uid, None)
        await self.send_one(AbortMsg(uid=uid))
```
{% enddetails %}

---

## <span class="step-badge">02</span> 静态批处理的困局与变长打包（Ragged Batching）

### 2.1 Batching 如何拉升 Decode 阶段的算术强度

HTTP 并发只解决了“同时接住多条请求”，要让 GPU 算力真正提升，必须将多条请求合并到同一次前向计算中。以单层线性投影 $Y = X W$（权重 $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$，精度为 FP16/BF16，每元素 2 Bytes）为例，对比单条 Decode 与 $B$ 条 Decode 合批的计算量（FLOPs）与 HBM 权重访存量：

<div markdown=1 class="formula-card">
<p class="box-label">公式推导：Batch Size 与线性层算术强度（Arithmetic Intensity）</p>

对于批量大小为 $B$ 的 Decode 输入 $X \in \mathbb{R}^{B \times d_{\text{in}}}$：

$$
\text{FLOPs}(B) = 2 B \cdot d_{\text{in}} \cdot d_{\text{out}}
$$

在权重占主导的 Decode 阶段（$B \ll d_{\text{in}}, d_{\text{out}}$），HBM 读写字节数近似由加载一次权重矩阵 $W$ 决定：

$$
\text{Bytes}(B) \approx 2 \cdot (d_{\text{in}} d_{\text{out}} + B d_{\text{in}} + B d_{\text{out}}) \approx 2 d_{\text{in}} d_{\text{out}}
$$

因此，该线性层的算术强度近似随 $B$ 线性增长：

$$
\text{AI}(B) = \frac{\text{FLOPs}(B)}{\text{Bytes}(B)} \approx \frac{2 B d_{\text{in}} d_{\text{out}}}{2 d_{\text{in}} d_{\text{out}}} = B \quad (\text{FLOPs / Byte})
$$

</div>

当 $B = 1$ 时，算术强度仅约 $1\text{ FLOP/Byte}$，远低于现代 GPU（如 H100/A100 的数百 FLOP/Byte）的 Roofline 拐点，完全受限于 HBM 带宽（Memory-bound）；增大 $B$ 让 CUDA GEMM 内核得以在片上 SRAM/寄存器中复用权重分块，并把前向中数十个算子的发射开销分摊给 $B$ 条请求，从而成倍拉高系统总吞吐。

### 2.2 静态批处理（Static Batching）的长尾空转

最朴素的合批策略是 **静态批处理**：凑齐一组请求组成固定批次，直到整批中**输出最长**的那条请求完全生成结束，才释放该批次并接纳下一批新请求。

假设 A、B 已完成 Prefill，接下来分别需要 1 轮与 4 轮 Decode，而 C 在第 1 轮时已经到达且资源充足：

| Decode 轮次 | 请求 A | 请求 B | 请求 C | 硬件槽位利用率状态 |
| --- | --- | --- | --- | --- |
| 1 | 生成后结束 | 继续生成 | 等待 | 满载（2/2） |
| 2 | 已结束（空转） | 继续生成 | 等待 | 半载（1/2），C 被迫阻塞 |
| 3 | 已结束（空转） | 继续生成 | 等待 | 半载（1/2），C 被迫阻塞 |
| 4 | 已结束（空转） | 生成后结束 | 等待 | 半载（1/2），C 被迫阻塞 |

![图 6.1 固定批处理中的槽位空转：A 在第 1 轮结束后，新到达的 C 仍被迫等待同批的长请求 B 完全结束](assets/images/part2/6-1-固定批处理中的等待.png)

LLM 生成任务的 Prompt 长度与实际输出长度（受不可预测的 EOS 控制）方差极大，无法在运行前把恰好同时结束的请求凑成一组。即使实现层面跳过已结束请求 A 的矩阵行，只要调度协议不允许 C 在中途补位，剩余轮次仍会退化为小 batch 执行，白白浪费合批机会。

### 2.3 变长输入打包（Ragged / Unpadded Batching）

不同请求不仅结束时间不同，输入长度也各异。传统做法会把短序列末尾补零（Padding）对齐到最长序列，造成大量无效计算。`mini-sglang` 与生产级 SGLang 均采用 **变长无填充打包（Ragged Batching）**：将本轮所有请求的有效 token 直接展平拼接为一维序列。

例如 A、B、C 无前缀缓存命中，输入分别为 `[123, 456, 789]`、`[321, 654]`、`[987]`：

```text
input_ids = [123, 456, 789, 321, 654, 987]   # 形状 [6]
Embedding / RMSNorm / QKV / FFN 线性层输入：  # 形状 [6, d_model]，零 Padding 浪费
```

按多头拆分后，$Q \in \mathbb{R}^{6 \times H_q \times D}$，$K, V \in \mathbb{R}^{6 \times H_{kv} \times D}$。施加 RoPE 位置编码后，各 token 的新 $K, V$ 按各自的页表位置写入公共 KV Cache 池。在 Attention 算子内部，后端依据 `cu_seqlens`（请求累积长度边界）与缓存索引，在逻辑上施加 **块对角因果掩码（Block-Diagonal Causal Mask）**——既保证单请求内部满足下三角因果可见，又严格阻断跨请求的注意力泄露，且无需在显存中实体化完整的 $[6, 6]$ 掩码矩阵：

![图 6.2 Prefill 变长输入打包与块对角逻辑注意力掩码：所有有效 token 展平共享线性计算，Attention 层按请求边界隔离上下文](assets/images/part2/6-2-Prefill批处理与注意力掩码.png)

进入 Decode 阶段后，每条请求每步仅贡献 1 个新 token，三条请求的打包输入自然为 `[3, d_model]`。Paged Attention 算子读取三条请求各自的历史 KV（即便长度分别为 3、2、1 且物理页分散），输出 `[3, H_q, D]`，再经合并与输出投影还原为 `[3, d_model]`。

---

## <span class="step-badge">03</span> Continuous Batching：迭代级调度与状态机

### 3.1 从请求级切换到迭代级（Iteration-Level Scheduling）

**Continuous Batching（连续批处理）** 的本质是将 batch 成员的调度粒度从“整条请求结束”细化到 **“单次模型前向迭代（Iteration）之间”**。每一轮前向结束后，调度器立刻剔除已达 EOS 或 `max_tokens` 的请求、回收其资源，并在下一轮前向开始前将等待队列中的新请求无缝补入。

需要注意两个常见误区：
1. “连续”并非指往正在 GPU 上执行的 CUDA Kernel 中途动态塞入数据，而是指在相邻两次前向边界上动态重组 batch 成员。
2. 它不改变单条请求的严格自回归依赖（第 $k+1$ 个 token 仍依赖第 $k$ 个 token 的输出），改变的是“下一次迭代与谁同批计算”。

### 3.2 端到端调度轨迹手算（A / B / C 三请求案例）

沿用 `mini-sglang` 规则：**系统共 2 个请求槽位、KV 充足、无前缀命中、每轮只执行 Prefill 或 Decode 之一、且能组出 Prefill 时优先执行 Prefill**。设 A、B、C 分别需生成 2、5、2 个 token（含 Prefill 末尾采样的第 1 个 token），均无提前 EOS，C 在第 0 轮结束后到达：

| 轮次 | 本轮执行的 Batch | 轮末累计输出（A / B / C） | 调度决策与状态变迁 |
| --- | --- | --- | --- |
| 0 | `Prefill: [A, B]` | 1 / 1 / 0 | A、B 占满 2 个槽位，各自产生首 token 并转入 Decode 集合；随后 C 到达 |
| 1 | `Decode: [A, B]` | 2 / 2 / 0 | C 虽在等待但无空闲槽位，继续 Decode；轮末 A 达到 2 token 结束，释放槽位 |
| 2 | `Prefill: [C]` | 2 / 2 / 1 | C 立即补位占用 A 归还的槽位执行 Prefill；B 留在 Decode 集合暂停一轮 |
| 3 | `Decode: [B, C]` | 2 / 3 / 2 | B 与 C 合批 Decode；轮末 C 达到 2 token 结束并释放资源 |
| 4 | `Decode: [B]` | 2 / 4 / 2 | 仅剩 B，继续推进 |
| 5 | `Decode: [B]` | 2 / 5 / 2 | B 生成完毕，系统进入空闲态 |

![图 6.3 连续批处理调度时间线：第 1 轮 A 结束归还槽位后，第 2 轮 C 无需等待 B 结束即可立即接入执行 Prefill](assets/images/part2/6-3-连续批处理调度时间线.png)

### 3.3 调度器三大核心状态与主循环

为了支持每一轮动态组批，`mini-sglang` 的 `Scheduler`（`python/minisgl/scheduler/scheduler.py`）将活跃请求拆分为两个请求池和一个临时执行批次：

| 状态对象 | 源码位置 | 职责与生命周期语义 |
| --- | --- | --- |
| **等待队列** | `PrefillManager.pending_list` | 按 FIFO 顺序存放尚未完成 Prompt 计算的新请求（及未完成分块 Prefill 的续块请求） |
| **Decode 运行集合** | `DecodeManager.running_reqs` | 存放已完成全部 Prompt Prefill、尚有生成余量的活跃请求集合；组批时按 `uid` 排序 |
| **本轮 Batch** | `Batch(reqs, phase)` | 当前迭代提交给 `Engine` 执行的请求列表，附带阶段标识 `phase="prefill" | "decode"` |

![图 6.4 Prefill 等待池与 Decode 运行池共用调度选择器与执行管线：本轮选中 C 执行 Prefill 时，B 仍安全保留在运行池中](assets/images/part2/6-4-Prefill与Decode请求池调度.png)

我们先看同步执行版本 `Scheduler.normal_loop` 的四步闭环（禁用 Overlap 时启用，便于理解核心逻辑）：

```python
# python/minisgl/scheduler/scheduler.py: Scheduler.normal_loop
blocking = not (self.prefill_manager.runnable or self.decode_manager.runnable)
for msg in self.receive_msg(blocking=blocking):
    self._process_one_msg(msg)

forward_input = self._schedule_next_batch()
ongoing_data = None
if forward_input is not None:
    ongoing_data = (forward_input, self._forward(forward_input))

self._process_last_data(ongoing_data)
```

1. **条件阻塞收消息**：仅当两个请求池都为空（系统完全空闲）时才 `blocking=True` 休眠等待；只要还有可算工作，就非阻塞批量排空 ZMQ 队列中已到达的所有 `UserMsg` / `AbortBackendMsg`，绝不人为等待“凑满 batch”。
2. **阶段选择与元数据准备（`_schedule_next_batch`）**：
   ```python
   batch = (
       self.prefill_manager.schedule_next_batch(self.prefill_budget)
       or self.decode_manager.schedule_next_batch()
   )
   return self._prepare_batch(batch) if batch else None
   ```
   Python 短路 `or` 编码了 **Prefill 优先** 策略：能组出合法 Prefill batch 就先执行 Prefill；若等待队列为空、或**队列非空但槽位/KV 资源不足**导致返回 `None`，则自然回退执行 Decode。随后 `_prepare_batch` 依次完成 CUDA Graph 填充、分页 KV 分配、位置张量与页表映射构造及 Attention 元信息准备。
3. **模型前向与运行集更新（`_forward`）**：执行 `engine.forward_batch`，随后调用 `decode_manager.filter_reqs(batch.reqs)` 将本轮已完成 Prefill 且 `req.can_decode` 为真的请求纳入运行集合。
4. **结果回传与资源回收（`_process_last_data`）**：等待采样结果从 GPU 拷回 CPU，更新宿主机 `input_ids`，依据 `not req.can_decode` 或 `next_token == eos_token_id`（非 `ignore_eos`）判定结束；对已结束请求移出 `DecodeManager` 并调用 `_free_req_resources` 归还请求表行与处理 KV 缓存，最后向 Detokenizer 发送 `DetokenizeMsg`。

![图 6.5 调度器的一轮主循环与请求状态流转：消息接收入队、资源检查与组批、Engine 前向、结果判定与资源回收构成完整闭环](assets/images/part2/6-5-调度循环与请求状态流转.png)

---

## <span class="step-badge">04</span> 准入控制、Chunked Prefill 与调度权衡

### 4.1 新请求准入的三项硬约束（`PrefillAdder`）

面对涌入等待队列的数十条请求，调度器绝不能无节制接纳。`PrefillAdder`（`python/minisgl/scheduler/prefill.py`）按 FIFO 顺序检查队首请求，必须同时通过**三项独立资源约束**（队首失败则立即 `break`，保证公平、不插队）：

1. **请求槽位上限（`table_manager.available_size`）**：
   `TableManager` 维护固定行数为 `max_running_req` 的请求表（`page_table` 与 `token_pool`），每条活跃请求独占一行 `table_idx`。无论 Prompt 是 100 还是 10,000 token，都占 1 个槽位。
2. **KV Cache 保守容量预留（`cache_manager.available_size`）**：
   必须保证既能放下新请求尚未缓存的 Prompt，又为**新请求及所有正在 Decode 的旧请求**后续可能生成的全部 token 留出足够显存，避免生成中途发生显存死锁（OOM）。

<div markdown=1 class="formula-card">
<p class="box-label">公式推导：mini-sglang 准入 KV 容量保守校验</p>

设新请求总输入长度为 $L_{\text{in}}$，在前缀缓存树（Radix Cache）中命中的长度为 $L_{\text{cached}}$，最大允许输出长度为 $L_{\text{out}}$，则该请求自身的新增 token 预留估计为：

$$
\text{estimated\_len} = (L_{\text{in}} - L_{\text{cached}}) + L_{\text{out}}
$$

对于当前仍在 `DecodeManager.running_reqs` 中运行的旧请求集合 $\mathcal{R}$，考虑到分页 KV Cache 末尾可能存在未填满页的碎片边界（每条请求最多多预留 `page_size - 1` 个槽位），在途总预留量（`DecodeManager.inflight_tokens`）为：

$$
\text{reserved\_size}_0 = \sum_{r \in \mathcal{R}} r.\text{remain\_len} + (\text{page\_size} - 1) \cdot |\mathcal{R}|
$$

本轮每接纳一条新请求，都会把该请求的剩余输入与输出预留累加进 `self.reserved_size`。只有满足以下不等式时才允许分配：

$$
\text{estimated\_len} + \text{reserved\_size} \le \text{cache\_manager.available\_size}
$$

</div>

> **源码级防踩坑细节**：在 `PrefillAdder._try_allocate_one` 中，校验通过后会调用 `self.cache_manager.lock(handle)` 锁定该请求命中的前缀缓存节点以防被驱逐；**锁定后源码会立刻再检查一次相同的容量不等式**！原因在于：此前 `available_size` 包含“当前未加锁、可随时按 LRU 驱逐回收的缓存页”，`lock(handle)` 可能把原本算作可驱逐的部分页变成了不可驱逐页，从而导致可用容量骤减。若二次检查失败，立即 `unlock(handle)` 并拒绝接入。

3. **单轮 Prefill 计算预算（`token_budget = config.max_extend_tokens`）**：
   默认配置为 `max_extend_tokens = 8192`。该预算由同一 Prefill batch 内的所有请求共享：例如预算为 1024 时，第一条请求消耗 800 个未缓存 token，本轮留给第二条请求的只剩 224 个 token。

![图 6.6 新请求准入前的三项资源检查与 KV 容量预留估算](assets/images/part2/6-6-接入检查与KV容量估计.png)

### 4.2 Chunked Prefill（分块 Prefill）实现机制

当单条长文档请求的未缓存输入长度超过单轮 `token_budget`（例如 2500 token，而预算为 1024）时，一次前向耗时过长不仅会拉爆显存峰值激活（Activation Memory），也会让所有其他请求陷入长停顿。

`PrefillAdder._add_one_req` 将长 Prompt 切分为连续块逐轮推进：

```python
# python/minisgl/scheduler/prefill.py: PrefillAdder._add_one_req (核心片段)
remain_len = pending_req.input_len - cached_len
chunk_size = min(self.token_budget, remain_len)
is_chunked = chunk_size < remain_len
CLS = ChunkedReq if is_chunked else Req
```

- **中间块（`ChunkedReq`）**：重写 `can_decode -> False`，因此不会被 `DecodeManager.filter_reqs` 收入 Decode 集合；在 `_process_last_data` 中遇到 `isinstance(req, ChunkedReq)` 会直接 `continue`，**既不采样提交输出 token，也不向前端发送回复**。该 `PendingReq` 会被放回 `pending_list` **队首**，下一轮从更新后的 `cached_len` 继续推进剩余块。
- **末尾块（普通 `Req`）**：完成全部 Prompt 的 KV 填充，采样出首个回答 token，发往 Detokenizer 并进入 `DecodeManager.running_reqs`。

![图 6.7 分块 Prefill：2500 个未缓存 token 在 1024 预算下分 3 轮（1024 + 1024 + 452）完成](assets/images/part2/6-7-分块Prefill.png)

### 4.3 五条请求全链路调度推演（A～E）

综合请求槽位、Prefill 预算与动态运行集合，考察如下配置：**最多同时接纳 2 条请求、每轮 Prefill 预算为 6 token、KV 充足、无前缀命中、Prefill 优先**。五条请求的到达时机与执行需求如下：

| 请求 | 到达时机 | 输入 token 数 | 生成 token 数（含首字） | 所需前向轮数 |
| --- | --- | ---: | ---: | --- |
| A | $t_0$ | 3 | 4 | 1 次 Prefill + 3 次 Decode |
| B | $t_0 + 0.4$ | 2 | 2 | 1 次 Prefill + 1 次 Decode |
| C | $t_1 + 0.4$ | 3 | 3 | 1 次 Prefill + 2 次 Decode |
| D | $t_3 + 0.4$ | 4 | 2 | 1 次 Prefill + 1 次 Decode |
| E | $t_5 + 0.4$ | 2 | 4 | 1 次 Prefill + 3 次 Decode |

![图 6.8 五条请求（A～E）在 2 槽位、预算 6 条件下的连续批处理调度轨迹](assets/images/part2/6-8-五条请求的连续批处理调度.png)

沿调度轴观察五个关键状态转折：
1. **$t_0 \to t_2$**：$t_0$ 仅 A 到达，立即 `Prefill[A]`；B 在中途到达无法插入已提交 batch，$t_1$ 尚有空槽且 Prefill 优先，执行 `Prefill[B]`（A 留在 Decode 运行池等待一轮）。
2. **$t_2 \to t_3$**：C 虽到达但 2 个槽位被 A、B 占满，无法组建 Prefill，调度器转向 `Decode[A, B]`；轮末 B 输出第 2 个 token 结束并释放槽位。
3. **$t_3 \to t_6$**：空出 1 个槽位立即执行 `Prefill[C]`，随后连续两轮 `Decode[A, C]`；期间 D、E 到达但槽位已满只能排队。$t_6$ 时 A、C 同时结束，2 个槽位全空。
4. **$t_6 \to t_8$**：D（4 token）与 E（2 token）合计 6 token 恰好不超预算，合批执行 `Prefill[D, E]`（这是因资源阻塞自然攒出的合批，而非刻意等待凑批）；随后 `Decode[D, E]`，轮末 D 结束。
5. **$t_8 \to t_{10}$**：运行池仅剩 E，连续两轮 `Decode[E]` 直至结束。

### 4.4 调度策略权衡：Prefill-first vs Decode-first vs 混合批处理

当等待队列有可接入的新请求 C、且运行集合有未完成的旧请求 B 时，调度器面临 **首 token 延迟（TTFT）** 与 **token 间延迟（ITL / TPOT）** 的直接冲突：

| 调度策略 | 代表实现 | 对新请求 TTFT 的影响 | 对运行中请求 ITL/TPOT 的影响 | 潜在风险与适用场景 |
| --- | --- | --- | --- | --- |
| **严格 Prefill 优先** | `mini-sglang` 默认 | 最低（新请求有资源即立刻算） | 较差（新请求/长块会连续抢占 Decode，如 `C1→C2→C3→B`） | 高并发突增时可能引起老用户输出明显卡顿 |
| **Decode 优先** | 部分低抖动配置 | 较高（需等运行中请求空出间隙） | 最稳（保障正在吐字的流畅度） | 长生成负载下新请求可能长期饥饿 |
| **Chunked + 块间插 Decode** | 交替调度策略 | 中等（`C1→B→C2→B→C3` 推迟 C 首字） | 显著改善（B 在每个 chunk 间都能吐字） | 需权衡块大小：块太小增加调度与 KV 读取冗余 |
| **Mixed Batch（融合批处理）** | 生产级 SGLang / Sarathi-Serve | 优 | 优（将若干 Decode token 与一个 Prefill chunk 塞进**同一次前向**） | 利用 Prefill 的 Compute-bound 特性顺带免费“搭车”算完 Memory-bound 的 Decode |

> **关键工程辨析：单用户速度 $\neq$ 系统吞吐 $\div$ 在线用户数**  
> 系统总吞吐量记为 $\text{token/s}$；单用户排除排队与 TTFT 后的稳定生成速度为 $\text{token/s/user} = 1 / \text{TPOT}$（其中 TPOT 单位为秒）。增大 Batch Size 通常会提升系统总 $\text{token/s}$，但单次前向时间变长往往会导致单用户的 $\text{token/s/user}$ 下降。评价任何调度改动必须同时汇报：**整体吞吐、单用户速度、TTFT（P50/P99）与 ITL（P50/P99）**。

### 4.5 为什么 `nvidia-smi` 的 GPU-Util 同为 85%，吞吐却相差数倍？

压测调优时极易陷入一个监控陷阱：小 Batch（如 `bs=1`）与大 Batch（如 `bs=64`）的 `nvidia-smi` 读数（NVML `utilization.gpu`）都显示约 85%，但大 Batch 的输出 token 吞吐量却高出数倍。

原因在于 `utilization.gpu` 的官方定义：**在采样窗口内，GPU 上至少有一个 CUDA Kernel 正在执行的时间占窗口总时长的比例**。

- 它只回答“有没有 Kernel 在跑”（时间占比），**完全不反映激活了多少个 SM、Tensor Core 算力占比，以及 HBM 带宽是否打满**。
- `bs=1` 的小规模 Decode 内核虽然几乎不停歇地占满时间轴（GPU-Util 85%），但每个内核都在等 HBM 搬运权重，Tensor Core 大量闲置，每次迭代只产出 1 个 token；
- `bs=64` 的合批内核保持相近的时间活跃度，却通过权重复用将单次迭代的有效产出放大了数十倍。

<p markdown=1 class="takeaway"><strong>工程法则：</strong><code>GPU-Util = 85%</code> 绝不意味着“只剩 15% 优化空间”。定位推理性能瓶颈必须深入 Nsight Systems / PyTorch Profiler，查看 Kernel 时间线气泡、SM Occupancy、Tensor Core 利用率与 HBM 带宽吞吐。</p>

{% details 点击展开完整源码分析：PrefillManager、PrefillAdder 与 DecodeManager 核心逻辑 %}
```python
# python/minisgl/scheduler/prefill.py (核心逻辑节选)
class ChunkedReq(Req):
    def append_host(self, next_token: torch.Tensor) -> None:
        raise NotImplementedError("ChunkedReq should not be sampled")

    @property
    def can_decode(self) -> bool:
        return False  # 阻断中间分块进入 DecodeManager

@dataclass
class PrefillAdder:
    token_budget: int
    reserved_size: int
    cache_manager: CacheManager
    table_manager: TableManager

    def _try_allocate_one(self, req: PendingReq) -> Tuple[BaseCacheHandle, int] | None:
        if self.table_manager.available_size == 0:
            return None
        handle = self.cache_manager.match_req(req).cuda_handle
        cached_len = handle.cached_len
        extend_len = req.input_len - cached_len
        estimated_len = extend_len + req.output_len

        if estimated_len + self.reserved_size > self.cache_manager.available_size:
            return None
        self.cache_manager.lock(handle)
        # 二次校验：锁定前缀可能将原本可驱逐的页面变为不可驱逐，缩小 available_size
        if estimated_len + self.reserved_size > self.cache_manager.available_size:
            return self.cache_manager.unlock(handle)

        table_idx = self.table_manager.allocate()
        if cached_len > 0:
            device_ids = self.table_manager.token_pool[table_idx][:cached_len]
            page_entry = self.table_manager.page_table[table_idx][:cached_len]
            device_ids.copy_(req.input_ids[:cached_len].pin_memory(), non_blocking=True)
            page_entry.copy_(handle.get_matched_indices())
        return handle, table_idx

# python/minisgl/scheduler/decode.py
@dataclass
class DecodeManager:
    page_size: int
    running_reqs: Set[Req] = field(default_factory=set)

    @property
    def inflight_tokens(self) -> int:
        tokens_reserved = (self.page_size - 1) * len(self.running_reqs)
        return sum(req.remain_len for req in self.running_reqs) + tokens_reserved

    def schedule_next_batch(self) -> Batch | None:
        if not self.runnable:
            return None
        return Batch(reqs=sorted(self.running_reqs, key=lambda req: req.uid), phase="decode")
```
{% enddetails %}

---

## <span class="step-badge">05</span> Overlap Scheduling：抹平 CPU 调度气泡

### 5.1 同步调度循环的 CPU 气泡瓶颈

回看第 03 节的同步 `normal_loop`，每一步 Decode 的真实硬件时间线呈现严重的串行交替：

```text
[CPU 组批 + 构造页表/元数据 + 发射] ──▶ [GPU 前向 + 采样 + D2H] ──▶ [CPU 同步阻塞 + EOS 判断 + 回传] ──▶ [下一轮 CPU 组批...]
                                                                  ▲
                                                      GPU 在此期间完全空转（CPU 气泡）！
```

当模型较小（如 Qwen3-0.6B / Llama-3-8B）或经过量化/TP 加速后，单步 Decode 的 GPU 纯计算时间往往只有 1～5 ms。此时 Python 调度器执行 `copy_done.synchronize()` 阻塞等待、遍历请求、分配页表、拼装 Attention 元数据与发送 ZMQ 消息的 1～2 ms CPU 开销，就会在 GPU 时间线上撕出高达 20%～50% 的纯空转气泡。

### 5.2 SGLang 的杀手锏：双流异步重叠调度（`overlap_loop`）

**Overlap Scheduling（Zero-Overhead Batch Scheduler）** 的核心思想是打破“必须等第 $t$ 步采样结果拷回 CPU，才能准备第 $t+1$ 步”的串行依赖：**让 CPU 提前一步（One-Step Ahead）调度第 $t+1$ 步，把第 $t+1$ 步的元数据准备与第 $t$ 步结果处理完全隐藏在第 $t$ 步的 GPU 前向执行时间内！**

在 `mini-sglang` 的 `Scheduler.__init__` 与 `overlap_loop`（`python/minisgl/scheduler/scheduler.py`）中，系统创建了两条独立的 CUDA Stream：
- `self.stream`：调度器默认流，用于异步拷贝第 $t+1$ 步的 `positions`、`input_tuple`、`write_tuple` 等元数据（H2D `non_blocking=True`）。
- `self.engine.stream`：引擎计算流，专职执行模型前向、采样与结果异步拷回（D2H）。

每轮 `overlap_loop(last_data)` 的执行顺序极为精妙（其中 `last_data` 是刚刚提交给 GPU 正在运行的第 $t$ 步句柄）：

```python
# python/minisgl/scheduler/scheduler.py: Scheduler.overlap_loop
blocking = not (
    last_data is not None  # 只要还有在途第 t 步未收尾，就绝不阻塞等待新消息
    or self.prefill_manager.runnable
    or self.decode_manager.runnable
)
for msg in self.receive_msg(blocking=blocking):
    self._process_one_msg(msg)

# 1. 在 self.stream 上准备第 t+1 步的元数据与页表映射（与 GPU 正在跑的第 t 步并行！）
forward_input = self._schedule_next_batch()
ongoing_data = None
if forward_input is not None:
    with self.engine_stream_ctx:
        # 2. 仅在 GPU 硬件层建立流同步依赖，CPU 零阻塞，立刻将第 t+1 步入队 engine.stream
        self.engine.stream.wait_stream(self.stream)
        ongoing_data = (forward_input, self._forward(forward_input))

# 3. 此时第 t+1 步已在 GPU 队列中排队，CPU 才同步等待第 t 步的 copy_done 并发送结果！
self._process_last_data(last_data)
return ongoing_data
```

### 5.3 打破步间依赖的三大底层工程机制

提前一步发射第 $t+1$ 步看似违背自回归因果律——**CPU 在发射第 $t+1$ 步时，根本还没收到第 $t$ 步采样出的新 token ID，怎么构造 `batch.input_ids`？万一第 $t$ 步的某条请求其实已经吐出 EOS 了怎么办？**

`mini-sglang` 用三个教科书级的系统设计彻底解决了这一难题：

1. **设备端 `token_pool` 接力闭环（解决“不知下一 token”悖论）**：
   `TableManager` 在 GPU 显存中维护与 `page_table` 同形状的二维张量 `token_pool[table_idx, pos]`。
   - 第 $t$ 步 `_forward` 采样得到 GPU 张量 `next_tokens_gpu` 后，**不经 CPU 中转**，直接在 `engine.stream` 上原地写入：
     ```python
     self.token_pool[output_mapping] = forward_output.next_tokens_gpu
     ```
     同时异步发起 D2H 拷贝（`next_tokens_gpu.to("cpu", non_blocking=True)`）并记录 CUDA Event `copy_done_event`。
   - 紧接着第 $t+1$ 步也在同一条 `engine.stream` 上执行，直接按预先算好的索引读取刚刚写入的 GPU 槽位：
     ```python
     batch.input_ids = self.token_pool[input_mapping]
     ```
   因为同一条 CUDA Stream 内核天然按 FIFO 顺序执行，GPU 硬件自动保证了第 $t+1$ 步读到的一定是第 $t$ 步刚采出来的真实 token！CPU 只需提前算出下标 `(table_idx, device_len)`，完全无需知道 token 的具体数值。

2. **宽容多算一步 + `finished_reqs` 拦截 Double Free（解决“提前不知 EOS”问题）**：
   因为第 $t+1$ 步发射前 CPU 还没看到第 $t$ 步的 `next_tokens_cpu`，若某请求在第 $t$ 步恰好采样出 EOS（且未达 `max_tokens`），它会被多纳入第 $t+1$ 步算一次无效 Decode。当第 $t$ 步的 `_process_last_data` 发现该请求已结束并释放其资源后，将它记入 `self.finished_reqs`；待下一轮处理第 $t+1$ 步结果时，判断 `if finished and req not in self.finished_reqs:`，跳过二次释放，防止 `TableManager` 与 `CacheManager` 发生 Double Free 损坏。

3. **延迟释放区 `lazy_free_region()`（防止 GPU 越界访问 IMA）**：
   在 `_process_last_data` 释放第 $t$ 步结束请求的物理页时，第 $t+1$ 步的 GPU Kernel 可能正处于运行中并读取/写入该请求对应的页表位置。`with self.cache_manager.lazy_free_region():` 保护了释放临界区，防止本轮刚归还的页表与显存页立刻被新分配覆写，从而杜绝异步重叠执行下的 Illegal Memory Access（IMA）。

现在，借助下方交互模拟器，切换对比 **静态批处理**、**连续批处理** 与 **Overlap 调度** 三种范式的 GPU/CPU 时间轴演化：

<div class="interactive-widget" data-widget="sgl-batch-scheduler"></div>

{% details 点击展开完整源码分析：Scheduler._forward、_process_last_data 与索引构造 %}
```python
# python/minisgl/scheduler/scheduler.py (Overlap 核心数据流)
def _forward(self, forward_input: ForwardInput) -> ForwardOutput:
    batch, sample_args, input_mapping, output_mapping = forward_input
    # 直接在 GPU 显存中读取上一步写入的 token，全程无 CPU 同步！
    batch.input_ids = self.token_pool[input_mapping]
    forward_output = self.engine.forward_batch(batch, sample_args)
    # 采样后立即写回 GPU token_pool，供下一步无缝接力
    self.token_pool[output_mapping] = forward_output.next_tokens_gpu
    self.decode_manager.filter_reqs(forward_input.batch.reqs)
    return forward_output

def _process_last_data(self, last_data: ForwardData | None) -> None:
    if last_data is None:
        return
    batch, (_, next_tokens_cpu, copy_done) = last_data[0].batch, last_data[1]
    copy_done.synchronize()  # 仅同步上一步的 D2H 事件，此时下一步已在 GPU 上执行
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

            # 防御 Overlap 下 EOS 请求多算一步导致的 Double Free
            if finished and req not in self.finished_reqs:
                self.decode_manager.remove_req(req)
                self._free_req_resources(req)
                new_finished_reqs.add(req)
            elif batch.is_prefill:
                self.cache_manager.cache_req(req, finished=False)

    self.finished_reqs = new_finished_reqs
    self.send_result(reply)
```
{% enddetails %}

---

## <span class="step-badge">06</span> CUDA Graph 捕获与重放：消除 Kernel Launch 瓶颈

即使通过 Overlap Scheduling 隐藏了调度器的 Python 逻辑开销，**Decode 阶段在 `Engine.forward_batch` 内部依然面临严重的 Kernel Launch 瓶颈**：一个 32 层 Transformer 单次前向需要按序发射数百个微小 CUDA Kernel（RMSNorm、QKV GEMV、RoPE、KV Store、Paged Attention、O-Proj、SwiGLU、AllReduce 等）。在中小 Batch 的 Decode 中，每个 Kernel 在 GPU 上的计算耗时可能仅有 $5\sim 20\ \mu\text{s}$，而 PyTorch 逐算子通过 CPU 发射的开销高达 $10\sim 30\ \mu\text{s}$——CPU 发射速度赶不上 GPU 执行速度，导致算子间充满微秒级缝隙（Launch-bound）。

**CUDA Graph** 的解决方案是：**在服务启动初始化阶段，将一整轮 Decode 前向涉及的所有 CUDA Kernel 拓扑与参数录制（Capture）为一张静态 GPU 执行图；线上推理时只需发起 1 次 `graph.replay()`，由 GPU 硬件一次性连续调度整张图中的数百个算子，彻底消除算子间的 Python/CUDA 发射开销。**

对照 `mini-sglang` 的 `python/minisgl/engine/graph.py`，生产级 CUDA Graph 引擎必须解决四大核心工程问题：

### 6.1 静态显存地址契约（`GraphCaptureBuffer`）

CUDA Graph 录制的是硬编码的显存虚拟地址与固定张量形状，重放时绝不能动态分配新 Tensor 或改变指针地址。为此，`GraphRunner` 在启动时按最大图批次 `max_graph_bs` 预先申请一组静态缓冲张量：

```python
# python/minisgl/engine/graph.py: GraphCaptureBuffer
@dataclass
class GraphCaptureBuffer:
    input_ids: torch.Tensor   # [max_graph_bs], int32
    out_loc: torch.Tensor     # [max_graph_bs], int32
    positions: torch.Tensor   # [max_graph_bs], int32
    logits: torch.Tensor      # [max_graph_bs, vocab_size], float32
```

每次推理重放 `GraphRunner.replay(batch)` 时，严格执行三步曲：
1. `self.buffer.copy_from(batch)`：将本轮动态 `batch` 的 `input_ids`、`out_loc`、`positions` 拷贝到静态缓冲的前 `batch.padded_size` 切片中（地址固定不变）。
2. `self.attn_backend.prepare_for_replay(batch)`：将变长的历史序列长度（`seq_lens`）与页表元数据更新到 Attention 后端的静态缓冲中。
3. `g.replay()`：单次硬件发射整张前向图，返回有效切片 `self.buffer.logits[:batch.size]` 交给采样器。

### 6.2 离散批次档位与 `dummy_req` 填充（Padding）

在线服务的 Decode 批次大小 $B$ 随请求进出动态波动，不可能为 $[1, 256]$ 的每一个整数都录制一张图（显存与启动耗时无法承受）。`_determine_cuda_graph_bs` 采用**稀疏离散档位**：

$$
\mathcal{B}_{\text{graph}} = \{1, 2, 4\} \cup \{8, 16, 24, \dots, B_{\max}\}
$$

其中默认上限 $B_{\max}$ 根据可用显存自动选择：剩余显存 $> 80\text{ GiB}$（如 H200）时取 $256$，否则取 $160$。

当实际 Decode 批次大小不在档位中（例如 `batch.size = 5`）时，`GraphRunner.pad_batch(batch)` 向上对齐到最近的档位 `padded_size = 8`，并用 3 个特殊的 **`dummy_req`** 补齐 `batch.padded_reqs`：

- `Engine.__init__` 专门为 `dummy_req` 预留了第 `max_running_req` 号表行（`page_table` 多开 1 行）与第 `num_pages` 号隔离 KV 物理页（`kv_cache` 多开 1 页，且 `page_table[dummy_req.table_idx].fill_(num_tokens)` 全部指向该哨兵页）。
- 重放时，这 3 个填充位计算产生的垃圾 KV 只会安全写入哨兵页，绝不污染任何真实请求；前向结束后，通过 `logits[:batch.size]` 精准截断，丢弃填充位输出。

### 6.3 逆序捕获与共享内存池（Shared Memory Pool）

如果为 23 个档位各自独立开辟中间激活显存，CUDA Graph 本身就会吃掉数 GB 宝贵 KV 显存。`GraphRunner._capture_graphs` 采用了两个关键显存优化：

1. **按 `bs` 从大到小逆序捕获（`sorted(self.graph_bs_list, reverse=True)`）**：首先捕获最大 `bs`（如 256），使其向 CUDA 申请足够容纳最大中间激活的专用内存池句柄 `pool = graph.pool()`。
2. **全档位共享同一内存池**：后续所有更小档位（248, 240, ..., 1）在 `with torch.cuda.graph(graph, pool=pool, stream=self.stream):` 中全部复用同一个 `pool`。由于任意时刻只会重放其中一张图，所有档位的临时激活显存实现 100% 重叠复用！

### 6.4 适用边界、销毁安全与生产级 SGLang 演进

- **为何仅用于 Decode？** `can_use_cuda_graph(batch)` 明确限定 `batch.is_decode and batch.size <= self.max_graph_bs`。Prefill 阶段每条请求长度组合无穷无尽，且大矩阵计算已是 Compute-bound，Kernel Launch 占比极小；Decode 阶段每条请求恒定 1 token，总 token 数唯一由 `bs` 决定，且 Launch 占比极高，收益最大。
- **销毁顺序死锁防护**：`Engine.shutdown()` 中必须先调用 `graph_runner.destroy_cuda_graphs()`（删除图引用并强制 `gc.collect()`），**然后**再销毁 PyTorch / PyNCCL 分布式进程组；否则 CUDA Graph 持有的 NCCL 通信上下文会导致进程退出时永久挂起（Hang）。
- **与生产级 SGLang 的差异**：生产版 SGLang 进一步支持 **Piecewise CUDA Graph**（允许在图内遇到无法捕获的算子时分段捕获）、以及面向 **Chunked Prefill / Extend** 与 **Speculative Decoding** 的多维度分桶图捕获，将零发射开销扩展到更广泛的运行形态。

{% details 点击展开完整源码分析：engine/graph.py 逆序捕获、共享内存池与重放逻辑 %}
```python
# python/minisgl/engine/graph.py (核心逻辑节选)
class GraphRunner:
    def _capture_graphs(self, max_seq_len: int, vocab_size: int, model: BaseLLMModel):
        self.graph_map: Dict[int, torch.cuda.CUDAGraph] = {}
        if self.max_graph_bs == 0:
            return
        self.attn_backend.init_capture_graph(max_seq_len=max_seq_len, bs_list=self.graph_bs_list)
        self.buffer = GraphCaptureBuffer.init(self.max_graph_bs, vocab_size, self.device)

        pool = None
        # 从大到小逆序捕获，确保首次建立的 pool 足以覆盖所有小 bs 档位的激活显存
        for bs in sorted(self.graph_bs_list, reverse=True):
            graph = torch.cuda.CUDAGraph()
            batch = Batch(reqs=[self.dummy_req] * bs, phase="decode")
            batch.padded_reqs = batch.reqs
            self.attn_backend.prepare_for_capture(batch)
            self.buffer.set_batch(batch)
            with get_global_ctx().forward_batch(batch):
                self.buffer.logits[:bs] = model.forward()  # Warmup，完成首次算子初始化
                with torch.cuda.graph(graph, pool=pool, stream=self.stream):
                    self.buffer.logits[:bs] = model.forward()
            if pool is None:
                pool = graph.pool()  # 复用显存池句柄，大幅降低多档位显存占用
            self.graph_map[bs] = graph

    def can_use_cuda_graph(self, batch: Batch) -> bool:
        return batch.is_decode and batch.size <= self.max_graph_bs

    def pad_batch(self, batch: Batch) -> None:
        padded_size = (
            next(bs for bs in self.graph_bs_list if bs >= batch.size)
            if self.can_use_cuda_graph(batch)
            else batch.size
        )
        batch.padded_reqs = batch.reqs + [self.dummy_req] * (padded_size - batch.size)

    def replay(self, batch: Batch) -> torch.Tensor:
        assert self.can_use_cuda_graph(batch)
        self.buffer.copy_from(batch)
        g = self.graph_map[batch.padded_size]
        self.attn_backend.prepare_for_replay(batch)
        g.replay()
        return self.buffer.logits[: batch.size]
```
{% enddetails %}

---

## <span class="step-badge">07</span> 工程检核与自测思考题

1. **事件循环与并发隔离**：在 `FrontendManager.wait_for_ack` 中，为什么必须同时维护 `ack_map`（列表）和 `event_map`（`asyncio.Event`）？如果在 `event.clear()` 与 `self.ack_map[uid] = []` 之间插入一个 `await`，会引发什么 Bug？
2. **准入控制计算**：假设某新请求还需处理 600 个未缓存输入 token，设置 `max_tokens = 200`，当前运行中请求的 `reserved_size = 500`，缓存管理器报告 `available_size = 1200`，且请求槽位充足。该请求能否通过 `PrefillAdder` 的准入检查？为什么在 `lock(handle)` 之后还必须做第二次容量校验？
3. **分块与延迟权衡**：为什么 `ChunkedReq` 的中间分块绝不能触发采样并提交输出 token？如果 `mini-sglang` 仅调小 `max_extend_tokens` 而不修改调度优先级策略，正在 Decode 的老请求能否自动获得更低的 ITL？
4. **监控口径辨析**：某线上推理服务在 `bs=4` 与 `bs=32` 下 `nvidia-smi` 的 `GPU-Util` 均为 85%，但后者总吞吐高出 5 倍。请用 NVML 指标定义与 Roofline 算术强度解释这一现象。
5. **Overlap 零同步闭环**：在 `Scheduler.overlap_loop` 中，CPU 尚未拿到第 $t$ 步的采样结果就发射了第 $t+1$ 步的 Decode，系统是如何同时解决“不知道下一 token ID”与“万一第 $t$ 步已 EOS 导致 Double Free”两个问题的？
6. **CUDA Graph 内存设计**：为什么 `GraphRunner._capture_graphs` 要按 `bs` 从大到小逆序捕获，且必须为 `dummy_req` 单独预留隔离的 `page_table` 行与哨兵 KV 页？

{% details 点击展开参考解析 %}
1. **并发隔离**：`Event` 仅传递“有新数据到达”的状态位，不存储消息内容，多次 `set()` 会合并；列表负责缓存全部到达的消息，但不具备异步阻塞唤醒能力。若在 `clear()` 与清空列表之间插入 `await`，`listen` 协程可能在此间隙追加新回复并 `set()`，随后旧协程恢复执行把新回复连同旧列表一起清掉或引发状态错乱；无 `await` 保证了单线程事件循环内的原子切换。
2. **准入控制**：不能通过。新请求估算需求为 $600 + 200 = 800$，加上在途预留 $500$ 共需 $1300 > 1200$，因此继续排队。`lock(handle)` 后需二次校验是因为：缓存管理器的 `available_size` 计入了“当前未加锁、可随时驱逐的 Radix 缓存页”；一旦将命中前缀加锁，这些页变成不可驱逐状态，`available_size` 可能立即缩水，不复检将导致后续页分配 OOM。
3. **分块与延迟**：中间分块尚未处理完完整 Prompt，此时最后位置的隐藏状态并未看到完整输入上下文，对其采样得到的 token 语义完全错误。在 `mini-sglang` 严格 Prefill-first 策略下，未完成的 `ChunkedReq` 会被放回队首且下一轮仍优先调度 Prefill，因此单纯调小预算只会形成 `C1 → C2 → C3 → B`，无法让 B 插队；必须配合块间插入 Decode 或 Mixed Batch 策略才能降低 B 的 ITL。
4. **监控辨析**：`utilization.gpu` 统计的是采样窗口内“至少有一个 CUDA Kernel 正在执行的时间占比”，不反映 SM 活跃度与 Tensor Core 算力占比。`bs=4` 时线性层算术强度极低（$\text{AI} \approx 4$），Kernel 持续运行但受困于 HBM 权重搬运；`bs=32` 提高权重复用与算术强度，在相近的 Kernel 活跃时间内产出数倍有效 token。
5. **Overlap 闭环**：(a) 利用 GPU 端 `token_pool` 与单计算流 FIFO 序，第 $t$ 步采样后直接在 GPU 写入 `token_pool[output_mapping]`，第 $t+1$ 步直接在 GPU 读取 `token_pool[input_mapping]`，绕开 CPU 同步；(b) 若请求在第 $t$ 步 EOS 而第 $t+1$ 步已提前入队，第 $t$ 步释放资源时将该请求记入 `self.finished_reqs`，下一轮收尾检测到已在该集合中则跳过第二次资源释放，同时配合 `lazy_free_region()` 防止正在运行的第 $t+1$ 步发生越界踩踏（IMA）。
6. **CUDA Graph**：逆序捕获让最大 `bs` 首先建立足以容纳最大中间激活张量的显存池 `pool`，后续小 `bs` 全部共享该 `pool`，避免重复分配激活显存；为 `dummy_req` 预留独立表行与哨兵 KV 页（`num_pages + 1`）确保 Padding 位执行 Paged Attention 与 KV 写入时只会读写垃圾哨兵页，绝不覆写任何正常用户的 KV Cache。
{% enddetails %}
