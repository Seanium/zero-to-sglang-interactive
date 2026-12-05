---
title: "Cookbook 部署、Profiling 分析与开源贡献"
---

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · Cookbook 生产部署</div>
    <p>基于官方 recipe 快速落地模型服务，精准调优 <code>--tp</code>、<code>--mem-fraction-static</code>、<code>--chunked-prefill-size</code> 与 <code>--enable-dp-attention</code>，掌握 Docker/K8s 部署要点。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · 服务验证与压测口径</div>
    <p>打通端到端 API 请求、<code>nvidia-smi</code> 显存水位解读与 <code>sglang.benchmark.serving</code> 控制变量基准测试，建立可复现的性能基线。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · Profiling 与 Trace 剖析</div>
    <p>结合 <code>torch.profiler</code>、<code>nsys</code>、<code>ncu</code> 与 Perfetto 时间线定位长算子、小核碎片与 GPU 气泡，深度拆解真实案例 PR #13587。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · SGLang 开源 PR 闭环</div>
    <p>规范执行 Fork、分支开发、<code>pre-commit</code>、单测、<code>run-ci</code> 触发与 Code Review 往返，完成高质量的社区工程贡献。</p>
  </div>
</div>

前面三个部分依次拆解了 LLM 推理的硬件与数学本质、手写 `mini-sglang` 引擎源码以及生产级 SGLang 的注意力后端、量化、分层缓存与 PD 分离架构。本章将这些底层机制收束到一条完整的工程落地闭环：**如何通过官方 Cookbook 启动并调优生产服务 → 如何用基准测试与多层级 Profiling 定位真实瓶颈 → 如何将修复与优化规范地回馈至 SGLang 上游主线**。

---

## <span class="step-badge">01</span> SGLang Cookbook 与生产级参数调优

在实际上线模型时，并行策略、权重精度、显存配额与调度策略会同时收敛到一条启动命令中。[SGLang Cookbook](https://docs.sglang.io/cookbook/intro) 是社区维护的部署 recipe 集合，围绕“**在特定硬件上如何把特定模型以合理吞吐和精度跑起来**”提供安装入口、推荐启动命令、接口调用与调优指引。

从 Cookbook 起步可以大幅压缩试错成本，但任何 recipe 都有严格的生效边界——复制启动命令前，必须依次核对四个前置条件：**模型权重版本（如原版 BF16 vs 官方 FP8）、GPU 架构与卡数、权重精度与量化格式、SGLang 及底层算子库版本**。

![从 Cookbook 到可用服务的工程闭环：核对模型、硬件和版本后启动服务，再经请求、日志与性能测试验证，且每次仅调整单一配置](assets/images/part4/1-1-从Cookbook到可用的服务.png)

### 1.1 以 Qwen3 Recipe 为例拆解启动决策

打开官方 Cookbook，在左侧目录展开 `Autoregressive Models → Qwen → Qwen3`，即可进入对应模型的配置页，使用 `Interactive Command Generator` 按硬件（如 H100）、参数规模（8B）、精度（BF16）以及可选解析器（`Reasoning Parser` / `Tool Call Parser`）实时生成命令。

![SGLang 官方 Cookbook 入口与左侧 Qwen 模型目录实页截图](assets/images/part4/1-2-Cookbook入口与模型目录实页.png)

![Qwen3 官方配置选择器实页：选择 H100、8B、BF16 且关闭可选 Parser 后自动生成启动命令](assets/images/part4/1-3-Qwen3配置选择器实页.png)

假设单卡 H100 80GB 已完成环境与依赖安装，将上述 recipe 显式展开为完整参数（注：`--model` 与 `--model-path` 等价）：

```bash
python3 -m sglang.launch_server \
  --model-path Qwen/Qwen3-8B \
  --dtype bfloat16 \
  --tp-size 1 \
  --host 127.0.0.1 \
  --port 30000
```

这条基础命令隐含了四个核心架构决策：

| 部署决策 | 启动参数 | 底层系统机制映射 |
|---|---|---|
| **模型与权重来源** | `--model-path Qwen/Qwen3-8B` | 确定 HuggingFace/本地权重与 `config.json` 结构；首次启动触发权重拉取 |
| **张量并行粒度** | `--tp-size 1`（简写 `--tp`） | 单卡不切分；多卡 TP 切分权重与 KV Cache，但每层引入 2 次 AllReduce 通信 |
| **数值精度与量化** | `--dtype bfloat16` | 指定权重与激活精度；开启 FP8/W4A16 需权重格式、GPU 算力架构与内核后端三者匹配 |
| **跨请求前缀缓存** | 默认开启 RadixAttention | 对应 Part 2 基数树缓存；若业务完全无共享前缀或做消融实验，可加 `--disable-radix-cache` |

### 1.2 生产环境高频调优参数矩阵

跑通最小可用命令后，面对高并发、长上下文或大规模 MoE 模型（如 DeepSeek-V3/R1、Qwen3-235B），需要重点调优以下核心参数。下表同时列出 SGLang 生产参数与 `mini-sglang` 真实源码中的对应配置字段：

| SGLang 生产参数 | `mini-sglang` 对应配置 | 核心作用与调优取舍 |
|---|---|---|
| `--tp-size` / `--tp` | `--tp-size`（`EngineConfig.tp_info`） | 沿隐藏维与注意力头切分线性层与 KV；优先控制在单机 NVLink 域内（如 TP=2/4/8），避免跨机 PCIe/以太网执行高频 AllReduce |
| `--mem-fraction-static` | `--memory-ratio`（`EngineConfig.memory_ratio`，默认 `0.9`） | 控制**权重 + 静态 KV Pool** 占单卡总显存的比例。调高可扩大 KV 槽位提升最大并发；过高会导致长 Prefill 激活峰值或 CUDA Graph 捕获期 OOM（一般从 `0.85~0.90` 起步） |
| `--chunked-prefill-size` | `--max-prefill-length`（`SchedulerConfig.max_extend_tokens`，默认 `8192`） | 限制单次前向步最多处理的 Prefill token 数。调小可抑制长 Prompt 对在线 Decode 的 ITL/TPOT 抖动；过小会增加 Prefill 分块次数、降低 GEMM 利用率并拉长 TTFT |
| `--enable-dp-attention` | —（生产 SGLang 扩展） | 配合 `--dp-size` 使用：Attention 层按数据并行切分请求，彻底消除多卡 TP 下 MLA/小 GQA 头的 KV 冗余复制，FFN/MoE 维持 TP/EP，显著放大全局 KV 容量与吞吐 |
| `--cuda-graph-max-bs` | `--cuda-graph-max-bs`（`EngineConfig.cuda_graph_max_bs`） | 设定 Decode 阶段 CUDA Graph 捕获的最大 Batch Size；增大可覆盖更高并发以消除 Python/CUDA launch 开销，但会占用额外静态显存并延长启动时间 |
| `--max-running-requests` | `--max-running-requests`（`EngineConfig.max_running_req`，默认 `256`） | 限制调度器同时处于运行态的请求上限，防止极端高并发下频繁触发 KV 驱逐与重算（Preemption / Retract） |

<div markdown=1 class="formula-card">
<p class="box-label">显存预算分配公式</p>

SGLang 与 `mini-sglang` 在引擎初始化阶段都会根据显存比例预先切出固定大小的 Paged KV Cache Pool。单卡可用 KV 显存预算为：

$$M_{\text{kv}} = \text{mem\_fraction\_static} \cdot M_{\text{total}} - M_{\text{weights}} - M_{\text{static\_overhead}}$$

其中 $M_{\text{weights}}$ 为当前 TP 分片上的模型权重显存，$M_{\text{static\_overhead}}$ 包含上下文初始化及部分静态缓冲；而剩余的 $(1 - \text{mem\_fraction\_static}) \cdot M_{\text{total}}$ 则保留给**前向动态激活张量（尤其是大 `--chunked-prefill-size` 时的临时 buffer）、NCCL 通信缓冲区以及 CUDA Graph 捕获池**。

若按单 token 全层 KV 占用 $b_{\text{tok}} = 2 \cdot L \cdot \frac{H_{\text{kv}}}{\text{TP}} \cdot D_{\text{head}} \cdot s_{\text{dtype}}$（MLA 架构则替换为压缩潜变量维度）估算，可容纳的总 KV token 数上限为：

$$N_{\text{tokens,max}} = \left\lfloor \frac{M_{\text{kv}}}{b_{\text{tok}}} \right\rfloor$$

因此，**开启 `--chunked-prefill-size` 增大时，动态激活峰值上升，往往需要同步小幅下调 `--mem-fraction-static`**，避免运行时 OOM。
</div>

{% details 源码对照：mini-sglang ServerArgs 参数继承链与启动入口 %}

在 `mini-sglang` 中，CLI 启动参数被清晰地分层为三层不可变 `dataclass` 继承链，直接映射“引擎计算层 → 调度与缓存层 → HTTP 服务层”的职责划分：

1. **`EngineConfig`（`minisgl/engine/config.py`）**：定义 `model_path`、`tp_info`、`dtype`、`max_running_req=256`、`attention_backend="auto"`、`moe_backend="auto"`、`cuda_graph_max_bs`、`page_size=1`、`memory_ratio=0.9`、`use_pynccl=True`。
2. **`SchedulerConfig(EngineConfig)`（`minisgl/scheduler/config.py`）**：追加调度与缓存参数 `max_extend_tokens=8192`（即 Chunked Prefill 预算）、`cache_type="radix"` 以及各子进程间 ZMQ IPC 地址。
3. **`ServerArgs(SchedulerConfig)`（`minisgl/server/args.py`）**：追加 `server_host`、`server_port`、`num_tokenizer` 等服务参数，并通过 `parse_args()` 完成别名解析（如 `--model-path`/`--model`、`--tensor-parallel-size`/`--tp-size`、`--max-prefill-length`/`--max-extend-length`）与 `dtype="auto"` 自动探测。

生产级 SGLang 的 `sglang.srt.server_args.ServerArgs` 采用相同思想，在此基础上扩展了量化（`--quantization`）、DP Attention（`--enable-dp-attention` / `--dp-size`）、专家并行（`--ep-size`）、PD 分离（`--disaggregation-mode`）以及在线 Profiler 等百余项生产特性开关。

{% enddetails %}

### 1.3 Docker 与 Kubernetes 生产部署要点

在集群中交付 SGLang 服务时，通常基于官方镜像 `lmsysorg/sglang:<version>` 进行容器化封装，有四个工程细节极易引发隐蔽故障：

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>Docker 单机部署关键参数</h4>
    <ul>
      <li><strong>共享内存（SHM）</strong>：必须显式指定 <code>--ipc=host</code> 或大尺寸 <code>--shm-size 32g</code>。Docker 默认 64 MB <code>/dev/shm</code> 会导致多卡 NCCL 通信与 PyTorch/ZMQ IPC 直接崩溃。</li>
      <li><strong>权重持久化与镜像锁定</strong>：挂载宿主模型缓存目录（<code>-v ~/.cache/huggingface:/root/.cache/huggingface</code>）避免反复拉取数十 GB 权重；生产环境锁定具体镜像 tag 而非 <code>latest</code>。</li>
      <li><strong>多卡网络隔离</strong>：跨机部署时通常搭配 <code>--network=host</code> 及 RDMA 设备映射（<code>--device=/dev/infiniband</code>）并显式设置 <code>NCCL_IB_DISABLE</code> / <code>NCCL_SOCKET_IFNAME</code>。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>Kubernetes 集群编排要点</h4>
    <ul>
      <li><strong>GPU 与 SHM 声明</strong>：<code>limits/requests</code> 中声明独占 <code>nvidia.com/gpu</code>，同时挂载 <code>emptyDir: { medium: Memory, sizeLimit: 32Gi }</code> 到 <code>/dev/shm</code>。</li>
      <li><strong>三类健康探针分离</strong>：大模型加载权重与 CUDA Graph 捕获往往耗时 2~8 分钟，必须配置高容忍度的 <code>startupProbe</code>（探测 <code>/health</code>），待启动完成后再交由 <code>readinessProbe</code> 接入流量，避免 Kubelet 误杀重启死循环。</li>
      <li><strong>前缀感知路由</strong>：多副本部署时，在 K8s Service 之前接入 SGLang Router（Cache-Aware Load Balancing），将同前缀请求稳定路由至同一副本以最大化 RadixAttention 命中率。</li>
    </ul>
  </div>
</div>

```bash
# 生产风格 Docker 单机启动示例（双卡 TP=2，锁定显存配额与 Chunked Prefill 预算）
docker run --gpus all \
  --ipc=host --shm-size 32g \
  -p 30000:30000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e HF_TOKEN="${HF_TOKEN}" \
  lmsysorg/sglang:v0.4.6.post5-cu124 \
  python3 -m sglang.launch_server \
    --model-path Qwen/Qwen3-8B \
    --dtype bfloat16 \
    --tp-size 2 \
    --mem-fraction-static 0.88 \
    --chunked-prefill-size 4096 \
    --host 0.0.0.0 \
    --port 30000
```

---

## <span class="step-badge">02</span> 服务验证、显存诊断与可控 Benchmark

服务进程打印 `The server is fired up and ready to roll!` 仅说明初始化阶段未抛异常。进入生产压测前，必须依次完成**接口连通性 → 显存与日志核查 → 控制变量基准压测**三步验证。

### 2.1 最小请求验证与日志/显存核查

在另一个终端向 OpenAI 兼容接口 `/v1/chat/completions` 发送一条短请求。对 Qwen3 这类默认支持推理链的模型，首次连通性检查可关闭 thinking 模式以快速验证输出通路：

```bash
curl --fail-with-body http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen3-8B",
    "messages": [{"role": "user", "content": "用一句话解释什么是 KV Cache。"}],
    "max_tokens": 128,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

确认 `choices[0].message.content` 返回连贯文本后，立即回到服务端日志与 `nvidia-smi` 进行系统侧检查：

<div markdown=1 class="intuition-box">
<p class="box-label">核心诊断点：显存高占用 ≠ 内存泄漏</p>

1. **静态 KV 池预分配**：SGLang 在启动期即按 `--mem-fraction-static` 将剩余显存一次性预留给 Paged KV Pool，因此在无请求状态下 `nvidia-smi` 显示 85%~90% 占用完全正常，属于零碎片静态池设计，并非显存泄漏。
2. **首条请求冷启动效应**：首条请求可能触发内核 JIT 缓存、Tokenizer 初始化或初次内存页映射，因此所有性能测量之前必须执行**统一口径的 Warmup**。
3. **三类首发故障速查**：
   - **OOM**：先区分发生在权重加载期（卡数/精度放不下，需增大 `--tp-size` 或启用受支持量化）还是运行/捕获期（下调 `--mem-fraction-static`、`--chunked-prefill-size` 或 `--cuda-graph-max-bs`）；
   - **模型拉取失败**：排查代理/镜像源、HuggingFace 访问令牌（Gated Model 权限）以及目标磁盘剩余空间；
   - **端口冲突**：修改服务端 `--port` 后，务必同步更新客户端与压测脚本目标端口。

</div>

### 2.2 可复现的端到端与微基准测试

确认服务健康后，在同一环境中执行官方 serving benchmark 工具检查延迟与吞吐（旧版本入口可能为 `sglang.bench_serving`，以当前安装版本的 `--help` 为准）：

```bash
python3 -m sglang.benchmark.serving \
  --backend sglang \
  --host 127.0.0.1 --port 30000 \
  --model Qwen/Qwen3-8B \
  --dataset-name random \
  --random-input-len 256 --random-output-len 64 \
  --random-range-ratio 1 \
  --num-prompts 80 --max-concurrency 4 \
  --seed 42
```

上述参数固定了随机种子（`--seed 42`）、严格定长输入 256 / 输出 64（`--random-range-ratio 1` 表示长度上下界比例均为 1，消除序列长度波动引入的方差）、总请求数 80 与最大并发 4。解读结果时遵循三条硬规则：

1. **先查完成率**：确认成功请求数等于 `num-prompts`，存在超时或报错时的延迟/吞吐数据一律无效。
2. **联动看三大核心指标**：结合 Part 1 定义的 **TTFT**（首字延迟）、**TPOT**（逐字平均延迟）与 **Output Throughput**（系统输出吞吐）综合评估，避免单看吞吐忽略长尾交互体验。
3. **随机负载不可替代精度评估**：`--dataset-name random` 生成的随机 token 序列只衡量系统速度，切换量化（如 BF16 → FP8）或修改核心算子时，必须额外使用 GSM8K、MMLU 等评测集校验模型输出正确性。

{% details 源码对照：mini-sglang 中的双层基准测试设计（端到端 Client vs CUDA 算子微基准） %}

在 `mini-sglang` 源码的 `minisgl/benchmark/` 目录下，分别提供了服务层与算子层两套测量工具，体现了推理系统的标准分层验证思路：

- **端到端并发压测（`minisgl/benchmark/client.py`）**：定义 `BenchmarkTrace`（到达时间戳、输入/输出长度）与 `BenchOneResult`（记录每个流式 chunk 到达的高精度时间戳列表 `tics`），通过异步 `AsyncOpenAI` 客户端维护 `inflight_counter` 与 `queue_counter`，精确还原真实到达分布下的 TTFT、ITL 与队列积压。
- **单算子 GPU 微基准（`minisgl/benchmark/perf.py`）**：核心函数 `perf_cuda()` 使用 `torch.cuda.Event(enable_timing=True)` 在独立 CUDA Stream 上计时，并支持先将待测函数录制进 `torch.cuda.CUDAGraph` 连续回放 $N$ 次再取均值 `dur / (N * repetitions)`，以此剥离 Python 解释器与主机侧 Kernel Launch 抖动；上层 `compare_memory_kernel_perf()` 直接按 `memory_footprint / (dur * 1e6)` 换算访存型算子的实测显存带宽（GB/s），直观对照 HBM 硬件理论带宽上限。

{% enddetails %}

<p markdown=1 class="takeaway"><strong>工程法则：</strong>做配置对比实验时必须坚持<strong>单一变量原则</strong>——固定 GPU、SGLang 版本、输入输出分布、并发度与 Warmup 方式，每次只改变一个参数；测试 RadixAttention 缓存收益时，必须构造含共享长前缀的真实 workload 并确保两组实验从相同冷/热缓存状态启动。</p>

---

## <span class="step-badge">03</span> Profiling 工具链与 Perfetto Trace 读图方法论

Benchmark 能够精确回答“**系统哪里慢了（症状）**”，却无法回答“**为什么慢（根因）**”。例如，TTFT 偏高既可能是调度队列积压，也可能是长 Prefill 计算耗时，甚至可能是前缀缓存未命中或 CPU 组包阻塞。

- **Benchmark 是黑盒测量**：从请求侧统计 TTFT、TPOT、ITL 与吞吐。
- **Profiling 是白盒观测**：向运行时的 CPU 线程、GPU Stream 与通信库插桩，记录每个算子与 CUDA Kernel 的起止时间戳和依赖关系。
- **三者分工**：**Profiler 负责采集，Trace 是记录下的原始事件数据，Viewer（Perfetto / Nsight GUI）负责时间线渲染与交互分析。**

### 3.1 推理系统三层 Profiling 工具链

不同粒度的瓶颈需要匹配不同层级的剖析工具，切忌“拿显微镜找架构瓶颈”或“拿望远镜看共享内存 bank 冲突”：

| 工具 | 观测层级 | 核心能力与轨道信息 | 典型排查场景与触发方式 |
|---|---|---|---|
| **`torch.profiler` + Perfetto** | Python / ATen 算子 → CUDA Kernel | 完整关联 Python 调用栈、PyTorch Operator、`cudaLaunchKernel` 与 GPU Kernel 执行块；支持 JSON/gzip 直接拖入 `ui.perfetto.dev` | 排查 Python 调度气泡、多余小算子（如独立 `fill_`/`copy_`）、隐式同步点。SGLang 支持服务端设置 `SGLANG_TORCH_PROFILER_DIR=/tmp/prof` 后，通过 `/start_profile` 与 `/stop_profile` 接口或 `sglang.benchmark.serving --profile` 在线抓短窗 Trace |
| **Nsight Systems (`nsys`)** | 全系统时间线（OS / CPU / GPU / NCCL） | 捕获多进程 CPU 线程调度、ZMQ/IPC 系统调用、CUDA API、多 GPU Stream、**NCCL 通信轨道（AllReduce / AllGather / AllToAll）**与 NVTX 范围标记 | 排查多卡 TP/EP 通信掩盖不足、Rank 间负载不均（Straggler）、CUDA Graph Replay 开销与多进程调度延迟。常用：`nsys profile -t cuda,nvtx,osrt,cudnn,cublas --cuda-graph-trace=node ...` |
| **Nsight Compute (`ncu`)** | 单个 CUDA Kernel 微架构内部 | 统计 Warp Occupancy、Roofline 算术强度、HBM/L2 命中率、Tensor Core 利用率、寄存器溢出与 Shared Memory Bank Conflict | 已经通过 Perfetto/`nsys` 锁定特定热点 Kernel（如自定义 MoE/Attention 核函数）后，进行底层指令与访存级调优。常用：`ncu --set full --kernel-name <regex> ...` |

### 3.2 Perfetto Trace 读图核心信号与 Stall 诊断

打开 Perfetto 时间线后，横轴是微秒级时间，纵轴按进程/线程（CPU 轨道）与 CUDA Stream（GPU 轨道）分层展开；色块宽度代表持续时间（Duration），虚线（Flow Arrows）把主机侧的 Kernel 提交事件与设备侧的实际执行块连接起来。读图时优先聚焦四个核心信号：

![Trace 时间线读图示意：CPU 提交与 GPU 执行异步分离，展示长 Kernel、高频小 Kernel、Stream 空隙以及多 Stream 重叠执行](assets/images/part4/2-1-Trace时间线读图示意.png)

1. **长耗时单事件（Long Kernels）**：占据时间线主体宽度的大块 GEMM、Prefill Attention 或长尾 NCCL AllReduce，决定计算或通信上限。
2. **高频重复小事件（High-frequency Small Kernels）**：单次耗时仅数微秒，但若出现在每一层 Transformer（例如 60+ 层）或每一个 Decode 步中，累计的 Launch Overhead 与串行延迟会积少成多。
3. **GPU 时间线空隙（Stalls / Bubbles）定位清单**：
   - **CPU-Bound Launch Stall**：GPU Stream 出现空白期间，对应时间窗口的 CPU 轨道持续繁忙（如 Python 调度构建 Metadata、Tokenizer/Detokenizer 争抢 GIL 或未开启 Overlap 调度），GPU 在“等 CPU 派活”。
   - **隐式 Host-Device 同步（Implicit Sync）**：CPU 轨道出现漫长的 `cudaStreamSynchronize` / `cudaMemcpyDtoH`，常见诱因是在前向热路径中调用了 `tensor.item()`、`.cpu()`、Python 标量分支判断或动态显存重分配。
   - **NCCL 通信阻塞**：某一张卡的计算微幅滞后（Straggler）导致其余所有 Rank 的 NCCL Stream 长时间停留在 `ncclKernel_AllReduce` 等待屏障对齐。
4. **多 Stream 重叠与关键路径（Overlap & Critical Path）**：如图中 Stream 0 出现空隙的时段，Stream 1 仍在执行计算或通信。**把所有 Kernel 的 Duration 简单累加绝不等于端到端请求延迟**；真正决定完成时间的是存在严格前后依赖的**关键路径（Critical Path）**。非关键路径上的算子即使优化一半，端到端耗时也可能纹丝不动。

### 3.3 科学 Profiling 闭环：从症状到验证

避免“盲目看 Trace 凭感觉改代码”，标准工程流程严格遵循四步闭环：

![Profiling 从症状到验证的闭环流程：固定环境与负载、按指标提假设、借 Trace 映射源码、单点修改后关闭 Profiler 做端到端压测与精度验证](assets/images/part4/2-2-Profiling从症状到验证.png)

1. **固定环境明确症状**：锁定模型、硬件、版本、输入输出分布与并发度，明确异常指标是 TTFT、TPOT 还是吞吐。
2. **提出可证伪假设**：TTFT 高优先排查排队等待、Prefix Cache 命中率与 Prefill 计算；TPOT 抖动优先检查是否被大块 Prefill 抢占或调度同步阻塞；吞吐上不去优先核对有效 Batch Size、KV 水位驱逐与通信占比。
3. **同条件短窗采样映射代码**：在相同 Rank、相同推理阶段（区分 Prefill 步与稳态 Decode 步）仅抓取数步至数十步的短 Trace（避免磁盘 I/O 与 Profiler 自身插桩扭曲真实行为），将异常色块精确对应到源码行。
4. **单点修改并关闭 Profiler 复测**：验证目标 Kernel 开销确实下降后，**必须彻底关闭 Profiler**，在完全一致的负载条件下重跑端到端 Benchmark，并补做输出正确性回归检查。若证据不支持原假设，则回到第 2 步修正假设。

---

## <span class="step-badge">04</span> 真实案例剖析：SGLang PR #13587 消除多余 Padding Kernel

理论流程需要落地到真实生产代码。下面沿着 SGLang Core Maintainer **BBuf** 提交并合并的 [PR #13587](https://github.com/sgl-project/sglang/pull/13587)（Kimi K2 性能优化系列，2025-11-21 合并），完整复盘一次高质量性能优化从假设、Trace 证据、源码修改到端到端验证的全过程。

### 4.1 症状与假设：MoE 对齐阶段是否多跑了一次 `fill_`？

在 MoE（Mixture-of-Experts）模型的前向路径中，Router 将 Batch 内的 token 路由到各个 Expert 后，为了匹配后续 Grouped GEMM / Block-wise 矩阵乘的硬件对齐要求，必须调用 `moe_align_block_size()` 将每个 Expert 分配到的 token 槽位补齐到 `block_size` 的整数倍。例如某 Expert 分配到 3 个 token、而 `block_size = 4` 时，末尾需要填入 1 个无效 token 哨兵值（`topk_ids.numel()`），后续计算核函数会自动忽略该位置。

审查优化前的代码发现，实现依据 buffer 长度拆出了两条分支：
- 当 `sorted_ids.shape[0] <= 4096` 时，直接由 `sgl_moe_align_block_size` CUDA Kernel 在内部顺带完成 padding；
- 当 `sorted_ids.shape[0] > 4096`（高并发或大 top-k 场景常触发）时，Python 层先调用 `sorted_ids.fill_(topk_ids.numel())` 独立启动一次 PyTorch 填充 Kernel，再启动 `sgl_moe_align_block_size`。

由此提出一个**清晰、可证伪的假设**：既然底层 alignment kernel 已经内置了 padding 能力，能否直接统一由它接管大 buffer 路径的 padding，从而消除一次独立的 `fill_` GPU Kernel 启动与全量显存写开销？

### 4.2 精读 Before / After 原始 Trace

对比作者在 PR 中贴出的 `main`（Before）与 `PR`（After）两张真实 Trace 截图。读图时先在时间线上定位同一段 MoE alignment 区间（`void moe_align_bl...` 所在行），并直接读取顶部蓝线标尺的微秒数值——**切勿仅凭截图缩放比例后的色块像素宽度做视觉误判**。

![PR #13587 Before（main 分支）原始 Trace 截图：moe_align_block_size 前存在独立的 void at:... 填充核函数，区间总耗时 7.854 μs](assets/images/part4/2-3-PR13587原始TraceBefore.png)

![PR #13587 After（PR 分支）原始 Trace 截图：独立的 fill_ 核函数消失，区间直接从 moe_align_block_size 开始，总耗时降至 6.544 μs](assets/images/part4/2-3-PR13587原始TraceAfter.png)

- **Before（`main`）**：蓝色选区起点存在一个 `void at:...` 色块（即 `sorted_ids.fill_()` 触发的 ATen Fill Kernel），随后才是 `void moe_align_bl...` 及后续算子，整段耗时 **7.854 μs**。
- **After（PR）**：前置 `void at:...` 色块完全消失，选区直接从 `void moe_align_bl...` 起跑，整段耗时降至 **6.544 μs**。
- **局部收益**：节省约 **1.31 μs**，该局部路径耗时下降约 **16.7%**。padding 工作本身并未被省略，而是融合进了已有 alignment kernel 内部，省下了额外 Kernel 的启动延迟（Launch Latency）与额外一次全局显存写遍历。

### 4.3 源码 Diff 与正确性边界核验

合并提交 [`bfcf15a`](https://github.com/sgl-project/sglang/commit/bfcf15a129fd4e26ef8d4af140f30cbcf02a6696) 的 Python 层改动极其克制，仅数行核心变更：

```python
# Before
fuse_sorted_ids_padding = sorted_ids.shape[0] <= 4096
if not fuse_sorted_ids_padding:
    sorted_ids.fill_(topk_ids.numel())
sgl_moe_align_block_size(..., fuse_sorted_ids_padding)

# After
sgl_moe_align_block_size(..., True)
```

做 Kernel 融合或删除预处理时，最危险的陷阱是“误删必需初始化导致读取脏显存”。回溯同版本底层 CUDA 实现 `sgl-kernel/csrc/moe/moe_align_kernel.cu` 可确认：当最后一个布尔参数 `pad_sorted_token_ids` 为 `true` 时，CUDA 核函数内部会显式把每个 Expert 末尾的 padding 槽位写入 `numel`（无效 token 标记）。因此，**被消除的只是多余的独立 Kernel 执行路径，正确性依赖的哨兵填充语义被完整保留**。

### 4.4 回到端到端 Benchmark：为何局部快 16.7%，整机只快 1.1%？

作者在 [Benchmark 记录](https://github.com/sgl-project/sglang/pull/13587#issuecomment-3558359315) 中使用 **DeepSeek-R1、TP8**，固定输入与输出长度均为 `1,000`、`random-range-ratio=1`，每组先跑 5 条 Warmup 请求，并在四个并发档位下完整汇报了对比结果：

| 最大并发 | 请求数 | Output Throughput: main → PR (tok/s) | 吞吐变化 | Mean TPOT: main → PR (ms) |
|---:|---:|---:|---:|---:|
| 1 | 5 | 105.806 → 105.542 | −0.25% | 9.067 → 9.164 |
| 4 | 20 | 372.914 → 373.976 | +0.28% | 10.243 → 10.211 |
| 16 | 80 | 1,049.407 → 1,060.126 | +1.02% | 14.590 → 14.482 |
| 32 | 160 | 1,657.395 → 1,675.659 | +1.10% | 18.158 → 18.030 |

同时，PR 正文附上了 GSM8K 精度评测结果：完成 1,319 道题，accuracy 达到 `0.938`，`invalid` 为 `0`。需客观指出的是，该记录验证了修改后模型输出处于正常精度区间，但由于未附带同环境 `main` 分支的成对 GSM8K 对照数值，严谨起见不能仅凭单组分数宣称两版本数值完全等价。

<div markdown=1 class="formula-card">
<p class="box-label">公式推导：Amdahl 定律解释局部加速与端到端收益的落差</p>

设目标优化路径（全模型所有 MoE 层的 `moe_align_block_size` 合计）在原始单步端到端耗时中的占比为 $f$，局部加速比为 $S_{\text{local}} = \frac{7.854}{6.544} \approx 1.200$（耗时降低 $16.7\%$）。由 **Amdahl 定律**，端到端理论加速比为：

$$S_{\text{e2e}} = \frac{1}{(1 - f) + \frac{f}{S_{\text{local}}}}$$

当并发度提升至 32 时，实测端到端吞吐提升 $+1.10\%$（$S_{\text{e2e}} \approx 1.011$），反推该路径在整步计算中的有效时间占比为：

$$f = \frac{1 - \frac{1}{S_{\text{e2e}}}}{1 - \frac{1}{S_{\text{local}}}} \approx \frac{1 - 0.9891}{1 - 0.8333} \approx 6.5\%$$

而在并发为 1 时，单步激活的 token 数极少，`sorted_ids.shape[0]` 本身大多未超过 `4096`（本来就走融合分支），因此 −0.25% 完全属于测试波动；随着并发升至 16/32，更多 MoE 层越过 `4096` 阈值并受益于消除 `fill_`，端到端收益才稳定浮现至 **+1.0% ~ +1.1%**。在大型推理引擎中，**持续叠加数十个这类 +1% 级别且无副作用的小范围精准优化，正是 SGLang 保持极致吞吐的工程常态**。
</div>

---

## <span class="step-badge">05</span> SGLang 开源 PR 工作流与工程协作规范

掌握部署与 Profiling 后，发现过期文档、复现配置 Bug 或定位某个热点算子瓶颈，都可以直接转化为向 SGLang 社区提交的高价值 PR。高质量的开源协作本质上是**降低维护者的理解成本、验证成本与长期维护风险**。

### 5.1 开源协作的三条底线

1. **定义明确的问题并附可复现证据**：
   - **性能优化类**：必须在相同硬件、模型、版本和负载下给出修改前后的 Profiling Trace 与端到端 Benchmark，清晰标明收益生效的负载区间。
   - **Bug 修复类**：提供最小复现脚本、完整报错日志、模型名称、GPU 型号、SGLang commit hash、启动命令，以及“预期行为 vs 实际结果”。
2. **大改动先议后做（RFC / Issue 先行）**：涉及新特性、公开 API/CLI 变更或架构重构，先在 Issue 或 RFC 中对齐使用场景、改动范围与技术方案，避免闭门造车导致返工；错别字、失效链接或清晰的小 Bug 修复可直接开 PR。
3. **严控 PR Scope 与 AI 辅助责任边界**：单个 PR 只解决一个独立问题，修调度器 Bug 时严禁顺手全局格式化整个目录。使用 AI 编码辅助时，提交者仍对每一行 diff 负全责——必须亲自通读逻辑、执行实测并如实标注未测试边界；严禁提交未经验证的“agent slop”或批量生成低质量 PR，避免消耗社区宝贵的 Review 精力与 GPU CI 算力。

### 5.2 一个 PR 的完整生命周期

![SGLang 开源 PR 生命周期：从 Fork、特性分支、本地检查与提交 PR，到自动 CI、Review 往返及最终合并](assets/images/part4/3-1-一个PR怎样走到合并.png)

| 阶段 | 核心动作 | 工程保护机制 |
|---|---|---|
| **1. Fork** | 在个人 GitHub 账号下建立 `sgl-project/sglang` 副本 | 无上游直接写权限也能独立开发并提出合并请求 |
| **2. Branch** | 从上游最新 `main` 切出语义化特性分支（如 `fix/cookbook-qwen3-cmd`） | 隔离不同任务，避免多个不相关修改互相污染 |
| **3. Local Dev & Check** | 编码、运行 `pre-commit` 与针对性单测，逐行自查 `git diff` | 在推给上游前消灭格式错误、语法低级缺陷与冗余改动 |
| **4. Open PR** | 推送至个人 Fork 分支并向上游 `main` 发起 PR，按模板填写说明 | 沉淀“改了什么、为何改、如何验证”的可审计工程记录 |
| **5. CI & Review** | 响应自动检查（含 GPU CI `run-ci`）与维护者审阅意见，在原分支追加提交 | 守住回归底线、设计一致性与代码长期可维护性 |
| **6. Merge** | 取得维护者 Approval 且必要检查通过后，由维护者 Squash/Merge 入主线 | 仅允许经双重校验的改动进入共享主线 |

### 5.3 Git、Pre-commit、单测与 CI/Review 实战清单

规范的本地开发与提交流程如下：

```bash
# 1. 保持本地与上游主线同步，避免基于过期 commit 开发导致合并冲突
git remote add upstream https://github.com/sgl-project/sglang.git  # 首次配置
git fetch upstream
git checkout -b fix/your-topic-name upstream/main

# 2. 开发完成后运行项目预提交钩子（自动检查 Ruff/Black/isort/clang-format 等）
pip install pre-commit
pre-commit install
pre-commit run --all-files

# 3. 针对修改模块运行本地单元测试与回归测试（示例路径，以最新 Contribution Guide 为准）
pytest test/srt/test_your_module.py -v

# 4. 提交前逐行检查 diff，确认无无关调试代码或格式化噪声
git diff --stat
git add <changed-files>
git commit -m "fix: concise description of what and why"
git push -u origin fix/your-topic-name
```

开出 PR 后，进入 **PR 描述、CI 与 Review 往返**阶段，以下细节决定合并效率：

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>高信噪比 PR 描述三要素</h4>
    <ul>
      <li><strong>Motivation（原问题）</strong>：给出具体失效场景（如某模型某硬件下的过期命令、报错堆栈或性能热点）。</li>
      <li><strong>Modifications（核心改动）</strong>：简述代码变更点与设计权衡，方便 Reviewer 快速建立心智模型。</li>
      <li><strong>Verification（实测证据）</strong>：按改动类型附对应证据（文档预览、单测输出、Benchmark 表格、精度评测）。<strong>若无对应 GPU 硬件实测，必须直白声明</strong>，绝不把“文档构建通过”包装成“部署验证通过”。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>CI 触发与 Review 协作纪律</h4>
    <ul>
      <li><strong>GPU CI 权限与 <code>run-ci</code></strong>：SGLang 的 GPU 测试集群受成本与安全限制，外部 PR 默认不会自动跑完所有 GPU 套件，需由维护者添加 <code>run-ci</code> 标签触发。未启动时礼貌请维护者协助即可。</li>
      <li><strong>日志排错拒绝盲目重跑</strong>：CI 失败先精读日志，区分真实代码回归与偶发环境抖动；严禁不看日志反复触发重跑。</li>
      <li><strong>原分支追加提交</strong>：收到 Review 意见后逐条回复（若有技术分歧，用源码与实测数据讨论），修改完成后直接 <code>git push</code> 到<strong>同一个分支</strong>即可自动更新 PR，切勿关闭重开。注意：每次新增 commit 后旧的绿色检查不再代表新代码状态，需重新验证；CI 全绿也不等于自动合并，需等待维护者最终审批。</li>
    </ul>
  </div>
</div>

### 5.4 从易到难的首次贡献路径

不必一开始就挑战复杂算子或调度内核，可以按能力边界循序渐进切入 [SGLang Issues](https://github.com/sgl-project/sglang/issues) 与主仓库 `docs/cookbook/`：

| 贡献梯度 | 典型任务 | 交付到什么程度即具备合并价值 |
|---|---|---|
| **L1 · 修复文档** | 修正拼写错误、失效链接或过期启动参数 | 对照 `docs/CONTRIBUTING.md` 本地检查渲染页面无误 |
| **L2 · 补充 Cookbook** | 为新模型或新硬件组合补写部署 recipe | 记录真实跑通的模型版本、GPU、SGLang 版本、完整命令与实测接口/性能验证 |
| **L3 · 最小复现与定位** | 针对社区疑难 Issue 缩小排查边界 | 提供可复现脚本、清晰日志或 Profiling Trace 定位到具体模块，即使暂未附修复代码也极有价值 |
| **L4 · 修复 Bug / 微优化** | 解决调度、缓存、路由或算子调用缺陷 | 说明根因、给出紧致 scope 的修改，并补充**修复前失败、修复后通过**的回归测试用例 |

---

## <span class="step-badge">06</span> 实战自检与思考题

完成本章后，建议结合实际 GPU 环境与源码完成以下 6 项检验练习（点击展开查看参考工程思路）：

{% details 练习 1–2：Cookbook 实操部署与单一变量对照实验 %}

1. **完整走通一份 Recipe**：在可用 GPU 上从 SGLang Cookbook 选择匹配的模型 recipe，完成服务启动、`/v1/chat/completions` 请求验证与 `sglang.benchmark.serving` 压测，完整记录 recipe 链接、GPU 型号、SGLang 版本、启动命令以及成功率、TTFT、TPOT 与输出吞吐。
2. **单一变量消融对比**：仅调整一个参数（如在 Hopper/Ada 架构上对比 BF16 与官方 FP8 权重，或开关 `--disable-radix-cache`），严格保持相同输入分布、并发数与 Warmup，测缓存时构造带共享长前缀的请求并重置缓存状态，重复多次用量化数据给出结论（“当前负载下无显著收益”同样是有效的工程结论）。

{% enddetails %}

{% details 练习 3–5：Profiling 假设推演、多 Stream 重叠与对照实验设计 %}

3. **TTFT 升高的假设拆解**：若压测显示 TTFT 显著升高，常见竞争假设包括：① 请求在调度队列中排队等待（查看 Scheduler 排队指标、CPU 调度轨道与并发度）；② Prefill 计算变慢（检查 Prefill 步长 Kernel 耗时、有效 `chunked-prefill-size` 及是否误退化到低效注意力后端）；③ RadixCache 前缀未命中导致重复 Prefill（核对前缀命中率日志与驱逐计数）；④ 通信/Host-Device 同步阻塞（检查 NCCL 轨道与 `cudaStreamSynchronize`）。
4. **单 Stream 空隙与局部加速陷阱**：单个 GPU Stream 出现空隙并不代表整张 GPU 空闲——需同时核对其他 Compute Stream 与 NCCL Stream 是否正处于重叠执行（Overlap）状态；局部算子耗时显著下降未必带来等比例端到端提升，既受 **Amdahl 定律**（该算子在关键路径总耗时中的占比 $f$）约束，也取决于它是否位于关键路径上或原本就被异步重叠掩盖。
5. **可信的前后对比方案**：固定硬件拓扑、驱动/CUDA/SGLang commit、模型权重、定长或同 seed 随机分布、并发度与 Warmup 次数；**仅在定位期短窗开启 Profiler，采集端到端吞吐与延迟数据时必须彻底关闭 Profiler**；性能侧多轮取均值与分位数（P50/P99），正确性侧除连通性检查外，涉及数值/算子/量化改动必须执行成对基准精度对比（如 GSM8K/MMLU 或输出 logit 误差校验）。

{% enddetails %}

{% details 练习 6–7：开源 PR 自查与异常场景应对 %}

6. **无对照基准是否有效？** 某项优化在更换更强 GPU 且缩短输入长度后吞吐翻倍，**完全不能证明代码改动有效**——更换硬件与缩短序列长度同时改变了算力上限与计算量，破坏了控制变量原则，必须退回原 GPU 与相同负载重测 `main` vs PR。
7. **外部 PR 的 CI 未启动如何处理？** 先确认本地 `pre-commit` 与相关 CPU/单卡测试已通过、PR 描述清晰完备，然后在 PR 评论区礼貌说明改动范围并请对应模块的维护者协助添加 `run-ci` 标签；待运行后仔细阅读失败日志定位原因，严禁盲目请求重跑。

{% enddetails %}

## 参考资料

- [SGLang Cookbook](https://docs.sglang.io/cookbook/intro) & [Qwen3 Recipe](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3)
- [SGLang Server Arguments](https://docs.sglang.io/docs/advanced_features/server_arguments) & [Bench Serving Guide](https://docs.sglang.io/docs/developer_guide/bench_serving)
- [SGLang Benchmark & Profiling Guide](https://docs.sglang.io/docs/developer_guide/benchmark_and_profiling)
- [SGLang PR #13587（BBuf）](https://github.com/sgl-project/sglang/pull/13587) & [合并 Commit `bfcf15a`](https://github.com/sgl-project/sglang/commit/bfcf15a129fd4e26ef8d4af140f30cbcf02a6696)
- [SGLang Contribution Guide](https://docs.sglang.io/docs/developer_guide/contribution_guide) & [文档贡献说明](https://github.com/sgl-project/sglang/blob/main/docs/CONTRIBUTING.md)
