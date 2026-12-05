---
title: "从零到 SGLang（Zero-to-SGLang 交互精学版）"
---

![Zero-to-SGLang：从推理本质出发，手写 mini-sglang，直通生产级 SGLang 源码](assets/images/zero_to_sglang.png)

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">Part 1 · 推理基石与 Roofline</div>
    <p>建立 Transformer 自回归计算模型、Prefill/Decode 瓶颈分化、GPU SM/HBM 架构、KV Cache 显存账本与 TTFT/TPOT 压测体系。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">Part 2 · 手写 mini-sglang</div>
    <p>对照 <code>sgl-project/mini-sglang</code> 真实源码，从零组装多进程架构、KV Pool、连续批处理、Paged KV、RadixAttention、TP 与投机解码。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">Part 3 · 生产级 SGLang 优化</div>
    <p>深入真实 SGLang 引擎核心：FlashInfer/FA3/FlashMLA 后端、FP8/W4A16 量化、HiCache 分层缓存、DP Attention/EP/PP 与 PD 分离。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">Part 4 · 部署、Profiling 与开源</div>
    <p>掌握 Cookbook 生产级参数调优、PyTorch/Nsight Trace 瓶颈剖析方法，走通 SGLang 开源社区 PR 贡献全流程。</p>
  </div>
</div>

## <span class="step-badge">01</span> 课程定位与全栈推理路线图

大语言模型落地后，工程瓶颈已从训练阶段全面转向**推理成本与尾延迟**：在同一张 GPU 上，具备连续批处理、分页显存管理与前缀复用的推理引擎，吞吐量可达朴素自回归实现的数倍。现有学习资料普遍存在两极分化——要么停留在概念层不落地代码，要么直接丢给读者数万行生产级 C++/Python 源码无从切入。

本指南基于 **Datawhale × RadixArk（SGLang 团队）** 联合发起的 `zero-to-sglang` 课程，结合精简高性能参考实现 **`sgl-project/mini-sglang`** 与生产级 **`sgl-project/sglang`** 源码，按四阶段推进：

1. **先立计算模型（Part 1）**：无需 GPU，先定量搞清 Prefill 与 Decode 的算术强度差异、GPU 访存墙、KV Cache 显存增长规律与标准压测口径。
2. **再手搓引擎（Part 2）**：以 `mini-sglang` 为蓝本，每次只叠加一个核心系统机制，从单请求前向逐步演进到多卡张量并行与投机解码。
3. **直通生产前沿（Part 3）**：切换到真实 `SGLang` 生产代码，拆解注意力内核后端、低精度量化、三级分层缓存与多机集群并行/分离架构。
4. **落地工程闭环（Part 4）**：通过真实 Trace 剖析与合并 PR 案例，建立“先 Profile、再优化、带证据提交”的系统工程师工作流。

<div class="interactive-widget" data-widget="sgl-roadmap"></div>

### 全书章节与源码演进总览

| 阶段 | 章节入口 | 核心机制与对应源码重点 |
| :--- | :--- | :--- |
| **Part 1.1** | [LLM 架构与自回归推理本质](p1-llm-inference/) | Transformer 推理计算流、Prefill vs Decode、Compute-bound vs Memory-bound、Roofline 模型 |
| **Part 1.2** | [GPU 硬件、核心数据结构与 Benchmark](p1-gpu-ds-bench/) | SM/Warp/HBM 内存层级、KV Cache 生命周期与显存推导、TTFT / TPOT / ITL / Goodput 与尾延迟 |
| **Part 2.1** | [mini-sglang 总体架构与请求旅程](p2-architecture/) | API Server / Tokenizer / Scheduler / Detokenizer 多进程模型、ZMQ IPC 通信与端到端链路 |
| **Part 2.2** | [模型前向、采样生成与 KV Cache 优化](p2-forward-kv/) | `Qwen3` / `Llama` 前向层实现、`Sampler` 采样、KV Cache 从 $O(n^2)$ 到 $O(n)$ 复用 |
| **Part 2.3** | [HTTP 并发服务、Continuous Batching 与 Overlap 调度](p2-http-batching/) | FastAPI SSE 流式并发、Chunked Prefill、Continuous Batching 与 CPU/GPU Overlap 调度 |
| **Part 2.4** | [Paged KV Cache 与显存池页表管理](p2-paged-kv/) | 页表映射、零碎片显存池分配与 `minisgl/kvcache/mha_pool.py` 源码剖析 |
| **Part 2.5** | [RadixAttention 与前缀缓存（含源码）](p2-radix-attention/) | 基数树前缀匹配、节点分裂、引用计数锁、LRU 驱逐与 `minisgl/kvcache/radix_cache.py` |
| **Part 2.6** | [多进程张量并行（TP）与投机解码](p2-tp-speculative/) | 列切/行切线性层、PyNCCL AllReduce、Draft-Verify 接收准则与拒绝采样校正 |
| **Part 3.1** | [注意力后端（FlashInfer / FA3）与量化推理](p3-attn-quant/) | 分块在线 Softmax、SplitKV、FlashInfer Plan/Run、FA3 流水线、FP8 / W4A16 / AWQ 量化 |
| **Part 3.2** | [分层缓存（HiCache）与集群横向扩展](p3-hicache-scale/) | L1 GPU / L2 Host DRAM / L3 外部存储预取与异步写回、DP Attention、MoE EP、PP 与 Router |
| **Part 3.3** | [Prefill / Decode 分离部署（PD Disaggregation）](p3-pd-disagg/) | 消除长 Prefill 对 Decode 的尾延迟干扰、Bootstrap 交接与 Mooncake / NIXL KV 传输 |
| **Part 4** | [Cookbook 部署、Profiling 分析与开源贡献](p4-deploy-profile/) | 生产部署 Recipe 选型、Torch Profiler / Nsight Trace 实战拆解（含真实 PR 案例）与 PR 流程 |

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>知识前置要求</h4>
    <ul>
      <li><strong>Python 工程基础</strong>：熟悉类型注解、异步 I/O（<code>asyncio</code>）与多进程基本概念。</li>
      <li><strong>深度学习与数学</strong>：熟悉 PyTorch 编程，理解矩阵乘法、Softmax 与注意力计算流程。</li>
      <li><strong>CUDA（非必需）</strong>：无需预先精通 CUDA；Part 1 会从 GPU 硬件执行模型补齐所需知识，Part 3 再按需深入算子后端。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>硬件环境要求</h4>
    <ul>
      <li><strong>Part 1（零硬件门槛）</strong>：纯原理与定量推导，完全不需要 GPU。</li>
      <li><strong>Part 2–4（建议单卡起）</strong>：教学基准模型 <code>Qwen/Qwen3-0.6B</code> 权重约 1.5 GB，<strong>显存 ≥ 4 GB 的 NVIDIA GPU</strong> 即可完整跑通服务与源码调试。</li>
      <li><strong>无本地 N 卡方案</strong>：可在 AutoDL 等云算力平台按小时租用入门级 Linux NVIDIA GPU 实例。</li>
    </ul>
  </div>
</div>

---

## <span class="step-badge">02</span> 快速上手：部署你的第一个 SGLang 服务

在进入底层源码之前，先在本地或云端 GPU 上跑起生产版 **SGLang**，部署教学模型 **`Qwen/Qwen3-0.6B`**（Qwen3 系列最小模型，权重约 1.5 GB，4 GB 显存可跑），完成健康检查与 OpenAI 兼容 API 调用，建立对推理服务的直观基线。

### 2.1 环境检查与 Python 隔离环境

- **操作系统**：Linux 或 Windows **WSL2**（不支持 Windows 原生；课程实验以 NVIDIA CUDA 环境为准）。
- **显卡与驱动**：NVIDIA GPU（显存 ≥ 4 GB）。RTX 30/40/50 系可直接运行；RTX 20 系 / T4 等 Turing 架构旧卡需在启动时指定 `--attention-backend triton`。
- **驱动验证**：执行 `nvidia-smi`，确认能正常显示显卡信息且右上角 **`CUDA Version ≥ 12.x`**。SGLang 依赖自带 CUDA 运行时，**无需单独安装系统级 CUDA Toolkit**（但后续编译 `mini-sglang` JIT 算子时需要匹配版本的 CUDA Toolkit）。WSL2 环境下驱动仅需安装在 Windows 宿主侧。

```bash
# 1. 验证 NVIDIA 驱动与最高支持的 CUDA 版本
nvidia-smi

# 2. 创建独立 Python 环境（要求 Python >= 3.10，推荐 3.12）
conda create -n sglang python=3.12 -y
conda activate sglang

# 若无 conda，可使用标准库 venv
# python3 -m venv ~/sglang-env && source ~/sglang-env/bin/activate
```

### 2.2 按驱动 CUDA 版本安装 SGLang

SGLang 默认按 **CUDA 13** 构建，安装命令需严格对照 `nvidia-smi` 右上角显示的 `CUDA Version` 选择：

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>分支 A：CUDA Version ≥ 13.0（推荐）</h4>

```bash
pip install --upgrade pip
pip install uv
uv pip install --prerelease=allow sglang
```

  </div>
  <div markdown=1 class="compare-card">
    <h4>分支 B：CUDA Version 12.x</h4>

```bash
pip install --upgrade pip
pip install uv
uv pip install --prerelease=allow sglang
uv pip install --force-reinstall \
  torch==2.13.0 torchaudio==2.11.0 torchvision \
  --index-url https://download.pytorch.org/whl/cu129
uv pip install --force-reinstall sglang-kernel \
  --index-url https://docs.sglang.ai/whl/cu129/
uv pip install --force-reinstall sgl-deep-gemm \
  --index-url https://docs.sglang.ai/whl/cu129/ --no-deps
```

  </div>
</div>

> 上述分支 B 的后三条命令将 PyTorch 与底层算子包替换为 CUDA 12 构建；也可以将宿主机驱动升级至 `≥ 580` 后直接使用分支 A。安装完成后运行以下验证命令（如因版本迭代报错，请以 [SGLang 官方安装文档](https://docs.sglang.io/get_started/install.html) 为准）：

```bash
python3 -c "import sglang; print(sglang.__version__)"
```

### 2.3 模型下载加速与启动服务

模型权重托管于 Hugging Face，首次启动服务时自动拉取。国内网络环境下，请在**启动服务的同一个终端**中设置以下镜像环境变量（二选一）：

```bash
# 方案 1：使用 hf-mirror 镜像（可写入 ~/.bashrc 永久生效）
export HF_ENDPOINT=https://hf-mirror.com
# echo 'export HF_ENDPOINT=https://hf-mirror.com' >> ~/.bashrc

# 方案 2：改用 ModelScope 下载
# uv pip install modelscope
# export SGLANG_USE_MODELSCOPE=true
```

随后启动 SGLang 推理服务（保持该终端运行，新开终端发起请求；更多硬件的 Qwen3 生产参数见 [SGLang Qwen3 Cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3)）：

```bash
python3 -m sglang.launch_server \
  --model-path Qwen/Qwen3-0.6B \
  --host 0.0.0.0 \
  --port 30000
```

等待权重下载、显存 KV Pool 预分配与 CUDA Graph 捕获完成，日志打印出以下提示即代表服务就绪：

```text
The server is fired up and ready to roll!
```

### 2.4 健康检查与 OpenAI 兼容 API 调用

在新终端中先确认服务探活，再通过 `curl` 或 Python `openai` SDK（`uv pip install openai`）发起对话请求：

```bash
# 1. 服务存活检查（返回 HTTP 200 即健康）
curl http://localhost:30000/health

# 2. 发送首个 Chat Completions 请求
curl -s http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "用一句话介绍一下你自己。"}],
    "max_tokens": 512
  }'
```

```python
import openai

client = openai.Client(base_url="http://127.0.0.1:30000/v1", api_key="None")

response = client.chat.completions.create(
    model="Qwen/Qwen3-0.6B",
    messages=[{"role": "user", "content": "列举 3 个国家和它们的首都。"}],
    max_tokens=512,
)
print(response.choices[0].message.content)
```

<div markdown=1 class="intuition-box">
<p class="box-label">Qwen3 思考模式（Thinking Mode）配置细节</p>

`Qwen3-0.6B` 默认启用思考模式，输出开头会包含 `<think>...</think>` 推理链，属于模型预期行为而非异常。工程接入时有两种标准控制方式：
- **请求级关闭思考**：传入 `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`。
- **服务端结构化分离**：启动 `launch_server` 时追加 `--reasoning-parser qwen3`，SGLang 会自动把思维链解析剥离至响应体的 `message.reasoning_content` 字段，保持 `message.content` 仅含最终答案。
</div>

{% details 点击展开：首次部署排错清单与非 NVIDIA 平台说明 %}

| 故障现象 / 报错 | 根因定位 | 解决命令 / 处理方式 |
| :--- | :--- | :--- |
| **OOM（Out of Memory）** | 显存较小或同卡运行桌面进程，静态 KV 池预留比例过高 | 调低显存占比并缩短上下文：`python3 -m sglang.launch_server --model-path Qwen/Qwen3-0.6B --mem-fraction-static 0.6 --context-length 8192 --port 30000` |
| **RTX 20 系 / T4 等老卡启动报错** | 默认 Attention Backend 要求 Ampere（SM80）及以上架构 | 显式切换至 Triton 后端：`python3 -m sglang.launch_server --model-path Qwen/Qwen3-0.6B --attention-backend triton --port 30000` |
| **CUDA driver version is insufficient / no kernel image** | 宿主机驱动为 CUDA 12.x，但安装了默认 CUDA 13 依赖 | 执行 2.2 节分支 B 的三条 `uv pip install --force-reinstall` 命令覆盖 `torch`、`sglang-kernel` 与 `sgl-deep-gemm` |
| **权重下载长期卡住** | `HF_ENDPOINT` 或 `SGLANG_USE_MODELSCOPE` 未在启动 server 的当前终端生效 | 确认当前 shell 中 `echo $HF_ENDPOINT` 非空，或写入 `~/.bashrc` 后重开终端 |
| **`address already in use`** | 目标端口（默认 `30000`）已被其他进程占用 | 改用 `--port 30001` 启动，并同步修改客户端请求端口 |
| **WSL2 中找不到 `nvidia-smi`** | NVIDIA 驱动未安装于 Windows 宿主侧或 WSL 未重载 | 在 Windows 侧安装最新 NVIDIA 驱动，随后在 PowerShell 执行 `wsl --shutdown` 重启 WSL2 |

**关于非 NVIDIA 硬件**：SGLang 官方也提供 [AMD Instinct](https://docs.sglang.io/docs/hardware-platforms/amd_gpu)、[Intel Xeon CPU](https://docs.sglang.io/docs/hardware-platforms/cpu_server) 与 [Apple Silicon（实验性）](https://docs.sglang.io/docs/hardware-platforms/apple_metal) 后端支持，但本课程实验与内核剖析均以 Linux + NVIDIA CUDA 为基准，无 N 卡读者建议租用按小时计费的云端 GPU 实例。提问排错时，请提供**文本格式**的完整命令、完整报错栈、`nvidia-smi` 输出与 `sglang.__version__`。

{% enddetails %}

---

## <span class="step-badge">03</span> `mini-sglang` 源码全景与生产 SGLang 对照

直接阅读生产级 `sgl-project/sglang` 往往会淹没在海量模型适配、硬件兼容与边界条件分支中。本课程 Part 2 全程围绕 SGLang 官方开源的精简参考实现 **`sgl-project/mini-sglang`** 展开——核心引擎仅约 **5,000 行 Python**（含多后端内核与完整工具链共约 8,090 行全类型注解代码），却完整保留了生产引擎的全部关键抽象与优化路径：

- **Radix Cache**（`minisgl/kvcache/radix_cache.py`）：跨请求前缀 KV 复用与 LRU 驱逐。
- **Chunked Prefill**（`--max-prefill-length`）：长 Prompt 切块前向，削峰显存并抑制对 Decode 的长尾阻塞。
- **Overlap Scheduling**（默认开启，可用 `MINISGL_DISABLE_OVERLAP_SCHEDULING=1` 消融关闭）：CPU 调度与 GPU 计算双流重叠。
- **CUDA Graph**（`--cuda-graph-max-bs`）：捕获并重放 Decode 计算图，消除 Python 与 CUDA Kernel Launch 开销。
- **Tensor Parallelism**（`--tp-size` / `--tensor-parallel-size`）：基于 PyNCCL 的多卡张量并行。
- **多注意力后端**（`--attn fa,fi`）：支持 Prefill / Decode 分别指定 FlashAttention、FlashInfer 或 TRT-LLM FMHA。

### 3.1 `mini-sglang` 多进程数据流与核心抽象

运行 `python -m minisgl --model "Qwen/Qwen3-0.6B"` 时，入口 `minisgl/__main__.py` 调用 `minisgl/server/launch.py` 中的 `launch_server()`，通过 `spawn` 拉起四类解耦进程，控制面走 **ZeroMQ IPC**，数据面多卡通信走 **PyNCCL / NCCL**：

1. **API Server**（`minisgl/server/api_server.py`，默认端口 `1919`）：FastAPI 异步接入 `/v1/chat/completions`（或 `--shell-mode` 终端交互），将请求封装为消息投递给 Tokenizer。
2. **Tokenizer Worker**（`minisgl/tokenizer/tokenize.py`）：将文本 Prompt 编码为 `token_ids`，通过 ZMQ 发送至 Rank 0 Scheduler。
3. **Scheduler Worker（每张 GPU 一个进程）**（`minisgl/scheduler/scheduler.py`）：Rank 0 接收请求并广播给其余 TP Rank；各 Rank 查 RadixCache、分配物理页表、组装 `Batch` 并驱动本地 `Engine`（`minisgl/engine/engine.py`）执行前向与采样。
4. **Detokenizer Worker**（`minisgl/tokenizer/detokenize.py`）：接收 Rank 0 返回的新增 `token_id`，增量解码为文本片段流式返回 API Server。

贯穿全引擎的 4 个核心状态对象全部集中在仅 136 行的 `minisgl/core.py` 中：
- `SamplingParams`：封装 `temperature`、`top_k`、`top_p`、`max_tokens` 与 `is_greedy` 判定。
- `Req`：记录单请求的 CPU `input_ids`、页表行索引 `table_idx`、已缓存长度 `cached_len`、当前设备长度 `device_len` 与 `cache_handle`。
- `Batch`：承载单步调度出的 `reqs`、`phase`（`"prefill"` / `"decode"`）、拼装后的 `input_ids` / `positions` / `out_loc` 与 `attn_metadata`。
- `Context`：通过 `with ctx.forward_batch(batch):` 上下文管理器向所有模型层暴露当前 `page_table`、`kv_cache` 与 `attn_backend`。

### 3.2 `python/minisgl/` 仓库模块地图

| 目录 / 文件 | 核心类与职责 | 对应精学章节 |
| :--- | :--- | :--- |
| `minisgl/core.py` | `Req`、`Batch`、`Context`、`SamplingParams` 全局状态抽象 | [Part 2.1](p2-architecture/) / [Part 2.3](p2-http-batching/) |
| `minisgl/server/` | `args.py`（`ServerArgs`）、`launch.py`（进程编排）、`api_server.py`（FastAPI 入口） | [Part 2.1](p2-architecture/) / [Part 2.3](p2-http-batching/) |
| `minisgl/tokenizer/` | `tokenize.py`、`detokenize.py`、`server.py`（`tokenize_worker` 增量编解码） | [Part 2.1](p2-architecture/) |
| `minisgl/message/` | ZMQ 跨进程控制消息序列化定义（Frontend / Tokenizer / Backend） | [Part 2.1](p2-architecture/) |
| `minisgl/models/` | `qwen3.py`、`qwen3_moe.py`、`llama.py`、`qwen2.py`、`mistral.py`、`weight.py` 权重切分加载 | [Part 2.2](p2-forward-kv/) |
| `minisgl/layers/` | TP 感知基础算子：`linear.py`、`attention.py`、`embedding.py`、`norm.py`、`rotary.py` | [Part 2.2](p2-forward-kv/) / [Part 2.6](p2-tp-speculative/) |
| `minisgl/engine/` | `engine.py`（`Engine` 单卡执行器）、`graph.py`（CUDA Graph 捕获重放）、`sample.py` | [Part 2.2](p2-forward-kv/) / [Part 2.3](p2-http-batching/) |
| `minisgl/scheduler/` | `scheduler.py`、`prefill.py`、`decode.py`、`cache.py`、`table.py`、`io.py`（Overlap 调度） | [Part 2.3](p2-http-batching/) / [Part 2.4](p2-paged-kv/) |
| `minisgl/kvcache/` | `mha_pool.py`（分页显存池）、`naive_cache.py`、`radix_cache.py`（`RadixCacheManager`） | [Part 2.4](p2-paged-kv/) / [Part 2.5](p2-radix-attention/) |
| `minisgl/attention/` | `fa.py`（FlashAttention）、`fi.py`（FlashInfer）、`trtllm.py`（TRT-LLM FMHA） | [Part 3.1](p3-attn-quant/) |
| `minisgl/distributed/` & `moe/` | `DistributedInfo`、AllReduce/AllGather 封装、`moe/fused.py` 融合专家计算 | [Part 2.6](p2-tp-speculative/) / [Part 3.2](p3-hicache-scale/) |
| `minisgl/kernel/` | 基于 `tvm-ffi` JIT 编译的自定义 CUDA / Triton 算子（`store.py`、`radix.py`、`pynccl.py`） | [Part 2.5](p2-radix-attention/) / [Part 2.6](p2-tp-speculative/) |
| `minisgl/llm/` & `benchmark/` | 离线 Python `LLM` 接口与 `client.py` / `perf.py` 压测脚本 | [Part 1.2](p1-gpu-ds-bench/) / [Part 4](p4-deploy-profile/) |

### 3.3 `mini-sglang` 本地源码安装与双引擎定位对比

```bash
# 从源码可编辑安装 mini-sglang（Linux / WSL2，需匹配版本的 CUDA Toolkit 支持 JIT 编译）
git clone https://github.com/sgl-project/mini-sglang.git
cd mini-sglang && uv venv --python=3.12 && source .venv/bin/activate
uv pip install -e .

# 1. 启动 OpenAI 兼容服务（默认监听 127.0.0.1:1919；国内可加 --model-source modelscope）
python -m minisgl --model "Qwen/Qwen3-0.6B"

# 2. 启动终端交互模式（内置历史缓存，输入 /reset 清空上下文）
python -m minisgl --model "Qwen/Qwen3-0.6B" --shell-mode

# 3. 多卡 TP + 显式指定 Prefill/Decode 双注意力后端与 Cache 策略
python -m minisgl --model "Qwen/Qwen3-32B" --tp-size 4 --port 30000 --attn fa,fi --cache-type radix
```

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4><code>mini-sglang</code>（教学与研究内核）</h4>
    <ul>
      <li><strong>代码规模</strong>：~5k–8k 行纯 Python + 少量 TVM-FFI JIT CUDA 算子，单人 1–2 周可读透全链路。</li>
      <li><strong>核心覆盖</strong>：Paged KV、RadixCache、Chunked Prefill、Overlap Scheduling、CUDA Graph、TP、Dense &amp; Qwen3-MoE。</li>
      <li><strong>最佳用途</strong>：理解系统边界、做调度/缓存算法原型与消融实验（如关闭 Overlap 对比吞吐）。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4><code>SGLang</code>（生产级分布式推理引擎）</h4>
    <ul>
      <li><strong>工程扩展</strong>：在相同核心架构上叠加量化（FP8/FP4/AWQ/GPTQ）、投机解码（EAGLE/NextN）、结构化输出（XGrammar）与多模态。</li>
      <li><strong>大规模集群特性</strong>：HiCache 三级分层缓存、DP Attention、Expert Parallelism、PD 分离（Mooncake/NIXL）与 SGLang Router。</li>
      <li><strong>最佳用途</strong>：生产上线部署、真实 Trace 性能调优与社区开源贡献。</li>
    </ul>
  </div>
</div>

{% details 点击展开完整源码分析：mini-sglang 进程拉起编排（minisgl/server/launch.py） %}

`minisgl/server/launch.py` 清晰展示了推理引擎如何避免 CUDA 在 `fork` 下的上下文死锁，并通过 `ack_queue` 实现多进程确定性启动：

```python
# upstream-minisgl/python/minisgl/server/launch.py（精简核心路径）
def launch_server(run_shell: bool = False) -> None:
    server_args, run_shell = parse_args(sys.argv[1:], run_shell)

    def start_subprocess() -> None:
        mp.set_start_method("spawn", force=True)  # CUDA 进程必须使用 spawn 而非 fork
        world_size = server_args.tp_info.size
        ack_queue: mp.Queue[str] = mp.Queue()

        # 1. 为每个 TP Rank 启动独立 Scheduler 进程（内部持有对应 GPU 的 Engine）
        for i in range(world_size):
            new_args = replace(server_args, tp_info=DistributedInfo(i, world_size))
            mp.Process(
                target=_run_scheduler,
                args=(new_args, ack_queue),
                name=f"minisgl-TP{i}-scheduler",
            ).start()

        # 2. 启动 1 个 Detokenizer 与 num_tokenizers 个 Tokenizer 进程
        #    当 num_tokenizer == 0（默认）时，Tokenizer 与 Detokenizer 共享同一进程
        ...

        # 3. 阻塞等待所有子进程就绪确认：
        #    1 (Primary Scheduler sync_all_ranks 后发 ack) + num_tokenizers + 1 (Detokenizer)
        for _ in range(num_tokenizers + 2):
            logger.info(ack_queue.get())

    # 4. 在主进程启动 FastAPI（或 Shell 客户端），内部回调 start_subprocess()
    run_api_server(server_args, start_subprocess, run_shell=run_shell)
```

注意 `_run_scheduler()` 中的关键顺序：先在 `with torch.inference_mode():` 下实例化 `Scheduler(args)` 并调用 `scheduler.sync_all_ranks()` 确保所有 TP 卡完成权重加载、KV Pool 分配与 CUDA Graph 捕获，再由 `args.tp_info.is_primary()` 向 `ack_queue` 发送 `"Scheduler is ready"`，最后进入 `scheduler.run_forever()` 主循环。

{% enddetails %}

---

## <span class="step-badge">04</span> 编码伦理与开源工程规范

在正式写下第一行引擎代码之前，需要明确系统工程社区的协作底线。AI 编程工具已成为工程师的常规生产力，社区并不反对借助 AI 编写代码；真正破坏开源协作可持续性的，是**将代码审查成本与正确性验证责任单方面转嫁给 Reviewer**。

以前手写 500 行系统代码需要半天，如今 AI 生成只需 30 秒，但 Reviewer 逐行审查逻辑边界、内存安全与并发竞态的时间成本一秒未减。维护高质量开源项目必须守住三条硬规范：

### 4.1 对自己的代码负责：提交 PR 前的四问自查

无论代码来自独立编写、资料参考还是 AI 辅助，只要以你的名义提交 PR，你就必须对每一行改动承担完整工程责任。点击 Submit 之前，先逐条回答以下四个问题——**任意一条答不上来，先不要提交**：

1. **动机清晰**：这个 PR 解决的具体问题是什么？是否存在明确的 Motivation？
2. **结果可验证**：这个 PR 带来了什么可量化成果？他人通过什么命令可以稳定复现？
3. **边界可控**：改动覆盖了哪些模块与组件？完整的函数调用链路是什么？对核心路径的侵入性有多大？
4. **完全理解**：任抽改动中的一个函数或分支，能否立刻说清楚删掉它会引发什么具体故障？

保持 PR 粒度小而聚焦，既能确保作者完全掌控逻辑，也能将 Reviewer 的审查与沟通成本压到最低。

### 4.2 沟通说人话：拒绝 AI Slop

在 Issue、PR 描述、Code Review 回复和技术讨论中，务必用自己的语言直述事实与数据，**不要把大模型生成的冗长客套段直接粘贴出去**。两百字中仅有十余字有效信息的“AI 包装回复”不仅浪费他人时间，更会立刻触发维护者的信任警报——如果连回复都是 AI 代笔，Reviewer 有充分理由怀疑 PR 代码本人同样未曾读懂。

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>反例：典型的 AI Slop（低信息密度、低可信度）</h4>
    <p><em>“感谢您的 review！您提出的观点非常有价值。关于是否启用 CUDA Graph 的问题，我进行了深入的分析。1. 性能方面：CUDA Graph 可以有效减少 kernel launch 的 CPU 开销，对小 batch 场景有显著收益…… 2. 显存方面：需要考虑 graph capture 带来的额外显存占用…… 综上所述，我认为当前的实现是一个合理的权衡。期待您的进一步指导……”</em></p>
  </div>
  <div markdown=1 class="compare-card">
    <h4>正例：工程师有效沟通（直给结论与实测数据）</h4>
    <p><em>“试了。开 CUDA Graph 后 <code>batch=n</code> 的 decode step 从 <code>xx ms</code> 降到 <code>yy ms</code>，以下是优化前后的 profile 对比图。graph capture 额外占用的显存为 <code>zz MB</code>。”</em></p>
  </div>
</div>

### 4.3 Profile 永远是性能优化的第一步

任何性能优化工作必须遵循严格闭环：**Profile 采样 → 定位热点瓶颈 → 实施改动 → 再次 Profile → 量化对比**，严禁“先写一个自以为快的优化，再反过来找理由合入”的射箭画靶行为。

根据 Amdahl 定律，如果待改动代码在真实推理负载中仅占 3% 耗时，即使将其优化至 0 耗时，端到端加速上限也只有 3%。动手写代码前先花一小时测清目标片段的真实耗时占比，往往能省下两周无效返工。

所有性能类 PR 必须附带**三项硬核证据**：

1. **PR 前后量化对比数据**：明确硬件型号、模型配置、Batch 大小与关键指标变化（TTFT / TPOT / 吞吐）。
2. **完整可复现命令**：包括服务端启动参数、压测脚本与数据集配置，确保他人可一键复现。
3. **Profile 时间线证据**：Reviewer 想看的不仅是“快了 12%”，而是“**为什么快了**”——附上 Profiler 时间线截图或 Trace 摘要，证实改动确实消除了 Motivation 中指出的瓶颈。

### 4.4 避坑清单与开源协作精神

<div markdown=1 class="intuition-box">
<p class="box-label">自查：5 类不受欢迎的 PR vs 优秀的首个 PR</p>

**5 类常见坏 PR 坑**：
1. AI 生成、作者本人未通读的千行大 PR，被追问细节一问三不知。
2. 性能 PR 不附任何基准数据、复现命令与 Profile 证据。
3. 未经架构讨论即大面积重构核心模块，代码侵入性极高。
4. 擅自做出未达成共识的设计决策：引入新第三方依赖、新增抽象层、修改全局默认参数。
5. 缺乏清晰动机，同时批量开启多个刷贡献数量的 Spam PR。

**优秀首个 PR 的标准**：**小、完整、精准解决一个已存在的 Issue、附带可复现验证结果**。推荐路径是**先读代码理解系统 → 发现真实问题并提交高质量 Issue → 与维护者对齐方案后再提 PR**。
</div>

本课程涉及的每一个基础设施——PyTorch、FlashAttention、FlashInfer、SGLang、开源模型权重乃至本教材本身——都源于开源社区的无偿共享。开源协作的本质是**“我为人人，人人为我”**：受益于前人铺好的基建，也把自己在搭建环境、调试 `mini-sglang` 或压测中踩过的坑沉淀回社区。工程贡献绝不仅限于编写 CUDA Kernel，**修正文档谬误、复现 Benchmark、精准定位 Issue 与沉淀排错记录**，与核心代码贡献同等重要。

<p markdown=1 class="takeaway"><strong>工程法则：</strong>尊重他人的时间，尊重技术事实，对自己的每一行代码负责。带着这三条准则，现在进入 <a href="p1-llm-inference/">Part 1.1：LLM 架构与自回归推理本质</a>，从第一性原理拆解大语言模型推理的计算与访存瓶颈。</p>
