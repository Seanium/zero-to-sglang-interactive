# Zero-to-SGLang 交互精学版

结合 [datawhalechina/zero-to-sglang](https://github.com/datawhalechina/zero-to-sglang) 教程与 [sgl-project/mini-sglang](https://github.com/sgl-project/mini-sglang) / SGLang 真实源码重构的 LLM 推理引擎交互学习站点，共 13 章，覆盖推理与 GPU 基础、从零手写 `mini-sglang`、生产级 SGLang 进阶特性与部署剖析。

## 在线阅读

https://seanium.github.io/zero-to-sglang-interactive/

## 主要内容

- **Part 0 & Part 1**：SGLang 快速部署、Transformer 推理 Roofline、GPU 硬件与核心数据结构、Benchmark 压测口径。
- **Part 2（对照 `mini-sglang` 源码）**：多进程架构与 ZMQ 通信、前向与 KV Cache 写核、HTTP 并发与 Continuous Batching / Overlap 调度、Paged KV Cache、RadixAttention 前缀树缓存、张量并行与投机解码。
- **Part 3 & Part 4（延伸生产级 SGLang）**：FlashInfer / FA3 / TRT-LLM 注意力后端与低精度量化、HiCache 分层缓存与 DP Attention / EP 横向扩展、Prefill/Decode 分离部署、Cookbook 部署与 Perfetto Trace 剖析。

## 本地构建

```bash
npm install
npm run build
```

## 参考项目

- [datawhalechina/zero-to-sglang](https://github.com/datawhalechina/zero-to-sglang)
- [sgl-project/mini-sglang](https://github.com/sgl-project/mini-sglang)
- [sgl-project/sglang](https://github.com/sgl-project/sglang)
