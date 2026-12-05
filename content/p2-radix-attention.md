---
title: "RadixAttention 与前缀缓存（含源码）"
---

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-kicker">01 · 跨请求复用原理</div>
    <div class="guide-card-title">因果注意力与前缀所有权</div>
    <p>将 KV Cache 的生命周期从单个请求解耦，归属到可共享的逻辑前缀；剖析为何因果掩码与 RoPE 决定了只能复用完全一致的前缀。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-kicker">02 · 核心数据结构</div>
    <div class="guide-card-title">路径压缩 Radix Tree 与原地分裂</div>
    <p>以连续 token 段作为边标签压缩路径，结合 C++ <code>fast_compare_key</code> 实现高效最长前缀匹配与零显存拷贝的 <code>split_at</code>。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-kicker">03 · 缓存全生命周期</div>
    <div class="guide-card-title">Lock 引用计数与 LRU 叶子驱逐</div>
    <p>打通 <code>match → lock → allocate → insert → unlock → evict/free</code> 完整源码链路，防止并发竞争态泄漏与活跃页误删。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-kicker">04 · 生产级架构选型</div>
    <div class="guide-card-title">Radix Tree vs vLLM Block Hashing</div>
    <p>从匹配粒度、拓扑感知调度、元数据开销与分层缓存扩展性等维度，系统对比 SGLang RadixAttention 与 vLLM APC 的工程权衡。</p>
  </div>
</div>

上一章通过 Paged KV Cache 解决了单个请求内部的显存连续分配与碎片问题。然而在真实的在线推理服务中，显存与算力浪费的另一大来源发生在**跨请求维度**：如果不同请求共享大量相同的上下文前缀，能否直接复用已经算好的 KV Cache，跳过冗余 Prefill？

**RadixAttention** 给出了系统级答案：它不修改 Attention 的数学计算公式，而是通过一棵**路径压缩基数树（Radix Tree）**将逻辑 token 序列映射到 GPU 上的 KV Cache 物理槽位，并与引用计数保护、LRU 叶子淘汰以及前缀感知调度器协同，实现自动化的跨请求 KV 复用。

---

## <span class="step-badge">01</span> 为什么需要前缀缓存：业务动机与因果注意力约束

### 1.1 传统请求绑定式 KV Cache 的瓶颈

在基础的推理引擎实现中，KV Cache 的生命周期与单个请求严格绑定：请求进入时分配物理页，请求结束时立即全部释放。这种设计在单请求自回归 Decode 阶段消除了历史 token 的重复投影，却在**跨请求场景**下引发严重的冗余计算。

在生产级 LLM 服务中，前缀高度重合属于常态而非特例：

| 典型业务场景 | 共享前缀特征 | 复用带来的直接收益 |
|---|---|---|
| **System Prompt 与 Agent 工具定义** | 成百上千并发请求以相同的系统指令、安全护栏、JSON Function Schema（常达 2K–16K tokens）开头 | 所有并发请求仅需计算一次系统前缀，大幅削减 TTFT 与 Prefill 算力消耗 |
| **多轮对话（Multi-turn Chat）** | 第 $t$ 轮请求的输入完整包含第 $1 \dots t-1$ 轮的对话历史，仅尾部新增本轮用户问题 | 历史轮次 KV 直接命中，每轮仅需对新增 prompt 增量 Prefill |
| **Few-shot / In-Context Learning** | 批量分类、抽取、代码评测任务共用相同的示例集前缀，仅末尾待测样本不同 | 示例集只需 Prefill 一次，批量请求共享同一份显存副本 |
| **Tree-of-Thought / 并行采样与推理分支** | 同一问题展开多条推理路径（如 Best-of-N、Beam Search、MCTS、多 Agent 协作） | 公共思考前缀在树上自动共享，分叉后的独立分支各自增量扩展 |

**Prefix Cache（前缀缓存）**的核心思想是**转移 KV Cache 的所有权**：KV 物理块不再从属于某个短暂的请求对象，而是归属到逻辑 token 前缀本身。请求结束后，其 KV 数据继续驻留在共享显存池中，直至显存紧张时由淘汰策略按需回收。

### 1.2 为什么只能复用前缀，而不能复用任意片段？

一个自然的工程追问是：如果两个请求共享相同的中间段落或后缀，为什么不能直接复用那一段的 KV Cache？答案根植于 Decoder-only Transformer 的**因果单向自注意力（Causal Self-Attention）**与位置编码机制。

<div markdown=1 class="formula-card">
<p class="box-label">因果依赖与位置耦合推导</p>

对于第 $l$ 层、序列位置 $i$ 的隐藏状态 $h_i^{(l)}$，因果掩码严格限制它只能聚合位置 $0 \dots i$ 的历史信息：

$$
h_i^{(l)} = \mathrm{Attention}\!\left(q_i^{(l)},\, K_{0:i}^{(l)},\, V_{0:i}^{(l)}\right) = \sum_{j=0}^{i} \mathrm{softmax}_j\!\left(\frac{\left\langle \mathrm{RoPE}\!\left(q_i^{(l)}, i\right),\, \mathrm{RoPE}\!\left(k_j^{(l)}, j\right) \right\rangle}{\sqrt{d_k}}\right) v_j^{(l)}
$$

经过 FFN 与残差连接后，下一层的 Key/Value 由当前层隐藏状态线性投影得到：

$$
k_i^{(l+1)} = W_K^{(l+1)} h_i^{(l)}, \qquad v_i^{(l+1)} = W_V^{(l+1)} h_i^{(l)}
$$

由此可得出两条不可绕过的数学约束：

1. **隐式左侧上下文耦合**：从第 $1$ 层注意力起，$h_i^{(1)}$ 已经融合了 $[0, i]$ 全部左侧 token 的语义；经逐层传播后，位置 $i$ 在任意深层的 $k_i^{(l)}, v_i^{(l)}$ 都是整个前缀序列 $x_{0:i}$ 的确定性函数。只要前序任意位置 $j < i$ 出现 $x_j \neq x'_j$，后续所有位置 $i \ge j$ 的隐藏状态与 KV 都会产生数值偏移。
2. **显式绝对位置绑定**：引入 RoPE 等旋转位置编码后，$k_i^{(l)}$ 还显式乘上了与绝对索引 $i$ 绑定的旋转矩阵 $R_{\Theta, i}$。即使某段子串内容完全相同，若起始位置偏移，其 KV 依然无法直接复用。

</div>

以两个具体请求为例：
- 请求 A：`["天气", "很", "好"]`
- 请求 B：`["心情", "很", "好"]`

尽管两者具有完全相同的后缀 `["很", "好"]` 且下标位置一致，但“很”在请求 A 中的左侧上下文是“天气”，在请求 B 中是“心情”。经过第一层 Attention 融合后，两者在位置 1 和位置 2 的隐状态已截然不同，后续所有 Transformer 层的 KV Cache 均不可跨请求直接复用。

此外，在推理的两个阶段中，因果掩码与前缀匹配的分工也截然不同：
- **Prefill 阶段**：对整段输入 prompt 并行计算，必须施加下三角因果掩码；**跨请求前缀匹配仅发生在进入 Prefill 前**，用于直接跳过已命中前缀的计算。
- **Decode 阶段**：每次只前向计算 1 个新生成的 token，因果性由“先读历史 KV、再写当前 KV”的时序天然保证；Decode 阶段不再查树匹配，只持续复用既有前缀并向自身页表追加新槽位。

<div markdown=1 class="intuition-box">
<p class="box-label">核心架构澄清：RadixAttention 并没有改动 Attention 算子</p>

“RadixAttention” 这一命名容易让人误以为它发明了新的注意力数学公式。实际上，**底层矩阵乘与 Attention Kernel 计算流程完全不变**。RadixAttention 的真实定位是**位于调度器与 KV 显存池之间的缓存组织与调度层**，由三大组件协作构成：
1. **KV Cache Pool**（GPU 显存）：以分页布局保存真实的各层 K/V 浮点张量。
2. **Radix Tree**（CPU 索引元数据）：维护逻辑 `token_ids` 序列到物理槽位 `indices` 的前缀树映射，支持匹配、插入、分裂与淘汰。
3. **Cache-Aware Scheduler**（调度策略）：结合前缀匹配结果编排请求执行顺序，最大化共享前缀的驻留命中率。

</div>

---

## <span class="step-badge">02</span> 核心数据结构：路径压缩 Radix Tree 与节点分裂

### 2.1 为什么选择路径压缩 Radix Tree 而非普通 Trie？

Prefix Cache 要求索引结构同时满足四项工程指标：
1. **快速最长前缀匹配**：给定新请求的 `input_ids`，迅速定位共享的最长公共前缀及其物理槽位。
2. **高效动态插入与原地分裂**：当新序列仅匹配某条压缩边的局部前缀时，能原地拆分节点，最小化树结构变更。
3. **前缀共享、后缀独立**：公共前缀指向同一份物理 KV，分叉后的不同后缀独立分配槽位、互不干扰。
4. **低元数据开销**：LLM Prompt 动辄数千至数万 token，必须避免为无分叉的长路径创建海量对象。

| 数据结构 | 单条边语义 | 长无分叉路径表示 | 在 LLM 前缀缓存中的工程代价 |
|---|---|---|---|
| 普通树 / 自定义树 | 无前缀组织约束 | 依赖手工规则 | 无法保证高效最长前缀检索 |
| 逐 token Trie | 单个 token ID | 每 1 个 token 创建 1 个节点 | 10K 长 prompt 产生 10K Python 对象与海量字典跳转，内存与 CPU 遍历开销极高 |
| **Radix Tree（压缩前缀树）** | **一段连续 token 序列** | **整段压缩为单节点 / 单条边** | 节点数与请求分叉次数成正比而非 token 总数；仅在分歧处触发原地 `split_at` |

### 2.2 `RadixTreeNode` 数据结构与 `mini-sglang` 真实定义

在 `mini-sglang`（`python/minisgl/kvcache/radix_cache.py`）中，每个 `RadixTreeNode` 存储一段连续的逻辑 token ID 序列 `_key` 及与其一一对应的物理缓存槽位索引 `_value`，同时维护树拓扑、引用计数与 LRU 时间戳。

![图 1. RadixTreeNode 核心数据结构与父子映射示意图](assets/images/part2/8-1-RadixTreeNode结构示意图.png)

对照 `radix_cache.py` 的核心字段定义：

```python
# python/minisgl/kvcache/radix_cache.py
class RadixTreeNode:
    counter: int = 0

    def __init__(self, key_fn: KEY_FN, tic: int | None = None) -> None:
        self.key_fn = key_fn                      # 从 key tensor 提取子节点字典索引键
        self.children: Dict[Any, RadixTreeNode] = {}
        self._parent: RadixTreeNode | None = None
        self.ref_count: int = 0                   # 活跃请求引用计数（>0 时禁止淘汰）
        self.uuid = RadixTreeNode.counter         # 全局单调递增节点标识
        RadixTreeNode.counter += 1
        self.timestamp = tic or time.monotonic_ns()  # 纳秒级单调访问时间戳（用于 LRU 最小堆）

        # 延迟赋值：由 set_key_value 在节点挂载或 split_at 时填充
        self._key: torch.Tensor                   # 1D CPU int Tensor：本段逻辑 token IDs
        self._value: torch.Tensor                 # 1D GPU int32 Tensor：对应物理槽位 indices
        self._length: int                         # 等于 len(_key) == len(_value)
```

设计上的四个关键细节：
- **严格一一对应**：`set_key_value` 强制断言 `len(key) == len(value)`，确保本段内每个逻辑 token ID 精确对应 KV Cache Pool 中的一个物理槽位索引。
- **路径拼接语义**：树中任一节点所代表的完整前缀序列，是从根节点到该节点沿途所有 `_key` 的顺次拼接；对应的完整物理槽位序列，则是同一路径上所有 `_value` 的拼接。
- **空根哨兵与永久保护**：`root_node` 不存储实际 `_key`/`_value`，初始化时固定设置 `self.root_node.ref_count = 1`，使其在任何驱逐循环中都天然免疫淘汰。
- **页粒度路由键 `key_fn`**：当 `page_size == 1` 时，`children` 字典直接以首 token 标量 `x[0].item()` 为键；当 `page_size > 1` 时，以首个完整页的 token 元组 `tuple(x[:page_size].tolist())` 为键，从路由入口即保证整页匹配。

`RadixTreeNode` 的核心管理方法一览：

| 方法 / 属性 | 工程职责 |
|---|---|
| `set_key_value(key, value)` | 校验等长并绑定节点的逻辑 token 段 `_key`、物理槽位 `_value` 及 `_length` |
| `set_parent(parent)` | 挂载父节点指针，并以 `self.key_fn(self._key)` 将自身注册到 `parent.children` |
| `is_root()` / `is_leaf()` | 分别判断 `_parent is None` 与 `len(children) == 0`，是回溯与叶子淘汰的边界条件 |
| `get_match_len(input_ids)` | 调用 C++ `fast_compare_key(self._key, input_ids)` 扫描最长公共前缀长度 |
| `split_at(pos)` | 在分歧位置 `0 < pos < self.length` 原地拆出前缀父节点，**继承 `ref_count` 且零 KV 拷贝** |
| `__lt__(other)` | 按 `self.timestamp < other.timestamp` 比较，直接支持 `heapq` 构建 LRU 最小堆 |

### 2.3 C++ 加速的最长公共前缀比对（`kernel/radix.py`）

在 Python 调度循环中，如果逐 token 遍历比较两个长度上万的 `torch.Tensor`，解释器循环开销会显著拉长调度延迟。为此，`mini-sglang` 将前缀比对下沉至 C++ AOT 扩展模块（`python/minisgl/kernel/radix.py` 与 `kernel/csrc/src/radix.cpp`）：

- **Python 封装层**（`kernel/radix.py`）：通过 `@functools.cache` 懒加载 `load_aot("radix", cpp_files=["radix.cpp"])`，暴露 `fast_compare_key(x, y) -> int`。
- **C++ 实现层**（`radix.cpp`）：通过 `TVM_FFI_DLL_EXPORT_TYPED_FUNC` 导出原生函数；校验输入为 1D 连续 CPU `int32`/`int64` 张量后，直接取出裸指针调用标准库 `std::mismatch(a_ptr, a_ptr + common_len, b_ptr)` 返回首个不相等元素的偏移量。

这种设计使得数千 token 的边内前缀比对可在微秒级完成，同时将比较操作完全留在 CPU 侧，避免触发 GPU 同步。

### 2.4 完整推导：插入、最长前缀匹配与原地分裂（A → B → C）

假设 `page_size = 1`（每个 token 对应 1 个物理槽位），观察三条请求依次到达时 Radix Tree 的拓扑演化：

- **请求 A**：“你好，世界！” $\to$ `[101, 11, 12, 21, 22]`
- **请求 B**：“你好，川西~” $\to$ `[101, 11, 12, 31, 32]`
- **请求 C**：“你怎么样？” $\to$ `[101, 11, 99]`

**阶段 1：请求 A 初始构建**
树初始为空，请求 A 的 Prefill 计算完成后，KV 写入物理槽位 `[p0, p1, p2, p3, p4]`，整段压缩为根节点下的单个节点：

![图 2. 请求 A 到达后的 Radix Tree 初始单节点构建](assets/images/part2/8-2-Radix Tree 初始构建.png)

**阶段 2：请求 B 触发首次分裂（`split_at(3)`）**
请求 B 进入首节点，经 `fast_compare_key` 比对得到 `match_len = 3`（命中 `[101, 11, 12]`）。由于 $0 < 3 < 5$（停在节点中部），系统原地调用 `split_at(3)`：
1. 新建公共前缀节点 `new_node`，接管 `_key[:3] = [101, 11, 12]` 与 `_value[:3] = [p0, p1, p2]`，挂回原父节点（Root）并**继承原节点的 `ref_count`**。
2. 原节点原地收缩为后缀 `[21, 22] → [p3, p4]`，改挂到 `new_node` 下。
3. 请求 B 只需为未命中后缀 `[31, 32]` 分配新槽位 `[p5, p6]`，Prefill 完成后作为 `new_node` 的另一子节点挂入。

![图 3. 请求 B 触发分歧位置处的 Radix Tree 节点原地分裂](assets/images/part2/8-3-Radix Tree节点分裂.png)

**阶段 3：请求 C 触发多级分支（`split_at(2)`）**
请求 C `[101, 11, 99]` 进入首节点 `[101, 11, 12]` 后仅匹配前 2 个 token（`[101, 11]`），再次触发 `split_at(2)`。原 `[101, 11, 12]` 被拆分为父节点 `[101, 11]` 与子节点 `[12]`，而 `[12]` 下方仍完整保留原有的两个分支 `[21, 22]` 与 `[31, 32]`；请求 C 的未命中后缀 `[99]` 分配新槽位 `[p7]` 并挂到 `[101, 11]` 之下：

![图 4. 请求 C 触发二级分裂后的多级分支结构](assets/images/part2/8-4-Radix Tree多级分支.png)

<p markdown=1 class="takeaway"><strong>工程法则：</strong>节点分裂是纯 CPU 元数据指针重组操作。整个 <code>split_at(pos)</code> 过程只对 <code>_key</code> 和 <code>_value</code> 做张量切片视图与父子引用改写，GPU 上 <code>[p0, p1, p2]</code> 对应的真实 KV Tensor <strong>零拷贝、零搬移</strong>。</p>

通过下方交互演示，可以直观切换观察共享前缀命中、原地节点分裂（Split）以及显存满时的引用计数保护与 LRU 叶子驱逐过程：

<div class="interactive-widget" data-widget="sgl-radix-tree"></div>

---

## <span class="step-badge">03</span> 核心算法与源码机制：匹配、插入、加锁与 LRU 驱逐

### 3.1 边界划分：索引层（Radix Tree）与物理池（MHAKVCache）

阅读源码时最关键的一条主线，是严格区分**逻辑映射索引**与**物理 KV 显存池**：

| 核心组件 | 源码位置 | 所在设备 | 存储内容与职责 |
|---|---|---|---|
| **RadixPrefixCache** | `kvcache/radix_cache.py` | 元数据在 CPU，`_value` 索引在 GPU | 仅维护 `token_ids → physical_slot_indices` 的前缀映射、引用计数与 LRU 时间戳，**不存任何浮点 KV 数据** |
| **MHAKVCache** | `kvcache/mha_pool.py` | GPU HBM | 预分配形状为 `(2, num_layers, num_pages, page_size, local_kv_heads, head_dim)` 的连续显存池，由 `store.cu` 按 `out_loc` 写入真实 K/V |

当缓存命中时，调度器从 `RadixCacheHandle` 读取已有的物理槽位 `indices` 填入请求页表，Attention Kernel 直接按这些地址读取 `MHAKVCache` 中的历史 KV；只有未命中后缀才会分配新槽位并执行 `store_kv`。

### 3.2 四大核心原语剖析（`RadixPrefixCache`）

#### ① `match_prefix` 与 `_tree_walk`：页对齐下行与时间戳刷新
`match_prefix(input_ids)` 直接委托给 `_tree_walk(input_ids)` 完成自顶向下遍历：
1. 从 `root_node` 出发，用 `self.key_fn(input_ids[prefix_len:])` 在 `node.children` 中 $O(1)$ 查找匹配子节点；若无匹配则终止返回 `(node, prefix_len)`。
2. 进入子节点后，调用 `node.get_match_len(input_ids[prefix_len:])`（底层 C++ `fast_compare_key`），并执行 `match_len = align_down(match_len, self.page_size)` **向下对齐到整页边界**——避免跨请求共享半页造成物理页回收冲突。
3. 若 `match_len != node.length`（停在节点中部），立即调用 `node = node.split_at(match_len)` 拆分节点、更新 `node.timestamp = tic` 并返回。
4. 若整节点完全命中，更新 `node.timestamp = tic` 并继续向下循环。

匹配结束后返回 `MatchResult(RadixCacheHandle(prefix_len, node))`。当需要将命中槽位写入请求页表时，调用 `handle.get_matched_indices()`：从 `handle.node` 沿 `parent` 指针一路回溯到 `root_node` 收集各段 `node.value`，反转列表后执行一次 `torch.cat` 还原出按序列正序排列的物理索引。

#### ② `insert_prefix`：增量入树与竞争态探测
Prefill 或整个请求完成后，调度器调用 `insert_prefix(input_ids, indices)` 将新算出的 KV 登记到共享树中：
1. 先按 `insert_len = align_down(len(input_ids), self.page_size)` 截断不足一页的尾部，确保树中所有节点长度恒为 `page_size` 的整数倍。
2. 调用 `_tree_walk(input_ids[:insert_len])` 找到当前树中已覆盖的最长前缀 `(node, prefix_len)`。
3. 若 `prefix_len < insert_len`，仅针对未入树后缀创建新叶节点，写入 `input_ids[prefix_len:]` 与 `indices[prefix_len:].clone()`（`.clone()` 解除对请求临时页表切片的内存别名依赖），挂到 `node` 下并累加 `self.evictable_size += new_node.length`。
4. 返回 `InsertResult(prefix_len, RadixCacheHandle(insert_len, node))`。注意返回值中的 `prefix_len` 至关重要——如果它大于请求入批时的 `old_handle.cached_len`，说明在并发执行期间**已有其他请求抢先将 `[old_handle.cached_len, prefix_len)` 写入了树中**，调用方必须立刻释放本请求为该段多分配的物理页，避免显存泄漏。

#### ③ `lock_handle`：沿路径向上更新引用计数与双容量计数器
`match_prefix` 只是只读查询，“匹配到”并不意味着“安全持有”。请求正式入批前，必须调用 `lock_handle(handle, unlock=False)` 将命中路径锁定：
- **加锁（`unlock=False`）**：从 `handle.node` 沿 `parent` 向上直至 `root_node`（不含根），对每个节点检查：若当前 `node.ref_count == 0`，说明该节点正从“可淘汰”转为“受保护”，于是执行 `evictable_size -= node.length`、`protected_size += node.length`；随后 `node.ref_count += 1`。
- **解锁（`unlock=True`）**：沿同一路径向上递减 `node.ref_count -= 1`；仅当 `ref_count` 恰好降回 `0`（已无任何活跃请求引用）时，将其长度迁回 `evictable_size` 并从 `protected_size` 扣除。

注意：**解锁后 `ref_count` 归零的节点仍保留在树中，物理槽位不会立即清空**。正是这种“延迟回收”策略，使后续请求得以持续命中历史热前缀。

#### ④ `evict`：基于最小堆的 LRU 叶子逐层淘汰

<div markdown=1 class="intuition-box">
<p class="box-label">核心不变式：为什么驱逐只能从 <code>ref_count == 0</code> 的叶子节点开始？</p>

1. **前缀完整性约束**：树中任一内部节点都是其整个子树所有路径的公共前缀。如果直接淘汰内部节点，所有子孙节点对应的 KV 将瞬间失去前序上下文，变成不可用的“悬空后缀”。
2. **活跃安全性约束**：若某节点 `ref_count > 0`，说明至少有一条正在运行（Prefill 或 Decode）的请求正在读取其物理槽位；并且因为加锁是沿路径向根逐级进行的，任意受保护节点的祖先必然也满足 `ref_count > 0`。

因此，安全淘汰的唯一合法候选集合就是满足 **`node.is_leaf() and node.ref_count == 0`** 的叶节点。

</div>

`RadixPrefixCache.evict(size)` 的具体执行步骤如下：
1. 若 `size == 0` 直接返回空张量；否则校验 `size <= self.evictable_size`。
2. 调用 `_collect_leave_nodes_for_evict()` 深度优先遍历整棵树，收集所有 `is_leaf() and ref_count == 0` 的叶节点。
3. 执行 `heapq.heapify(leave_nodes)`，借助 `RadixTreeNode.__lt__` 按 `timestamp` 构建最小堆（堆顶即为最久未访问的 LRU 叶子）。
4. 循环弹出堆顶 `node = heapq.heappop(leave_nodes)`，累加 `evicted_size += node.length`、收集 `node.value`、扣减 `evictable_size`，并从父节点字典删除 `del parent.children[self.key_fn(node._key)]`。
5. **级联向上晋升**：若摘除该子节点后，其父节点变成新的叶子且无引用（`parent.is_leaf() and parent.ref_count == 0`），则立即 `heapq.heappush(leave_nodes, parent)` 使其有资格在同一轮继续被淘汰（由于 `root_node.ref_count == 1`，级联永远安全止步于根之前）。
6. 当 `evicted_size >= size` 时退出循环，返回 `torch.cat(evicted_indices)`。

> **mini-sglang 与完整 SGLang 的分工差异**：在 `mini-sglang` 中，`RadixPrefixCache.evict` 只负责按 LRU 策略摘除树节点并返回被淘汰的物理索引张量，实际将页放回 `free_slots` 由上层 `CacheManager._allocate` 完成；而在完整 SGLang 中，`evict` 直接与 `token_to_kv_pool_allocator` 联动释放物理页。

{% details 点击展开：radix_cache.py 与 kernel/csrc/src/radix.cpp 完整核心源码剖析 %}

```python
# upstream-minisgl/python/minisgl/kvcache/radix_cache.py（关键逻辑完整摘录）
class RadixTreeNode:
    def split_at(self, pos: int) -> RadixTreeNode:
        assert 0 < pos < self.length
        parent = self.parent

        new_node = RadixTreeNode(self.key_fn, self.timestamp)
        new_node.set_key_value(self._key[:pos], self._value[:pos])
        new_node.set_parent(parent)
        new_node.ref_count = self.ref_count  # 关键：公共前缀必须继承原保护状态

        self.set_key_value(self._key[pos:], self._value[pos:])
        self.set_parent(new_node)
        return new_node

    def __lt__(self, other: RadixTreeNode) -> bool:
        return self.timestamp < other.timestamp


class RadixPrefixCache(BasePrefixCache):
    def lock_handle(self, handle: BaseCacheHandle, unlock: bool = False) -> None:
        assert isinstance(handle, RadixCacheHandle)
        node = handle.node
        if unlock:
            while not node.is_root():
                node.ref_count -= 1
                assert node.ref_count >= 0
                if node.ref_count == 0:
                    self.evictable_size += node.length
                    self.protected_size -= node.length
                node = node.parent
        else:
            while not node.is_root():
                if node.ref_count == 0:
                    self.evictable_size -= node.length
                    self.protected_size += node.length
                node.ref_count += 1
                node = node.parent

    def _tree_walk(self, input_ids: torch.Tensor) -> Tuple[RadixTreeNode, int]:
        prefix_len = 0
        indice_len = len(input_ids)
        node = self.root_node
        tic = time.monotonic_ns()

        while prefix_len < indice_len:
            child_node = node.children.get(self.key_fn(input_ids[prefix_len:]))
            if child_node is None:
                return node, prefix_len
            node = child_node

            match_len = node.get_match_len(input_ids[prefix_len:])
            match_len = align_down(match_len, self.page_size)
            prefix_len += match_len

            if match_len != node.length:  # 停在节点中部 → 原地分裂
                node = node.split_at(match_len)
                node.timestamp = tic
                return node, prefix_len

            node.timestamp = tic  # 整节点命中，刷新 LRU 时间戳

        return node, prefix_len

    def insert_prefix(self, input_ids: torch.Tensor, indices: torch.Tensor) -> InsertResult:
        insert_len = align_down(len(input_ids), self.page_size)
        input_ids, indices = input_ids[:insert_len], indices[:insert_len]
        node, prefix_len = self._tree_walk(input_ids)
        if prefix_len != insert_len:  # prefix_len < insert_len
            new_node = RadixTreeNode(self.key_fn)
            new_node.set_key_value(input_ids[prefix_len:], indices[prefix_len:].clone())
            new_node.set_parent(node)
            self.evictable_size += new_node.length
            node = new_node
        return InsertResult(prefix_len, RadixCacheHandle(insert_len, node))

    def evict(self, size: int) -> torch.Tensor:
        if size == 0:
            return self.empty_tensor
        assert size <= self.evictable_size
        leave_nodes = self._collect_leave_nodes_for_evict()
        heapq.heapify(leave_nodes)
        evicted_indices: List[torch.Tensor] = []
        evicted_size = 0

        while evicted_size < size:
            node = heapq.heappop(leave_nodes)
            assert node.ref_count == 0 and node.is_leaf() and not node.is_root()
            evicted_size += node.length
            evicted_indices.append(node.value)
            self.evictable_size -= node.length
            parent = node.parent
            del parent.children[self.key_fn(node._key)]
            if parent.is_leaf() and parent.ref_count == 0:  # 级联回收空父节点
                heapq.heappush(leave_nodes, parent)

        return torch.cat(evicted_indices)
```

C++ 侧加速前缀比较的核心实现（`upstream-minisgl/python/minisgl/kernel/csrc/src/radix.cpp`）：

```cpp
auto fast_compare_key(const tvm::ffi::TensorView a,
                      const tvm::ffi::TensorView b) -> size_t {
  host::RuntimeCheck(_is_1d_cpu_int_tensor(a) && _is_1d_cpu_int_tensor(b),
                     "Both tensors must be 1D CPU int tensors.");
  host::RuntimeCheck(a.dtype() == b.dtype());
  const auto common_len = std::min(a.size(0), b.size(0));
  if (a.dtype().bits == 64) {
    const auto a_ptr = static_cast<const int64_t *>(a.data_ptr());
    const auto b_ptr = static_cast<const int64_t *>(b.data_ptr());
    return static_cast<size_t>(std::mismatch(a_ptr, a_ptr + common_len, b_ptr).first - a_ptr);
  } else {
    const auto a_ptr = static_cast<const int32_t *>(a.data_ptr());
    const auto b_ptr = static_cast<const int32_t *>(b.data_ptr());
    return static_cast<size_t>(std::mismatch(a_ptr, a_ptr + common_len, b_ptr).first - a_ptr);
  }
}
```

{% enddetails %}

---

## <span class="step-badge">04</span> 完整请求生命周期：与 Scheduler、Page Table 的协同

单看 `RadixPrefixCache` 只是独立的数据结构；它在引擎中真正发挥威力，依赖与 `CacheManager`（`scheduler/cache.py`）、`PrefillManager`/`PrefillAdder`（`scheduler/prefill.py`）、`DecodeManager`（`scheduler/decode.py`）和主 `Scheduler`（`scheduler/scheduler.py`）的精密配合。

### 4.1 关键状态对象与工作示例

在追踪生命周期前，先对齐六个核心运行时对象：
- **`page`**：显存池分配与回收的最小单位，包含 `page_size` 个连续 `token slot`。
- **`token slot`**：单个 token 在 `MHAKVCache` 中的扁平化物理槽位索引。
- **`page_table`**：二维 GPU 张量，第 `table_idx` 行记录该请求每个逻辑位置对应的物理 `token slot`。
- **`free_slots`**：`CacheManager` 维护的空闲页起始索引列表（恒为 `page_size` 的整数倍）。
- **`handle`（`RadixCacheHandle`）**：持有匹配到的树节点指针与 `cached_len`，是连接匹配、页表填充与加锁解锁的凭证。
- **`available_size`**：调度器可用于接纳新请求的逻辑可用槽位总数：

$$
\text{available\_size} = \text{prefix\_cache.evictable\_size} + |\text{free\_slots}| \times \text{page\_size}
$$

假设当前 Radix Tree 中已驻留共享前缀 $S = [900, 10, 11, 12]$，映射到物理槽位 `[p0, p1, p2, p3]`，且此时 `ref_count = 0`。系统同时收到两个新请求：

| 请求 | 完整 Prompt Token IDs | 匹配结果 | 未命中待计算后缀 |
|---|---|---|---|
| **R1** | `[900, 10, 11, 12, 31, 32]` | `cached_len = 4`, `indices = [p0, p1, p2, p3]` | `[31, 32]`（需 2 个新槽位） |
| **R2** | `[900, 10, 11, 12, 41, 42, 43]` | `cached_len = 4`, `indices = [p0, p1, p2, p3]` | `[41, 42, 43]`（需 3 个新槽位） |

![图 5. Radix Cache 从 Match、Lock、Allocate 到 Insert、Unlock 与 Evict/Free 的完整生命周期](assets/images/part2/8-5-Radix Cache管理的生命周期.png)

### 4.2 七步完整生命周期拆解

1. **Step 1 · Match（只读匹配并刻意留尾）**：
   `CacheManager.match_req(req)` 调用 `prefix_cache.match_prefix(req.input_ids[:input_len - 1])`。**为什么故意少传最后一个 token？** 因为即使整条 prompt 与历史缓存 100% 相同，模型在 Prefill 阶段仍必须至少前向计算 1 个 token，才能经 LM Head 产出**第一个生成 token 的 logits**。此时获得 `handle`，但尚未加锁，命中节点仍可能被驱逐。

2. **Step 2 · Schedule（调度选批）**：
   - 在 `mini-sglang` 中，`PrefillManager.schedule_next_batch` 采用简化 FCFS 顺序遍历 `pending_list`，结合 `token_budget`（支持 Chunked Prefill）与显存预算逐个尝试加入，遇空间不足直接 `break`。
   - 在完整 **SGLang** 中，`schedule_policy.py` 提供丰富的前缀感知策略（`lpm` 最长前缀优先、`dfs-weight` 树深度权重、`hrrn`、`shortest-prefill-first` 等）与非感知策略（`fcfs`、`lof`、`random`）。例如采用 `shortest-prefill-first` 时，共享前缀相同的 R1 和 R2 中，未命中后缀更短的 R1 会被优先选中入批。

3. **Step 3 · Lock 与“二次容量检查”（核心防错机制）**：
   在 `PrefillAdder._try_allocate_one` 中，估算新请求总需求 `estimated_len = (input_len - cached_len) + output_len` 后，会围绕 `lock(handle)` 执行**前后两次完全相同的容量检查**：
   - **首次检查**（加锁前）：验证 `estimated_len + reserved_size <= available_size`，快速过滤明显放不下的请求。
   - **加锁**：调用 `cache_manager.lock(handle)`，将 `[p0, p1, p2, p3]` 沿路径向根 `ref_count += 1`，使其从 `evictable_size` 迁入 `protected_size`。
   - **二次检查**（加锁后）：**为什么必须再查一次？** 因为如果命中节点原先 `ref_count == 0`，本次加锁会使 `evictable_size` 立刻减少 `cached_len`，导致 `available_size` 瞬时缩水！若缩水后容量不再满足 `estimated_len + reserved_size`，必须立即 `unlock(handle)` 回滚并放弃接纳该请求，否则后续分配必然 OOM。通过检查后，才分配 `table_idx` 并将 `handle.get_matched_indices()` 拷贝进 `page_table[table_idx, :cached_len]`。

4. **Step 4 · Allocate（仅补缺口，按需触发 Evict）**：
   批次组装完毕、进入 Prefill forward 之前，`CacheManager.allocate_paged(reqs)` 仅针对未命中区间 `[div_ceil(req.cached_len, page_size), div_ceil(req.device_len, page_size))` 计算所需页数 `needed_pages`（绝不为已命中的 `[p0..p3]` 重复分配）。若 `len(free_slots) < needed_pages`，`_allocate` 先调用 `prefix_cache.evict((needed_pages - free_pages) * page_size)` 淘汰最旧无引用叶子，将回收页按步长 `page_size` 拼回 `free_slots`，再完成分配并由 `_write_page_table` 写入 R1 的 `page_table`（变为 `[p0, p1, p2, p3, p6, p7]`）。

5. **Step 5 · Forward & Insert（`cache_req` 的三段区间精确处理）**：
   Prefill 前向完成、新算出的 KV 通过 `store_kv` 落入 `[p6, p7]` 后，调度器调用 `cache_manager.cache_req(req, finished=...)` 将新后缀 `[31, 32] → [p6, p7]` 登记进树。`cache_req` 内部把请求已持有的 `[0, req.cached_len)` 划分为极其清晰的三段：
   - **`[old_handle.cached_len, cached_len)`**：本请求计算前未命中、但前向期间被并发请求抢先入树的**重复区**。调用 `self._free(...)` 立即回收，彻底杜绝并发竞争态下的物理页泄漏！
   - **`[cached_len, new_handle.cached_len)`**：本次由 `insert_prefix` 新挂入 Radix Tree 的整页共享前缀。
   - **`[new_handle.cached_len, req.cached_len)`**：不足一整页的**尾部残余区**（`page_size > 1` 时出现）。若 `finished=True` 则立即 `_free`；若 `finished=False`（即将进入 Decode），则保留该页并更新 `req.cache_handle = new_handle` 后重新 `lock(new_handle)`。

6. **Step 6 · Chunked Prefill 边界与 Decode 推进**：
   超长请求受 `token_budget` 限制时会被封装为 `ChunkedReq`（其 `can_decode` 属性恒返回 `False`，避免半成品 Prefill 被误送去采样），本轮算完后放回 `pending_list` 队头优先续算。真正完成完整 Prefill 的普通 `Req` 进入 `DecodeManager` 后，每步生成新 token 仅通过 `req.complete_one()` 推进 `cached_len`/`device_len` 并追加至自身 `page_table`，**不在 Decode 每一步频繁修改 Radix Tree**，显著降低树锁与分裂开销。

7. **Step 7 · 正常结束 / 用户取消与 `lazy_free_region`**：
   无论是自然生成到 `EOS` / `max_tokens`，还是收到 `AbortBackendMsg` 主动取消，两条退出路径统一收敛到 `_free_req_resources(req)` → `table_manager.free(req.table_idx)` + `cache_manager.cache_req(req, finished=True)`：
   - 整页对齐且有价值的历史 prompt + output 被归档入树，同时解锁 `old_handle`（节点 `ref_count` 降为 0，留在树中等待复用或未来驱逐）。
   - 尾部未对齐页与并发重复页在 `lazy_free_region()` 上下文管理器中先暂存至 `lazy_free_list`，退出上下文时一次性 `torch.cat` 拼回 `free_slots`，减少小张量反复拼接并保证 Overlap Scheduling 下状态一致性。
   - 调试期可通过 `CacheManager.check_integrity()` 严格校验全局守恒定律：`len(self.free_slots) + prefix_cache.size_info.total_size // page_size == self.num_pages`。

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4><code>evict</code>（策略性摘树淘汰）</h4>
    <ul>
      <li><strong>触发时机</strong>：<code>_allocate</code> 发现空闲页 <code>free_slots</code> 不足时被动触发。</li>
      <li><strong>作用对象</strong>：Radix Tree 中已共享但 <code>ref_count == 0</code> 的<strong>最旧叶子节点</strong>。</li>
      <li><strong>行为本质</strong>：按 LRU 策略修改树拓扑、摘除缓存映射，并将释放的物理页归还空闲池。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4><code>free</code>（无条件直接归还）</h4>
    <ul>
      <li><strong>触发时机</strong>：<code>cache_req</code> 发现并发竞争重复页，或请求结束释放无法按页入树的尾部时主动触发。</li>
      <li><strong>作用对象</strong>：从未成功归属到树节点（或已被别人抢先占位）的<strong>私有/冗余物理页</strong>。</li>
      <li><strong>行为本质</strong>：不碰 Radix Tree 拓扑，直接将物理页起始索引归还 <code>free_slots</code>。</li>
    </ul>
  </div>
</div>

{% details 点击展开：CacheManager / PrefillAdder 协同源码走读与生产 SGLang 模块映射 %}

#### 1. `CacheManager` 核心协同代码（`python/minisgl/scheduler/cache.py`）

```python
class CacheManager:
    def match_req(self, req: PendingReq) -> MatchResult:
        input_len = req.input_len
        assert input_len > 0
        # 刻意少匹配最后 1 个 token，保证 Prefill 至少产出首字 logits
        return self.prefix_cache.match_prefix(req.input_ids[: input_len - 1])

    @property
    def available_size(self) -> int:
        return self.prefix_cache.size_info.evictable_size + len(self.free_slots) * self.page_size

    def cache_req(self, req: Req, *, finished: bool) -> None:
        insert_ids = req.input_ids[: req.cached_len]
        page_indices = self.page_table[req.table_idx, : req.cached_len]
        old_handle = req.cache_handle
        cached_len, new_handle = self.prefix_cache.insert_prefix(insert_ids, page_indices)
        # 必须在 insert_prefix 完成后再解锁旧句柄，防止旧路径中途被破坏
        self.unlock(old_handle)
        # 释放竞争态下已被其他请求抢先缓存的重复页，防止内存泄漏
        self._free(page_indices[old_handle.cached_len : cached_len])
        if finished:
            self._free(page_indices[new_handle.cached_len :])  # 释放未对齐尾部
        else:
            req.cache_handle = new_handle
            self.lock(new_handle)                              # 继续锁定供 Decode 使用

    def _allocate(self, needed_pages: int) -> torch.Tensor:
        if needed_pages > (free_pages := len(self.free_slots)):
            evicted = self.prefix_cache.evict((needed_pages - free_pages) * self.page_size)
            self.free_slots = torch.cat([self.free_slots, evicted[:: self.page_size]])
            assert len(self.free_slots) >= needed_pages
        allocated = self.free_slots[:needed_pages]
        self.free_slots = self.free_slots[needed_pages:]
        return allocated
```

#### 2. `PrefillAdder._try_allocate_one` 双重容量校验（`python/minisgl/scheduler/prefill.py`）

```python
def _try_allocate_one(self, req: PendingReq) -> Tuple[BaseCacheHandle, int] | None:
    if self.table_manager.available_size == 0:
        return None
    handle = self.cache_manager.match_req(req).cuda_handle
    cached_len = handle.cached_len
    extend_len = req.input_len - cached_len
    estimated_len = extend_len + req.output_len

    # 第一次检测：加锁前预判容量
    if estimated_len + self.reserved_size > self.cache_manager.available_size:
        return None
    self.cache_manager.lock(handle)
    # 第二次检测：加锁后 evictable_size 可能缩减，需复核容量并在不足时回滚解锁
    if estimated_len + self.reserved_size > self.cache_manager.available_size:
        return self.cache_manager.unlock(handle)

    table_idx = self.table_manager.allocate()
    if cached_len > 0:
        device_ids = self.table_manager.token_pool[table_idx][:cached_len]
        page_entry = self.table_manager.page_table[table_idx][:cached_len]
        device_ids.copy_(req.input_ids[:cached_len].pin_memory(), non_blocking=True)
        page_entry.copy_(handle.get_matched_indices())
    return handle, table_idx
```

#### 3. `mini-sglang` 与生产级 `SGLang` 模块对照表

| 核心功能 | `mini-sglang`（`python/minisgl/`） | 生产级 `SGLang`（`python/sglang/`） |
|---|---|---|
| Radix / 前缀缓存树 | `kvcache/radix_cache.py` | `srt/mem_cache/radix_cache.py`，向 `unified_cache/`（支持混合注意力的 Unified Radix Cache）与 `HiCache` 分层缓存演进 |
| 缓存协调（match / lock / free） | `scheduler/cache.py` | 分散在 `srt/mem_cache/` 与 `srt/managers/scheduler.py` |
| 调度策略 | `scheduler/prefill.py`（简化 FCFS） | `srt/managers/schedule_policy.py`（LPM、DFS-Weight、HRRN、FCFS 等） |
| 物理 KV 显存池 | `kvcache/mha_pool.py` | `srt/mem_cache/pool/` 与 `srt/mem_cache/storage/` |
| 底层算子与前缀比对 | `kernel/radix.py`、`kernel/csrc/jit/store.cu` | `kernels/`（`ops/`、`jit/`）及独立预编译包 `sgl-kernel` |

{% enddetails %}

---

## <span class="step-badge">05</span> 架构深度对比：RadixAttention vs vLLM Automatic Prefix Caching

在主流开源推理引擎中，前缀缓存演化出两条最具代表性的技术路线：**SGLang 的 Radix Tree（基数树）**与 **vLLM 的 Automatic Prefix Caching（APC，基于链式块哈希 Block Hashing）**。理解两者的底层取舍，对选型与性能调优至关重要。

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>SGLang：Radix Tree（路径压缩基数树）</h4>
    <p>以显式树拓扑组织所有驻留前缀，每条边保存变长 token 段及其物理槽位列表。天然感知请求之间的<strong>父子与兄弟分支关系</strong>，支持动态原地分裂与自底向上叶子淘汰。</p>
  </div>
  <div markdown=1 class="compare-card">
    <h4>vLLM APC：Block Hashing（链式定长块哈希）</h4>
    <p>将 prompt 按固定 <code>block_size</code>（通常 16 或 32 tokens）切块，对每个满块计算前缀链式哈希 <code>H_k = Hash(H_{k-1}, tokens_k)</code>，直接用哈希表映射到物理块 ID。</p>
  </div>
</div>

从六大系统工程维度展开横向对比：

| 比较维度 | SGLang RadixAttention（Radix Tree） | vLLM Automatic Prefix Caching（Block Hashing） |
|---|---|---|
| **核心索引结构** | 路径压缩前缀树（边为变长 token 切片） | 哈希表（`prefix_hash → PhysicalTokenBlock`） |
| **匹配最小粒度** | 原生支持 **`page_size = 1` 的 token 粒度**（也可按需设为 16/32 对齐分页 Attention 后端） | 强绑定定长 `block_size`（如 16/32）；未满一整块的尾部或块内首 token 分歧即整块 miss |
| **前缀查找复杂度** | 沿树下行 + C++ `std::mismatch` 比对，复杂度 $O(L)$，长公共边一次指针跳转 | 对每个定长块做顺序哈希查表，共 $L / B$ 次哈希计算与 $O(1)$ 查表 |
| **调度器协同（防缓存抖动）** | **原生具备全局树拓扑**：调度器可直接运行 **LPM（最长前缀优先）** 或 **DFS 权重遍历**，将共享前缀的请求聚簇连续执行，极大降低 Cache Thrashing | 哈希表缺乏全局分支拓扑，天然难以按树分支做 DFS 聚簇调度（需额外维护辅助结构） |
| **驱逐机制** | 严格维护 `ref_count == 0` 叶子最小堆，按 LRU 自底向上逐层摘树并级联回收空父节点 | `ref_count == 0` 的块进入全局 LRU 驱逐队列，按访问时间与块深度（优先淘汰深层尾部块）驱逐 |
| **实现复杂度与扩展性** | 需维护节点分裂、父子指针与树锁，实现更精细；但极易自然扩展到 **HiCache（GPU→DRAM→Disk 多级树）**与**混合注意力（Mamba/Sliding Window）的 Unified Radix Cache** | 实现极简、无节点分裂与树结构变更开销，在纯固定块大小标准 Transformer 下 CPU 元数据开销极低 |

<p markdown=1 class="takeaway"><strong>工程法则：</strong>如果业务存在高并发多分支共享（如 Agent 多轮工具调用、Tree-of-Thought、多路由集群前缀亲和调度）或需要 GPU/CPU/SSD 多级分层缓存，Radix Tree 带来的<strong>拓扑感知调度</strong>与<strong>精细分裂能力</strong>具有不可替代的系统红利；而若场景以定长块对齐为主且追求极简管理器开销，链式 Block Hashing 则以极低的实现复杂度胜出。</p>

---

## <span class="step-badge">06</span> 工程自测题与深度解析

1. **为什么 Prefix Cache 选择路径压缩的 Radix Tree，而不采用逐 token 的普通 Trie？**
   {% details 点击查看参考解析 %}
   在 LLM 服务中，System Prompt 与多轮历史通常包含数千至数万个连续无分叉 token。逐 token Trie 会为每一个 token 分配独立对象与子节点字典，导致极高的 CPU 内存开销与深层指针跳转延迟；而 Radix Tree 将连续无分叉的 token 序列压缩进单个节点，节点总数仅与请求的分叉次数成正比，且借助 C++ `std::mismatch` 对连续内存段做向量化比对，兼顾了极低元数据开销与高匹配吞吐。
   {% enddetails %}

2. **为什么 `CacheManager.match_req` 刻意传入 `req.input_ids[:input_len - 1]` 而不是完整的 `req.input_ids`？**
   {% details 点击查看参考解析 %}
   Prefill 阶段承担双重任务：一是计算并写入未命中 token 的 KV Cache，二是将序列最后一个输入 token 的隐状态送入 LM Head，产出**第一个生成 token 的 logits**。如果允许整条 prompt 100% 命中（`cached_len == input_len`），未命中计算长度为 0，前向网络没有待计算的输入 token，就无法产生首个输出 token 的 logits。截去最后 1 个 token 保证了至少有 1 个 token 参与前向计算。
   {% enddetails %}

3. **为什么 `PrefillAdder._try_allocate_one` 必须在 `lock(handle)` 前后各检查一次 `available_size`？**
   {% details 点击查看参考解析 %}
   `available_size = evictable_size + len(free_slots) * page_size`。在首次检查通过时，当前请求命中的共享前缀节点可能原本处于 `ref_count == 0` 的可淘汰状态（被统计在 `evictable_size` 中）。调用 `lock(handle)` 后，这些节点从 `evictable_size` 迁移到 `protected_size`，导致 `available_size` 瞬间减少了被新锁定节点的长度。若不做第二次检查，在剩余空间不足以为本请求的新增后缀与 Decode 预留兜底时，后续分配会直接触发断言失败或 OOM；二次检查不通过时立即 `unlock(handle)` 回滚即可保证调度安全。
   {% enddetails %}

4. **在 `CacheManager.cache_req` 中，为什么必须释放 `page_indices[old_handle.cached_len : cached_len]`？不释放会引发什么故障？**
   {% details 点击查看参考解析 %}
   这一区间对应**并发竞争态（Race Condition）**：当本请求在 Prefill 前向计算未命中后缀期间，另一个共享同一前缀的请求抢先完成了计算并把 `[old_handle.cached_len, cached_len)` 写入了 Radix Tree。当本请求随后调用 `insert_prefix` 时，树中该段已经绑定了前一个请求的物理槽位，因此 `insert_prefix` 不会采纳本请求为这段区间新分配的物理页。如果不立刻 `_free` 这段被丢弃的槽位，这些物理页既不在 `free_slots` 中，也不在任何 Radix Tree 节点里，会形成永久性的**显存页泄漏**，并触发 `check_integrity()` 报错。
   {% enddetails %}

5. **为什么 `RadixPrefixCache.evict` 只能从 `ref_count == 0` 的叶子节点开始淘汰？如果在淘汰后父节点变为空叶子该如何处理？**
   {% details 点击查看参考解析 %}
   第一，因果注意力决定了任意子孙节点的 KV 语义都依赖其所有祖先前缀，淘汰内部节点会导致整棵子树失效；第二，`ref_count > 0` 表明有活跃请求正在使用该物理槽位，强行回收会引发显存踩踏。在 `evict` 的最小堆循环中，每当从 `parent.children` 摘除一个最旧叶子后，代码都会立即检查 `if parent.is_leaf() and parent.ref_count == 0:`，若成立则将 `parent` 压入最小堆，从而实现自底向上的级联回收（根节点因 `ref_count = 1` 永不被压入）。
   {% enddetails %}

6. **`RadixCacheHandle.get_matched_indices()` 为什么要沿 `parent` 走到根后再 `reverse()` 拼接？**
   {% details 点击查看参考解析 %}
   为了保持 O(1) 节点体积与零冗余拷贝，每个 `RadixTreeNode` 只保存**当前压缩边这一段**的物理索引 `_value`，而不保存从根到自身的完整索引。匹配返回句柄时只指向最深匹配节点 `handle.node`；因此还原完整物理槽位必须自底向上沿 `parent` 回溯至 `root_node` 逐段收集，再执行 `value_list.reverse()` 恢复从序列起点到终点的正确顺序，最后 `torch.cat` 供页表拷贝。
   {% enddetails %}
