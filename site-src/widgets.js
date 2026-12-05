// Interactive Labs for Zero-to-SGLang Interactive Edition
(function () {
  const REGISTRY = {
    'sgl-roadmap'(el) {
      const PARTS = [
        { p: 'Part 1 · 推理基石', c: 'var(--primary)', items: [
          { t: 'LLM 与自回归推理', u: 'p1-llm-inference/', d: 'Prefill/Decode Roofline、算术强度与 KV Cache 内存推导' },
          { t: 'GPU、数据结构与压测', u: 'p1-gpu-ds-bench/', d: 'SM/HBM、请求队列与 TTFT / TPOT / ITL 压测口径' }
        ]},
        { p: 'Part 2 · 手写 mini-sglang', c: 'var(--success)', items: [
          { t: '总体架构与请求旅程', u: 'p2-architecture/', d: 'Tokenizer / Scheduler / Detokenizer 多进程与 ZMQ 通信' },
          { t: '前向生成与 KV Pool', u: 'p2-forward-kv/', d: 'Qwen3/Llama 前向实现、Sampler 与 KV Cache 写入' },
          { t: 'HTTP 并发与连续批处理', u: 'p2-http-batching/', d: 'Continuous Batching、Chunked Prefill 与 Overlap 调度' },
          { t: 'Paged KV 显存管理', u: 'p2-paged-kv/', d: '页表映射、零碎片显存池与 mha_pool.py 源码' },
          { t: 'RadixAttention 前缀树', u: 'p2-radix-attention/', d: '基数树分裂、引用计数、LRU 驱逐与 radix_cache.py' },
          { t: '张量并行与投机解码', u: 'p2-tp-speculative/', d: 'PyNCCL AllReduce、分布式层切分与 Draft-Verify 加速' }
        ]},
        { p: 'Part 3–4 · 生产级 SGLang', c: 'var(--warning)', items: [
          { t: '注意力后端与量化', u: 'p3-attn-quant/', d: 'FlashInfer / FA3 / SplitKV 与 FP8 / W4A16 量化' },
          { t: 'HiCache 与横向扩展', u: 'p3-hicache-scale/', d: 'L1/L2/L3 分层缓存、DP Attention、EP 与 Router' },
          { t: 'PD 分离架构', u: 'p3-pd-disagg/', d: 'Prefill/Decode 解耦、Mooncake/NIXL KV 传输' },
          { t: '部署、Profiling 与 PR', u: 'p4-deploy-profile/', d: 'Cookbook 参数调优、Trace 分析与社区 PR 实战' }
        ]}
      ];
      let idx = 1;
      function render() {
        const cur = PARTS[idx];
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">全课程知识与源码演进路线图</div>
            <div class="w-btn-group">${PARTS.map((x, i) => `<button type="button" class="w-btn ${i === idx ? 'active' : ''}" data-i="${i}">${x.p}</button>`).join('')}</div>
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:0.6rem;">
            ${cur.items.map(it => `<a href="${it.u}" style="display:block;padding:0.75rem 0.85rem;border-radius:8px;border:1px solid var(--border);background:var(--bg);text-decoration:none;color:var(--text);"><div style="font-weight:700;font-size:0.88rem;color:${cur.c};margin-bottom:0.2rem;">${it.t} →</div><div style="font-size:0.79rem;color:var(--text-muted);line-height:1.5;">${it.d}</div></a>`).join('')}
          </div>
        `;
        el.querySelectorAll('[data-i]').forEach(b => b.addEventListener('click', () => { idx = +b.dataset.i; render(); }));
      }
      render();
    },

    'sgl-prefill-decode'(el) {
      el.innerHTML = `
        <div class="w-header"><div class="w-title">交互计算器 · Prefill (TTFT) vs Decode (TPOT) 与 KV Cache 显存账本（Qwen3-8B / H100）</div></div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>输入长度 S_in</span><span class="w-val" data-vi>2048</span></span><input type="range" min="128" max="16384" step="128" value="2048" data-i /></label>
          <label class="w-field"><span class="w-field-row"><span>并发请求数 Batch B</span><span class="w-val" data-vb>32</span></span><input type="range" min="1" max="256" value="32" data-b /></label>
          <label class="w-field"><span class="w-field-row"><span>输出长度 S_out</span><span class="w-val" data-vo>512</span></span><input type="range" min="32" max="2048" step="32" value="512" data-o /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const iEl = el.querySelector('[data-i]'), bEl = el.querySelector('[data-b]'), oEl = el.querySelector('[data-o]');
      const vi = el.querySelector('[data-vi]'), vb = el.querySelector('[data-vb]'), vo = el.querySelector('[data-vo]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const Sin = +iEl.value, B = +bEl.value, Sout = +oEl.value;
        vi.textContent = Sin; vb.textContent = B; vo.textContent = Sout;
        // Qwen3-8B: 36 layers, 8 kv heads, 128 head_dim -> 2 * 36 * 8 * 128 * 2 bytes = 147,456 B/token (~144 KiB/tok)
        const wtGB = 16, kvBytesPerTok = 2 * 36 * 8 * 128 * 2;
        const kvGB = (B * (Sin + Sout) * kvBytesPerTok) / 1e9;
        const h100Peak = 989e12, h100BW = 3.35e12;
        const ttft = Math.max((2 * B * Sin * 8e9) / h100Peak, (wtGB * 1e9) / h100BW) * 1e3;
        const tpot = Math.max((2 * B * 8e9) / h100Peak, ((wtGB + kvGB * 0.7) * 1e9) / h100BW) * 1e3;
        kpis.innerHTML = [
          { t: 'Prefill 首字延迟 TTFT', v: `${ttft.toFixed(1)} ms`, c: 'var(--primary)' },
          { t: 'Decode 逐字延迟 TPOT', v: `${tpot.toFixed(2)} ms`, c: 'var(--warning)' },
          { t: '系统总输出吞吐', v: `${(B / (tpot / 1e3)).toFixed(0)} tok/s`, c: 'var(--success)' },
          { t: '总显存（16GB 权重 + KV）', v: `${(wtGB + kvGB).toFixed(1)} / 80 GB`, c: wtGB + kvGB > 80 ? 'var(--danger)' : 'var(--text)' }
        ].map(x => `<div class="w-kpi"><div class="w-kpi-label">${x.t}</div><div class="w-kpi-val" style="color:${x.c}">${x.v}</div></div>`).join('');
      }
      [iEl, bEl, oEl].forEach(x => x.addEventListener('input', draw)); draw();
    },

    'sgl-request-flow'(el) {
      const STEPS = [
        { s: '1. HTTP Frontend', f: 'server/api_server.py', d: 'FastAPI 接收 OpenAI 格式 JSON，分配唯一 uid，异步投递给 Tokenizer 进程。' },
        { s: '2. Tokenizer 进程', f: 'tokenizer/tokenize.py', d: '把 Prompt 编码为 token_ids，通过 ZMQ PUSH/PULL 零拷贝队列发给 Scheduler。' },
        { s: '3. Scheduler 调度进程', f: 'scheduler/scheduler.py', d: '查 RadixCache 前缀命中 → 分配 KV 物理页 → 按 Chunked Prefill / Decode 组 Batch。' },
        { s: '4. ModelRunner & Engine', f: 'engine/engine.py', d: '在 GPU 上执行前向传播（FlashInfer/FA3 + CUDA Graph）与采样，Overlap 掩盖 CPU 开销。' },
        { s: '5. Detokenizer 进程', f: 'tokenizer/detokenize.py', d: '将新生成的 token_id 增量解码成 UTF-8 文本片段（处理多字节中文边界），SSE 流式推回客户端。' }
      ];
      let cur = 0;
      function render() {
        const x = STEPS[cur];
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互步进 · mini-sglang 一个请求的完整跨进程旅程</div>
            <button type="button" class="w-btn active" data-next>下一步 → (${cur + 1}/${STEPS.length})</button>
          </div>
          <div class="w-btn-group" style="margin-bottom:0.8rem;">
            ${STEPS.map((st, i) => `<button type="button" class="w-btn ${i === cur ? 'active' : ''}" data-i="${i}">${st.s}</button>`).join('')}
          </div>
          <div style="background:var(--bg);border:1px solid var(--border);border-left:4px solid var(--primary);border-radius:8px;padding:0.85rem 1rem;">
            <div style="font-family:monospace;font-size:0.8rem;color:var(--primary);margin-bottom:0.3rem;">源码模块：minisgl/${x.f}</div>
            <div style="font-size:0.86rem;line-height:1.6;">${x.d}</div>
          </div>
        `;
        el.querySelectorAll('[data-i]').forEach(b => b.addEventListener('click', () => { cur = +b.dataset.i; render(); }));
        el.querySelector('[data-next]').addEventListener('click', () => { cur = (cur + 1) % STEPS.length; render(); });
      }
      render();
    },

    'sgl-batch-scheduler'(el) {
      let mode = 'overlap';
      function render() {
        const desc = {
          static: '静态批处理：必须等整批最长请求（Req 3）吐完所有字才能接新请求，大量短请求槽位空转浪费！',
          cb: 'Continuous Batching + Chunked Prefill：任意请求结束立刻插新请求，长 Prompt 切块塞入 Decode 步，避免长尾卡顿！',
          overlap: 'Overlap Scheduling（SGLang 杀手锏）：GPU 执行第 t 步前向的同时，CPU 异步调度第 t+1 步的 Batch 与页表，彻底抹平 Python 调度气泡！'
        };
        const bars = {
          static:  [[0, 35, 'Req 1 完成', 'var(--success)'], [35, 65, '空转等待 Req 3!', 'var(--danger)']],
          cb:      [[0, 35, 'Req 1', 'var(--success)'], [35, 40, 'Req 4 立即插入', 'var(--primary)'], [75, 25, 'Req 5', 'var(--warning)']],
          overlap: [[0, 32, 'GPU Step t', 'var(--success)'], [33, 32, 'GPU Step t+1', 'var(--success)'], [66, 33, 'GPU Step t+2 (零CPU间隙!)', 'var(--success)']]
        };
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互对比 · 静态批处理 vs Continuous Batching vs Overlap 调度</div>
            <div class="w-btn-group">
              <button type="button" class="w-btn ${mode === 'static' ? 'active' : ''}" data-m="static">静态批处理</button>
              <button type="button" class="w-btn ${mode === 'cb' ? 'active' : ''}" data-m="cb">连续批处理</button>
              <button type="button" class="w-btn ${mode === 'overlap' ? 'active' : ''}" data-m="overlap">Overlap 调度</button>
            </div>
          </div>
          <div style="height:26px;background:var(--bg);border:1px solid var(--border);border-radius:6px;position:relative;overflow:hidden;margin-bottom:0.55rem;">
            ${bars[mode].map(([l, w, t, c]) => `<div style="position:absolute;left:${l}%;width:${w}%;top:2px;bottom:2px;background:${c};color:#fff;font-size:11px;font-weight:600;display:flex;align-items:center;justify-content:center;border-radius:4px;">${t}</div>`).join('')}
          </div>
          ${mode === 'overlap' ? `<div style="height:20px;background:var(--bg);border:1px solid var(--border);border-radius:6px;position:relative;overflow:hidden;margin-bottom:0.55rem;"><div style="position:absolute;left:5%;width:24%;top:2px;bottom:2px;background:var(--primary);color:#fff;font-size:11px;display:flex;align-items:center;justify-content:center;border-radius:4px;">CPU 准备 t+1</div><div style="position:absolute;left:38%;width:24%;top:2px;bottom:2px;background:var(--primary);color:#fff;font-size:11px;display:flex;align-items:center;justify-content:center;border-radius:4px;">CPU 准备 t+2</div></div>` : ''}
          <div class="w-note">${desc[mode]}</div>
        `;
        el.querySelectorAll('[data-m]').forEach(b => b.addEventListener('click', () => { mode = b.dataset.m; render(); }));
      }
      render();
    },

    'sgl-paged-kv'(el) {
      const TOTAL = 16;
      let state = {
        reqs: [
          { id: 'Req A', color: '#2563eb', pages: [0, 3, 7] },
          { id: 'Req B', color: '#16a34a', pages: [1, 5] }
        ]
      };
      function getOwner(p) {
        for (const r of state.reqs) if (r.pages.includes(p)) return r;
        return null;
      }
      function freePages() {
        const used = new Set(state.reqs.flatMap(r => r.pages));
        const res = [];
        for (let i = 0; i < TOTAL; i++) if (!used.has(i)) res.push(i);
        return res;
      }
      function render() {
        const free = freePages();
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互演示 · Paged KV Cache 物理显存池与页表分配器（16 物理槽位）</div>
            <div class="w-btn-group">
              <button type="button" class="w-btn active" data-act="addA">Req A +1 页</button>
              <button type="button" class="w-btn" data-act="addB">Req B +1 页</button>
              <button type="button" class="w-btn" data-act="freeA">释放 Req A</button>
              <button type="button" class="w-btn" data-act="reset">重置</button>
            </div>
          </div>
          <div style="display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:5px;margin-bottom:0.75rem;">
            ${Array.from({ length: TOTAL }, (_, i) => {
              const o = getOwner(i);
              return `<div style="border:2px solid ${o ? o.color : 'var(--border)'};background:${o ? `color-mix(in srgb,${o.color} 15%,var(--bg))` : 'var(--bg)'};border-radius:6px;padding:6px 2px;text-align:center;font-family:monospace;font-size:0.74rem;"><div style="color:var(--text-muted);">P${i}</div><div style="font-weight:700;color:${o ? o.color : 'var(--text-muted)'};">${o ? o.id.slice(-1) : 'Free'}</div></div>`;
            }).join('')}
          </div>
          <div style="font-family:monospace;font-size:0.78rem;color:var(--text-muted);">
            ${state.reqs.map(r => `<span style="color:${r.color};font-weight:700;margin-right:14px;">${r.id} 页表: [${r.pages.join(', ')}]</span>`).join('')}
            <span>空闲池: ${free.length}/${TOTAL} 页（零外部碎片！）</span>
          </div>
        `;
        el.querySelector('[data-act="addA"]').addEventListener('click', () => { const f = freePages(); if (f.length) { state.reqs[0].pages.push(f[0]); render(); } });
        el.querySelector('[data-act="addB"]').addEventListener('click', () => { const f = freePages(); if (f.length) { state.reqs[1].pages.push(f[0]); render(); } });
        el.querySelector('[data-act="freeA"]').addEventListener('click', () => { state.reqs[0].pages = []; render(); });
        el.querySelector('[data-act="reset"]').addEventListener('click', () => {
          state.reqs = [{ id: 'Req A', color: '#2563eb', pages: [0, 3, 7] }, { id: 'Req B', color: '#16a34a', pages: [1, 5] }];
          render();
        });
      }
      render();
    },

    'sgl-radix-tree'(el) {
      const SCENARIOS = [
        {
          id: 'sys', label: '① 共享 System Prompt',
          nodes: [
            { lvl: 0, text: 'Root', ref: 2, hit: false },
            { lvl: 1, text: '"你是一个资深代码助手..." (128 tok) · KV 复用命中!', ref: 2, hit: true },
            { lvl: 2, text: '分支 A: "请优化这段 CUDA 核函数..." (42 tok)', ref: 1, hit: false },
            { lvl: 2, text: '分支 B: "请解释 RadixAttention 原理..." (36 tok)', ref: 1, hit: false }
          ],
          hitRate: '76.2%', saved: '128 tokens KV 零重复计算'
        },
        {
          id: 'split', label: '② 节点分裂 (Split)',
          nodes: [
            { lvl: 0, text: 'Root', ref: 1, hit: false },
            { lvl: 1, text: '"请帮我分析一下" (公共前缀分裂出父节点!)', ref: 2, hit: true },
            { lvl: 2, text: '旧后缀: "vLLM 的调度器源码" (lock_ref=0 · 可被 LRU 驱逐)', ref: 0, hit: false },
            { lvl: 2, text: '新后缀: "SGLang 的基数树实现" (lock_ref=1 · 运行中锁定)', ref: 1, hit: false }
          ],
          hitRate: '50.0%', saved: '自动在最长公共前缀处原地 Split，无需拷贝 KV 显存'
        },
        {
          id: 'evict', label: '③ 显存满触发 LRU 驱逐',
          nodes: [
            { lvl: 0, text: 'Root', ref: 1, hit: false },
            { lvl: 1, text: '共享 System Prompt (lock_ref=1 · 锁定不可驱逐)', ref: 1, hit: true },
            { lvl: 2, text: '[已驱逐] 最久未访问叶子 (lock_ref=0, last_access 最小) → 物理页归还空闲池!', ref: 0, hit: false },
            { lvl: 2, text: '当前活跃对话分支 (lock_ref=1 · 安全保留)', ref: 1, hit: false }
          ],
          hitRate: '保留高频前缀', saved: '仅驱逐 lock_ref==0 的最旧叶子节点，绝不影响运行中请求'
        }
      ];
      let cur = 'sys';
      function render() {
        const s = SCENARIOS.find(x => x.id === cur);
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互演示 · RadixAttention 基数树（匹配 / 分裂 / 引用计数 LRU 驱逐）</div>
            <div class="w-btn-group">${SCENARIOS.map(x => `<button type="button" class="w-btn ${x.id === cur ? 'active' : ''}" data-s="${x.id}">${x.label}</button>`).join('')}</div>
          </div>
          <div style="display:grid;gap:6px;margin-bottom:0.7rem;">
            ${s.nodes.map(n => `
              <div style="margin-left:${n.lvl * 22}px;padding:0.5rem 0.75rem;border-radius:7px;border:1px solid ${n.hit ? 'var(--success)' : 'var(--border)'};background:${n.hit ? 'var(--success-soft)' : 'var(--bg)'};font-size:0.82rem;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
                <span>${n.lvl > 0 ? '└─ ' : ''}${n.text}</span>
                <span style="font-family:monospace;font-size:0.75rem;color:${n.ref > 0 ? 'var(--primary)' : 'var(--danger)'};">lock_ref=${n.ref}</span>
              </div>
            `).join('')}
          </div>
          <div class="w-note">前缀命中率：<strong>${s.hitRate}</strong> ｜ 核心机制：${s.saved}</div>
        `;
        el.querySelectorAll('[data-s]').forEach(b => b.addEventListener('click', () => { cur = b.dataset.s; render(); }));
      }
      render();
    },

    'sgl-spec-decode'(el) {
      el.innerHTML = `
        <div class="w-header"><div class="w-title">交互计算器 · 投机解码（Speculative Decoding）期望产出与加速比</div></div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>每轮起草步数 γ</span><span class="w-val" data-vg>5</span></span><input type="range" min="1" max="10" value="5" data-g /></label>
          <label class="w-field"><span class="w-field-row"><span>单 Token 接受率 α</span><span class="w-val" data-va>0.80</span></span><input type="range" min="0.30" max="0.95" step="0.05" value="0.80" data-a /></label>
          <label class="w-field"><span class="w-field-row"><span>草稿模型相对耗时 c</span><span class="w-val" data-vc>0.08</span></span><input type="range" min="0.02" max="0.30" step="0.02" value="0.08" data-c /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const gEl = el.querySelector('[data-g]'), aEl = el.querySelector('[data-a]'), cEl = el.querySelector('[data-c]');
      const vg = el.querySelector('[data-vg]'), va = el.querySelector('[data-va]'), vc = el.querySelector('[data-vc]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const g = +gEl.value, a = +aEl.value, c = +cEl.value;
        vg.textContent = g; va.textContent = a.toFixed(2); vc.textContent = c.toFixed(2);
        const expectedToks = (1 - Math.pow(a, g + 1)) / (1 - a);
        const speedup = expectedToks / (g * c + 1);
        kpis.innerHTML = [
          { t: '每轮期望产出 Token 数', v: `${expectedToks.toFixed(2)} tok`, c: 'var(--primary)' },
          { t: '单轮总相对耗时 (γc+1)', v: `${(g * c + 1).toFixed(2)}×`, c: 'var(--warning)' },
          { t: '理论净加速比', v: `${speedup.toFixed(2)}×`, c: speedup >= 1.5 ? 'var(--success)' : 'var(--danger)' }
        ].map(x => `<div class="w-kpi"><div class="w-kpi-label">${x.t}</div><div class="w-kpi-val" style="color:${x.c}">${x.v}</div></div>`).join('');
      }
      [gEl, aEl, cEl].forEach(x => x.addEventListener('input', draw)); draw();
    },

    'sgl-pd-disagg'(el) {
      el.innerHTML = `
        <div class="w-header"><div class="w-title">交互计算器 · Prefill / Decode 分离部署节点配比与 KV 跨机传输耗时</div></div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>平均输入长度 S_in</span><span class="w-val" data-vi>4096</span></span><input type="range" min="512" max="32768" step="512" value="4096" data-i /></label>
          <label class="w-field"><span class="w-field-row"><span>平均输出长度 S_out</span><span class="w-val" data-vo>512</span></span><input type="range" min="64" max="2048" step="64" value="512" data-o /></label>
          <label class="w-field"><span class="w-field-row"><span>RDMA 互联带宽 (GB/s)</span><span class="w-val" data-vb>50 GB/s (400GbE)</span></span><input type="range" min="12" max="100" step="4" value="50" data-b /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const iEl = el.querySelector('[data-i]'), oEl = el.querySelector('[data-o]'), bEl = el.querySelector('[data-b]');
      const vi = el.querySelector('[data-vi]'), vo = el.querySelector('[data-vo]'), vb = el.querySelector('[data-vb]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const Sin = +iEl.value, Sout = +oEl.value, bw = +bEl.value;
        vi.textContent = Sin; vo.textContent = Sout; vb.textContent = `${bw} GB/s`;
        // 70B GQA-8 KV per token = 2 * 80 * 8 * 128 * 2 = 327,680 B (~320 KiB)
        const kvMB = (Sin * 327680) / 1e6;
        const xferMs = (kvMB / 1000) / bw * 1e3;
        const pCost = Sin * 1.0, dCost = Sout * 6.5; // rough relative GPU-ms per req
        const ratio = dCost / pCost;
        kpis.innerHTML = [
          { t: '单请求需传输 KV 体积 (70B)', v: `${kvMB.toFixed(0)} MB`, c: 'var(--primary)' },
          { t: 'RDMA 跨节点传输耗时', v: `${xferMs.toFixed(1)} ms`, c: xferMs < 50 ? 'var(--success)' : 'var(--warning)' },
          { t: '建议 Prefill : Decode 节点比', v: ratio >= 1 ? `1 : ${Math.max(1, Math.round(ratio))}` : `${Math.max(1, Math.round(1 / ratio))} : 1`, c: 'var(--text)' }
        ].map(x => `<div class="w-kpi"><div class="w-kpi-label">${x.t}</div><div class="w-kpi-val" style="color:${x.c}">${x.v}</div></div>`).join('');
      }
      [iEl, oEl, bEl].forEach(x => x.addEventListener('input', draw)); draw();
    }
  };

  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('.interactive-widget[data-widget]').forEach(el => {
      const fn = REGISTRY[el.dataset.widget];
      if (fn) try { fn(el); } catch (e) { console.error(e); }
    });
  });
})();
