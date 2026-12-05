import fs from 'node:fs';
import path from 'node:path';
import MarkdownIt from 'markdown-it';
import hljs from 'highlight.js';

const ROOT = process.cwd();
const CONTENT_DIR = path.join(ROOT, 'content');
const SRC_DIR = path.join(ROOT, 'site-src');
const OUT_DIR = path.join(ROOT, 'docs');

export const CHAPTERS = [
  { file: 'index.md',                slug: '',                    part: 'Part 0',  short: '课程总览与快速起步',    title: '从零到 SGLang（Zero-to-SGLang 交互精学版）',     subtitle: '结合 mini-sglang 真实源码与 SGLang 架构的推理引擎系统课', group: '起步与基础' },
  { file: 'p1-llm-inference.md',     slug: 'p1-llm-inference',    part: 'Part 1.1',short: 'LLM 与推理本质',        title: 'LLM 架构与自回归推理本质',                       subtitle: 'Transformer 推理计算流、Prefill/Decode 与 Roofline',      group: '起步与基础' },
  { file: 'p1-gpu-ds-bench.md',      slug: 'p1-gpu-ds-bench',     part: 'Part 1.2',short: 'GPU、数据结构与压测',   title: 'GPU 硬件、核心数据结构与 Benchmark',             subtitle: 'SM/HBM/Roofline、张量与队列结构、TTFT/TPOT 压测方法',     group: '起步与基础' },
  { file: 'p2-architecture.md',      slug: 'p2-architecture',     part: 'Part 2.1',short: 'mini-sglang 架构与请求流', title: 'mini-sglang 总体架构与请求旅程',               subtitle: '多进程模型、ZMQ 通信与端到端源码链路拆解',                 group: '手写 mini-sglang' },
  { file: 'p2-forward-kv.md',        slug: 'p2-forward-kv',       part: 'Part 2.2',short: '前向生成与 KV Cache',   title: '模型前向、采样生成与 KV Cache 优化',             subtitle: 'Qwen3/Llama 前向实现、采样器与 KV Pool 源码剖析',         group: '手写 mini-sglang' },
  { file: 'p2-http-batching.md',     slug: 'p2-http-batching',    part: 'Part 2.3',short: '并发服务与连续批处理',  title: 'HTTP 并发服务、Continuous Batching 与 Overlap 调度', subtitle: 'FastAPI 流式响应、Chunked Prefill 与调度器核心源码',   group: '手写 mini-sglang' },
  { file: 'p2-paged-kv.md',          slug: 'p2-paged-kv',         part: 'Part 2.4',short: 'Paged KV 与显存管理',   title: 'Paged KV Cache 与显存池页表管理',                subtitle: '虚拟页表映射、零碎片分配与 mha_pool 源码实现',             group: '手写 mini-sglang' },
  { file: 'p2-radix-attention.md',   slug: 'p2-radix-attention',  part: 'Part 2.5',short: 'RadixAttention 前缀缓存', title: 'RadixAttention 与前缀缓存（含源码）',           subtitle: '基数树节点分裂、引用计数、LRU 驱逐与 radix_cache.py',      group: '手写 mini-sglang' },
  { file: 'p2-tp-speculative.md',    slug: 'p2-tp-speculative',   part: 'Part 2.6',short: '张量并行与投机解码',    title: '多进程张量并行（TP）与投机解码',                 subtitle: 'PyNCCL AllReduce、分布式层切分与 Draft-Verify 加速',      group: '手写 mini-sglang' },
  { file: 'p3-attn-quant.md',        slug: 'p3-attn-quant',       part: 'Part 3.1',short: '注意力后端与低精度量化', title: '注意力后端（FlashInfer/FA3）与量化推理',        subtitle: 'SplitKV、Paged Attention 后端、FP8/W4A16/AWQ 量化',       group: '生产级 SGLang' },
  { file: 'p3-hicache-scale.md',     slug: 'p3-hicache-scale',    part: 'Part 3.2',short: '分层缓存与横向扩展',    title: '分层缓存（HiCache）与集群横向扩展',              subtitle: 'GPU/DRAM/Disk 三级缓存、DP Attention、EP 与 Router',      group: '生产级 SGLang' },
  { file: 'p3-pd-disagg.md',         slug: 'p3-pd-disagg',        part: 'Part 3.3',short: 'Prefill/Decode 分离',   title: 'Prefill / Decode 分离部署（PD Disaggregation）', subtitle: '消除首字与逐字互相干扰、Mooncake/NIXL KV 传输架构',       group: '生产级 SGLang' },
  { file: 'p4-deploy-profile.md',    slug: 'p4-deploy-profile',   part: 'Part 4',  short: '部署、Profiling 与 PR', title: 'Cookbook 部署、Profiling 分析与开源贡献',        subtitle: '生产参数配置、PyTorch/Nsight Trace 剖析与 SGLang PR 流程', group: '部署与工程实践' }
];

const UPSTREAM_URL = 'https://github.com/datawhalechina/zero-to-sglang';
const MINISGL_URL = 'https://github.com/sgl-project/mini-sglang';
const REPO_URL = 'https://github.com/Seanium/zero-to-sglang-interactive';

function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function makeMd() {
  return new MarkdownIt({
    html: true,
    linkify: false,
    typographer: false,
    highlight(str, lang) {
      if (lang && hljs.getLanguage(lang)) {
        try { return `<pre><code class="hljs language-${lang}">${hljs.highlight(str, { language: lang, ignoreIllegals: true }).value}</code></pre>`; } catch {}
      }
      return `<pre><code class="hljs">${escapeHtml(str)}</code></pre>`;
    }
  });
}

function stripFrontmatter(mdText) {
  const m = mdText.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?/);
  return m ? mdText.slice(m[0].length) : mdText;
}

function normalizeKramdownMath(rawText, forceInline = false) {
  return rawText.replace(/\$\$([\s\S]*?)\$\$/g, (match, inner, offset, full) => {
    const hasBlockEnv = /\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}/.test(inner);
    if (hasBlockEnv || inner.includes('\n')) return `\\[${inner}\\]`;
    if (forceInline) return `\\(${inner}\\)`;
    const lineStart = full.lastIndexOf('\n', offset - 1) + 1;
    let lineEnd = full.indexOf('\n', offset + match.length);
    if (lineEnd === -1) lineEnd = full.length;
    const before = full.slice(lineStart, offset).trim().replace(/^[>\s]+/, '');
    const after = full.slice(offset + match.length, lineEnd).trim();
    return (before === '' && after === '') ? `\\[${inner}\\]` : `\\(${inner}\\)`;
  });
}

function renderMarkdownProtected(rawMd, mdEngine) {
  const store = [];
  const hold = (text) => { const id = store.length; store.push(text); return `@@HOLD_${id}@@`; };
  let s = rawMd;
  s = s.replace(/(^|\n)(```[^\n]*\n[\s\S]*?\n```|~~~[^\n]*\n[\s\S]*?\n~~~)/g, (_, pre, block) => pre + hold(block));
  s = s.replace(/`[^`\n]+`/g, (m) => hold(m));
  s = normalizeKramdownMath(s, false);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => hold(m));
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => hold(m));
  s = s.replace(/\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}[\s\S]*?\\end\{\1\}/g, (m) => hold(m));
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => hold(m));
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => hold(m));
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  const mathPlaceholders = new Set();
  for (let i = 0; i < store.length; i++) {
    const v = store[i];
    if (v.startsWith('```') || v.startsWith('~~~') || v.startsWith('`')) s = s.replace(`@@HOLD_${i}@@`, () => v);
    else mathPlaceholders.add(i);
  }
  let html = mdEngine.render(s);
  for (const i of mathPlaceholders) html = html.replaceAll(`@@HOLD_${i}@@`, () => store[i]);
  return html;
}

function renderInlineProtected(rawText, mdEngine) {
  const store = [];
  let s = rawText;
  s = s.replace(/`[^`\n]+`/g, (m) => { const i = store.length; store.push({ t: m, code: true }); return `@@IH_${i}@@`; });
  s = normalizeKramdownMath(s, true);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  for (let i = 0; i < store.length; i++) if (store[i].code) s = s.replace(`@@IH_${i}@@`, () => store[i].t);
  let html = mdEngine.renderInline(s);
  for (let i = 0; i < store.length; i++) if (!store[i].code) html = html.replaceAll(`@@IH_${i}@@`, () => store[i].t);
  return html;
}

function slugify(text, used) {
  let base = text.replace(/<[^>]+>/g, '').toLowerCase().replace(/[^\p{L}\p{N}\s-]/gu, '').trim().replace(/\s+/g, '-') || 'sec';
  let id = base, n = 2;
  while (used.has(id)) id = `${base}-${n++}`;
  used.add(id);
  return id;
}

function processChapterContent(rawBody, assetPrefix, mdEngine) {
  const footnotes = [];
  const blockStore = [];
  const stashBlock = (html) => { const id = blockStore.length; blockStore.push(html); return `\n\n<div data-stash="${id}"></div>\n\n`; };
  let text = rawBody;

  text = text.replace(/!\[([^\]]*)\]\((\/?assets\/[^)]+)\)/g, (_, alt, p) => {
    const clean = p.replace(/^\/+/, '');
    const encoded = clean.split('/').map(seg => encodeURIComponent(decodeURIComponent(seg))).join('/');
    const capHtml = alt ? renderInlineProtected(alt, mdEngine) : '';
    return stashBlock(`<figure class="book-figure"><img src="${assetPrefix}${encoded}" alt="${escapeHtml(alt)}" loading="lazy" />${capHtml ? `<figcaption>${capHtml}</figcaption>` : ''}</figure>`);
  });

  text = text.replace(/<d-footnote>([\s\S]*?)<\/d-footnote>/g, (_, inner) => {
    const idx = footnotes.length + 1;
    const rendered = renderInlineProtected(inner.trim(), mdEngine);
    footnotes.push({ idx, html: rendered });
    return `<button type="button" class="fn-ref" id="fnref-${idx}" data-fn="${idx}" aria-label="注释 ${idx}">[${idx}]</button><span class="fn-inline" id="fn-inline-${idx}" hidden><strong>[注 ${idx}]</strong> ${rendered}</span>`;
  });

  function replaceBalanced(input) {
    const openRe = /<(p|h[1-6]|div)\s+markdown=(?:"1"|'1'|1)([^>]*)>/i;
    let out = input, guard = 0;
    while (guard++ < 500) {
      const m = openRe.exec(out);
      if (!m) break;
      const tag = m[1].toLowerCase(), attrs = m[2], startIdx = m.index, contentStart = startIdx + m[0].length;
      const tagTokenRe = new RegExp(`<(\\/?)${tag}\\b[^>]*>`, 'gi');
      tagTokenRe.lastIndex = contentStart;
      let depth = 1, endTagStart = -1, endTagEnd = -1, tm;
      while ((tm = tagTokenRe.exec(out)) !== null) {
        if (tm[1] === '/') { depth--; if (depth === 0) { endTagStart = tm.index; endTagEnd = tm.index + tm[0].length; break; } }
        else if (!tm[0].endsWith('/>')) depth++;
      }
      if (endTagStart === -1) break;
      const rawInner = replaceBalanced(out.slice(contentStart, endTagStart));
      let renderedInner = tag === 'div' ? renderMarkdownProtected(rawInner.trim(), mdEngine) : renderInlineProtected(rawInner.trim(), mdEngine);
      for (let i = 0; i < blockStore.length; i++) renderedInner = renderedInner.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
      out = out.slice(0, startIdx) + stashBlock(`<${tag}${attrs}>${renderedInner}</${tag}>`) + out.slice(endTagEnd);
    }
    return out;
  }
  text = replaceBalanced(text);

  text = text.replace(/\{%\s*details\s+([\s\S]*?)%\}([\s\S]*?)\{%\s*enddetails\s*%\}/g, (_, summary, body) => {
    let innerHtml = renderMarkdownProtected(body.trim(), mdEngine);
    for (let i = 0; i < blockStore.length; i++) innerHtml = innerHtml.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
    const sumHtml = renderInlineProtected(summary.trim(), mdEngine);
    return stashBlock(`<details class="problem-details"><summary>${sumHtml}</summary><div class="details-body">${innerHtml}</div></details>`);
  });

  let html = renderMarkdownProtected(text, mdEngine);
  for (let i = 0; i < blockStore.length; i++) html = html.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
  html = html.replace(/<table>([\s\S]*?)<\/table>/g, '<div class="table-wrap"><table>$1</table></div>');

  const toc = [], usedIds = new Set();
  html = html.replace(/<(h[23])>([\s\S]*?)<\/\1>/g, (_, tag, inner) => {
    let customId = null;
    let cleanInner = inner.replace(/\s*\{#([a-zA-Z0-9_-]+)\}\s*$/, (__, id) => { customId = id; return ''; });
    const id = customId || slugify(cleanInner, usedIds);
    usedIds.add(id);
    toc.push({ tag, id, text: cleanInner.replace(/<[^>]+>/g, '').trim() });
    return `<${tag} id="${id}">${cleanInner}</${tag}>`;
  });

  return { html, toc, footnotes };
}

function buildSidebar(currentSlug, assetPrefix) {
  const groups = [], gMap = new Map();
  for (const ch of CHAPTERS) {
    if (!gMap.has(ch.group)) { const arr = []; gMap.set(ch.group, arr); groups.push({ name: ch.group, items: arr }); }
    gMap.get(ch.group).push(ch);
  }
  return groups.map(g => {
    const links = g.items.map(ch => {
      const href = ch.slug === '' ? `${assetPrefix}index.html` : `${assetPrefix}${ch.slug}/`;
      return `<a class="nav-link${ch.slug === currentSlug ? ' active' : ''}" href="${href}"><span class="nav-part">${ch.part.replace('Part ', 'P')}</span><span>${ch.short}</span></a>`;
    }).join('\n');
    return `<div class="sidebar-group-title">${g.name}</div>\n${links}`;
  }).join('\n');
}

function buildPageHtml(ch, idx, rendered) {
  const isRoot = ch.slug === '';
  const assetPrefix = isRoot ? './' : '../';
  const prev = idx > 0 ? CHAPTERS[idx - 1] : null;
  const next = idx < CHAPTERS.length - 1 ? CHAPTERS[idx + 1] : null;
  const tocHtml = rendered.toc.length
    ? `<aside class="toc-sidebar" aria-label="本页目录"><div class="toc-title">本页目录</div><ul class="toc-list">${rendered.toc.map(t => `<li class="toc-${t.tag}"><a href="#${t.id}">${escapeHtml(t.text)}</a></li>`).join('')}</ul></aside>`
    : `<aside class="toc-sidebar"></aside>`;
  const footnotesHtml = rendered.footnotes.length
    ? `<section class="endnotes-section" id="footnotes"><h2>本节注释</h2><ol>${rendered.footnotes.map(f => `<li id="fn-${f.idx}">${f.html} <a class="fn-back" href="#fnref-${f.idx}">↩ 返回正文</a></li>`).join('')}</ol></section>`
    : '';
  const prevHref = prev ? (prev.slug === '' ? `${assetPrefix}index.html` : `${assetPrefix}${prev.slug}/`) : '';
  const nextHref = next ? `${assetPrefix}${next.slug}/` : '';

  return `<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>${escapeHtml(ch.title)} · Zero-to-SGLang 交互精学版</title>
  <meta name="description" content="${escapeHtml(ch.subtitle)}" />
  <link rel="stylesheet" href="${assetPrefix}assets/styles.css" />
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/highlight.js@11.10.0/styles/github-dark.min.css" />
  <script>
    window.MathJax = {
      tex: { inlineMath: [['$', '$'], ['\\\\(', '\\\\)']], displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']], processEscapes: true, tags: 'ams' },
      options: { skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'] }
    };
  </script>
  <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
</head>
<body>
  <div class="progress-bar" id="readProgress"></div>
  <header class="site-header">
    <div class="header-left">
      <button type="button" class="menu-btn" id="menuToggle" aria-label="打开章节目录">☰</button>
      <a class="brand" href="${assetPrefix}index.html">Zero-to-SGLang<span>交互精学版</span></a>
    </div>
    <div class="header-right">
      <a class="icon-btn" href="${MINISGL_URL}" target="_blank" rel="noopener">mini-sglang ↗</a>
      <a class="icon-btn" href="${UPSTREAM_URL}" target="_blank" rel="noopener">原课程 ↗</a>
      <a class="icon-btn" href="${REPO_URL}" target="_blank" rel="noopener" aria-label="GitHub 仓库" title="查看 GitHub 仓库">
        <svg viewBox="0 0 16 16" width="16" height="16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>
      </a>
      <button type="button" class="icon-btn" id="themeToggle">☾ 深色</button>
    </div>
  </header>
  <div class="sidebar-backdrop" id="sidebarBackdrop" hidden></div>
  <div class="page-shell">
    <aside class="sidebar" id="sidebarNav" aria-label="全书章节导航">${buildSidebar(ch.slug, assetPrefix)}</aside>
    <main class="article-wrap">
      <header class="chapter-header">
        <div class="chapter-kicker">${ch.part} · Zero-to-SGLang 交互精学版</div>
        <h1 class="chapter-title">${escapeHtml(ch.title)}</h1>
        <p class="chapter-subtitle">${escapeHtml(ch.subtitle)}</p>
        <div class="chapter-meta">
          <span>参考：<a href="${UPSTREAM_URL}" target="_blank" rel="noopener">datawhalechina/zero-to-sglang</a> &amp; <a href="${MINISGL_URL}" target="_blank" rel="noopener">sgl-project/mini-sglang</a></span>
        </div>
      </header>
      <article class="prose">${rendered.html}</article>
      ${footnotesHtml}
      <nav class="chapter-pager" aria-label="章节导航">
        ${prev ? `<a class="pager-card prev" href="${prevHref}"><span class="pager-dir">← 上一章 (${prev.part})</span><span class="pager-title">${prev.short}</span></a>` : '<div></div>'}
        ${next ? `<a class="pager-card next" href="${nextHref}"><span class="pager-dir">下一章 (${next.part}) →</span><span class="pager-title">${next.short}</span></a>` : '<div></div>'}
      </nav>
    </main>
    ${tocHtml}
  </div>
  <div class="lightbox" id="imgLightbox" hidden><img id="lightboxImg" src="" alt="" /></div>
  <script src="${assetPrefix}assets/app.js"></script>
  <script src="${assetPrefix}assets/widgets.js"></script>
</body>
</html>`;
}

function main() {
  const mdEngine = makeMd();
  fs.mkdirSync(path.join(OUT_DIR, 'assets'), { recursive: true });
  for (const f of ['styles.css', 'app.js', 'widgets.js']) {
    if (fs.existsSync(path.join(SRC_DIR, f))) fs.copyFileSync(path.join(SRC_DIR, f), path.join(OUT_DIR, 'assets', f));
  }
  fs.writeFileSync(path.join(OUT_DIR, '.nojekyll'), '');
  let built = 0;
  for (let i = 0; i < CHAPTERS.length; i++) {
    const ch = CHAPTERS[i];
    const srcPath = path.join(CONTENT_DIR, ch.file);
    if (!fs.existsSync(srcPath)) continue;
    const body = stripFrontmatter(fs.readFileSync(srcPath, 'utf8'));
    const isRoot = ch.slug === '';
    const rendered = processChapterContent(body, isRoot ? './' : '../', mdEngine);
    const outDir = isRoot ? OUT_DIR : path.join(OUT_DIR, ch.slug);
    fs.mkdirSync(outDir, { recursive: true });
    fs.writeFileSync(path.join(outDir, 'index.html'), buildPageHtml(ch, i, rendered));
    built++;
    console.log(`[OK] ${ch.part.padEnd(8)} -> ${path.relative(ROOT, path.join(outDir, 'index.html'))}`);
  }
  console.log(`\nBuilt ${built}/${CHAPTERS.length} chapters into docs/`);
}

main();
