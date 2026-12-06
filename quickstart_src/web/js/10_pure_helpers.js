function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }
function svgEl(tag, attrs) {
  const e = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const k in attrs) e.setAttribute(k, String(attrs[k]));
  return e;
}
function makeCrestSvg(cls) {
  const s = svgEl('svg', { class: cls, viewBox: '0 0 512 512', 'aria-hidden': 'true' });
  s.appendChild(svgEl('use', { href: '#yskn-crest' }));
  return s;
}
function put(id, text) { const e = $(id); if (e && e.textContent !== text) e.textContent = text; }
const modelName = (k, obj) => {
  if (obj && typeof obj === 'object') {
    const customLbl = langCode === 'ja' ? (obj.label_ja || obj.name_ja || obj.label) : (obj.label || obj.label_ja);
    if (customLbl && !(k in QWEN4_I18N) && !(k in KNOWN)) return String(customLbl);
  }
  if (k in QWEN4_I18N) return t(QWEN4_I18N[k][0]);
  if (k in KNOWN) return t('m_' + k);
  if (isQwen4Key(k)) return k;
  if (cfg.qwen4 && typeof cfg.qwen4 === 'object') {
    const qid = (typeof cfg.qwen4.model_id === 'string' && cfg.qwen4.model_id) || modelId() || 'Qwen4-35B-A3B';
    const prof = cfg.qwen4.profile ? ' (' + cfg.qwen4.profile + ')' : '';
    return qid + prof;
  }
  const mid = modelId();
  if (k === 'custom' && mid && mid !== 'qwen3.8-27b') return mid;
  return t('m_custom');
};
const activeModelLabel = () => (isKnownModel(cfg.model) ? cfg.model : (modelId() || 'custom'));
const modelId = () => (typeof cfg.model_id === 'string' && cfg.model_id) || (health && health.model) || '';
const inkling = () => cfg.model === 'inkling2' || /^inkling/i.test(modelId());
const gemma4 = () => cfg.model === 'gemma4' || /^gemma-?4/i.test(modelId());
const qwen4 = () => cfg.is_qwen4 === true || isQwen4Key(cfg.model) || /^qwen4/i.test(modelId()) || !!cfg.qwen4;
const emptyTitle = () => (inkling() ? L.e_title_ink : (gemma4() ? L.e_title_g4 : (qwen4() ? L.e_title_q4 : L.e_title)));
const ctxLimit = () => Number(cfg.max_context_tokens) || (health && Number(health.max_context_tokens)) || 0;
const waiting = () => phase === 'loading' || phase === 'switching';
const over = () => phase === 'failed' || phase === 'stopped' || phase === 'ended';
const quiet = () => over() || phase === 'updating';
const sleep = ms => new Promise(done => setTimeout(done, ms));
const uid = pfx => (pfx || 'n') + '_' + Date.now().toString(36) + '_' + Math.random().toString(36).slice(2, 7);

// ---- Moving-average speed smoother & progress normalizer
const speedWindow = [];
function smoothMbps(rawMbps) {
  if (typeof rawMbps !== 'number' || !Number.isFinite(rawMbps) || rawMbps <= 0) return 0;
  speedWindow.push(rawMbps);
  if (speedWindow.length > 6) speedWindow.shift();
  let sum = 0;
  for (const v of speedWindow) sum += v;
  return sum / speedWindow.length;
}
function resetSpeedWindow() { speedWindow.length = 0; }
function fmtEta(sec) {
  if (typeof sec !== 'number' || !Number.isFinite(sec) || sec <= 0) return '';
  const s = Math.round(sec);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  return h > 0 ? (h + ':' + String(m).padStart(2, '0') + ':' + String(r).padStart(2, '0')) : (m + ':' + String(r).padStart(2, '0'));
}
function normProgress(src) {
  if (!src || typeof src !== 'object') return null;
  const rawPhase = String(src.phase || src.switch_stage || '');
  const rawMbps = typeof src.mbps === 'number' ? src.mbps : (typeof src.speed_mbps === 'number' ? src.speed_mbps : 0);
  const rawEta = typeof src.eta_sec === 'number' ? src.eta_sec : (typeof src.eta_s === 'number' ? src.eta_s : null);
  const verifyFile = typeof src.verify_file === 'string' ? src.verify_file : '';
  const verifyPct = typeof src.verify_pct === 'number' && Number.isFinite(src.verify_pct) ? src.verify_pct : null;
  const bytesDone = Number(src.bytes_done) || 0;
  const bytesTotal = Number(src.bytes_total) || 0;
  let pct = typeof src.percent === 'number' && Number.isFinite(src.percent) ? src.percent : null;
  if (rawPhase === 'verifying' && verifyPct !== null) pct = verifyPct;
  else if (pct === null && bytesTotal > 0) pct = Math.min(100, (bytesDone / bytesTotal) * 100);
  return {
    phase: rawPhase,
    switching: !!src.switching || src.state === 'switching',
    switchStage: typeof src.switch_stage === 'string' ? src.switch_stage : rawPhase,
    mbps: rawMbps,
    etaSec: rawEta,
    verifyFile,
    verifyPct,
    bytesDone,
    bytesTotal,
    percent: pct,
    message: src.error || src.message || '',
    cancelRequested: !!src.cancel_requested,
  };
}
function diagStatusLabel(st) {
  const s = String(st || '').toLowerCase();
  if (s === 'green' || s === 'ok' || s === 'pass') return L.diag_st_ok;
  if (s === 'yellow' || s === 'amber' || s === 'warn' || s === 'warning') return L.diag_st_warn;
  if (s === 'red' || s === 'fail' || s === 'error') return L.diag_st_err;
  if (s === 'running') return L.diag_st_run;
  if (s === 'skip' || s === 'skipped') return L.diag_st_skip;
  return L.diag_st_wait;
}
function fmtCompactTok(n) {
  const v = Math.max(0, Math.round(Number(n) || 0));
  if (v >= 1000000) return (v / 1000000).toFixed(v >= 10000000 ? 0 : 1) + 'M';
  if (v >= 1000) return (v / 1000).toFixed(v >= 100000 ? 0 : 1) + 'K';
  return String(v);
}

// ---- Theme System (Dark / Light / High-Contrast)
const THEMES = ['dark', 'light', 'hc'];
let themeMode = (() => {
  try { const s = localStorage.getItem('yasakani_theme'); if (THEMES.includes(s)) return s; } catch (e) {}
  return window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
})();
function applyTheme() {
  if (themeMode === 'dark') document.documentElement.removeAttribute('data-theme');
  else document.documentElement.setAttribute('data-theme', themeMode);
  put('theme_btn', L['theme_' + themeMode] || themeMode);
  try { localStorage.setItem('yasakani_theme', themeMode); } catch (e) {}
}
$('theme_btn').addEventListener('click', () => {
  themeMode = THEMES[(THEMES.indexOf(themeMode) + 1) % THEMES.length];
  applyTheme();
});
$('lang_btn').addEventListener('click', () => {
  langCode = langCode === 'ja' ? 'en' : 'ja';
  L = TEXT[langCode];
  try { localStorage.setItem('yasakani_lang', langCode); } catch (e) {}
  applyLanguage();
});

// ---- Offline Zero-CDN Syntax Highlighter (DOM-only)
const HL_LANGS = {
  py: 'python', python: 'python', js: 'js', jsx: 'js', ts: 'js', tsx: 'js', javascript: 'js', typescript: 'js',
  c: 'c', h: 'c', cpp: 'c', cxx: 'c', hpp: 'c', cu: 'c', cuh: 'c', cuda: 'c', 'c++': 'c',
  rs: 'rust', rust: 'rust', go: 'go', sh: 'bash', bash: 'bash', zsh: 'bash', shell: 'bash',
  ps1: 'powershell', pwsh: 'powershell', powershell: 'powershell',
  json: 'json', html: 'html', htm: 'html', svg: 'html', xml: 'html', css: 'css', sql: 'sql', yaml: 'yaml', yml: 'yaml',
};
const HL_KW = {
  python: /^(?:and|as|assert|async|await|break|class|continue|def|del|elif|else|except|False|finally|for|from|global|if|import|in|is|lambda|None|nonlocal|not|or|pass|raise|return|True|try|while|with|yield)$/,
  js: /^(?:async|await|break|case|catch|class|const|continue|debugger|default|delete|do|else|export|extends|false|finally|for|from|function|if|import|in|instanceof|let|new|null|of|return|static|super|switch|this|throw|true|try|typeof|undefined|var|void|while|yield|interface|type)$/,
  c: /^(?:auto|break|case|char|const|continue|default|do|double|else|enum|extern|float|for|goto|if|inline|int|long|namespace|new|nullptr|operator|private|protected|public|register|return|short|signed|sizeof|static|struct|switch|template|this|throw|true|false|typedef|typename|union|unsigned|using|virtual|void|volatile|while|__global__|__device__|__host__|__shared__|__forceinline__|__restrict__|constexpr|size_t|uint8_t|uint16_t|uint32_t|uint64_t|int32_t|int64_t|float16|half|__nv_bfloat16)$/,
  rust: /^(?:as|async|await|break|const|continue|crate|dyn|else|enum|extern|false|fn|for|if|impl|in|let|loop|match|mod|move|mut|pub|ref|return|self|Self|static|struct|super|trait|true|type|unsafe|use|where|while|i32|i64|u32|u64|usize|f32|f64|bool|str|String|Vec|Option|Result)$/,
  go: /^(?:break|case|chan|const|continue|default|defer|else|fallthrough|for|func|go|goto|if|import|interface|map|package|range|return|select|struct|switch|type|var|true|false|nil|int|int64|uint64|float64|string|bool|error|byte)$/,
  bash: /^(?:if|then|else|elif|fi|for|in|do|done|while|until|case|esac|function|local|export|unset|readonly|return|exit|set|echo|printf|cd|pwd|exec|source|true|false)$/,
  powershell: /^(?:if|elseif|else|foreach|for|while|switch|function|param|return|try|catch|finally|throw|Invoke-RestMethod|ConvertTo-Json|ConvertFrom-Json|Write-Output|Set-Content|Get-Content|curl\.exe)$/i,
  sql: /^(?:SELECT|FROM|WHERE|INSERT|INTO|VALUES|UPDATE|SET|DELETE|CREATE|TABLE|ALTER|DROP|JOIN|LEFT|RIGHT|INNER|OUTER|ON|GROUP|BY|ORDER|ASC|DESC|LIMIT|OFFSET|HAVING|AS|AND|OR|NOT|NULL|IS|IN|LIKE|DISTINCT|COUNT|SUM|AVG|MIN|MAX|CASE|WHEN|THEN|ELSE|END|UNION|ALL)$/i,
  css: /^(?:display|flex|grid|color|background|border|margin|padding|position|width|height|font|top|left|right|bottom|gap|overflow|z-index|opacity|transition|transform|animation|content|cursor|align-items|justify-content|border-radius|box-sizing)$/i,
};
const HL_EXT = { python: 'py', js: 'js', c: 'cpp', rust: 'rs', go: 'go', bash: 'sh', powershell: 'ps1', json: 'json', html: 'html', css: 'css', sql: 'sql', yaml: 'yaml' };
function highlightLineInto(parent, line, langKey) {
  if (!line) return;
  const mode = HL_LANGS[(langKey || '').toLowerCase()] || '';
  if (!mode) { parent.appendChild(document.createTextNode(line)); return; }
  const kw = HL_KW[mode];
  const re = mode === 'python' || mode === 'bash' || mode === 'yaml' || mode === 'powershell'
    ? /(#[^\n]*|"(?:\\.|[^"\\])*"|'(?:''|\\.|[^'\\])*'|\$[A-Za-z_][\w:]*|\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b|@[A-Za-z_]\w*|\b[A-Za-z_][\w.-]*\b)/g
    : mode === 'json'
      ? /("(?:\\.|[^"\\])*"\s*:|"(?:\\.|[^"\\])*"|\b(?:true|false|null)\b|-?\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)/g
      : mode === 'sql'
        ? /(--[^\n]*|'(?:''|[^'])*'|\b\d+(?:\.\d+)?\b|\b[A-Za-z_]\w*\b)/g
        : mode === 'html'
          ? /(<!--[\s\S]*?-->|<\/?[A-Za-z][\w:-]*|\/?>|\b[A-Za-z-:]+(?==)|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')/g
          : /(\/\/[^\n]*|\/\*[\s\S]*?\*\/|^\s*#\s*\w+|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`|\b0x[0-9a-fA-F]+\b|\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b|\b[A-Za-z_]\w*\b)/g;
  let last = 0, m;
  while ((m = re.exec(line)) !== null) {
    if (m.index > last) parent.appendChild(document.createTextNode(line.slice(last, m.index)));
    const tok = m[0];
    let cls = '';
    if (mode === 'json') {
      if (tok.endsWith(':')) cls = 'hl-fn';
      else if (tok[0] === '"') cls = 'hl-str';
      else if (/^(?:true|false|null)$/.test(tok)) cls = 'hl-kw';
      else cls = 'hl-num';
    } else if (mode === 'html') {
      if (tok.startsWith('<!--')) cls = 'hl-com';
      else if (tok[0] === '<' || tok === '>' || tok === '/>') cls = 'hl-kw';
      else if (tok[0] === '"' || tok[0] === "'") cls = 'hl-str';
      else cls = 'hl-fn';
    } else if (tok.startsWith('//') || tok.startsWith('/*') || tok.startsWith('--') || (tok[0] === '#' && (mode === 'python' || mode === 'bash' || mode === 'yaml' || mode === 'powershell'))) {
      cls = 'hl-com';
    } else if (tok[0] === '"' || tok[0] === "'" || tok[0] === '`') {
      cls = 'hl-str';
    } else if (tok[0] === '$' || tok[0] === '@' || /^\s*#/.test(tok)) {
      cls = 'hl-type';
    } else if (/^-?(?:0x|\d)/.test(tok)) {
      cls = 'hl-num';
    } else if (kw && kw.test(tok)) {
      cls = 'hl-kw';
    } else if (/^[A-Z][A-Za-z0-9_]*$/.test(tok) && tok.length > 1) {
      cls = 'hl-type';
    }
    if (cls) parent.appendChild(el('span', cls, tok));
    else parent.appendChild(document.createTextNode(tok));
    last = re.lastIndex;
  }
  if (last < line.length) parent.appendChild(document.createTextNode(line.slice(last)));
}

function codeBlock(code, lang) {
  const normLang = (lang || '').trim();
  const lcLang = normLang.toLowerCase();
  const box = el('div', 'cb');
  const bar = el('div', 'cb-bar');
  bar.appendChild(el('span', 'cb-lang', normLang || 'text'));
  const btns = el('div', 'cb-btns');
  const isSvg = lcLang === 'svg' || (lcLang === 'xml' && /^\s*<svg\b/i.test(code));
  const isPreviewable = lcLang === 'html' || lcLang === 'htm' || isSvg;
  let pvWrap = null;
  if (isPreviewable) {
    const pvBtn = el('button', 'cb-act', L.code_preview); pvBtn.type = 'button';
    pvBtn.addEventListener('click', () => {
      if (pvWrap) {
        pvWrap.remove(); pvWrap = null;
        pvBtn.textContent = L.code_preview;
        pvBtn.classList.remove('on');
        return;
      }
      pvWrap = el('div', 'cb-preview');
      const frame = document.createElement('iframe');
      frame.className = 'cb-iframe';
      frame.setAttribute('sandbox', '');
      frame.setAttribute('referrerpolicy', 'no-referrer');
      frame.title = 'Sandboxed preview';
      frame.srcdoc = isSvg
        ? '<!doctype html><html><head><meta charset="utf-8"></head><body style="margin:0;padding:12px;background:#ffffff;color:#111111;display:flex;justify-content:center;align-items:center;min-height:100vh;box-sizing:border-box">' + code + '</body></html>'
        : (/<!doctype\b|<html\b/i.test(code) ? code : ('<!doctype html><html><head><meta charset="utf-8"></head><body style="margin:12px;background:#ffffff;color:#111111;font-family:system-ui,sans-serif">' + code + '</body></html>'));
      pvWrap.appendChild(frame);
      box.appendChild(pvWrap);
      pvBtn.textContent = L.code_hide_preview;
      pvBtn.classList.add('on');
    });
    btns.appendChild(pvBtn);
  }
  const lnBtn = el('button', 'cb-act', L.code_lines); lnBtn.type = 'button';
  lnBtn.addEventListener('click', () => box.classList.toggle('linenos'));
  const dlBtn = el('button', 'cb-act', L.code_dl); dlBtn.type = 'button';
  dlBtn.addEventListener('click', () => {
    const ext = isSvg ? 'svg' : (HL_EXT[HL_LANGS[lcLang] || ''] || 'txt');
    downloadBlob(code, 'snippet.' + ext, 'text/plain;charset=utf-8');
  });
  const cpBtn = el('button', 'copy', L.copy); cpBtn.type = 'button';
  btns.appendChild(lnBtn); btns.appendChild(dlBtn); btns.appendChild(cpBtn);
  bar.appendChild(btns);
  box.appendChild(bar);
  const pre = el('pre');
  const c = el('code');
  const lines = code.split('\n');
  for (let i = 0; i < lines.length; i++) {
    const sp = el('span', 'cl');
    highlightLineInto(sp, lines[i], normLang);
    c.appendChild(sp);
  }
  pre.appendChild(c);
  box.appendChild(pre);
  return box;
}

function downloadBlob(text, filename, mime) {
  try {
    const blob = new Blob([text], { type: mime || 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = el('a'); a.href = url; a.download = filename;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
    return true;
  } catch (e) { return false; }
}

// ---- Markdown renderer (pure DOM nodes, safe escaped links, arithmetic & table-code guards)
function codeInto(node, text) {
  text.split(/(`[^`\n]+`)/).forEach(seg => {
    if (seg.length > 2 && seg[0] === '`' && seg[seg.length - 1] === '`') node.appendChild(el('code', null, seg.slice(1, -1)));
    else if (seg) node.appendChild(document.createTextNode(seg));
  });
}
const MD_PREV_BLOCK = /[A-Za-z0-9)\]]/;
const MD_NEXT_BLOCK = /[A-Za-z0-9(\[]/;
function inlineInto(node, text) {
  const safe = String(text || '').replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '$1 ($2)');
  let i = 0, buf = '';
  const flush = () => { if (buf) { node.appendChild(document.createTextNode(buf)); buf = ''; } };
  while (i < safe.length) {
    const ch = safe[i];
    if (ch === '`') {
      let tickLen = 1;
      while (i + tickLen < safe.length && safe[i + tickLen] === '`') tickLen++;
      const delim = '`'.repeat(tickLen);
      const end = safe.indexOf(delim, i + tickLen);
      if (end > i + tickLen) {
        flush();
        node.appendChild(el('code', null, safe.slice(i + tickLen, end)));
        i = end + tickLen;
        continue;
      }
    }
    if (ch === '*' && safe[i + 1] === '*' && i + 2 < safe.length && !/\s/.test(safe[i + 2])) {
      let end = -1, p = i + 2;
      while (p < safe.length - 1) {
        if (safe[p] === '`') {
          const ce = safe.indexOf('`', p + 1);
          if (ce > p) { p = ce + 1; continue; }
        }
        if (safe[p] === '*' && safe[p + 1] === '*' && !/\s/.test(safe[p - 1])) { end = p; break; }
        p++;
      }
      if (end > i + 2) {
        flush();
        const s = el('strong');
        codeInto(s, safe.slice(i + 2, end));
        node.appendChild(s);
        i = end + 2;
        continue;
      }
    }
    if (ch === '*' && safe[i + 1] !== '*') {
      const prev = i > 0 ? safe[i - 1] : '';
      const next = i + 1 < safe.length ? safe[i + 1] : '';
      if (next && !/\s/.test(next) && !MD_PREV_BLOCK.test(prev)) {
        let end = -1, p = i + 1;
        while (p < safe.length) {
          if (safe[p] === '`') {
            const ce = safe.indexOf('`', p + 1);
            if (ce > p) { p = ce + 1; continue; }
          }
          if (safe[p] === '*' && safe[p + 1] !== '*') {
            const chPrev = safe[p - 1];
            const chNext = p + 1 < safe.length ? safe[p + 1] : '';
            if (!/\s/.test(chPrev) && !MD_NEXT_BLOCK.test(chNext)) { end = p; break; }
          }
          p++;
        }
        if (end > i + 1) {
          const inner = safe.slice(i + 1, end);
          if (!inner.includes('*')) {
            flush();
            const em = el('em');
            codeInto(em, inner);
            node.appendChild(em);
            i = end + 1;
            continue;
          }
        }
      }
    }
    buf += ch;
    i++;
  }
  flush();
}
const isRow = s => /^\s*\|.*\|\s*$/.test(s);
function rowCells(s) {
  const inner = s.trim().slice(1, -1);
  const cells = [];
  let cur = '', inCode = false, tickLen = 0;
  for (let i = 0; i < inner.length; i++) {
    const ch = inner[i];
    if (ch === '\\' && !inCode && i + 1 < inner.length && inner[i + 1] === '|') {
      cur += '|';
      i++;
      continue;
    }
    if (ch === '`') {
      let n = 1;
      while (i + n < inner.length && inner[i + n] === '`') n++;
      if (!inCode) { inCode = true; tickLen = n; }
      else if (n === tickLen) { inCode = false; tickLen = 0; }
      cur += inner.slice(i, i + n);
      i += n - 1;
      continue;
    }
    if (ch === '|' && !inCode) {
      cells.push(cur.trim());
      cur = '';
      continue;
    }
    cur += ch;
  }
  cells.push(cur.trim());
  return cells;
}
const isRule = s => isRow(s) && rowCells(s).every(c => /^:?-+:?$/.test(c));
function proseInto(node, part) {
  const lines = part.split('\n');
  let cur = null, curKind = '';
  const add = (kind, text) => {
    if (!cur || curKind !== kind) { cur = el(kind === 'q' ? 'blockquote' : 'p'); curKind = kind; node.appendChild(cur); }
    else cur.appendChild(document.createTextNode('\n'));
    inlineInto(cur, text);
  };
  for (let i = 0; i < lines.length; i++) {
    const s = lines[i].replace(/\s+$/, '');
    let m;
    if (!s) { cur = null; continue; }
    if (isRow(s) && i + 1 < lines.length && isRule(lines[i + 1]) && rowCells(lines[i + 1]).length === rowCells(s).length) {
      cur = null;
      const table = el('table'), n = rowCells(s).length;
      const row = (text, tag) => { const tr = el('tr'); rowCells(text).slice(0, n).forEach(c => { const cell = el(tag); inlineInto(cell, c); tr.appendChild(cell); }); table.appendChild(tr); };
      row(s, 'th');
      for (i += 2; i < lines.length && isRow(lines[i]); i++) row(lines[i], 'td');
      i--;
      const wrap = el('div', 'tw'); wrap.appendChild(table); node.appendChild(wrap);
      continue;
    }
    if ((m = /^ {0,3}#{1,6}\s+(.+)$/.exec(s))) { cur = null; const h = el('p', 'h'); inlineInto(h, m[1]); node.appendChild(h); continue; }
    if (/^ {0,3}(?:-{3,}|\*{3,}|_{3,})$/.test(s)) { cur = null; node.appendChild(el('hr')); continue; }
    if ((m = /^ {0,3}>\s?(.*)$/.exec(s))) { add('q', m[1]); continue; }
    if ((m = /^(\s*)[-*+]\s+(.+)$/.exec(s))) { add('p', m[1] + '• ' + m[2]); continue; }
    add('p', s);
  }
}
const painted = new WeakMap();
function renderInto(node, raw) {
  const parts = raw.split(/```/);
  let kept = painted.get(node);
  if (!kept) { kept = []; painted.set(node, kept); node.textContent = ''; }
  let same = 0;
  while (same < kept.length && same < parts.length && kept[same].text === parts[same]) same++;
  for (const old of kept.splice(same)) for (const n of old.nodes) n.remove();
  for (let i = same; i < parts.length; i++) {
    const part = parts[i], piece = document.createDocumentFragment();
    if (i % 2 === 1) {
      const nl = part.indexOf('\n');
      const header = nl >= 0 ? part.slice(0, nl).trim() : '';
      const hasLang = nl >= 0 && /^[\w+#.-]{0,20}$/.test(header);
      const code = hasLang ? part.slice(nl + 1) : part;
      piece.appendChild(codeBlock(code.replace(/\n$/, ''), hasLang ? header : ''));
    } else proseInto(piece, part);
    kept.push({ text: part, nodes: Array.from(piece.childNodes) });
    node.appendChild(piece);
  }
}

let toastTimer = null;
function showToast(msg) {
  const elT = $('toast'); if (!elT || !msg) return;
  elT.textContent = msg; elT.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { elT.hidden = true; }, 2200);
}
let modalResolve = null;
function openInputModal(title, initialValue, chips) {
  return new Promise(resolve => {
    modalResolve = resolve;
    put('im_title', title);
    put('im_ok', L.modal_ok);
    put('im_cancel', L.modal_cancel);
    const inp = $('im_input'); inp.value = initialValue || '';
    const cbox = $('im_chips'); cbox.textContent = '';
    if (Array.isArray(chips) && chips.length) {
      cbox.hidden = false;
      for (const [val, lbl] of chips) {
        const b = el('button', 'btn2', lbl); b.type = 'button'; b.style.fontSize = '12px';
        b.addEventListener('click', () => { inp.value = val; inp.focus(); });
        cbox.appendChild(b);
      }
    } else cbox.hidden = true;
    $('drawer_bg').hidden = false;
    $('input_modal').hidden = false;
    inp.focus(); inp.select();
  });
}
function closeInputModal(val) {
  if (!modalResolve) return;
  const r = modalResolve; modalResolve = null;
  $('input_modal').hidden = true;
  if ($('settings_drawer').hidden && $('model_drawer').hidden && $('confirm_modal').hidden) $('drawer_bg').hidden = true;
  r(val);
}
$('im_ok').addEventListener('click', () => closeInputModal($('im_input').value));
$('im_cancel').addEventListener('click', () => closeInputModal(null));
$('im_input').addEventListener('keydown', e => {
  if (e.key === 'Enter') { e.preventDefault(); closeInputModal($('im_input').value); }
  else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); closeInputModal(null); }
});
let confirmResolve = null;
function openConfirmModal(title, message, okLabel) {
  return new Promise(resolve => {
    confirmResolve = resolve;
    put('cm_title', title);
    put('cm_msg', message);
    put('cm_ok', okLabel || L.del_confirm_ok);
    put('cm_cancel', L.modal_cancel);
    $('drawer_bg').hidden = false;
    $('confirm_modal').hidden = false;
    $('cm_cancel').focus();
  });
}
function closeConfirmModal(ok) {
  if (!confirmResolve) return;
  const r = confirmResolve; confirmResolve = null;
  $('confirm_modal').hidden = true;
  if ($('settings_drawer').hidden && $('model_drawer').hidden && $('input_modal').hidden) $('drawer_bg').hidden = true;
  r(!!ok);
}
$('cm_ok').addEventListener('click', () => closeConfirmModal(true));
$('cm_cancel').addEventListener('click', () => closeConfirmModal(false));

// ---- Copy delegation
async function copyText(btn, node) {
  let done = false;
  let txt = '';
  if (typeof node === 'string') txt = node;
  else {
    const cls = node.querySelectorAll ? node.querySelectorAll('.cl') : [];
    txt = cls.length ? Array.from(cls).map(s => s.textContent).join('\n') : node.textContent;
  }
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) { await navigator.clipboard.writeText(txt); done = true; }
  } catch (e) { done = false; }
  if (!done && typeof node !== 'string') {
    try { const r = document.createRange(); r.selectNodeContents(node); const s = window.getSelection(); s.removeAllRanges(); s.addRange(r); } catch (e) {}
  }
  const orig = btn.textContent;
  btn.textContent = done ? L.copied : L.copy_fail;
  if (done) showToast(L.toast_copied);
  setTimeout(() => { btn.textContent = orig; }, done ? 1500 : 4000);
}
document.addEventListener('click', e => {
  const b = e.target instanceof Element ? e.target.closest('button.copy') : null;
  if (!b) return;
  const box = b.closest('.cb');
  const node = b.dataset.from ? $(b.dataset.from) : (box ? box.querySelector('pre') : b.parentNode.querySelector('pre'));
  if (node) copyText(b, node);
});

// ---- IndexedDB + localStorage fallback for Tree Conversations
const DB_NAME = 'yasakani_db_v2', DB_STORE = 'chats', LEGACY_KEY = 'yasakani_chats_v1', FALLBACK_KEY = 'yasakani_chats_v2';
let idb = null;
function openDB() {
  return new Promise(resolve => {
    if (!window.indexedDB) { resolve(null); return; }
    try {
      const req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = () => { if (!req.result.objectStoreNames.contains(DB_STORE)) req.result.createObjectStore(DB_STORE, { keyPath: 'id' }); };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch (e) { resolve(null); }
  });
}
async function dbGetAll() {
  if (idb) {
    try {
      const list = await new Promise((res, rej) => {
        const tx = idb.transaction(DB_STORE, 'readonly');
        const r = tx.objectStore(DB_STORE).getAll();
        r.onsuccess = () => res(Array.isArray(r.result) ? r.result : []);
        r.onerror = () => rej(r.error);
      });
      return list.sort((a, b) => (b.pinned ? 1 : 0) - (a.pinned ? 1 : 0) || (b.at || 0) - (a.at || 0));
    } catch (e) {}
  }
  try {
    const raw = localStorage.getItem(FALLBACK_KEY);
    const arr = raw ? JSON.parse(raw) : [];
    return Array.isArray(arr) ? arr.sort((a, b) => (b.pinned ? 1 : 0) - (a.pinned ? 1 : 0) || (b.at || 0) - (a.at || 0)) : [];
  } catch (e) { return []; }
}
function stripHeavyImageUris(chatObj) {
  const clone = JSON.parse(JSON.stringify(chatObj));
  for (const k in (clone.nodes || {})) {
    const nd = clone.nodes[k];
    if (nd && Array.isArray(nd.images)) {
      nd.images = nd.images.map(im => ({ name: im.name || 'image', thumb: im.thumb || '', size: im.size || 0 }));
    }
  }
  return clone;
}
async function dbPut(chatObj) {
  if (idb) {
    try {
      await new Promise((res, rej) => {
        const tx = idb.transaction(DB_STORE, 'readwrite');
        tx.objectStore(DB_STORE).put(chatObj);
        tx.oncomplete = () => res();
        tx.onerror = () => rej(tx.error);
      });
      return;
    } catch (e) {}
  }
  try {
    const compact = stripHeavyImageUris(chatObj);
    const arr = (await dbGetAll()).filter(x => x.id !== compact.id);
    arr.unshift(compact);
    localStorage.setItem(FALLBACK_KEY, JSON.stringify(arr.slice(0, 60)));
  } catch (e) {}
}
async function dbDelete(id) {
  if (idb) {
    try {
      await new Promise((res, rej) => {
        const tx = idb.transaction(DB_STORE, 'readwrite');
        tx.objectStore(DB_STORE).delete(id);
        tx.oncomplete = () => res();
        tx.onerror = () => rej(tx.error);
      });
      return;
    } catch (e) {}
  }
  try {
    const arr = (await dbGetAll()).filter(x => x.id !== id);
    localStorage.setItem(FALLBACK_KEY, JSON.stringify(arr));
  } catch (e) {}
}
function migrateLegacyTurns(entry) {
  const nodes = {}, rootChildren = [];
  let prevId = null;
  for (const m of (entry.turns || [])) {
    const uId = uid('u'), aId = uid('a');
    nodes[uId] = { id: uId, parentId: prevId, role: 'user', text: m.u || '', files: Array.isArray(m.f) ? m.f : [], imgNames: [], children: [aId], activeChild: 0 };
    nodes[aId] = { id: aId, parentId: uId, role: 'assistant', text: m.a || '', reasoning: m.r || '', thinkMs: 0, stats: null, children: [], activeChild: 0 };
    if (prevId === null) rootChildren.push(uId);
    else nodes[prevId].children.push(uId);
    prevId = aId;
  }
  return { id: entry.id || uid('c'), title: entry.title || 'Chat', at: entry.at || Date.now(), pinned: false, tag: 'General', sys: entry.sys || '', nodes, rootChildren, activeRoot: 0 };
}
async function migrateLegacyStore() {
  try {
    const raw = localStorage.getItem(LEGACY_KEY);
    if (!raw) return;
    const arr = JSON.parse(raw);
    if (Array.isArray(arr)) {
      for (const item of arr) {
        if (item && item.id && Array.isArray(item.turns)) await dbPut(migrateLegacyTurns(item));
      }
    }
    localStorage.removeItem(LEGACY_KEY);
  } catch (e) {}
}

// ---- Tree Conversation State
let savedChats = [];
let activeChat = null;       // {id, title, at, pinned, tag, sys, nodes, rootChildren, activeRoot}
let sbFilter = 'All', sbQuery = '';
let branchParentId = undefined;  // undefined = normal append at leaf; null = new root branch; string = sibling under parentId
let runtimeImageMap = new Map(); // nodeId -> [{name, uri, thumb, size}] (thumbnails also persisted on nodes in IndexedDB)

function makeEmptyChat() {
  return { id: '', title: '', at: Date.now(), pinned: false, tag: 'General', sys: $('sys_prompt').value || '', nodes: {}, rootChildren: [], activeRoot: 0 };
}
function activePath(chat) {
  if (!chat || !chat.rootChildren.length) return [];
  const path = [];
  let curId = chat.rootChildren[Math.max(0, Math.min(chat.activeRoot || 0, chat.rootChildren.length - 1))];
  while (curId && chat.nodes[curId]) {
    const nd = chat.nodes[curId];
    path.push(nd);
    if (!nd.children || !nd.children.length) break;
    const idx = Math.max(0, Math.min(nd.activeChild || 0, nd.children.length - 1));
    curId = nd.children[idx];
  }
  return path;
}
function chatAllText(chat) {
  let out = (chat.title || '') + ' ' + (chat.tag || '') + ' ';
  for (const k in (chat.nodes || {})) out += (chat.nodes[k].text || '') + ' ';
  return out.toLowerCase();
}
function buildFullPrompt(text, files) {
  if (!files || !files.length) return text;
  const blocks = files.map(f => '```' + (f.ext || '') + '\n# ' + f.name + '\n' + f.text.replace(/\n$/, '') + '\n```');
  return blocks.join('\n\n') + (text ? '\n\n' + text : '');
}
function buildApiMessages(chat, upToParentId) {
  const path = activePath(chat);
  const slice = [];
  if (upToParentId === null) return [];
  for (const nd of path) {
    slice.push(nd);
    if (upToParentId !== undefined && nd.id === upToParentId) break;
  }
  return slice.map(nd => {
    if (nd.role === 'user') {
      const full = buildFullPrompt(nd.text || '', nd.files || []);
      const storedImgs = Array.isArray(nd.images)
        ? nd.images.filter(a => a && typeof (a.uri || a.thumb) === 'string' && (a.uri || a.thumb).startsWith('data:image/'))
            .map(a => ({ name: a.name || 'image', uri: a.uri || a.thumb }))
        : [];
      const rawImgs = runtimeImageMap.get(nd.id) || storedImgs;
      const imgs = vision ? rawImgs : [];
      if (imgs.length) {
        return { role: 'user', content: imgs.map(a => ({ type: 'image_url', image_url: { url: a.uri } })).concat(full ? [{ type: 'text', text: full }] : []) };
      }
      return { role: 'user', content: full };
    }
    return { role: 'assistant', content: nd.text || '' };
  });
}

async function persistActiveChat() {
  if (!activeChat || !activeChat.rootChildren.length) return;
  if (!activeChat.id) activeChat.id = uid('c');
  if (!activeChat.title) {
    const first = activeChat.nodes[activeChat.rootChildren[0]];
    const raw = (first && (first.text || (first.files && first.files[0] && first.files[0].name))) || 'Chat';
    activeChat.title = raw.replace(/\s+/g, ' ').trim().slice(0, 44) || 'Chat';
  }
  activeChat.at = Date.now();
  activeChat.sys = $('sys_prompt').value || '';
  await dbPut(activeChat);
  savedChats = await dbGetAll();
  paintSidebar();
}

// ---- Prompt Presets, Sampling & Structured Output (response_format)
const DEFAULT_PRESETS = [
  { id: 'default', name: { ja: '標準アシスタント', en: 'Default Assistant' }, sys: '', temp: '', top_p: '', top_k: '', min_p: '', rf: 'text' },
  { id: 'coder', name: { ja: 'シニア開発者', en: 'Senior Coder' }, sys: 'You are a pragmatic senior software engineer. Write clean, production-grade code with concise explanations and edge-case checks.', temp: '0.2', top_p: '0.9', top_k: '', min_p: '', rf: 'text' },
  { id: 'math', name: { ja: '数学・推論', en: 'Olympiad Math' }, sys: 'Solve mathematically with rigorous step-by-step derivations, verify every step, and clearly box the final answer.', temp: '0.1', top_p: '0.95', top_k: '', min_p: '', rf: 'text' },
  { id: 'translate', name: { ja: '精密翻訳', en: 'Precision Translator' }, sys: 'Translate accurately between Japanese and English while preserving technical terminology, nuance, and formatting. Output only the translation.', temp: '0.2', top_p: '0.9', top_k: '', min_p: '', rf: 'text' },
  { id: 'json', name: { ja: 'JSON 抽出器', en: 'Strict JSON Extractor' }, sys: 'Extract structured data from the user input and return strictly valid JSON matching the schema with no surrounding markdown.', temp: '0', top_p: '', top_k: '', min_p: '', rf: 'json_object' },
];
const EXAMPLE_SCHEMA = JSON.stringify({
  name: 'analysis_result',
  strict: true,
  schema: {
    type: 'object',
    properties: {
      summary: { type: 'string' },
      sentiment: { type: 'string', enum: ['positive', 'neutral', 'negative'] },
      key_points: { type: 'array', items: { type: 'string' } },
      confidence: { type: 'number' },
    },
    required: ['summary', 'sentiment', 'key_points', 'confidence'],
    additionalProperties: false,
  },
}, null, 2);

let customPresets = (() => {
  try { const r = localStorage.getItem('yasakani_presets_v1'); const a = r ? JSON.parse(r) : []; return Array.isArray(a) ? a : []; } catch (e) { return []; }
})();
let activePresetId = 'default';

function getRfMode() {
  const checked = document.querySelector('input[name="rf_mode"]:checked');
  return checked ? checked.value : 'text';
}
function setRfMode(mode) {
  for (const r of document.querySelectorAll('input[name="rf_mode"]')) r.checked = (r.value === mode);
  $('rf_schema_box').hidden = mode !== 'json_schema';
  $('rf_badge').hidden = mode === 'text';
  $('rf_badge').textContent = mode === 'json_schema' ? 'JSON Schema' : 'JSON';
  validateSchemaInput();
}
function validateSchemaInput() {
  const mode = getRfMode();
  if (mode !== 'json_schema') { put('rf_err', ''); return true; }
  const raw = $('rf_schema_in').value.trim();
  if (!raw) { $('rf_valid_badge').className = 'badge yellow'; put('rf_valid_badge', L.rf_invalid); put('rf_err', ''); return false; }
  try {
    const o = JSON.parse(raw);
    if (!o || typeof o !== 'object') throw new Error('must be object');
    $('rf_valid_badge').className = 'badge green'; put('rf_valid_badge', L.rf_valid); put('rf_err', '');
    return true;
  } catch (e) {
    $('rf_valid_badge').className = 'badge red'; put('rf_valid_badge', L.rf_invalid); put('rf_err', e.message);
    return false;
  }
}
function paintPresets() {
  const bar = $('preset_bar'); bar.textContent = '';
  const all = DEFAULT_PRESETS.concat(customPresets);
  for (const p of all) {
    const label = typeof p.name === 'object' ? (p.name[langCode] || p.name.en) : p.name;
    const b = el('button', 'btn2' + (p.id === activePresetId ? ' on' : ''), label);
    b.type = 'button'; b.style.fontSize = '12px';
    b.addEventListener('click', () => {
      activePresetId = p.id;
      $('sys_prompt').value = p.sys || '';
      $('temp_in').value = p.temp !== undefined ? p.temp : '';
      $('top_p_in').value = p.top_p !== undefined ? p.top_p : '';
      $('top_k_in').value = p.top_k !== undefined ? p.top_k : '';
      $('min_p_in').value = p.min_p !== undefined ? p.min_p : '';
      setRfMode(p.rf || 'text');
      if (p.schema) $('rf_schema_in').value = p.schema;
      updateTempLabel();
      paintPresets();
    });
    bar.appendChild(b);
    if (p.custom) {
      const x = el('button', 'sb-act', '×'); x.type = 'button';
      x.addEventListener('click', () => {
        customPresets = customPresets.filter(c => c.id !== p.id);
        try { localStorage.setItem('yasakani_presets_v1', JSON.stringify(customPresets)); } catch (e) {}
        if (activePresetId === p.id) activePresetId = 'default';
        paintPresets();
      });
      bar.appendChild(x);
    }
  }
  const cur = all.find(p => p.id === activePresetId) || DEFAULT_PRESETS[0];
  put('preset_badge', typeof cur.name === 'object' ? (cur.name[langCode] || cur.name.en) : cur.name);
}
function updateTempLabel() {
  put('temp_val_lbl', $('temp_in').value === '' ? 'auto' : $('temp_in').value);
}
$('temp_in').addEventListener('input', updateTempLabel);
for (const r of document.querySelectorAll('input[name="rf_mode"]')) r.addEventListener('change', () => setRfMode(getRfMode()));
$('rf_schema_in').addEventListener('input', validateSchemaInput);
$('rf_example_btn').addEventListener('click', () => { $('rf_schema_in').value = EXAMPLE_SCHEMA; validateSchemaInput(); });
$('preset_save_btn').addEventListener('click', () => {
  const nm = $('preset_name_in').value.trim();
  if (!nm) return;
  const entry = {
    id: uid('pr'), name: nm, custom: true, sys: $('sys_prompt').value,
    temp: $('temp_in').value, top_p: $('top_p_in').value, top_k: $('top_k_in').value, min_p: $('min_p_in').value,
    rf: getRfMode(), schema: $('rf_schema_in').value,
  };
  customPresets.push(entry);
  activePresetId = entry.id;
  $('preset_name_in').value = '';
  try { localStorage.setItem('yasakani_presets_v1', JSON.stringify(customPresets)); } catch (e) {}
  paintPresets();
});
$('sd_reset_btn').addEventListener('click', () => {
  activePresetId = 'default';
  $('sys_prompt').value = '';
  for (const id of ['temp_in', 'top_p_in', 'top_k_in', 'min_p_in', 'max_tok_in', 'seed_in', 'stop_in']) $(id).value = '';
  $('think_budget_in').value = '0';
  setRfMode('text');
  updateTempLabel();
  paintPresets();
});

