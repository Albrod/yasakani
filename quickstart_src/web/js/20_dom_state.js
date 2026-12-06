// ---- Drawers
function openDrawer(id) {
  closeDrawers();
  $('drawer_bg').hidden = false;
  $(id).hidden = false;
  if (id === 'model_drawer' && !quiet()) {
    Promise.all([loadConfig(), fetchSetupState()]).then(() => { modelsShown = null; refresh(); });
  }
}
function closeDrawers() {
  highlightVisionInDrawer = false;
  $('drawer_bg').hidden = true;
  $('settings_drawer').hidden = true;
  $('model_drawer').hidden = true;
  $('loop_pop').hidden = true;
  $('loop_pill').setAttribute('aria-expanded', 'false');
}
$('drawer_bg').addEventListener('click', () => {
  if (!$('input_modal').hidden) { closeInputModal(null); return; }
  if (!$('confirm_modal').hidden) { closeConfirmModal(false); return; }
  closeDrawers();
});
$('open_settings').addEventListener('click', () => openDrawer('settings_drawer'));
$('close_settings').addEventListener('click', closeDrawers);
$('sd_done_btn').addEventListener('click', closeDrawers);
$('state').addEventListener('click', () => openDrawer('model_drawer'));
$('vram_pill').addEventListener('click', () => showTab('diag'));
$('close_model').addEventListener('click', closeDrawers);

// ---- Sidebar: Search, Folder/Tag Filters, Pin, Rename, Tag, Delete, Import/Export
function allTags() {
  const base = ['All', 'Pinned', 'Coding', 'Math', 'General'];
  const extra = new Set();
  for (const c of savedChats) if (c.tag && !base.includes(c.tag)) extra.add(c.tag);
  return base.concat(Array.from(extra).sort());
}
function filterLabel(k) {
  const map = { All: L.sb_all, Pinned: L.sb_pinned, Coding: L.sb_coding, Math: L.sb_math, General: L.sb_general };
  return map[k] || k;
}
function paintSidebar() {
  const fbox = $('sb_filters'); fbox.textContent = '';
  for (const f of allTags()) {
    const b = el('button', 'sb-pill' + (sbFilter === f ? ' on' : ''), filterLabel(f));
    b.type = 'button';
    b.addEventListener('click', () => { sbFilter = f; paintSidebar(); });
    fbox.appendChild(b);
  }
  const list = $('sb_list'); list.textContent = '';
  const q = sbQuery.trim().toLowerCase();
  const filtered = savedChats.filter(c => {
    if (sbFilter === 'Pinned' && !c.pinned) return false;
    if (sbFilter !== 'All' && sbFilter !== 'Pinned' && (c.tag || 'General') !== sbFilter) return false;
    if (q && !chatAllText(c).includes(q)) return false;
    return true;
  });
  if (!filtered.length) {
    list.appendChild(el('div', 'hint', L.sb_empty));
    return;
  }
  for (const item of filtered) {
    const card = el('div', 'sb-item' + (activeChat && activeChat.id === item.id ? ' active' : ''));
    const top = el('div', 'sb-item-row');
    const title = el('span', 'sb-item-title', (item.pinned ? '★ ' : '') + (item.title || 'Chat'));
    top.appendChild(title);
    const acts = el('div', 'sb-item-acts');
    const pinB = el('button', 'sb-act' + (item.pinned ? ' pinned' : ''), '★'); pinB.type = 'button'; pinB.title = L.sb_pin;
    pinB.addEventListener('click', async ev => {
      ev.stopPropagation();
      item.pinned = !item.pinned;
      if (activeChat && activeChat.id === item.id) activeChat.pinned = item.pinned;
      await dbPut(item); savedChats = await dbGetAll(); paintSidebar();
    });
    const renB = el('button', 'sb-act', '✎'); renB.type = 'button'; renB.title = L.sb_rename;
    renB.addEventListener('click', async ev => {
      ev.stopPropagation();
      const next = await openInputModal(L.sb_rename_prompt, item.title || '', null);
      if (next && next.trim()) {
        item.title = next.trim().slice(0, 60);
        if (activeChat && activeChat.id === item.id) { activeChat.title = item.title; put('chat_title_now', item.title); }
        await dbPut(item); savedChats = await dbGetAll(); paintSidebar();
      }
    });
    const tagB = el('button', 'sb-act', '#'); tagB.type = 'button'; tagB.title = L.sb_tag;
    tagB.addEventListener('click', async ev => {
      ev.stopPropagation();
      const tagChips = [['General', L.sb_general], ['Coding', L.sb_coding], ['Math', L.sb_math]];
      const next = await openInputModal(L.sb_tag_prompt, item.tag || 'General', tagChips);
      if (next && next.trim()) {
        item.tag = next.trim().slice(0, 24);
        if (activeChat && activeChat.id === item.id) activeChat.tag = item.tag;
        await dbPut(item); savedChats = await dbGetAll(); paintSidebar();
      }
    });
    const delB = el('button', 'sb-act', '✕'); delB.type = 'button'; delB.title = L.sb_delete;
    delB.addEventListener('click', async ev => {
      ev.stopPropagation();
      const ok = await openConfirmModal(L.del_chat_title, t('del_chat_msg', { t: item.title || 'Chat' }), L.del_confirm_ok);
      if (!ok) return;
      await dbDelete(item.id);
      savedChats = await dbGetAll();
      if (activeChat && activeChat.id === item.id) startNewChat();
      else paintSidebar();
    });
    acts.appendChild(pinB); acts.appendChild(renB); acts.appendChild(tagB); acts.appendChild(delB);
    top.appendChild(acts);
    card.appendChild(top);
    const meta = el('div', 'sb-item-meta');
    const rawTag = item.tag || 'General';
    const tagDisp = rawTag === 'General' ? L.sb_general : rawTag === 'Coding' ? L.sb_coding : rawTag === 'Math' ? L.sb_math : rawTag;
    meta.appendChild(el('span', null, tagDisp));
    const cnt = Object.keys(item.nodes || {}).length;
    meta.appendChild(el('span', null, new Date(item.at || Date.now()).toLocaleDateString() + ' · ' + Math.ceil(cnt / 2)));
    card.appendChild(meta);
    card.addEventListener('click', () => loadChat(item));
    list.appendChild(card);
  }
}
$('sb_search').addEventListener('input', e => { sbQuery = e.target.value; paintSidebar(); });
$('sb_toggle').addEventListener('click', () => $('sidebar').classList.toggle('collapsed'));

function loadChat(item) {
  if (busy) busy.abort(); busy = null;
  branchParentId = undefined; $('branch_banner').hidden = true;
  activeChat = JSON.parse(JSON.stringify(item));
  $('sys_prompt').value = activeChat.sys || '';
  put('chat_title_now', activeChat.title || '');
  clearImages(); attachedFiles = []; paintImages();
  renderChatTree();
  paintSidebar();
  refresh();
}
function startNewChat() {
  if (busy) busy.abort(); busy = null;
  branchParentId = undefined; $('branch_banner').hidden = true;
  activeChat = makeEmptyChat();
  put('chat_title_now', '');
  attachedFiles = []; clearImages(); meterEnd(0);
  showEmpty(); paintSidebar(); refresh();
  if (tab === 'chat') $('box').focus();
}
$('fresh').addEventListener('click', startNewChat);
$('branch_cancel').addEventListener('click', () => { branchParentId = undefined; $('branch_banner').hidden = true; });

// Import / Export (JSON backup, JSONL training/log, Markdown)
$('btn_exp_json').addEventListener('click', () => {
  const payload = { version: 2, exported_at: new Date().toISOString(), chats: savedChats };
  downloadBlob(JSON.stringify(payload, null, 2), 'yasakani_chats_' + new Date().toISOString().slice(0, 10) + '.json', 'application/json;charset=utf-8');
});
$('btn_exp_jsonl').addEventListener('click', () => {
  const src = activeChat && activeChat.rootChildren.length ? [activeChat] : savedChats;
  const lines = [];
  for (const c of src) {
    const msgs = [];
    if (c.sys) msgs.push({ role: 'system', content: c.sys });
    for (const nd of activePath(c)) msgs.push({ role: nd.role, content: nd.role === 'user' ? buildFullPrompt(nd.text || '', nd.files || []) : (nd.text || '') });
    if (msgs.length) lines.push(JSON.stringify({ id: c.id, title: c.title, tag: c.tag || 'General', messages: msgs }));
  }
  if (lines.length) downloadBlob(lines.join('\n') + '\n', 'yasakani_chats_' + new Date().toISOString().slice(0, 10) + '.jsonl', 'application/x-ndjson;charset=utf-8');
});
$('export_md').addEventListener('click', async () => {
  const path = activePath(activeChat);
  if (!path.length) return;
  const lines = ['# ' + (activeChat.title || 'YASAKANI Chat'), ''];
  if ($('sys_prompt').value.trim()) lines.push('> System: ' + $('sys_prompt').value.trim(), '');
  for (const nd of path) {
    lines.push('## ' + (nd.role === 'user' ? L.me : L.ai), '');
    if (nd.role === 'user') lines.push(buildFullPrompt(nd.text || '', nd.files || ''), '');
    else {
      if (nd.reasoning) lines.push('<details><summary>Thinking</summary>', '', nd.reasoning, '', '</details>', '');
      lines.push(nd.text || '', '');
    }
  }
  const md = lines.join('\n');
  if (!downloadBlob(md, 'yasakani_chat_' + new Date().toISOString().slice(0, 10) + '.md', 'text/markdown;charset=utf-8')) {
    try { if (navigator.clipboard) await navigator.clipboard.writeText(md); } catch (e) {}
  }
});
$('btn_import').addEventListener('click', () => $('pick_import').click());
$('pick_import').addEventListener('change', async e => {
  const f = e.target.files && e.target.files[0];
  e.target.value = '';
  if (!f) return;
  const raw = await f.text();
  let count = 0;
  try {
    if (f.name.endsWith('.jsonl')) {
      for (const ln of raw.split('\n').filter(s => s.trim())) {
        const o = JSON.parse(ln);
        if (o && Array.isArray(o.messages)) {
          const turns = [];
          let sys = '';
          for (let i = 0; i < o.messages.length; i++) {
            const m = o.messages[i];
            if (m.role === 'system') sys = m.content || '';
            else if (m.role === 'user') {
              const next = o.messages[i + 1];
              const ans = next && next.role === 'assistant' ? (i++, next.content || '') : '';
              turns.push({ u: m.content || '', f: [], r: '', a: ans });
            }
          }
          const c = migrateLegacyTurns({ id: uid('c'), title: o.title || 'Imported', sys, turns });
          if (o.tag) c.tag = o.tag;
          await dbPut(c); count++;
        }
      }
    } else {
      const parsed = JSON.parse(raw);
      const arr = Array.isArray(parsed) ? parsed : (Array.isArray(parsed.chats) ? parsed.chats : [parsed]);
      for (const item of arr) {
        if (!item || typeof item !== 'object') continue;
        if (item.nodes && Array.isArray(item.rootChildren)) {
          const copy = Object.assign({}, item, { id: item.id || uid('c') });
          await dbPut(copy); count++;
        } else if (Array.isArray(item.turns)) {
          await dbPut(migrateLegacyTurns(item)); count++;
        }
      }
    }
    savedChats = await dbGetAll();
    paintSidebar();
    imgNote(t('sb_imported', { n: count }));
    showToast(t('sb_imported', { n: count }));
    setTimeout(() => imgNote(''), 3000);
  } catch (err) {
    imgNote(L.sb_imp_err + err.message);
  }
});

// ---- Tree Conversation Rendering, Scroll-Yank Guard, Context Meter & Branching
const nearBottom = () => { const m = $('main'); return m.scrollHeight - m.scrollTop - m.clientHeight < 140; };
const toBottom = () => { const m = $('main'); m.scrollTop = m.scrollHeight; };
let autoScrollSticky = true;
function updateScrollGuard() {
  const m = $('main');
  if (!m) return;
  const gapPx = m.scrollHeight - m.scrollTop - m.clientHeight;
  const atBottom = gapPx < 90;
  autoScrollSticky = atBottom;
  const btn = $('jump_bottom');
  if (btn) btn.hidden = atBottom || m.scrollHeight <= m.clientHeight + 120;
}
$('main').addEventListener('scroll', updateScrollGuard, { passive: true });
$('jump_bottom').addEventListener('click', () => {
  autoScrollSticky = true;
  const m = $('main');
  if (m && m.scrollTo) m.scrollTo({ top: m.scrollHeight, behavior: 'smooth' });
  else toBottom();
  $('jump_bottom').hidden = true;
});

function estimateChatTokens() {
  const path = activePath(activeChat);
  let baseTok = 0, exact = false, afterIdx = -1;
  for (let i = path.length - 1; i >= 0; i--) {
    const nd = path[i];
    if (nd.role === 'assistant' && nd.stats && (nd.stats.promptTok || nd.stats.genTok)) {
      baseTok = (Number(nd.stats.promptTok) || 0) + (Number(nd.stats.genTok) || 0);
      exact = true;
      afterIdx = i;
      break;
    }
  }
  let extraChars = 0;
  if (!exact) {
    extraChars += ($('sys_prompt').value || '').length;
    for (const nd of path) {
      extraChars += (nd.text || '').length;
      if (nd.files) for (const f of nd.files) extraChars += (f.text || '').length;
    }
  } else {
    for (let i = afterIdx + 1; i < path.length; i++) {
      extraChars += (path[i].text || '').length;
      if (path[i].files) for (const f of path[i].files) extraChars += (f.text || '').length;
    }
  }
  const boxEl = $('box');
  if (boxEl && boxEl.value) extraChars += boxEl.value.length;
  for (const f of attachedFiles) extraChars += (f.text || '').length;
  const extraTok = extraChars > 0 ? Math.ceil(extraChars / 3.2) : 0;
  return { used: baseTok + extraTok, exact: exact && extraTok === 0 };
}
function paintContextMeter() {
  const wrap = $('ctx_meter');
  if (!wrap) return;
  const maxCtx = ctxLimit();
  const { used, exact } = estimateChatTokens();
  if (!maxCtx && !used) { wrap.hidden = true; return; }
  wrap.hidden = false;
  const pct = maxCtx > 0 ? Math.min(100, (used / maxCtx) * 100) : 0;
  const cls = maxCtx > 0 ? (pct >= 92 ? 'err' : pct >= 80 ? 'warn' : '') : '';
  wrap.className = 'ctx-meter' + (cls ? ' ' + cls : '');
  $('ctx_meter_bar').style.width = (maxCtx > 0 ? pct.toFixed(1) : '0') + '%';
  const pfx = exact ? '' : '~';
  put('ctx_meter_txt', maxCtx > 0 ? ('CTX ' + pfx + fmtCompactTok(used) + ' / ' + fmtCompactTok(maxCtx)) : ('CTX ' + pfx + fmtCompactTok(used)));
  wrap.title = maxCtx > 0 ? t('ctx_meter_tip', { u: fmt(used), m: fmt(maxCtx), p: pct.toFixed(1) }) : t('ctx_meter_est', { u: fmt(used) });
}

function showEmpty() {
  const log = $('log'); log.textContent = '';
  const box = el('div', 'empty');
  const crestWrap = el('div', 'empty-crest');
  crestWrap.appendChild(el('span', 'empty-crest-ring'));
  crestWrap.appendChild(makeCrestSvg('crest-hero'));
  box.appendChild(crestWrap);
  box.appendChild(el('h1', null, emptyTitle()));
  box.appendChild(el('p', null, L.e_sub));
  const tries = el('div', 'tries');
  L.tries.forEach((s, idx) => {
    const [label, prompt] = Array.isArray(s) ? s : [s, s];
    const b = el('button'); b.type = 'button'; b.disabled = !ready;
    const top = el('span', 'try-top');
    top.appendChild(el('span', null, String(idx + 1).padStart(2, '0')));
    top.appendChild(el('span', null, '↗'));
    b.appendChild(top);
    b.appendChild(el('span', 'try-txt', label));
    b.addEventListener('click', () => { if (!busy && !bench && ready) { $('box').value = prompt; send(); } });
    tries.appendChild(b);
  });
  box.appendChild(tries);
  log.appendChild(box);
  $('jump_bottom').hidden = true;
  autoScrollSticky = true;
  paintContextMeter();
}

function makeBranchNav(siblings, currentIdx, onSwitch) {
  if (!siblings || siblings.length <= 1) return null;
  const nav = el('span', 'branch-nav');
  const prev = el('button', null, '‹'); prev.type = 'button'; prev.disabled = currentIdx <= 0;
  const lbl = el('span', null, (currentIdx + 1) + ' / ' + siblings.length);
  const next = el('button', null, '›'); next.type = 'button'; next.disabled = currentIdx >= siblings.length - 1;
  prev.addEventListener('click', () => onSwitch(currentIdx - 1));
  next.addEventListener('click', () => onSwitch(currentIdx + 1));
  nav.appendChild(prev); nav.appendChild(lbl); nav.appendChild(next);
  return nav;
}

function makeStampEl(stats) {
  if (!stats) return null;
  const stamp = el('div', 'stamp');
  if (stats.tps) { const s = el('span'); s.appendChild(el('b', null, stats.tps.toFixed(1))); s.appendChild(document.createTextNode(' tok/s')); stamp.appendChild(s); }
  if (stats.ttftMs) stamp.appendChild(el('span', null, 'TTFT ' + Math.round(stats.ttftMs) + ' ms'));
  if (stats.tau) stamp.appendChild(el('span', null, 'τ=' + stats.tau.toFixed(2)));
  if (stats.cached) stamp.appendChild(el('span', null, 'cache ' + fmt(stats.cached) + ' tok'));
  if (stats.genTok) stamp.appendChild(el('span', null, t('s_tok', { n: fmt(stats.genTok) })));
  if (stats.secs) stamp.appendChild(el('span', null, t('s_sec', { n: stats.secs.toFixed(2) })));
  return stamp;
}

function renderChatTree(scrollToEnd) {
  const log = $('log'); log.textContent = '';
  const path = activePath(activeChat);
  if (!path.length) { showEmpty(); return; }
  path.forEach((nd, pathIdx) => {
    const isMe = nd.role === 'user';
    const turn = el('div', 'turn ' + (isMe ? 'me' : 'ai'));
    const head = el('div', 'turn-head');
    if (!isMe) head.appendChild(makeCrestSvg('who-crest'));
    head.appendChild(el('div', 'who', isMe ? L.me : L.ai));
    const parent = nd.parentId ? activeChat.nodes[nd.parentId] : null;
    const siblings = parent ? parent.children : activeChat.rootChildren;
    const sibIdx = siblings.indexOf(nd.id);
    const nav = makeBranchNav(siblings, sibIdx, async nextIdx => {
      if (busy) return;
      if (parent) parent.activeChild = nextIdx; else activeChat.activeRoot = nextIdx;
      renderChatTree();
      await persistActiveChat();
    });
    if (nav) head.appendChild(nav);
    turn.appendChild(head);

    const body = el('div', 'body');
    if (isMe) {
      if (nd.files && nd.files.length) body.appendChild(el('div', 'imgs', t('file_sent', { n: nd.files.length }) + ': ' + nd.files.map(f => f.name).join(', ')));
      const nodeImgs = runtimeImageMap.get(nd.id) || (Array.isArray(nd.images) ? nd.images : []);
      if (nodeImgs.length) {
        const gal = el('div', 'msg-imgs');
        for (const im of nodeImgs) {
          const src = im && (im.thumb || im.uri);
          if (typeof src === 'string' && src.startsWith('data:image/')) {
            const card = el('div', 'msg-img-card');
            const pic = document.createElement('img');
            pic.className = 'msg-img-thumb';
            pic.src = src;
            pic.alt = im.name || 'image';
            pic.loading = 'lazy';
            card.appendChild(pic);
            if (im.name) card.appendChild(el('span', 'msg-img-cap', im.name));
            gal.appendChild(card);
          }
        }
        if (gal.childNodes.length) body.appendChild(gal);
      } else if (nd.imgNames && nd.imgNames.length) {
        body.appendChild(el('div', 'imgs', t('img_sent', { n: nd.imgNames.length }) + ': ' + nd.imgNames.join(', ')));
      }
      body.appendChild(el('p', null, nd.text || ''));
    } else {
      if (nd.reasoning) {
        const th = el('details', 'think');
        const secs = (typeof nd.thinkMs === 'number' && nd.thinkMs >= 0) ? Math.max(0.1, nd.thinkMs / 1000).toFixed(1) : '–';
        th.appendChild(el('summary', null, t('thought', { s: secs, n: nd.stats && nd.stats.thinkTok ? fmt(nd.stats.thinkTok) : '–' })));
        th.appendChild(el('div', 't', nd.reasoning));
        body.appendChild(th);
      }
      if (nd.text) {
        const ans = el('div'); renderInto(ans, nd.text); body.appendChild(ans);
      }
    }
    turn.appendChild(body);
    if (!isMe && nd.stats) { const st = makeStampEl(nd.stats); if (st) turn.appendChild(st); }
    if (!isMe && nd.finishReason === 'length') {
      const cbar = el('div', 'continue-bar');
      cbar.appendChild(el('span', null, L.cut));
      const cbtn = el('button', 'btn2 continue-btn', L.continue_btn);
      cbtn.type = 'button'; cbtn.dataset.act = 'continue'; cbtn.disabled = !ready || !!busy || !!bench;
      cbtn.addEventListener('click', () => {
        if (busy || bench || !ready) return;
        continueFromAssistantNode(nd.id);
      });
      cbar.appendChild(cbtn);
      turn.appendChild(cbar);
    }

    const bar = el('div', 'tacts');
    const cp = el('button', null, L.act_copy); cp.type = 'button';
    cp.addEventListener('click', () => copyText(cp, nd.text || ''));
    bar.appendChild(cp);
    if (isMe) {
      const ed = el('button', null, L.act_edit); ed.type = 'button'; ed.dataset.act = 'edit'; ed.disabled = !ready || !!busy || !!bench;
      ed.addEventListener('click', () => {
        if (busy || bench || !ready) return;
        branchParentId = nd.parentId; // null = root sibling, string = child sibling of parent AI node
        $('box').value = nd.text || '';
        attachedFiles = (nd.files || []).map(f => ({ name: f.name, text: f.text, ext: f.ext }));
        paintImages(); grow();
        put('branch_banner_txt', t('branch_editing', { n: Math.floor(pathIdx / 2) + 1 }));
        $('branch_banner').hidden = false;
        $('box').focus();
      });
      bar.appendChild(ed);
    } else {
      const rg = el('button', null, L.act_regen); rg.type = 'button'; rg.dataset.act = 'regen'; rg.disabled = !ready || !!busy || !!bench;
      rg.addEventListener('click', () => {
        if (busy || bench || !ready || !nd.parentId) return;
        regenerateForUserNode(nd.parentId);
      });
      bar.appendChild(rg);
    }
    const dl = el('button', null, L.act_del); dl.type = 'button'; dl.disabled = !!busy;
    dl.addEventListener('click', async () => {
      if (busy) return;
      const nSub = countSubtreeNodes(nd.id);
      const ok = await openConfirmModal(L.del_msg_title, t('del_msg_msg', { n: nSub }), L.del_confirm_ok);
      if (!ok) return;
      deleteBranchNode(nd.id);
      if (!activeChat.rootChildren.length) {
        const deadId = activeChat.id;
        activeChat = makeEmptyChat();
        put('chat_title_now', '');
        if (deadId) await dbDelete(deadId);
        savedChats = await dbGetAll();
        paintSidebar();
        showEmpty();
        return;
      }
      renderChatTree();
      await persistActiveChat();
    });
    bar.appendChild(dl);
    turn.appendChild(bar);
    log.appendChild(turn);
  });
  paintContextMeter();
  if (scrollToEnd !== false) { autoScrollSticky = true; toBottom(); $('jump_bottom').hidden = true; }
  else updateScrollGuard();
}

function collectSubtreeIds(nodeId) {
  const seen = new Set();
  if (!activeChat || !activeChat.nodes || !activeChat.nodes[nodeId]) return seen;
  const stack = [nodeId];
  while (stack.length) {
    const id = stack.pop();
    if (!id || seen.has(id)) continue;
    seen.add(id);
    const cur = activeChat.nodes[id];
    if (cur && Array.isArray(cur.children)) {
      for (const cid of cur.children) if (!seen.has(cid)) stack.push(cid);
    }
    for (const k in activeChat.nodes) {
      if (!seen.has(k) && activeChat.nodes[k] && activeChat.nodes[k].parentId === id) stack.push(k);
    }
  }
  return seen;
}
function countSubtreeNodes(nodeId) { return Math.max(1, collectSubtreeIds(nodeId).size); }

function deleteBranchNode(nodeId) {
  const nd = activeChat && activeChat.nodes[nodeId];
  if (!nd) return;
  const toDrop = collectSubtreeIds(nodeId);
  const parent = nd.parentId ? activeChat.nodes[nd.parentId] : null;
  const list = parent ? parent.children : activeChat.rootChildren;
  const idx = list.indexOf(nodeId);
  if (idx >= 0) list.splice(idx, 1);
  if (parent) parent.activeChild = Math.max(0, Math.min(parent.activeChild, list.length - 1));
  else activeChat.activeRoot = Math.max(0, Math.min(activeChat.activeRoot, list.length - 1));
  // Also purge any rootChildren or child refs pointing into deleted set
  activeChat.rootChildren = activeChat.rootChildren.filter(id => !toDrop.has(id) && !!activeChat.nodes[id]);
  for (const id of toDrop) {
    delete activeChat.nodes[id];
    runtimeImageMap.delete(id);
  }
  // Sweep any zombie/unreachable nodes not reachable from remaining rootChildren
  const reachable = new Set();
  const q = activeChat.rootChildren.slice();
  while (q.length) {
    const id = q.pop();
    if (!id || reachable.has(id) || !activeChat.nodes[id]) continue;
    reachable.add(id);
    const cur = activeChat.nodes[id];
    if (Array.isArray(cur.children)) {
      cur.children = cur.children.filter(cid => !!activeChat.nodes[cid]);
      cur.activeChild = Math.max(0, Math.min(cur.activeChild || 0, Math.max(0, cur.children.length - 1)));
      for (const cid of cur.children) q.push(cid);
    }
  }
  for (const k of Object.keys(activeChat.nodes)) {
    if (!reachable.has(k)) { delete activeChat.nodes[k]; runtimeImageMap.delete(k); }
  }
  if (branchParentId && !reachable.has(branchParentId)) {
    branchParentId = undefined;
    $('branch_banner').hidden = true;
  }
}

// ---- Speed meter
const arrivals = [];
let meterTimer = null, meterFirst = 0;
function meterTick() {
  const now = performance.now();
  while (arrivals.length && now - arrivals[0] > 1000) arrivals.shift();
  if (!busy && !bench) return;
  if (arrivals.length && !meterFirst) meterFirst = arrivals[0];
  const span = Math.min(1000, now - meterFirst);
  $('num').textContent = arrivals.length && span >= 250 ? fmt(Math.round(arrivals.length * 1000 / span)) : '–';
  $('what').textContent = L.w_now;
}
function meterStart() { arrivals.length = 0; meterFirst = 0; $('num').textContent = '–'; $('what').textContent = L.w_now; meterTimer = setInterval(meterTick, 200); }
function meterEnd(avg) { clearInterval(meterTimer); meterTimer = null; $('num').textContent = avg ? fmt(Math.round(avg)) : '–'; $('what').textContent = avg ? L.w_avg : L.w_idle; }

// ---- SSE Reader & Chat Completion Payload Builder
async function refusal(r) {
  let m = r.statusText;
  try { const j = await r.json(); m = (j.error && j.error.message) || m; } catch (e) {}
  return Object.assign(new Error(t('err_http', { c: r.status, m })), { shown: true });
}
async function readEvents(r, each) {
  const reader = r.body.getReader(); const dec = new TextDecoder('utf-8');
  let buf = '';
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let cut;
    while ((cut = buf.indexOf('\n\n')) >= 0) {
      const line = buf.slice(0, cut).trim(); buf = buf.slice(cut + 2);
      if (!line.startsWith('data:')) continue;
      const data = line.slice(5).trim();
      if (data === '[DONE]') continue;
      let o; try { o = JSON.parse(data); } catch (e) { continue; }
      each(o);
    }
  }
}

function buildSamplingPayload(messages) {
  const payload = { messages, stream: true, stream_options: { include_usage: true } };
  const numOpt = (id, key, isInt) => {
    const v = $(id).value.trim();
    if (v !== '' && !Number.isNaN(Number(v))) payload[key] = isInt ? parseInt(v, 10) : Number(v);
  };
  numOpt('temp_in', 'temperature', false);
  numOpt('top_p_in', 'top_p', false);
  numOpt('top_k_in', 'top_k', true);
  numOpt('min_p_in', 'min_p', false);
  numOpt('max_tok_in', 'max_tokens', true);
  numOpt('seed_in', 'seed', true);
  const stopRaw = $('stop_in').value.trim();
  if (stopRaw) {
    const stops = stopRaw.split(',').map(s => s.trim()).filter(Boolean);
    if (stops.length) payload.stop = stops;
  }
  const budget = parseInt($('think_budget_in').value || '0', 10);
  if (!$('think').checked) {
    payload.chat_template_kwargs = { enable_thinking: false };
  } else {
    payload.reasoning_effort = $('effort').value;
    if (budget > 0) payload.chat_template_kwargs = { enable_thinking: true, thinking_budget: budget };
  }
  const rf = getRfMode();
  if (rf === 'json_object') {
    payload.response_format = { type: 'json_object' };
  } else if (rf === 'json_schema' && validateSchemaInput()) {
    const sch = JSON.parse($('rf_schema_in').value.trim());
    payload.response_format = { type: 'json_schema', json_schema: sch };
  }
  return payload;
}

// ---- Request Telemetry History (shared by Chat, Speed Bench & Diagnostics)
const reqHistory = [];
const vramSamples = [];
let lastMetricsText = '';

function recordTelemetry(entry) {
  reqHistory.unshift(entry);
  if (reqHistory.length > 50) reqHistory.pop();
  paintDiagnostics();
}

async function send() {
  const box = $('box');
  const text = box.value.trim();
  const images = vision ? attached.slice() : [];
  const files = attachedFiles.slice();
  if ((!text && !images.length && !files.length) || busy || bench || !ready) return;
  if (getRfMode() === 'json_schema' && !validateSchemaInput()) { openDrawer('settings_drawer'); return; }
  if (!activeChat) activeChat = makeEmptyChat();

  const path = activePath(activeChat);
  let parentId = null;
  if (branchParentId !== undefined) {
    parentId = branchParentId;
  } else if (path.length) {
    parentId = path[path.length - 1].id;
  }

  const prevMsgs = buildApiMessages(activeChat, parentId);
  const fullText = buildFullPrompt(text, files);
  const msg = images.length ? images.map(a => ({ type: 'image_url', image_url: { url: a.uri } })).concat(fullText ? [{ type: 'text', text: fullText }] : []) : fullText;
  const sysText = $('sys_prompt').value.trim();
  const reqMessages = (sysText ? [{ role: 'system', content: sysText }] : []).concat(prevMsgs, [{ role: 'user', content: msg }]);
  if (images.length || files.length || prevMsgs.some(m => Array.isArray(m.content))) {
    const size = new TextEncoder().encode(JSON.stringify({ messages: reqMessages })).length + 4096;
    if (size > BODY_MAX) { imgNote(t('img_total', { n: BODY_MAX / 1024 / 1024 })); return; }
  }

  box.value = ''; attached = []; attachedFiles = []; paintImages(); imgNote(''); grow();
  if (branchParentId !== undefined) {
    branchParentId = undefined;
    $('branch_banner').hidden = true;
  }

  const uId = uid('u');
  const persistedImages = images.map(a => ({ name: a.name, thumb: a.thumb || a.uri, uri: a.uri, size: a.size || 0 }));
  const uNode = { id: uId, parentId, role: 'user', text, files, imgNames: images.map(a => a.name), images: persistedImages, children: [], activeChild: 0 };
  activeChat.nodes[uId] = uNode;
  if (images.length) runtimeImageMap.set(uId, persistedImages);
  if (parentId === null) { activeChat.rootChildren.push(uId); activeChat.activeRoot = activeChat.rootChildren.length - 1; }
  else { activeChat.nodes[parentId].children.push(uId); activeChat.nodes[parentId].activeChild = activeChat.nodes[parentId].children.length - 1; }

  await streamAssistantReply(uId, reqMessages);
}

async function continueFromAssistantNode(assistantNodeId) {
  if (!activeChat || !activeChat.nodes[assistantNodeId] || busy || bench || !ready) return;
  const prevMsgs = buildApiMessages(activeChat, assistantNodeId);
  const sysText = $('sys_prompt').value.trim();
  const text = L.continue_prompt;
  const reqMessages = (sysText ? [{ role: 'system', content: sysText }] : []).concat(prevMsgs, [{ role: 'user', content: text }]);
  const uId = uid('u');
  const uNode = { id: uId, parentId: assistantNodeId, role: 'user', text, files: [], imgNames: [], images: [], children: [], activeChild: 0 };
  activeChat.nodes[uId] = uNode;
  activeChat.nodes[assistantNodeId].children.push(uId);
  activeChat.nodes[assistantNodeId].activeChild = activeChat.nodes[assistantNodeId].children.length - 1;
  await streamAssistantReply(uId, reqMessages);
}

async function regenerateForUserNode(userNodeId) {
  const uNode = activeChat && activeChat.nodes[userNodeId];
  if (!uNode) return;
  const sysText = $('sys_prompt').value.trim();
  const msgs = buildApiMessages(activeChat, userNodeId);
  const reqMessages = (sysText ? [{ role: 'system', content: sysText }] : []).concat(msgs);
  await streamAssistantReply(userNodeId, reqMessages);
}

async function streamAssistantReply(userNodeId, reqMessages) {
  const chatRef = activeChat;
  autoScrollSticky = true;
  renderChatTree(true);
  const log = $('log');
  const turn = el('div', 'turn ai');
  const head = el('div', 'turn-head'); head.appendChild(makeCrestSvg('who-crest')); head.appendChild(el('div', 'who', L.ai)); turn.appendChild(head);
  const body = el('div', 'body'); turn.appendChild(body);
  log.appendChild(turn); toBottom();

  const think = el('details', 'think'); const sum = el('summary'); const thinkText = el('div', 't');
  think.appendChild(sum); think.appendChild(thinkText);
  const answer = el('div');

  let reasoning = '', content = '', nThink = 0, nAnswer = 0, tSend = performance.now(), tFirst = 0, tThinkStart = 0, tThinkEnd = 0, tLast = 0;
  let usage = null, timings = null, finish = null, failed = null, dirty = false;
  const paint = () => {
    if (!dirty && !tThinkStart) return;
    dirty = false;
    const stick = autoScrollSticky && nearBottom();
    if (reasoning && !think.parentNode) { body.insertBefore(think, body.firstChild); think.open = true; }
    if (reasoning) {
      const thinkSec = (((tThinkEnd || performance.now()) - (tThinkStart || tSend)) / 1000).toFixed(1);
      thinkText.textContent = reasoning;
      sum.textContent = t(content ? 'thought' : 'thinking', { s: thinkSec, n: fmt(nThink) });
      if (content && think.open && !think.dataset.kept) { think.open = false; think.dataset.kept = '1'; }
    }
    if (content) { if (!answer.parentNode) body.appendChild(answer); renderInto(answer, content); }
    if (stick) toBottom();
    else updateScrollGuard();
  };
  const painter = setInterval(paint, 66);
  busy = new AbortController(); refresh(); meterStart();
  const payload = buildSamplingPayload(reqMessages);

  try {
    const r = await fetch('/v1/chat/completions', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload), signal: busy.signal });
    if (!r.ok) throw await refusal(r);
    await readEvents(r, o => {
      if (o.error) { failed = t('err_http', { c: o.error.code || 500, m: o.error.message || '' }); return; }
      if (o.usage) { usage = o.usage; if (!timings && o.usage.timings) timings = o.usage.timings; }
      if (o.timings) timings = o.timings;
      const c = o.choices && o.choices[0];
      if (!c) return;
      if (c.finish_reason) finish = c.finish_reason;
      const d = c.delta || {};
      const now = performance.now();
      if (typeof d.reasoning_content === 'string' && d.reasoning_content) {
        if (!tThinkStart) tThinkStart = now;
        reasoning += d.reasoning_content; nThink++;
      } else if (typeof d.content === 'string' && d.content) {
        if (tThinkStart && !tThinkEnd) tThinkEnd = now;
        content += d.content; nAnswer++;
      } else return;
      if (!tFirst) tFirst = now;
      tLast = now; arrivals.push(now); dirty = true;
    });
  } catch (e) {
    if (e.name === 'AbortError') failed = L.stopped; else failed = e.shown ? e.message : L.err_net;
    if (!e.shown && e.name !== 'AbortError') pollIn(300);
  }
  clearInterval(painter);
  busy = null;
  if (chatRef !== activeChat) { refresh(); return; }
  dirty = true; paint();

  const genTok = usage ? usage.completion_tokens : (nThink + nAnswer);
  const promptTok = usage ? (usage.prompt_tokens || 0) : 0;
  const cachedTok = (usage && usage.prompt_tokens_details && usage.prompt_tokens_details.cached_tokens) || (timings && timings.cache_n) || 0;
  const draftN = (timings && timings.draft_n) || (usage && usage.draft_n) || 0;
  const draftAcc = (timings && timings.draft_n_accepted) || (usage && usage.draft_n_accepted) || 0;
  const secs = tFirst && tLast > tFirst ? (tLast - tFirst) / 1000 : 0;
  const ttftMs = tFirst ? (tFirst - tSend) : ((timings && (timings.prompt_ms || timings.ttft_ms)) || 0);
  const tps = (genTok >= 4 && secs > 0.08) ? (genTok - 1) / secs : ((timings && Number(timings.predicted_per_second || timings.tok_per_s)) || 0);
  const acceptPct = draftN > 0 ? (draftAcc / draftN * 100) : (timings && typeof timings.draft_accept_rate === 'number' ? timings.draft_accept_rate * 100 : null);
  const passes = draftN > 0 ? Math.max(1, genTok - draftAcc) : ((timings && Number(timings.passes)) || 0);
  const timingTau = timings && typeof timings.tokens_per_pass === 'number' ? timings.tokens_per_pass : (timings && typeof timings.avg_tau === 'number' ? timings.avg_tau : null);
  const tau = (timingTau != null && timingTau > 0) ? timingTau : (passes > 0 ? (genTok / passes) : null);
  const thinkTok = (usage && usage.completion_tokens_details && usage.completion_tokens_details.reasoning_tokens) || nThink;
  const thinkMs = tThinkStart ? Math.max(10, Math.round((tThinkEnd || tLast || performance.now()) - tThinkStart)) : 0;

  meterEnd(tps);
  const stats = { tps, ttftMs, tau, cached: cachedTok, genTok, promptTok, secs, thinkTok, draftN, draftAcc, acceptPct };
  if (genTok > 0) {
    recordTelemetry({
      at: new Date().toLocaleTimeString(), model: activeModelLabel(), loop: Number(cfg.loop_passes) || 1,
      promptTok, cachedTok, genTok, ttftMs, tps, draftN, draftAcc, acceptPct, tau,
    });
  }

  if (content || reasoning) {
    const aId = uid('a');
    const aNode = { id: aId, parentId: userNodeId, role: 'assistant', text: content, reasoning, thinkMs, stats, finishReason: finish || null, children: [], activeChild: 0 };
    activeChat.nodes[aId] = aNode;
    activeChat.nodes[userNodeId].children.push(aId);
    activeChat.nodes[userNodeId].activeChild = activeChat.nodes[userNodeId].children.length - 1;
    await persistActiveChat();
    const keepStick = autoScrollSticky && nearBottom();
    const prevTop = $('main').scrollTop;
    renderChatTree(keepStick);
    if (!keepStick) { $('main').scrollTop = prevTop; updateScrollGuard(); }
    if (failed) { const lastTurn = $('log').lastElementChild; if (lastTurn) lastTurn.appendChild(el('div', 'note', failed)); }
  } else {
    if (failed) turn.appendChild(el('div', 'note', failed));
  }
  refresh();
  if (tab === 'chat') $('box').focus();
}

// ---- Images & Code/Text Attachments (Vision banner, Canvas->PNG fallback, IndexedDB thumbnails)
function imgNote(text) { const n = $('imgnote'); n.textContent = text || ''; n.hidden = !text; }
function showVisionBanner() {
  $('vision_banner').hidden = false;
  showToast(L.vision_inactive);
}
function hideVisionBanner() { $('vision_banner').hidden = true; }
$('vision_banner_close').addEventListener('click', hideVisionBanner);
$('vision_switch_btn').addEventListener('click', () => {
  hideVisionBanner();
  highlightVisionInDrawer = true;
  openDrawer('model_drawer');
});
function makeChipIcon(isImg) {
  const s = svgEl('svg', { viewBox: '0 0 16 16', fill: 'none', stroke: 'currentColor', 'stroke-width': '1.5' });
  if (isImg) {
    s.appendChild(svgEl('rect', { x: 2, y: 2.5, width: 12, height: 11, rx: 1.5 }));
    s.appendChild(svgEl('circle', { cx: 6, cy: 6.2, r: 1.2 }));
    s.appendChild(svgEl('path', { d: 'M3 12 L6.5 8.5 L9.5 11 L11.5 9 L13.5 12' }));
  } else {
    s.appendChild(svgEl('path', { d: 'M4 2 H10 L13 5 V14 H4 Z' }));
    s.appendChild(svgEl('path', { d: 'M9.5 2 V5.5 H13' }));
  }
  return s;
}
function paintImages() {
  const c = $('chips'); c.textContent = '';
  attached.forEach((a, k) => {
    const chip = el('span', 'chip');
    const previewSrc = a.thumb || a.uri;
    if (previewSrc && previewSrc.startsWith('data:image/')) {
      const pic = document.createElement('img');
      pic.className = 'chip-thumb';
      pic.src = previewSrc;
      pic.alt = a.name || 'image';
      chip.appendChild(pic);
    } else {
      chip.appendChild(makeChipIcon(true));
    }
    chip.appendChild(el('span', null, a.name + (a.size ? ' (' + Math.round(a.size / 1024) + ' KB)' : '')));
    const x = el('button', null, '×'); x.type = 'button'; x.title = L.img_remove; x.setAttribute('aria-label', L.img_remove + ' ' + a.name);
    x.addEventListener('click', () => { attached.splice(k, 1); paintImages(); setButton(); paintContextMeter(); });
    chip.appendChild(x); c.appendChild(chip);
  });
  attachedFiles.forEach((f, k) => {
    const chip = el('span', 'chip');
    chip.appendChild(makeChipIcon(false));
    chip.appendChild(el('span', null, f.name));
    const x = el('button', null, '×'); x.type = 'button'; x.title = L.img_remove; x.setAttribute('aria-label', L.img_remove + ' ' + f.name);
    x.addEventListener('click', () => { attachedFiles.splice(k, 1); paintImages(); setButton(); paintContextMeter(); });
    chip.appendChild(x); c.appendChild(chip);
  });
  c.hidden = !attached.length && !attachedFiles.length;
}
function clearImages() { attached = []; paintImages(); imgNote(''); }
function readImage(file) {
  return new Promise(done => {
    const fr = new FileReader();
    fr.onload = () => done(typeof fr.result === 'string' ? fr.result : null);
    fr.onerror = () => done(null);
    fr.readAsDataURL(file);
  });
}
function loadImageElement(src) {
  return new Promise(resolve => {
    const pic = document.createElement('img');
    pic.onload = () => resolve(pic);
    pic.onerror = () => resolve(null);
    pic.src = src;
  });
}
async function convertImageToPngDataUrl(dataUri) {
  const pic = await loadImageElement(dataUri);
  if (!pic || !pic.naturalWidth || !pic.naturalHeight) return null;
  const maxDim = 4096;
  let w = pic.naturalWidth, h = pic.naturalHeight;
  if (w > maxDim || h > maxDim) {
    const sc = maxDim / Math.max(w, h);
    w = Math.max(1, Math.round(w * sc));
    h = Math.max(1, Math.round(h * sc));
  }
  const cv = document.createElement('canvas');
  cv.width = w; cv.height = h;
  const ctx = cv.getContext('2d');
  if (!ctx) return null;
  ctx.drawImage(pic, 0, 0, w, h);
  try {
    let out = cv.toDataURL('image/png');
    if (out.length > IMG_MAX * 1.37) out = cv.toDataURL('image/jpeg', 0.92);
    return out && out.startsWith('data:image/') ? out : null;
  } catch (e) { return null; }
}
async function makeThumbDataUrl(dataUri) {
  if (!dataUri || !dataUri.startsWith('data:image/')) return '';
  if (dataUri.length <= 36000) return dataUri;
  const pic = await loadImageElement(dataUri);
  if (!pic || !pic.naturalWidth || !pic.naturalHeight) return '';
  const maxSide = 320;
  let w = pic.naturalWidth, h = pic.naturalHeight;
  if (w > maxSide || h > maxSide) {
    const sc = maxSide / Math.max(w, h);
    w = Math.max(1, Math.round(w * sc));
    h = Math.max(1, Math.round(h * sc));
  }
  const cv = document.createElement('canvas');
  cv.width = w; cv.height = h;
  const ctx = cv.getContext('2d');
  if (!ctx) return '';
  ctx.drawImage(pic, 0, 0, w, h);
  try { return cv.toDataURL('image/jpeg', 0.82); } catch (e) { return ''; }
}
const IMG_EXT_RE = /\.(png|jpe?g|gif|webp|bmp|avif|ico|jfif|tiff?)$/i;
const NATIVE_IMG_MIME = /^image\/(png|jpe?g|gif)$/i;
function isImageFile(f) { return !!(f && (/^image\//i.test(f.type || '') || IMG_EXT_RE.test(f.name || ''))); }
function needsPngConvert(f, uri) {
  const mime = (f && f.type) || '';
  if (mime && !NATIVE_IMG_MIME.test(mime)) return true;
  if (uri && !/^data:image\/(png|jpe?g|gif);/i.test(uri)) return true;
  if (f && /\.webp$/i.test(f.name || '')) return true;
  return false;
}
function readTextFile(file) {
  return new Promise(done => {
    const fr = new FileReader();
    fr.onload = () => {
      if (!(fr.result instanceof ArrayBuffer)) { done(null); return; }
      const bytes = new Uint8Array(fr.result);
      for (let i = 0; i < Math.min(bytes.length, 8192); i++) { if (bytes[i] === 0) { done(null); return; } }
      try { done(new TextDecoder('utf-8', { fatal: true }).decode(bytes)); }
      catch (e) { try { done(new TextDecoder('shift-jis', { fatal: true }).decode(bytes)); } catch (e2) { done(null); } }
    };
    fr.onerror = () => done(null);
    fr.readAsArrayBuffer(file);
  });
}
async function addImages(files) {
  if (!files) return;
  if (!vision) { showVisionBanner(); return; }
  hideVisionBanner();
  let note = '';
  for (const f of Array.from(files)) {
    let name = f.name || 'image.png';
    if (!isImageFile(f)) { note = t('img_type', { m: name }); continue; }
    if (f.size > IMG_MAX) { note = t('img_big', { m: name, n: IMG_MAX / 1024 / 1024 }); continue; }
    if (attached.length >= IMG_COUNT) { note = t('img_many', { n: IMG_COUNT }); break; }
    let uri = await readImage(f);
    if (!uri || !uri.startsWith('data:image/')) { note = t('img_read', { m: name }); continue; }
    if (needsPngConvert(f, uri)) {
      const converted = await convertImageToPngDataUrl(uri);
      if (converted) {
        uri = converted;
        name = name.replace(/\.[^.]+$/, '') + '.png';
        showToast(t('img_converted', { m: f.name || 'image' }));
      }
    }
    if (attached.length >= IMG_COUNT) { note = t('img_many', { n: IMG_COUNT }); break; }
    const thumb = await makeThumbDataUrl(uri);
    attached.push({ name, uri, thumb: thumb || uri, size: f.size || 0 });
  }
  imgNote(note); paintImages(); setButton();
}
async function addTextFiles(files) {
  if (!files) return;
  let note = '';
  for (const f of Array.from(files)) {
    const name = f.name || 'file.txt';
    if (isImageFile(f)) {
      if (vision) await addImages([f]);
      else showVisionBanner();
      continue;
    }
    if (f.size > FILE_MAX) { note = t('file_big', { m: name, n: Math.round(FILE_MAX / 1024) }); continue; }
    if (attachedFiles.length >= FILE_COUNT) { note = t('file_many', { n: FILE_COUNT }); break; }
    const text = await readTextFile(f);
    if (text === null) { note = t('file_bin', { m: name }); continue; }
    const dot = name.lastIndexOf('.');
    const ext = dot > 0 ? name.slice(dot + 1).toLowerCase().replace(/[^a-z0-9+#-]/g, '').slice(0, 16) : '';
    attachedFiles.push({ name, text, ext });
  }
  if (note) imgNote(note); else imgNote('');
  paintImages(); setButton(); paintContextMeter();
}
$('attach').addEventListener('click', () => { if (vision && ready) $('pick').click(); else if (!vision) showVisionBanner(); });
$('pick').addEventListener('change', async e => { await addImages(e.target.files); e.target.value = ''; $('box').focus(); });
$('attach_file').addEventListener('click', () => { if (ready) $('pick_file').click(); });
$('pick_file').addEventListener('change', async e => { await addTextFiles(e.target.files); e.target.value = ''; $('box').focus(); });
$('box').addEventListener('paste', e => {
  const files = e.clipboardData && e.clipboardData.files;
  if (!files || !files.length) return;
  const imgFiles = Array.from(files).filter(isImageFile);
  if (imgFiles.length) {
    e.preventDefault();
    if (vision) addImages(imgFiles);
    else showVisionBanner();
  }
});
$('composer').addEventListener('dragover', e => { if (e.dataTransfer && Array.from(e.dataTransfer.types || []).includes('Files')) { e.preventDefault(); $('composer').classList.add('dropping'); } });
$('composer').addEventListener('dragleave', () => $('composer').classList.remove('dropping'));
$('composer').addEventListener('drop', e => {
  $('composer').classList.remove('dropping');
  if (!e.dataTransfer) return;
  e.preventDefault();
  const all = Array.from(e.dataTransfer.files || []);
  const imgs = all.filter(isImageFile), others = all.filter(f => !isImageFile(f));
  if (imgs.length) { if (vision) addImages(imgs); else showVisionBanner(); }
  if (others.length) addTextFiles(others);
});

function setButton() {
  const b = $('send');
  b.textContent = busy ? L.stop : L.send; b.classList.toggle('stop', !!busy);
  b.disabled = !busy && (!ready || !!bench || (!$('box').value.trim() && !attached.length && !attachedFiles.length));
}
function grow() { const b = $('box'); b.style.height = 'auto'; b.style.height = Math.min(b.scrollHeight + 2, window.innerHeight * 0.36) + 'px'; setButton(); paintContextMeter(); }
$('box').addEventListener('input', grow);
$('box').addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && e.keyCode !== 229) { e.preventDefault(); send(); } });
$('send').addEventListener('click', () => { if (busy) busy.abort(); else send(); });
$('think').addEventListener('change', () => { $('effort').disabled = !$('think').checked; });

