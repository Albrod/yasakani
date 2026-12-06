// ---- Header Status, Tabs & Polling
function loadSeconds() {
  const now = performance.now();
  return Math.max(0, Math.floor(switchAt ? (now - switchAt) / 1000 : loadBase + (now - loadAt) / 1000));
}
function paintStatus() {
  const n = loadSeconds();
  let cls = '', st = '', more = '', text = '', hint = '', bad = false;
  const prog = activeSwitchProgress();
  if (phase === 'setup') {
    cls = 'wait'; st = L.st_setup; more = '';
  } else if (phase === 'ready') {
    const ctx = ctxLimit();
    const lp = Number(cfg.loop_passes) || (health && Number(health.loop_passes)) || 1;
    cls = 'ready'; st = modelName(cfg.model);
    more = (ctx ? t('ctx', { n: fmt(ctx) }) : '') + (lp > 1 ? ' · ' + t('loop_tag', { t: lp }) : '');
  } else if (phase === 'loading' && !checking) {
    cls = 'wait'; st = t('st_loading', { n }); more = modelName(cfg.model); text = t('ld_load', { m: more, n }); hint = L.ld_hint;
  } else if (waiting()) {
    const to = phase === 'switching' ? switchTo : cfg.model, m = typeof to === 'string' && isKnownModel(to) ? modelName(to) : '';
    cls = 'wait';
    const isVerifying = prog && prog.phase === 'verifying';
    const isLinking = prog && prog.phase === 'linking';
    const isLoopDlQ4 = isLoopQwen4() && ((prog && prog.phase === 'loop_download') || (switchLoop > 1 && downloading));
    st = isVerifying ? L.wiz_phase_verify : isLinking ? L.wiz_phase_link : t(downloading ? 'st_dl' : checking ? 'st_check' : 'st_switch', { n });
    text = (prog && prog.message) || (isVerifying ? (L.wiz_phase_verify + (prog.verifyFile ? ': ' + prog.verifyFile : ''))
      : isLinking ? L.wiz_phase_link
      : isLoopDlQ4 ? t('ld_loop_dl_q4', { n })
      : (switchUpgradeV2 && m) ? t('ld_v2_upg', { m, n })
      : t((downloading ? 'ld_dl' : checking ? 'ld_check' : 'ld_switch') + (m ? '' : '0'), { m, n }));
    hint = isLoopDlQ4 ? L.ld_loop_dl_hint_q4 : switchUpgradeV2 ? L.ld_v2_upg_hint : (downloading ? L.ld_dl_hint : (checking || isVerifying) ? L.ld_check_hint : L.ld_sw_hint);
  } else if (phase === 'failed') { cls = 'bad'; st = ran ? L.st_died : L.st_failed; text = ran ? L.ld_died : L.ld_failed; bad = true; }
  else if (phase === 'stopped') { st = L.st_stopped; text = L[endText] || L.ld_stopped; }
  else if (phase === 'ended') { bad = endText !== 'ld_ended'; cls = bad ? 'bad' : ''; st = L.st_ended; text = L[endText] || L.ld_ended; }
  else if (phase === 'updating') { cls = 'wait'; st = L.st_update; }
  else { cls = 'bad'; st = L.gone; text = L.ld_gone; bad = true; }

  $('state').className = 'pill model-pill' + (cls ? ' ' + cls : '');
  put('st', st); put('st_more', more); put('m_state', phase === 'ready' ? L.st_ready : st);
  const load = $('load');
  load.hidden = !text; load.classList.toggle('bad', bad);
  put('load_text', text);
  const hasDetProg = !!(prog && prog.percent != null && prog.percent > 0 && !bad);
  $('load_bar').hidden = !hint || hasDetProg;
  $('load_pbar_wrap').hidden = !hasDetProg;
  if (hasDetProg) $('load_pbar').style.width = Math.max(0, Math.min(100, prog.percent)).toFixed(1) + '%';
  const metaParts = [];
  if (prog && !bad) {
    if (prog.phase === 'verifying' && (prog.verifyFile || prog.verifyPct != null)) {
      metaParts.push(L.wiz_phase_verify + (prog.verifyFile ? ': ' + prog.verifyFile : '') + (prog.verifyPct != null ? ' (' + prog.verifyPct.toFixed(1) + '%)' : ''));
    } else if (prog.phase === 'linking') {
      metaParts.push(L.wiz_phase_link);
    } else {
      if (prog.bytesTotal > 0) {
        if (prog.bytesTotal < 5e8) metaParts.push((prog.bytesDone / 1048576).toFixed(1) + ' / ' + (prog.bytesTotal / 1048576).toFixed(1) + ' MiB');
        else metaParts.push((prog.bytesDone / 1e9).toFixed(2) + ' / ' + (prog.bytesTotal / 1e9).toFixed(2) + ' GB');
      }
      const avg = prog.mbps > 0 ? smoothMbps(prog.mbps) : 0;
      if (avg > 0) metaParts.push(avg.toFixed(1) + ' MB/s');
      const eta = fmtEta(prog.etaSec);
      if (eta) metaParts.push('ETA ' + eta);
    }
    if (prog.switchStage && prog.switchStage !== prog.phase) metaParts.push(prog.switchStage);
  }
  const metaTxt = metaParts.join(' · ');
  $('load_meta').hidden = !metaTxt;
  if (metaTxt) put('load_meta', metaTxt);
  const canCancelLoad = !!(controls && !bad && (phase === 'switching' || downloading || checking || (prog && prog.switching)));
  $('load_cancel').hidden = !canCancelLoad;
  $('load_cancel').disabled = !!(prog && prog.cancelRequested);

  put('load_hint', hint); $('load_hint').hidden = !hint;
  const box = $('box'), off = quiet();
  box.disabled = waiting() || phase === 'setup' || phase === 'failed' || phase === 'stopped' || phase === 'updating';
  box.placeholder = waiting() ? L.ph_wait : L.ph;
  for (const b of document.querySelectorAll('.tries button')) b.disabled = !ready;
  $('attach').hidden = !vision; $('attach').disabled = !ready || !!busy || !!bench;
  if (vision) hideVisionBanner();
  $('attach_file').disabled = !ready || !!busy || !!bench;
  for (const b of document.querySelectorAll('.tacts button[data-act="regen"], .tacts button[data-act="edit"], button.continue-btn[data-act="continue"]')) b.disabled = !ready || !!busy || !!bench;
  $('quit').hidden = !controls; $('row_quit').hidden = !controls;
  $('quit').disabled = off; $('quit2').disabled = off;
  const now = phase + (downloading ? '*' : checking ? '+' : '');
  if (said !== now) { said = now; $('live').textContent = phase === 'loading' && !checking && !downloading ? L.loading : text || st; }
}
// ---- Integrated DeepSeek Harness Controller (Zero-Telemetry Local Agent)
let dshState = null, dshAutoOpen = false;
async function fetchDshState() {
  if (!cfg.dsh_available) { paintDsh(); return; }
  try {
    const r = await get('/webchat/dsh/state');
    if (r.ok) {
      dshState = await r.json();
      if (dshAutoOpen && dshState && dshState.status === 'running' && dshState.url) {
        dshAutoOpen = false;
        try { window.open(dshState.url, '_blank', 'noopener,noreferrer'); } catch (e) {}
        showToast('DeepSeek Harness: ' + dshState.url);
      }
      paintDsh();
    }
  } catch (e) {}
}
function scheduleDshPoll() {
  clearTimeout(dshTimer);
  if (tab !== 'agent' || quiet() || !cfg.dsh_available) return;
  const fast = dshState && (dshState.status === 'installing' || dshState.status === 'starting');
  dshTimer = setTimeout(async () => { await fetchDshState(); scheduleDshPoll(); }, fast ? 1000 : 3500);
}
function paintDsh() {
  const card = $('dsh_card');
  if (!card) return;
  const avail = !!cfg.dsh_available;
  const s = dshState || { status: 'idle', dsh_installed: false, dsh_version: '0.2.1-rc.2', node_version: '', disabled_count: 20, model: cfg.model, loop_passes: cfg.loop_passes || 1, url: '', message: '', error: '' };
  const st = s.status || 'idle';
  const stMap = {
    idle: [L.dsh_st_idle, ''],
    installing: [L.dsh_st_inst, 'amber'],
    starting: [L.dsh_st_boot, 'blue'],
    running: [L.dsh_st_run, 'green'],
    error: [L.dsh_st_err, 'red'],
  };
  const [stTxt, stCls] = stMap[st] || [st, ''];
  const sb = $('dsh_status_badge');
  sb.textContent = stTxt;
  sb.className = 'badge' + (stCls ? ' ' + stCls : '');
  const running = st === 'running' && !!s.url;
  const busyDsh = st === 'installing' || st === 'starting';
  $('dsh_start_btn').hidden = running;
  $('dsh_start_btn').disabled = !avail || !ready || busyDsh;
  $('dsh_start_btn').textContent = busyDsh ? L.dsh_starting : L.dsh_start;
  $('dsh_think').disabled = !avail || busyDsh || running;
  $('dsh_open_link').hidden = !running;
  if (running) $('dsh_open_link').href = s.url;
  $('dsh_copy_btn').hidden = !running;
  $('dsh_stop_btn').hidden = !(running || busyDsh);
  const msgEl = $('dsh_msg');
  const errTxt = typeof s.error === 'string' ? s.error : (s.error && s.error.message) || '';
  let msg = '';
  if (!avail) msg = L.dsh_unavail;
  else if (!ready && !running && !busyDsh) msg = L.dsh_wait_model;
  else if (st === 'error' && errTxt) msg = errTxt;
  else if (s.message) msg = s.message;
  msgEl.textContent = msg;
  msgEl.className = 'hint' + (st === 'error' ? ' bad' : '');
  msgEl.hidden = !msg;
  const instStr = s.dsh_installed ? t('dsh_inst_yes', { v: s.dsh_version || '0.2.1-rc.2' }) : L.dsh_inst_no;
  put('dsh_meta', t('dsh_meta_tpl', {
    m: (s.model && s.model !== 'custom') ? s.model : activeModelLabel(),
    t: String(s.loop_passes || cfg.loop_passes || 1),
    i: instStr,
    n: s.node_version || 'auto (v24)',
    c: String(s.disabled_count || 20),
  }));
}
$('dsh_start_btn').addEventListener('click', async () => {
  dshAutoOpen = true;
  $('dsh_start_btn').disabled = true;
  $('dsh_start_btn').textContent = L.dsh_starting;
  try {
    const r = await fetchWithControlToken('/webchat/dsh/start', {
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ thinking: $('dsh_think').value || 'high' }),
    });
    if (!r) { dshAutoOpen = false; paintDsh(); return; }
    const j = await r.json().catch(() => ({}));
    if (!r.ok) {
      dshAutoOpen = false;
      const errMsg = typeof j.error === 'string' ? j.error : (j.error && j.error.message) || ('HTTP ' + r.status);
      dshState = Object.assign({}, dshState || {}, { status: 'error', error: errMsg });
      paintDsh();
      return;
    }
  } catch (e) {
    dshAutoOpen = false;
    dshState = Object.assign({}, dshState || {}, { status: 'error', error: L.gone });
    paintDsh();
    return;
  }
  await fetchDshState();
  scheduleDshPoll();
});
$('dsh_stop_btn').addEventListener('click', async () => {
  dshAutoOpen = false;
  try {
    const r = await fetchWithControlToken('/webchat/dsh/stop', {});
    if (r && r.ok) dshState = await r.json();
  } catch (e) {}
  paintDsh();
});
$('dsh_copy_btn').addEventListener('click', () => {
  if (dshState && dshState.url) copyText($('dsh_copy_btn'), dshState.url);
});

function refresh() {
  paintStatus(); setButton(); paintSpeed(); paintApi(); paintModel(); paintDiagnostics(); paintContextMeter(); paintDsh(); showUpdate(); paintCheck();
  const h = document.querySelector('#log .empty h1');
  if (h && h.textContent !== emptyTitle()) h.textContent = emptyTitle();
}

function showTab(name, fromAddress) {
  let target = name;
  if (name === 'speed') target = 'diag';
  else if (name === 'api') target = 'agent';
  else if (name === 'model') { openDrawer('model_drawer'); target = tab || 'chat'; }
  tab = TABS.includes(target) ? target : 'chat';
  for (const k of TABS) {
    const on = k === tab, b = $('t_' + k);
    $('p_' + k).hidden = !on; b.setAttribute('aria-selected', on ? 'true' : 'false'); b.tabIndex = on ? 0 : -1;
  }
  if (!fromAddress) { try { window.history.replaceState(null, '', '#' + tab); } catch (e) {} }
  if (tab === 'diag') { loadConfig().then(() => { refresh(); }); scheduleDiagPoll(); }
  else { clearTimeout(diagTimer); diagTimer = null; }
  if (tab === 'setup') { fetchSetupState(); scheduleWizPoll(); }
  else { clearTimeout(wizTimer); wizTimer = null; }
  if (tab === 'agent') { fetchDshState(); scheduleDshPoll(); }
  else { clearTimeout(dshTimer); dshTimer = null; }
  if (name === 'speed') { const sc = $('speed_card'); if (sc) sc.scrollIntoView({ behavior: 'smooth' }); }
}
for (const k of TABS) $('t_' + k).addEventListener('click', () => showTab(k));
$('tabs').addEventListener('keydown', e => {
  if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
  const next = TABS[(TABS.indexOf(tab) + (e.key === 'ArrowRight' ? 1 : TABS.length - 1)) % TABS.length];
  e.preventDefault(); showTab(next); $('t_' + next).focus();
});
window.addEventListener('hashchange', () => showTab(location.hash.slice(1), true));
document.addEventListener('visibilitychange', () => { if (!document.hidden && tab === 'diag') scheduleDiagPoll(); });

function applyLanguage() {
  document.documentElement.lang = L === TEXT.ja ? 'ja' : 'en';
  document.title = L.title;
  for (const id in LABELS) put(id, L[LABELS[id]]);
  $('attach').title = L.attach_title;
  $('attach_file').title = L.attach_f_title;
  $('sys_prompt').placeholder = L.sys_ph;
  $('sb_search').placeholder = L.sb_search_ph;
  $('preset_name_in').placeholder = L.sd_preset_ph;
  const agp = $('ag_prompt').value.trim();
  if (!agp || agp === TEXT.ja.ag_prompt_def || agp === TEXT.en.ag_prompt_def) $('ag_prompt').value = L.ag_prompt_def;
  for (const o of $('effort').options) o.textContent = L['ef_' + o.value];
  for (const o of $('loop_sel').options) o.textContent = loopModeLabel(Number(o.value));
  $('sp_cond').textContent = t('sp_cond', { n: fmt(BENCH_MAX) });
  put('lang_btn', langCode === 'ja' ? 'EN' : '日本語');
  applyTheme();
  paintPresets();
  paintAgentTools();
  paintAgentTrace();
  paintSidebar();
  paintSetup();
  paintDiagCards();
  paintDsh();
  const f = $('support'); f.textContent = '';
  for (const [tag, text, key] of L.sup) {
    const e = el(tag, null, text);
    if (tag === 'a') { e.href = cfg[key]; e.target = '_blank'; e.rel = 'noopener noreferrer'; }
    f.appendChild(e);
  }
  apiShown = null; modelsShown = null; loopShown = null;
  refresh();
  if (!activeChat || !activeChat.rootChildren.length) showEmpty();
  else if (!busy) renderChatTree();
}

// ---- Global Keyboard Shortcuts (Ctrl+K search, Alt+N new chat, Ctrl+, settings, Esc close overlays)
document.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
    e.preventDefault();
    if (tab !== 'chat') showTab('chat');
    $('sidebar').classList.remove('collapsed');
    $('sb_search').focus(); $('sb_search').select();
  } else if (e.altKey && e.key.toLowerCase() === 'n') {
    e.preventDefault();
    if (tab !== 'chat') showTab('chat');
    startNewChat();
  } else if ((e.ctrlKey || e.metaKey) && e.key === ',') {
    e.preventDefault();
    if ($('settings_drawer').hidden) openDrawer('settings_drawer'); else closeDrawers();
  } else if (e.key === 'Escape') {
    if (!$('input_modal').hidden) { closeInputModal(null); return; }
    if (!$('confirm_modal').hidden) { closeConfirmModal(false); return; }
    if (!$('loop_pop').hidden) { $('loop_pop').hidden = true; $('loop_pill').setAttribute('aria-expanded', 'false'); return; }
    if (!$('settings_drawer').hidden || !$('model_drawer').hidden) { closeDrawers(); return; }
  }
});

// ---- Launcher API: Config, Status, Vision, Health, Control Token Auto-Refresh
async function get(path) {
  const c = new AbortController(), timer = setTimeout(() => c.abort(), ASK_MS);
  try { return await fetch(path, { cache: 'no-store', signal: c.signal }); } finally { clearTimeout(timer); }
}
async function fetchWithControlToken(path, opts) {
  const o = Object.assign({ method: 'POST', cache: 'no-store' }, opts || {});
  const sendOnce = tok => fetch(path, Object.assign({}, o, {
    headers: Object.assign({}, o.headers || {}, { 'X-YASAKANI-Control': tok }),
  }));
  if (!cfg.control_token) await loadConfig();
  let tok = cfg.control_token;
  if (!tok) return null;
  let r = await sendOnce(tok);
  if (r.status === 403) {
    cfg.control_token = null;
    await loadConfig();
    if (cfg.control_token && cfg.control_token !== tok) {
      tok = cfg.control_token;
      r = await sendOnce(tok);
    }
  }
  return r;
}
async function loadConfig() {
  try {
    const r = await get('/webchat/config');
    if (!r.ok) return false;
    const c = await r.json();
    if (!c || typeof c !== 'object' || over()) return false;
    controls = 'control_token' in c;
    Object.assign(cfg, { control_token: null }, c);
    if (typeof cfg.vision_enabled === 'boolean' && !ready) vision = cfg.vision_enabled;
    if (cfg.gpu) pushVramSample(cfg.gpu.used_mib, cfg.gpu.total_mib);
    return true;
  } catch (e) { return false; }
}
async function loadVision() {
  try {
    const r = await get('/v1/models'); const j = await r.json();
    const first = j && Array.isArray(j.data) ? j.data[0] : null;
    if (first && typeof first.vision === 'boolean') vision = first.vision;
    else vision = cfg.vision_enabled === true;
  } catch (e) { vision = cfg.vision_enabled === true; }
  if (!vision) clearImages();
}
async function loadHealth() {
  try { const r = await get('/health'); const h = await r.json(); if (h && h.status === 'ok') health = h; } catch (e) {}
}
async function askStatus() {
  if (statusApi) {
    try {
      const r = await get('/webchat/status');
      if (r.status !== 404) return r.ok ? await r.json() : null;
      statusApi = false;
    } catch (e) { return null; }
  }
  try {
    const r = await get('/health'); let h = null;
    try { h = await r.json(); } catch (e) {}
    if (h && h.status === 'ok') { health = h; return { state: 'ready' }; }
    return { state: 'loading' };
  } catch (e) { return null; }
}
async function onStatus(s) {
  if (quiet()) return;
  const was = phase, now = performance.now();
  if (!s || typeof s.state !== 'string') {
    if (!lostAt) lostAt = now;
    lostTries++; gap = true; health = null;
    const slow = was === 'switching' || was === 'setup' || checking || downloading;
    if (now - lostAt < LOST_MS || lostTries < 3 || (slow && now - (switchAt || lostAt) < SWITCH_MS)) {
      if (!slow) { phase = 'gone'; ready = false; }
      return;
    }
    endNow('ended', slow ? 'ld_sw_lost' : 'ld_ended');
    return;
  }
  lostAt = 0; lostTries = 0;
  if (s.state === 'setup') { phase = 'setup'; ready = false; wasSetupFlow = true; liveStatusProgress = null; return; }
  if (s.state === 'stopping') { endNow('stopped', 'ld_stopped'); return; }
  if (s.state === 'failed') { endNow('failed'); return; }
  checking = s.phase === 'checking' || s.phase === 'verifying';
  downloading = s.phase === 'downloading' || s.phase === 'model_download' || s.phase === 'loop_download';
  const hasProgFields = s.state === 'switching' || s.switching === true || checking || downloading || s.phase === 'linking' || s.mbps > 0 || s.speed_mbps > 0 || !!s.verify_file;
  liveStatusProgress = hasProgFields ? normProgress(s) : null;
  if (s.state === 'switching' || s.switching === true) {
    if (was !== 'switching') { switchAt = now - ((checking || downloading) && typeof s.elapsed === 'number' && s.elapsed > 0 ? s.elapsed * 1000 : 0); switchTo = ''; switchLoop = 0; health = null; resetSpeedWindow(); }
    if ((checking || downloading || s.phase === 'linking') && !switchTo && typeof s.model === 'string' && isKnownModel(s.model)) switchTo = s.model;
    phase = 'switching'; ready = false; ran = false; return;
  }
  const sLoop = Number(s.loop_passes) || 1, curLoop = Number(cfg.loop_passes) || 1;
  const up = s.state === 'ready', other = (typeof s.model === 'string' && s.model !== cfg.model) || sLoop !== curLoop;
  if (was === 'switching' && ((switchTo && typeof s.model === 'string' && s.model !== switchTo) || (switchLoop && sLoop !== switchLoop)) && now - switchAt < 15000) return;
  if (gap || other || was === 'switching' || was === 'setup' || was === 'gone' || (up && was !== 'ready')) {
    gap = false;
    if (other || was === 'switching') health = null;
    await loadConfig();
    if (up && !ctxLimit()) await loadHealth();
    if (up) await loadVision(); else { vision = cfg.vision_enabled === true; if (!vision) clearImages(); }
    if (phase !== was) return;
  }
  if (typeof s.elapsed === 'number') { loadBase = s.elapsed; loadAt = now; }
  else if (!up && was !== 'loading') { loadBase = 0; loadAt = now; }
  phase = up ? 'ready' : 'loading'; ready = up;
  if ((switchTo && typeof s.model === 'string' && s.model !== switchTo) || (switchLoop && sLoop !== switchLoop)) { $('m_note').textContent = L.md_sw_back; if (tab === 'chat') imgNote(L.md_sw_back); }
  const finishedUpgrade = switchUpgradeV2 && up;
  switchAt = 0; switchTo = ''; switchLoop = 0;
  if (up) {
    ran = true; checking = false; downloading = false; switchUpgradeV2 = false; liveStatusProgress = null; resetSpeedWindow();
    if (finishedUpgrade || was === 'switching') { fetchSetupState(); }
    if ((was === 'setup' || wasSetupFlow) && tab === 'setup') { wasSetupFlow = false; showTab('chat'); }
    else if (wasSetupFlow) { wasSetupFlow = false; }
  }
}
function pollIn(ms) { clearTimeout(pollTimer); pollTimer = setTimeout(tick, ms); }
async function tick() {
  if (ticking || quiet()) return;
  ticking = true;
  const was = phase;
  try { await onStatus(await askStatus()); } catch (e) {}
  ticking = false;
  if (quiet()) return;
  refresh();
  if (phase === 'ready' && was !== 'ready' && tab === 'chat' && (!document.activeElement || document.activeElement === document.body)) $('box').focus();
  pollIn(waiting() ? 900 : 1800);
}

// ---- Control Requests (Quit, Model Switch, LOOPthinking T=1..3 Switch, Check Update, Update)
async function control(path, body, say, wanted) {
  if (!cfg.control_token) {
    if (say) say(L.c_wait);
    const until = performance.now() + 8000;
    for (;;) {
      await loadConfig();
      if (cfg.control_token || quiet() || !(waiting() || phase === 'gone') || performance.now() >= until) break;
      await sleep(1000);
    }
  }
  if (quiet() || (wanted && !wanted())) return { ok: false, dropped: true };
  let token = cfg.control_token;
  if (!token) return { ok: false, later: true };
  const postOnce = tok => fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-YASAKANI-Control': tok },
    body: JSON.stringify(body),
    cache: 'no-store',
  });
  cfg.control_token = null;
  let r;
  try { r = await postOnce(token); } catch (e) { return { ok: false, message: L.gone }; }
  if (r.status === 403) {
    await loadConfig();
    if (!quiet() && (!wanted || wanted()) && cfg.control_token && cfg.control_token !== token) {
      token = cfg.control_token;
      cfg.control_token = null;
      try { r = await postOnce(token); } catch (e) { return { ok: false, message: L.gone }; }
    }
  }
  if (r.status === 202) return { ok: true };
  let message = 'HTTP ' + r.status;
  try { const j = await r.json(); if (j.error && j.error.message) message = j.error.message + ' - ' + message; } catch (e) {}
  await loadConfig();
  return { ok: false, message, retry: r.status === 403 && !!cfg.control_token };
}
function endNow(state, why) {
  phase = state; ready = false; checking = false; downloading = false; switchUpgradeV2 = false; liveStatusProgress = null; endText = why || '';
  if (state === 'stopped') { if (busy) busy.abort(); if (bench) bench.abort(); if (agAbort) agAbort.abort(); }
  clearTimeout(pollTimer); clearTimeout(gpuTimer); clearTimeout(diagTimer); clearTimeout(wizTimer); clearTimeout(dshTimer); clearInterval(clockTimer);
  $('ask').hidden = true; $('upd').hidden = true; $('upd_pill').hidden = true; updOff = true;
  refresh();
}
let asked = 0;
function askQuit() {
  if (quiet()) return;
  closeDrawers();
  asked++;
  $('ask_text').textContent = L.q_ask; $('ask_yes').disabled = false; $('ask').hidden = false;
  $('ask_no').focus();
}
$('quit').addEventListener('click', askQuit);
$('quit2').addEventListener('click', askQuit);
$('ask_no').addEventListener('click', () => { asked++; $('ask').hidden = true; });
$('ask_yes').addEventListener('click', async () => {
  const mine = asked;
  $('ask_yes').disabled = true;
  const res = await control('/webchat/shutdown', {}, text => { $('ask_text').textContent = text; }, () => asked === mine);
  if (res.ok) { endNow('stopped', 'q_done'); return; }
  if (res.dropped) return;
  $('ask_yes').disabled = false;
  $('ask_text').textContent = res.later ? L.c_later : res.retry ? L.c_retry : t('q_fail', { m: res.message });
});

$('m_list').addEventListener('click', async e => {
  const up = e.target instanceof Element ? e.target.closest('button[data-upgrade-v2]') : null;
  if (up && !up.disabled && !pending && !busy && !bench) {
    await startV2Upgrade(up.dataset.upgradeV2, 'm_note');
    return;
  }
  const b = e.target instanceof Element ? e.target.closest('button[data-model]') : null;
  if (!b || b.disabled || pending || busy || bench) return;
  const name = b.dataset.model, wantDl = b.dataset.download === '1';
  resetSpeedWindow();
  if (phase === 'setup' || (wizData && wizData.needs_setup)) {
    pending = true; $('m_note').textContent = ''; paintModel();
    try {
      const r = await fetchWithControlToken('/webchat/setup/start', {
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: name, install_loop: false }),
      });
      const j = r ? await r.json().catch(() => ({})) : {};
      if (!r || !r.ok) {
        $('m_note').textContent = (j && j.error && j.error.message) || (r ? ('HTTP ' + r.status) : L.c_later);
      } else {
        wizSelected = name;
        closeDrawers();
        showTab('setup');
        await fetchSetupState();
        scheduleWizPoll();
      }
    } catch (err) { $('m_note').textContent = L.gone; }
    pending = false;
    refresh();
    return;
  }
  const reqBody = wantDl ? { model: name, download: true } : { model: name };
  pending = true; $('m_note').textContent = ''; paintModel();
  const res = await control('/webchat/switch_model', reqBody, text => { $('m_note').textContent = text; });
  pending = false;
  $('m_note').textContent = res.ok || res.dropped ? '' : res.later ? L.c_later : res.retry ? L.c_retry : t('md_sw_fail', { m: res.message });
  if (res.ok && !quiet()) {
    phase = 'switching'; ready = false; ran = false; checking = false; downloading = wantDl; health = null;
    switchAt = performance.now(); switchTo = name; switchLoop = 0; lostAt = 0; lostTries = 0;
    closeDrawers(); pollIn(800);
  }
  refresh();
});
async function switchLoopMode(passes) {
  const maxL = Math.max(3, Number(cfg.loop_max) || 3);
  const lp = Number(cfg.loop_passes) || 1;
  if (!Number.isInteger(passes) || passes < 1 || passes > maxL || passes === lp || pending || busy || bench || !controls || cfg.loop_supported !== true) { paintModel(); return; }
  const wantDl = passes > 1 && !cfg.loop_installed;
  pending = true; $('m_note').textContent = ''; imgNote(''); paintModel();
  const res = await control('/webchat/switch_model', { model: cfg.model, loop: passes }, text => { $('m_note').textContent = text; if (tab === 'chat') imgNote(text); });
  pending = false;
  const note = res.ok || res.dropped ? '' : res.later ? L.c_later : res.retry ? L.c_retry : t('md_sw_fail', { m: res.message });
  $('m_note').textContent = note; if (tab === 'chat') imgNote(note);
  if (res.ok && !quiet()) {
    phase = 'switching'; ready = false; ran = false; checking = false; downloading = wantDl; health = null;
    switchAt = performance.now(); switchTo = cfg.model; switchLoop = passes; lostAt = 0; lostTries = 0;
    pollIn(1000);
  }
  refresh();
}
$('loop_btns').addEventListener('click', e => {
  const b = e.target instanceof Element ? e.target.closest('button[data-loop]') : null;
  if (!b || b.disabled) return;
  const n = Number(b.dataset.loop);
  if (n >= 1 && n <= (Number(cfg.loop_max) || 3)) switchLoopMode(n);
});
$('loop_sel').addEventListener('change', e => {
  const n = Number(e.target.value);
  if (n >= 1 && n <= (Number(cfg.loop_max) || 3)) switchLoopMode(n);
});

function showUpdate() {
  const u = cfg.update;
  if (!u || !cfg.update_token || updOff) { $('upd_pill').hidden = true; return; }
  put('upd_pill', '↑ v' + u.version);
  $('upd_pill').hidden = false;
  if (!$('upd').hidden) return;
  $('upd_text').textContent = t('upd', { v: u.version });
  $('upd_go').textContent = L.upd_go; $('upd_later').textContent = L.upd_later;
  $('upd').hidden = false;
}
$('upd_pill').addEventListener('click', () => { updOff = false; $('upd').hidden = false; });
$('upd_later').addEventListener('click', () => { $('upd').hidden = true; updOff = true; });

function paintCheck() {
  const show = controls && cfg.update_check_now === true && !cfg.update && !quiet();
  const b = $('chk_upd');
  b.hidden = !show && !checkingUpd; b.disabled = checkingUpd;
  put('chk_upd', checkingUpd ? L.chk_run : L.chk); b.title = L.chk_tip;
  if (!show && !checkingUpd) put('chk_note', '');
}
$('chk_upd').addEventListener('click', async () => {
  if (checkingUpd || quiet()) return;
  checkingUpd = true; put('chk_note', ''); paintCheck();
  let note = '';
  const c = new AbortController(), timer = setTimeout(() => c.abort(), CHECK_MS);
  try {
    const r = await fetchWithControlToken('/webchat/check_update', { signal: c.signal });
    if (!r) { note = L.c_later; }
    else {
      let j = null;
      try { j = await r.json(); } catch (e) {}
      if (r.status === 403) { await loadConfig(); note = L.c_retry; }
      else if (!r.ok || !j || typeof j !== 'object') note = t('chk_fail', { m: (j && j.error && j.error.message) || 'HTTP ' + r.status });
      else if (j.state === 'newer') { await loadConfig(); }
      else if (j.state === 'latest') note = t('chk_latest', { v: String(j.version) });
      else if (j.state === 'busy') note = L.chk_busy;
      else note = t('chk_fail', { m: String(j.message || '') });
    }
  } catch (e) { note = t('chk_fail', { m: e.name === 'AbortError' ? 'timeout' : L.gone }); }
  finally { clearTimeout(timer); }
  checkingUpd = false;
  if (quiet()) return;
  refresh(); put('chk_note', note);
});

$('upd_go').addEventListener('click', async () => {
  if (busy) busy.abort();
  if (bench) bench.abort();
  $('upd_go').disabled = true;
  try {
    const r = await fetch('/webchat/update', { method: 'POST', headers: { 'X-Yasakani-Token': cfg.update_token }, cache: 'no-store' });
    if (r.status !== 202) throw new Error('HTTP ' + r.status);
  } catch (e) {
    $('upd_text').textContent = t('upd_fail', { m: e.message }); $('upd_go').disabled = false; return;
  }
  cfg.update_token = null;
  phase = 'updating'; ready = false; checking = false; updOff = true;
  clearTimeout(pollTimer); clearTimeout(gpuTimer); clearTimeout(diagTimer); $('ask').hidden = true;
  refresh();
  $('upd_go').hidden = true; $('upd_later').hidden = true; $('send').disabled = true;
  $('upd_text').textContent = L.upd_wait;
  const t0 = performance.now(), old = cfg.version, oldToken = cfg.control_token;
  let away = false;
  (async function back() {
    let c = null;
    try { const r = await get('/webchat/config'); if (r.ok) c = await r.json(); } catch (e) { if (e.name !== 'AbortError') away = true; }
    if (phase !== 'updating') return;
    if (c && c.version && c.version !== old) { location.reload(); return; }
    if (c && typeof c === 'object' && (away || (typeof c.control_token === 'string' && c.control_token !== oldToken))) {
      controls = 'control_token' in c; Object.assign(cfg, { control_token: null }, c);
      phase = 'loading'; loadBase = 0; loadAt = performance.now(); gap = true;
      $('upd_text').textContent = L.upd_same;
      tick(); return;
    }
    if (performance.now() - t0 > UPDATE_MS) { endNow('ended', 'upd_lost'); return; }
    setTimeout(back, 2000);
  })();
});

// ---- Bootstrap
(async function start() {
  idb = await openDB();
  await migrateLegacyStore();
  savedChats = await dbGetAll();
  activeChat = makeEmptyChat();
  await loadConfig();
  let savedLang = null;
  try { savedLang = localStorage.getItem('yasakani_lang'); } catch (e) {}
  if (!savedLang && cfg.lang && TEXT[cfg.lang]) { langCode = cfg.lang; L = TEXT[langCode]; }
  applyLanguage();
  grow();
  const initialHash = location.hash.slice(1);
  if (cfg.needs_setup) {
    phase = 'setup';
    wasSetupFlow = true;
    showTab('setup', true);
  } else {
    showTab(initialHash || 'chat', true);
  }
  clockTimer = setInterval(() => { if (waiting()) paintStatus(); }, 500);
  tick();
})();
