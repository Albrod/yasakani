// ---- View 1: Setup Wizard Controller (#setup)
let wizData = null, wizSelected = 'qwen4-35b-a3b-balanced-16gb';
function modelDesc(m) {
  if (!m) return '';
  const descMap = {
    quality: L.m_desc_quality, speed: L.m_desc_speed, max: L.m_desc_max,
    light: L.m_desc_light, inkling2: L.m_desc_inkling2, gemma4: L.m_desc_g4,
  };
  const customDesc = langCode === 'ja' ? (m.description_ja || m.desc_ja || '') : (m.description || m.desc || '');
  if (customDesc) return String(customDesc);
  if (m.key in QWEN4_I18N) return t(QWEN4_I18N[m.key][1]);
  return descMap[m.key] || '';
}
function modelUnfitText(m) {
  if (!m || m.fits !== false) return '';
  const txt = langCode === 'ja' ? (m.unfit_reason_ja || m.unfit_reason || '') : (m.unfit_reason || m.unfit_reason_ja || '');
  return String(txt || L.wiz_unfit_generic);
}
function modelSharedNote(m) {
  if (!m) return '';
  const txt = langCode === 'ja' ? (m.shared_note_ja || m.shared_note || '') : (m.shared_note || m.shared_note_ja || '');
  return String(txt || '');
}
function isModelInstalled(m) {
  return !!(m && (m.installed === true || m.downloaded === true));
}
function v2UpgradeLabel(m) {
  const g = (m && typeof m.v2_upgrade_gib === 'number' && m.v2_upgrade_gib > 0) ? m.v2_upgrade_gib : null;
  return g !== null ? t('v2_upgrade_btn', { g: g.toFixed(1) }) : L.v2_upgrade_btn_plain;
}
async function startV2Upgrade(modelKey, errId) {
  if (!modelKey || !controls || pending || busy || bench) return;
  const setErr = msg => {
    if (errId === 'm_note') { $('m_note').textContent = msg; }
    else if (errId) { put(errId, msg); }
  };
  setErr('');
  resetSpeedWindow();
  if (phase === 'setup' || (wizData && wizData.needs_setup)) {
    pending = true; paintModel(); paintSetup();
    try {
      const r = await fetchWithControlToken('/webchat/setup/start', {
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: modelKey, install_loop: false, upgrade_v2: true }),
      });
      const j = r ? await r.json().catch(() => ({})) : {};
      if (!r || !r.ok) {
        setErr((j && j.error && j.error.message) || (r ? ('HTTP ' + r.status) : L.c_later));
      } else {
        wizSelected = modelKey;
        closeDrawers();
        showTab('setup');
        await fetchSetupState();
        scheduleWizPoll();
      }
    } catch (e) { setErr(L.gone); }
    pending = false;
    refresh();
    paintSetup();
    return;
  }
  pending = true; paintModel(); paintSetup();
  const res = await control('/webchat/switch_model', { model: modelKey, download: true, upgrade_v2: true }, setErr);
  pending = false;
  if (res.ok && !quiet()) {
    phase = 'switching'; ready = false; ran = false; checking = false; downloading = true; switchUpgradeV2 = true; health = null;
    switchAt = performance.now(); switchTo = modelKey; switchLoop = 0; lostAt = 0; lostTries = 0;
    closeDrawers();
    showTab('chat');
    pollIn(800);
  } else if (!res.dropped) {
    setErr(res.later ? L.c_later : res.retry ? L.c_retry : t('md_sw_fail', { m: res.message || '' }));
  }
  refresh();
  paintSetup();
}
function paintStorageReadout() {
  const dir = (wizData && wizData.storage_dir) || cfg.storage_dir || '';
  const freeRaw = (wizData && typeof wizData.free_gib === 'number') ? wizData.free_gib
    : (typeof cfg.free_gib === 'number' ? cfg.free_gib
    : (wizData && wizData.hardware && typeof wizData.hardware.disk_free_gb === 'number' ? wizData.hardware.disk_free_gb : null));
  const freeTxt = freeRaw != null && Number.isFinite(freeRaw) ? t('storage_free', { g: Number(freeRaw).toFixed(1) }) : '';
  put('wiz_storage_path', dir || '–');
  put('md_storage_path', dir || '–');
  $('wiz_storage_free').hidden = !freeTxt;
  if (freeTxt) put('wiz_storage_free', freeTxt);
  $('md_storage_free').hidden = !freeTxt;
  if (freeTxt) put('md_storage_free', freeTxt);
  $('wiz_storage_btn').disabled = !controls || quiet();
  $('md_storage_btn').disabled = !controls || quiet();
  $('wiz_rescan_btn').disabled = !controls || quiet();
  $('md_rescan_btn').disabled = !controls || quiet();
}
async function fetchSetupState() {
  try {
    const r = await get('/webchat/setup/state');
    if (!r.ok) return null;
    wizData = await r.json();
    if (wizData && typeof wizData.storage_dir === 'string') cfg.storage_dir = wizData.storage_dir;
    if (wizData && typeof wizData.free_gib === 'number') cfg.free_gib = wizData.free_gib;
    if (wizData && typeof wizData.model_drawer_unlocked === 'boolean') cfg.model_drawer_unlocked = wizData.model_drawer_unlocked;
    if (wizData && typeof wizData.is_qwen4 === 'boolean' && cfg.is_qwen4 === undefined) cfg.is_qwen4 = wizData.is_qwen4;
    if (wizData && typeof wizData.vision_enabled === 'boolean' && !ready && cfg.vision_enabled === undefined) {
      cfg.vision_enabled = wizData.vision_enabled;
      vision = wizData.vision_enabled;
    }
    if (wizData && Array.isArray(wizData.models)) {
      const rec = wizData.models.find(m => (m.qwen4_recommended || m.recommended) && m.fits !== false) || wizData.models.find(m => m.fits !== false);
      if (!wizData.models.some(m => m.key === wizSelected && m.fits !== false) && rec) wizSelected = rec.key;
    }
    paintSetup();
    modelsShown = null;
    paintModel();
    return wizData;
  } catch (e) { return null; }
}
async function triggerRescan(btn) {
  if (btn) btn.disabled = true;
  try {
    const r = await fetchWithControlToken('/webchat/setup/rescan', {
      headers: { 'Content-Type': 'application/json' },
      body: '{}',
    });
    if (r && r.ok) {
      const j = await r.json().catch(() => ({}));
      const st = (j && j.state && typeof j.state === 'object') ? j.state : j;
      if (st && (Array.isArray(st.models) || st.hardware || st.storage_dir)) {
        wizData = Object.assign({}, wizData || {}, st);
      } else {
        await fetchSetupState();
      }
      await loadConfig();
      paintSetup();
      modelsShown = null;
      paintModel();
      showToast(L.rescan_done);
      return;
    }
    await loadConfig();
    await fetchSetupState();
    modelsShown = null;
    paintModel();
    showToast(L.rescan_done);
  } catch (e) {
    showToast(L.gone);
  } finally {
    if (btn) btn.disabled = false;
  }
}
async function promptChangeStorage(errId) {
  const curDir = (wizData && wizData.storage_dir) || cfg.storage_dir || '';
  const next = await openInputModal(L.storage_prompt, curDir, null);
  if (next === null) return;
  const trimmed = next.trim();
  if (!trimmed) return;
  if (errId) put(errId, '');
  try {
    const r = await fetchWithControlToken('/webchat/setup/storage', {
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: trimmed }),
    });
    if (!r) { if (errId) put(errId, L.c_later); return; }
    const j = await r.json().catch(() => ({}));
    if (!r.ok || j.ok === false) {
      const msg = (typeof j.error === 'string' && j.error) || (j.error && j.error.message) || ('HTTP ' + r.status);
      if (errId) put(errId, msg);
      showToast(msg);
      return;
    }
    if (typeof j.storage_dir === 'string') { cfg.storage_dir = j.storage_dir; if (wizData) wizData.storage_dir = j.storage_dir; }
    if (typeof j.free_gib === 'number') { cfg.free_gib = j.free_gib; if (wizData) wizData.free_gib = j.free_gib; }
    if (j.state && typeof j.state === 'object') wizData = j.state;
    await loadConfig();
    await fetchSetupState();
    modelsShown = null;
    paintModel();
    showToast(L.storage_saved);
  } catch (e) {
    if (errId) put(errId, L.gone);
  }
}
async function cancelActiveSwitchOrSetup() {
  try {
    let r = await fetchWithControlToken('/webchat/setup/switch_cancel', {
      headers: { 'Content-Type': 'application/json' },
      body: '{}',
    });
    if (!r || r.status === 404) {
      r = await fetchWithControlToken('/webchat/setup/cancel', {
        headers: { 'Content-Type': 'application/json' },
        body: '{}',
      });
    }
    if (r && r.ok) {
      showToast(L.cancel_sent);
      await fetchSetupState();
      pollIn(500);
    }
  } catch (e) {}
}
$('wiz_rescan_btn').addEventListener('click', () => triggerRescan($('wiz_rescan_btn')));
$('md_rescan_btn').addEventListener('click', () => triggerRescan($('md_rescan_btn')));
$('wiz_storage_btn').addEventListener('click', () => promptChangeStorage('wiz_storage_err'));
$('md_storage_btn').addEventListener('click', () => promptChangeStorage('md_storage_err'));
$('load_cancel').addEventListener('click', cancelActiveSwitchOrSetup);
$('md_sw_cancel').addEventListener('click', cancelActiveSwitchOrSetup);

function paintSetup() {
  paintStorageReadout();
  if (!wizData) return;
  const hw = wizData.hardware || {}, g = hw.gpu || {};
  const drvBadge = $('wiz_drv_badge');
  const dv = hw.driver_verdict || 'unknown';
  const isRocmGpu = g.backend === 'rocm' || /^rocm/i.test(String(g.driver || ''));
  drvBadge.className = 'badge ' + (dv === 'ok' ? 'green' : dv === 'old' ? 'red' : 'yellow');
  drvBadge.textContent = dv === 'ok' ? (isRocmGpu ? L.wiz_drv_rocm : L.wiz_drv_ok) : dv === 'old' ? L.wiz_drv_old : L.wiz_drv_unk;

  const hgrid = $('wiz_hw_grid'); hgrid.textContent = '';
  const ram = hw.ram && typeof hw.ram === 'object' ? hw.ram : null;
  const ramText = ram && ram.total_mib
    ? ((ram.available_gb != null ? ram.available_gb.toFixed(1) + ' / ' : '') + (ram.total_gb != null ? ram.total_gb.toFixed(1) : (ram.total_mib / 1024).toFixed(1)) + ' GB' + (ram.ple_mode ? ' · ' + ram.ple_mode : ''))
    : L.unknown;
  const freeDisk = typeof wizData.free_gib === 'number' ? wizData.free_gib : hw.disk_free_gb;
  const gpuArchSuffix = g.cc ? ' (CC ' + g.cc + ')' : (g.rocm_arch ? ' (ROCm ' + g.rocm_arch + ')' : (isRocmGpu ? ' (ROCm)' : ''));
  const items = [
    [L.wiz_hw_os, (hw.os === 'linux' ? 'Linux' : 'Windows') + ' · Python ' + (hw.python_version || '?')],
    [L.wiz_hw_gpu, (g.name || L.unknown) + gpuArchSuffix],
    [L.wiz_hw_vram, g.total_mib ? ((g.used_mib != null ? (g.used_mib / 1024).toFixed(1) + ' / ' : '') + (g.total_mib / 1024).toFixed(1) + ' GB') : L.unknown],
    [L.wiz_hw_ram, ramText],
    [L.wiz_hw_disk, freeDisk != null ? Number(freeDisk).toFixed(1) + ' GB' : L.unknown],
  ];
  for (const [k, v] of items) {
    const box = el('div', 'hw-item');
    box.appendChild(el('div', 'k', k));
    box.appendChild(el('div', 'v', v));
    hgrid.appendChild(box);
  }

  const models = Array.isArray(wizData.models) ? wizData.models : [];
  if (models.length) put('wiz_models_title', t('wiz_models_title_n', { n: models.length }));
  const mgrid = $('wiz_model_grid'); mgrid.textContent = '';
  const task = wizData.task || { phase: 'idle' };
  const prog = normProgress(task);
  const running = ['engine', 'venv', 'model_download', 'downloading', 'loop_download', 'verifying', 'linking', 'starting'].includes(task.phase);

  const drawerUnlocked = cfg.model_drawer_unlocked !== false && wizData.model_drawer_unlocked !== false;
  const canSwitchFromSetup = !!(controls && cfg.setup_available && (drawerUnlocked || isKnownModel(cfg.model)));
  for (const m of models) {
    const fits = m.fits !== false;
    const inst = isModelInstalled(m);
    const hasV2Upg = m.v2_upgrade_available === true;
    const card = el('div', 'mcard' + (m.key === wizSelected ? ' selected' : '') + (!fits ? ' disabled' : ''));
    const top = el('div', 'mcard-top');
    top.appendChild(el('div', 'mcard-name', modelName(m.key, m)));
    const bwrap = el('div', 'line');
    if (m.recommended || m.qwen4_recommended) bwrap.appendChild(el('span', 'badge gold', L.wiz_rec));
    if (m.current) bwrap.appendChild(el('span', 'badge green', L.md_cur));
    else if (inst) bwrap.appendChild(el('span', 'badge green', L.wiz_inst));
    else if (!fits) bwrap.appendChild(el('span', 'badge red', L.wiz_nofit));
    else bwrap.appendChild(el('span', 'badge blue', L.wiz_fits));
    if (hasV2Upg) bwrap.appendChild(el('span', 'badge yellow', L.v2_badge_cur));
    else if ((isQwen4Key(m.key) || m.is_qwen4) && inst && m.weights_generation === 'v2') bwrap.appendChild(el('span', 'badge green', L.v2_badge_ready));
    top.appendChild(bwrap);
    card.appendChild(top);
    card.appendChild(el('div', 'mcard-desc', modelDesc(m)));
    const tags = el('div', 'mcard-tags');
    if (isQwen4Key(m.key) || m.is_qwen4) tags.appendChild(el('span', 'badge dim', 'Qwen4 MoE'));
    if (m.ple_file && m.ple_host_gib) tags.appendChild(el('span', 'badge dim', 'PLE ' + m.ple_file + ' ' + Number(m.ple_host_gib).toFixed(1) + 'G'));
    if (m.loop_supported) tags.appendChild(el('span', 'badge dim', 'LOOPthinking T=1..3'));
    if (m.vision) tags.appendChild(el('span', 'badge blue', 'Vision'));
    if (m.experimental) tags.appendChild(el('span', 'badge yellow', 'Experimental'));
    card.appendChild(tags);
    const shNote = modelSharedNote(m);
    if (shNote) card.appendChild(el('div', 'mcard-note', shNote));
    if (!fits) card.appendChild(el('div', 'mcard-unfit', modelUnfitText(m)));
    if (hasV2Upg && fits) {
      const urow = el('div', 'mcard-v2-row');
      const ubtn = el('button', 'btn2 v2-upg-btn', v2UpgradeLabel(m));
      ubtn.type = 'button';
      ubtn.title = L.v2_upgrade_tip;
      ubtn.dataset.upgradeV2 = m.key;
      ubtn.disabled = running || pending || !!busy || !!bench || !controls || !cfg.setup_available || (!wizData.needs_setup && !canSwitchFromSetup);
      ubtn.addEventListener('click', ev => {
        ev.stopPropagation();
        startV2Upgrade(m.key, 'wiz_err');
      });
      urow.appendChild(ubtn);
      card.appendChild(urow);
    }
    const stats = el('div', 'mcard-stats');
    const netDl = (typeof m.net_download_gib === 'number' && !inst) ? m.net_download_gib : null;
    const szVal = typeof m.size_gb === 'number' ? m.size_gb : (typeof m.weights_gib === 'number' ? m.weights_gib : null);
    const szTxt = netDl !== null ? t('wiz_dl_net', { g: netDl.toFixed(1) }) : (szVal !== null ? szVal.toFixed(1) + ' GB' : '–');
    stats.appendChild(el('span', null, szTxt));
    stats.appendChild(el('span', null, m.est_context ? 'ctx ' + fmt(m.est_context) : '–'));
    card.appendChild(stats);
    if (fits && !running) {
      card.addEventListener('click', () => { wizSelected = m.key; paintSetup(); });
    }
    mgrid.appendChild(card);
  }

  const hasQ4InModels = models.some(m => m && (isQwen4Key(m.key) || m.is_qwen4));
  const q4Profs = Array.isArray(wizData.qwen4_profiles) ? wizData.qwen4_profiles : [];
  const q4Card = $('wiz_q4_card');
  if (q4Card) {
    // When v0.6.4 backend includes all 4 Qwen4 tiers in models[], hide legacy read-only card completely
    q4Card.hidden = hasQ4InModels || !q4Profs.length;
    if (!q4Card.hidden) {
      const p0 = q4Profs[0];
      put('wiz_q4_ple_badge', 'PLE ' + (p0.ple_file || '.ple8') + ' (' + Number(p0.ple_host_gib || 0).toFixed(2) + ' GB · ' + (p0.ple_mode || 'auto') + ')');
      const q4Grid = $('wiz_q4_grid'); q4Grid.textContent = '';
      const q4NameMap = { p1_max32: L.q4_p1_max32, p2_lnord4: L.q4_p2_lnord4, p3_lnord3: L.q4_p3_lnord3, p4_lnord2: L.q4_p4_lnord2 };
      const q4DescMap = { p1_max32: L.q4_desc_p1_max32, p2_lnord4: L.q4_desc_p2_lnord4, p3_lnord3: L.q4_desc_p3_lnord3, p4_lnord2: L.q4_desc_p4_lnord2 };
      for (const qp of q4Profs) {
        const canSelectProf = !!(qp.selectable || qp.model_key);
        const fits = qp.fits !== false;
        const cardCls = (canSelectProf ? 'mcard' : 'mcard info-only') + ((canSelectProf ? (qp.model_key === wizSelected) : qp.recommended) ? ' selected' : '') + (!fits ? ' disabled' : '');
        const card = el('div', cardCls);
        const top = el('div', 'mcard-top');
        top.appendChild(el('div', 'mcard-name', q4NameMap[qp.key] || qp.key));
        const bwrap = el('div', 'line');
        if (qp.recommended) bwrap.appendChild(el('span', 'badge gold', L.wiz_rec));
        if (qp.installed || qp.downloaded) bwrap.appendChild(el('span', 'badge green', L.wiz_q4_detected));
        else if (!fits) bwrap.appendChild(el('span', 'badge red', L.wiz_nofit));
        else bwrap.appendChild(el('span', 'badge blue', L.wiz_fits));
        top.appendChild(bwrap);
        card.appendChild(top);
        card.appendChild(el('div', 'mcard-desc', q4DescMap[qp.key] || ''));
        const tags = el('div', 'mcard-tags');
        tags.appendChild(el('span', 'badge dim', qp.target_vram_gb + ' GB GPU'));
        tags.appendChild(el('span', 'badge dim', 'PLE ' + (qp.ple_file || '.ple8') + ' ' + Number(qp.ple_host_gib || 0).toFixed(2) + 'G'));
        if (qp.addons_fit || qp.vision) tags.appendChild(el('span', 'badge blue', 'DFlash2 + Vision Q8'));
        if (qp.local_dir) tags.appendChild(el('span', 'badge green', 'models/' + qp.local_dir));
        card.appendChild(tags);
        if (!fits) card.appendChild(el('div', 'mcard-unfit', modelUnfitText(qp)));
        if (qp.local_dir && !canSelectProf) {
          const cmdRow = el('div', 'q4-cmd-row');
          const launchCmd = (hw.os === 'linux' ? './START.sh' : 'START.cmd') + ' --model-dir models/' + qp.local_dir;
          cmdRow.appendChild(el('code', null, launchCmd));
          const cpBtn = el('button', 'cb-act', L.copy); cpBtn.type = 'button';
          cpBtn.addEventListener('click', () => copyText(cpBtn, launchCmd));
          cmdRow.appendChild(cpBtn);
          card.appendChild(cmdRow);
        }
        const stats = el('div', 'mcard-stats');
        stats.appendChild(el('span', null, Number(qp.weights_gib || 0).toFixed(2) + ' GB VRAM'));
        stats.appendChild(el('span', null, qp.est_context ? 'ctx ' + fmt(qp.est_context) : '–'));
        card.appendChild(stats);
        if (canSelectProf && fits && !running) {
          card.addEventListener('click', () => { wizSelected = qp.model_key; paintSetup(); });
        }
        q4Grid.appendChild(card);
      }
    }
  }

  const selObj = models.find(m => m.key === wizSelected);
  const loopSupp = !!(selObj && selObj.loop_supported);
  const selIsQ4 = !!(selObj && (isQwen4Key(selObj.key) || selObj.is_qwen4 || selObj.loop_arch === 'qwen4'));
  const selLoopInst = (selObj && typeof selObj.loop_installed === 'boolean')
    ? selObj.loop_installed
    : (selIsQ4 ? !!wizData.loop_installed_qwen4 : !!wizData.loop_installed);
  $('wiz_loop_wrap').hidden = !loopSupp || selLoopInst;
  $('wiz_loop_done').hidden = !loopSupp || !selLoopInst;
  put('wiz_loop_lbl', selIsQ4 ? L.wiz_loop_lbl_q4 : L.wiz_loop_lbl);
  put('wiz_loop_done', selIsQ4 ? L.wiz_loop_done_q4 : L.wiz_loop_done);
  const startBtn = $('wiz_start_btn');
  if (wizData.needs_setup) {
    startBtn.textContent = L.wiz_start;
    startBtn.disabled = running || !selObj || selObj.fits === false || !controls || !cfg.setup_available;
  } else if (selObj && selObj.current && selObj.v2_upgrade_available) {
    startBtn.textContent = (typeof selObj.v2_upgrade_gib === 'number' && selObj.v2_upgrade_gib > 0)
      ? t('wiz_v2_start', { g: selObj.v2_upgrade_gib.toFixed(1) }) : L.v2_upgrade_btn_plain;
    startBtn.disabled = running || selObj.fits === false || !canSwitchFromSetup || !!busy || !!bench || pending;
  } else {
    startBtn.textContent = selObj && isModelInstalled(selObj) ? L.wiz_switch_now : L.wiz_dl_switch;
    startBtn.disabled = running || !selObj || selObj.fits === false || !canSwitchFromSetup || (selObj && selObj.current) || !!busy || !!bench;
    if (!canSwitchFromSetup && !isKnownModel(cfg.model)) put('wiz_err', L.md_custom);
  }

  const showProg = task.phase && task.phase !== 'idle';
  $('wiz_prog_card').hidden = !showProg;
  if (showProg && prog) {
    const phaseMap = { engine: 0, venv: 1, model_download: 2, downloading: 2, loop_download: 2, linking: 2, verifying: 3, starting: 4, ready: 4 };
    const effPhase = task.phase === 'error' ? (task.failed_phase || '') : task.phase;
    const curIdx = effPhase in phaseMap ? phaseMap[effPhase] : -1;
    const stepper = $('wiz_stepper'); stepper.textContent = '';
    L.wiz_steps.forEach((lbl, idx) => {
      let cls = 'step-box';
      if (task.phase === 'error' && idx === Math.max(0, curIdx)) cls += ' err';
      else if (task.phase === 'ready' || (curIdx >= 0 && idx < curIdx)) cls += ' done';
      else if (idx === curIdx) cls += ' active';
      stepper.appendChild(el('div', cls, (idx + 1) + '. ' + lbl));
    });
    const pctVal = Math.max(0, Math.min(100, prog.percent != null ? prog.percent : 0));
    $('wiz_pbar').style.width = pctVal.toFixed(1) + '%';
    const phaseLabel = task.phase === 'verifying' ? L.wiz_phase_verify : task.phase === 'linking' ? L.wiz_phase_link
      : task.phase === 'loop_download' ? L.wiz_phase_loop_dl
      : (task.phase === 'downloading' || task.phase === 'model_download') ? L.wiz_phase_dl : task.phase === 'ready' ? L.wiz_phase_ready : '';
    put('wiz_prog_msg', prog.message || phaseLabel || task.phase);
    if (prog.bytesTotal > 0) {
      if (prog.bytesTotal < 5e8) put('wiz_prog_bytes', (prog.bytesDone / 1048576).toFixed(1) + ' / ' + (prog.bytesTotal / 1048576).toFixed(1) + ' MiB (' + pctVal.toFixed(1) + '%)');
      else put('wiz_prog_bytes', (prog.bytesDone / 1e9).toFixed(2) + ' / ' + (prog.bytesTotal / 1e9).toFixed(2) + ' GB (' + pctVal.toFixed(1) + '%)');
    } else put('wiz_prog_bytes', pctVal.toFixed(0) + '%');
    let sp = '';
    const avgMbps = prog.mbps > 0 ? smoothMbps(prog.mbps) : 0;
    if (avgMbps > 0) sp += avgMbps.toFixed(1) + ' MB/s';
    const etaStr = fmtEta(prog.etaSec);
    if (etaStr) sp += (sp ? ' · ETA ' : 'ETA ') + etaStr;
    put('wiz_prog_speed', sp);
    const vEl = $('wiz_prog_verify');
    if (task.phase === 'verifying' && (prog.verifyFile || prog.verifyPct != null)) {
      vEl.hidden = false;
      vEl.textContent = L.wiz_phase_verify + (prog.verifyFile ? ': ' + prog.verifyFile : '') + (prog.verifyPct != null ? ' (' + prog.verifyPct.toFixed(1) + '%)' : '');
    } else {
      vEl.hidden = true;
    }
    $('wiz_cancel_btn').hidden = !running;
    $('wiz_cancel_btn').disabled = !!prog.cancelRequested;

    const cbox = $('wiz_checks'); cbox.textContent = '';
    const ch = task.checks || {};
    for (const k of ['info', 'verify', 'selfcheck']) {
      const st = ch[k] || 'pending';
      const color = st === 'pass' ? 'green' : st === 'warn' ? 'yellow' : st === 'fail' ? 'red' : st === 'running' ? 'blue' : 'dim';
      cbox.appendChild(el('span', 'badge ' + color, k + ': ' + diagStatusLabel(st)));
    }
    $('wiz_ready_bar').hidden = task.phase !== 'ready';
  } else {
    resetSpeedWindow();
  }
}

$('wiz_start_btn').addEventListener('click', async () => {
  if (!wizData || !controls) return;
  put('wiz_err', '');
  const selObj = (wizData.models || []).find(m => m.key === wizSelected);
  if (!selObj || selObj.fits === false) return;
  if (!wizData.needs_setup && phase !== 'setup') {
    const drawerUnlocked = cfg.model_drawer_unlocked !== false && wizData.model_drawer_unlocked !== false;
    if (!cfg.setup_available || (!drawerUnlocked && !isKnownModel(cfg.model))) { put('wiz_err', L.md_custom); return; }
    if (selObj.current && selObj.v2_upgrade_available) {
      await startV2Upgrade(wizSelected, 'wiz_err');
      return;
    }
    const inst = isModelInstalled(selObj);
    const reqBody = inst ? { model: wizSelected } : { model: wizSelected, download: true };
    const wantLoop = !!(selObj.loop_supported && !$('wiz_loop_wrap').hidden && $('wiz_loop_chk').checked);
    const selIsQ4Now = !!(isQwen4Key(selObj.key) || selObj.is_qwen4 || selObj.loop_arch === 'qwen4');
    const selLoopInstNow = typeof selObj.loop_installed === 'boolean'
      ? selObj.loop_installed
      : (selIsQ4Now ? !!wizData.loop_installed_qwen4 : !!wizData.loop_installed);
    if (wantLoop) reqBody.loop = 2;
    resetSpeedWindow();
    const res = await control('/webchat/switch_model', reqBody, text => put('wiz_err', text));
    if (res.ok) {
      phase = 'switching'; ready = false; downloading = !inst || (wantLoop && !selLoopInstNow);
      switchAt = performance.now(); switchTo = wizSelected; switchLoop = wantLoop ? 2 : 0;
      showTab('chat'); pollIn(800); refresh();
    } else if (!res.dropped) put('wiz_err', res.message || L.c_later);
    return;
  }
  resetSpeedWindow();
  try {
    const r = await fetchWithControlToken('/webchat/setup/start', {
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: wizSelected, install_loop: !!$('wiz_loop_chk').checked }),
    });
    if (!r) { put('wiz_err', L.c_later); return; }
    const j = await r.json().catch(() => ({}));
    if (!r.ok) { put('wiz_err', (j.error && j.error.message) || ('HTTP ' + r.status)); return; }
    await fetchSetupState();
    scheduleWizPoll();
  } catch (e) { put('wiz_err', L.gone); }
});
$('wiz_cancel_btn').addEventListener('click', async () => {
  await cancelActiveSwitchOrSetup();
});
$('wiz_go_chat').addEventListener('click', () => showTab('chat'));

function scheduleWizPoll() {
  clearTimeout(wizTimer); wizTimer = null;
  if (tab !== 'setup' || quiet()) return;
  const active = wizData && wizData.task && ['engine', 'venv', 'model_download', 'downloading', 'loop_download', 'verifying', 'linking', 'starting'].includes(wizData.task.phase);
  wizTimer = setTimeout(async () => { await fetchSetupState(); scheduleWizPoll(); }, active ? 700 : 3000);
}

// ---- View 3: Live Diagnostics, Telemetry & Speed Bench (#diag)
function pushVramSample(used, total) {
  if (typeof used !== 'number' || typeof total !== 'number' || total <= 0) return;
  vramSamples.push({ t: Date.now(), used, total });
  if (vramSamples.length > 60) vramSamples.shift();
}
function paintVramSparkline() {
  const svg = $('vram_spark'); svg.textContent = '';
  if (!vramSamples.length) {
    const txt = svgEl('text', { x: 300, y: 50, 'text-anchor': 'middle', fill: 'var(--dim)', 'font-size': 12 });
    txt.textContent = L.spark_wait;
    svg.appendChild(txt);
    return;
  }
  const total = vramSamples[vramSamples.length - 1].total || 1;
  const W = 600, H = 94, pad = 6;
  const pts = vramSamples.map((s, i) => {
    const x = vramSamples.length === 1 ? W : (i / (vramSamples.length - 1)) * W;
    const y = H - pad - Math.min(1, s.used / total) * (H - pad * 2);
    return [x.toFixed(1), y.toFixed(1)];
  });
  for (const frac of [0.25, 0.5, 0.75]) {
    const y = (H - pad - frac * (H - pad * 2)).toFixed(1);
    svg.appendChild(svgEl('line', { x1: 0, y1: y, x2: W, y2: y, stroke: 'var(--line)', 'stroke-dasharray': '4 4' }));
  }
  const poly = pts.map(p => p.join(',')).join(' ');
  const area = '0,' + (H - pad) + ' ' + poly + ' ' + pts[pts.length - 1][0] + ',' + (H - pad);
  svg.appendChild(svgEl('polygon', { points: area, fill: 'var(--accent-dim)' }));
  svg.appendChild(svgEl('polyline', { points: poly, fill: 'none', stroke: 'var(--accent)', 'stroke-width': 2.2 }));
  const vals = vramSamples.map(s => s.used);
  const minV = Math.min(...vals), maxV = Math.max(...vals), curV = vals[vals.length - 1];
  put('spark_meta', 'min ' + (minV / 1024).toFixed(1) + ' GB · now ' + (curV / 1024).toFixed(1) + ' GB · max ' + (maxV / 1024).toFixed(1) + ' / ' + (total / 1024).toFixed(1) + ' GB');
}
function paintDiagnostics() {
  const g = cfg.gpu && typeof cfg.gpu === 'object' ? cfg.gpu : {};
  const total = typeof g.total_mib === 'number' ? g.total_mib : 0, used = typeof g.used_mib === 'number' ? g.used_mib : -1;
  if (total > 0 && used >= 0) {
    const pct = Math.min(100, used / total * 100);
    put('dk_vram_v', (used / 1024).toFixed(1) + ' GB');
    put('dk_vram_sub', fmt(used) + ' / ' + fmt(total) + ' MiB (' + pct.toFixed(0) + '%)');
    $('dk_vram_bar').style.width = pct.toFixed(1) + '%';
    $('vram_mini_fill').style.width = pct.toFixed(1) + '%';
    $('vram_mini_fill').className = pct >= 92 ? 'err' : pct >= 78 ? 'warn' : '';
    put('vram_pill_txt', (used / 1024).toFixed(1) + '/' + (total / 1024).toFixed(0) + 'G');
  } else {
    put('dk_vram_v', '–'); put('dk_vram_sub', ''); put('vram_pill_txt', 'VRAM –');
  }
  const latest = reqHistory[0];
  put('dk_spd_v', latest && Number.isFinite(latest.tps) && latest.tps > 0 ? latest.tps.toFixed(1) : '–');
  put('dk_spd_sub', latest && Number.isFinite(latest.ttftMs) ? 'TTFT ' + Math.round(latest.ttftMs) + ' ms' : 'tok/s');

  const isQ4 = qwen4();
  let sumDraft = 0, sumAcc = 0, sumTau = 0, cntTau = 0, sumPrompt = 0, sumCached = 0, sumAccPct = 0, cntAccPct = 0;
  for (const r of reqHistory) {
    sumDraft += r.draftN || 0; sumAcc += r.draftAcc || 0;
    if (r.acceptPct != null && Number.isFinite(r.acceptPct)) { sumAccPct += r.acceptPct; cntAccPct++; }
    if (r.tau && Number.isFinite(r.tau)) { sumTau += r.tau; cntTau++; }
    sumPrompt += r.promptTok || 0; sumCached += r.cachedTok || 0;
  }
  const healthAcc = health && typeof health.draft_accept_rate === 'number' && Number.isFinite(health.draft_accept_rate) && health.draft_accept_rate > 0 ? health.draft_accept_rate * 100 : null;
  const accPct = sumDraft > 0 ? (sumAcc / sumDraft * 100) : (cntAccPct > 0 ? (sumAccPct / cntAccPct) : healthAcc);
  put('dk_acc_l', isQ4 ? L.dk_q4_acc_l : L.dk_acc);
  const validAcc = accPct != null && Number.isFinite(accPct);
  put('dk_acc_v', validAcc ? accPct.toFixed(1) + '%' : '–');
  put('dk_acc_sub', sumDraft > 0 ? fmt(sumAcc) + ' / ' + fmt(sumDraft) : (validAcc ? L.dk_server_avg : (isQ4 ? L.dk_q4_acc_sub : L.dk_draft_lbl)));
  const ring = $('acc_ring_fg');
  const circ = 113.1;
  ring.setAttribute('stroke-dashoffset', validAcc ? (circ * (1 - Math.min(100, Math.max(0, accPct)) / 100)).toFixed(1) : String(circ));

  const rawHealthTau = health ? (typeof health.tokens_per_pass === 'number' ? health.tokens_per_pass : health.avg_tau) : null;
  const healthTau = typeof rawHealthTau === 'number' && Number.isFinite(rawHealthTau) && rawHealthTau > 0 ? rawHealthTau : null;
  const shownTau = cntTau ? (sumTau / cntTau) : healthTau;
  const validTau = shownTau != null && Number.isFinite(shownTau) && shownTau > 0;
  put('dk_tau_v', validTau ? shownTau.toFixed(2) : '–');
  put('dk_tau_sub', cntTau ? t('dk_runs', { n: cntTau }) : (validTau ? L.dk_server_avg : (isQ4 ? L.dk_q4_tau_sub : 'tok/pass')));

  const cachePct = sumPrompt > 0 ? (sumCached / sumPrompt * 100) : null;
  const healthCached = health && typeof health.cached_tokens_total === 'number' && health.cached_tokens_total > 0 ? health.cached_tokens_total : 0;
  put('dk_cache_v', cachePct != null && Number.isFinite(cachePct) ? cachePct.toFixed(0) + '%' : (healthCached > 0 ? fmt(healthCached) : '–'));
  put('dk_cache_sub', sumPrompt > 0 ? fmt(sumCached) + ' / ' + fmt(sumPrompt) + ' tok' : (healthCached > 0 ? L.dk_cached_tok : L.dk_cached));

  paintVramSparkline();

  const tbody = $('req_hist_body'); tbody.textContent = '';
  if (!reqHistory.length) {
    const tr = el('tr'); const td = el('td', null, L.req_empty); td.colSpan = 10; td.style.color = 'var(--dim)'; tr.appendChild(td); tbody.appendChild(tr);
  } else {
    for (const r of reqHistory) {
      const tr = el('tr');
      const cols = [r.at, r.model, 'T=' + r.loop, fmt(r.promptTok), fmt(r.cachedTok), fmt(r.genTok),
        Math.round(r.ttftMs) + 'ms', r.tps && Number.isFinite(r.tps) ? r.tps.toFixed(1) : '–',
        r.acceptPct != null && Number.isFinite(r.acceptPct) ? r.acceptPct.toFixed(0) + '%' : '–',
        r.tau && Number.isFinite(r.tau) ? r.tau.toFixed(2) : '–'];
      for (const c of cols) tr.appendChild(el('td', null, c));
      tbody.appendChild(tr);
    }
  }
}

let lastDiagSummary = '', lastDiagResult = null;
function diagCheckLabel(c) {
  if (!c) return '';
  if (langCode === 'ja' && c.label_ja) return String(c.label_ja);
  const k = c.id ? ('diag_lbl_' + c.id) : '';
  if (k && L[k]) return L[k];
  return String(c.label || c.id || '');
}
function paintDiagCards() {
  const box = $('diag_cards'); box.textContent = '';
  if (!lastDiagResult || !Array.isArray(lastDiagResult.checks)) return;
  for (const c of lastDiagResult.checks) {
    const card = el('div', 'diag-card');
    const top = el('div', 'diag-card-top');
    top.appendChild(el('span', null, diagCheckLabel(c)));
    const stKey = String(c.status || 'dim').toLowerCase();
    const badgeCls = stKey === 'green' || stKey === 'ok' || stKey === 'pass' ? 'green'
      : stKey === 'yellow' || stKey === 'amber' || stKey === 'warn' ? 'yellow'
      : stKey === 'red' || stKey === 'fail' || stKey === 'error' ? 'red' : 'dim';
    top.appendChild(el('span', 'badge ' + badgeCls, diagStatusLabel(c.status)));
    card.appendChild(top);
    const detail = langCode === 'ja' && c.detail_ja ? String(c.detail_ja) : String(c.detail || '');
    card.appendChild(el('div', 'diag-card-detail', detail));
    box.appendChild(card);
  }
}
$('diag_run_btn').addEventListener('click', async () => {
  if (!controls || quiet()) return;
  $('diag_run_btn').disabled = true; put('diag_run_btn', L.diag_running);
  try {
    const r = await fetchWithControlToken('/webchat/diag/run', {});
    if (!r) { put('diag_run_hint', L.c_later); return; }
    const j = await r.json().catch(() => ({}));
    if (!r.ok) {
      put('diag_run_hint', (j && j.error && j.error.message) || ('HTTP ' + r.status));
      return;
    }
    put('diag_run_hint', L.diag_hint);
    lastDiagResult = j;
    paintDiagCards();
    lastDiagSummary = j.summary || '';
    $('diag_copy').hidden = !lastDiagSummary;
  } catch (e) {
    put('diag_run_hint', L.gone);
  } finally {
    $('diag_run_btn').disabled = false; put('diag_run_btn', L.diag_run_btn);
  }
});
$('diag_copy').addEventListener('click', () => { if (lastDiagSummary) copyText($('diag_copy'), lastDiagSummary); });
$('req_hist_clr').addEventListener('click', () => { reqHistory.length = 0; paintDiagnostics(); });
$('req_hist_exp').addEventListener('click', () => {
  downloadBlob(JSON.stringify(reqHistory, null, 2), 'yasakani_timings_' + new Date().toISOString().slice(0, 10) + '.json', 'application/json;charset=utf-8');
});

async function refreshMetrics() {
  try {
    const r = await get('/metrics');
    if (!r.ok) { put('metrics_status', 'HTTP ' + r.status); return; }
    lastMetricsText = await r.text();
    put('metrics_status', L.diag_st_ok + ' (' + lastMetricsText.length + ' B)');
    const box = $('metrics_box'); box.textContent = '';
    box.appendChild(codeBlock(lastMetricsText.slice(0, 12000), 'text'));
  } catch (e) { put('metrics_status', L.dk_unavail); }
}
$('metrics_refresh').addEventListener('click', refreshMetrics);
$('metrics_card').addEventListener('toggle', () => { if ($('metrics_card').open && !lastMetricsText) refreshMetrics(); });

function scheduleDiagPoll() {
  clearTimeout(diagTimer); diagTimer = null;
  if (tab !== 'diag' || document.hidden || quiet()) return;
  diagTimer = setTimeout(async () => {
    await loadConfig();
    paintDiagnostics();
    if ($('metrics_card').open) refreshMetrics();
    scheduleDiagPoll();
  }, 2000);
}

// ---- In-Browser Speed Benchmark
const BENCH_MAX = 768, BENCH_EDIT_MAX = 1536;
const BENCH_PROMPT = 'Write a Python class for a small LRU cache with get, put and delete, with type hints and docstrings. Then write five unit tests for it and explain the design in a few short paragraphs.';
const BENCH_EDIT_PROMPT = (() => {
  const rows = [];
  for (let i = 1; i <= 40; i++) rows.push(JSON.stringify({ id: 1000 + i, sku: 'ITEM-' + String(i).padStart(3, '0'), warehouse: i % 2 ? 'Tokyo-East' : 'Osaka-Bay', stock: 20 + (i * 7) % 90, active: true }));
  return 'Return all 40 JSONL lines below in full, changing only record id 1018 so that stock is 0 and active is false. Output only the 40 JSONL lines with no extra prose.\n\n' + rows.join('\n');
})();
function peakRate(stamps) {
  let best = 0, lo = 0;
  for (let hi = 0; hi < stamps.length; hi++) {
    while (stamps[hi] - stamps[lo] >= 1000) lo++;
    if (stamps[hi] - stamps[0] >= 1000) best = Math.max(best, hi - lo + 1);
  }
  return best;
}
function paintSpeed() {
  const isQ4 = qwen4();
  const b = $('sp_go'), be = $('sp_edit');
  b.textContent = bench ? L.stop : benchDone ? L.sp_again : L.sp_run; b.classList.toggle('stop', !!bench);
  b.disabled = !bench && (!ready || !!busy);
  $('sp_q4_badge').hidden = !isQ4;
  be.hidden = isQ4;
  be.textContent = L.sp_edit_run; be.disabled = !!bench || !ready || !!busy || isQ4;
  put('sp_lead', isQ4 ? L.sp_lead_q4 : L.sp_lead);
  put('sp_note', isQ4 ? L.sp_note_q4 : L.sp_note);
  put('sp_why', bench ? '' : busy ? L.sp_busy : waiting() ? L.sp_wait : '');
}
async function measure(editMode) {
  if (bench || busy || !ready) return;
  const maxTok = editMode ? BENCH_EDIT_MAX : BENCH_MAX;
  const promptText = editMode ? BENCH_EDIT_PROMPT : BENCH_PROMPT;
  $('sp_cond').textContent = t('sp_cond', { n: fmt(maxTok) });
  const run = bench = new AbortController(), stamps = [];
  let usage = null, timings = null, failed = null;
  for (const id of ['sp_avg', 'sp_peak', 'sp_ttft', 'sp_tok']) $(id).textContent = '–';
  put('sp_state', t('sp_running', { n: 0 }));
  refresh(); meterStart();
  const live = setInterval(() => put('sp_state', t('sp_running', { n: fmt(stamps.length) })), 200);
  const payload = { messages: [{ role: 'user', content: promptText }], stream: true, stream_options: { include_usage: true },
                    temperature: 0, max_tokens: maxTok, chat_template_kwargs: { enable_thinking: false } };
  const tSend = performance.now();
  try {
    const r = await fetch('/v1/chat/completions', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload), signal: run.signal });
    if (!r.ok) throw await refusal(r);
    await readEvents(r, o => {
      if (o.error) { failed = t('err_http', { c: o.error.code || 500, m: o.error.message || '' }); return; }
      if (o.usage) { usage = o.usage; if (!timings && o.usage.timings) timings = o.usage.timings; }
      if (o.timings) timings = o.timings;
      const d = (o.choices && o.choices[0] && o.choices[0].delta) || {};
      if (!(typeof d.content === 'string' && d.content) && !(typeof d.reasoning_content === 'string' && d.reasoning_content)) return;
      const now = performance.now(); stamps.push(now); arrivals.push(now);
    });
  } catch (e) {
    if (e.name === 'AbortError') failed = L.stopped; else failed = e.shown ? e.message : L.err_net;
  }
  clearInterval(live); bench = null; benchDone = true;
  const pieces = stamps.length, n = usage ? usage.completion_tokens : pieces;
  const secs = pieces ? (stamps[pieces - 1] - stamps[0]) / 1000 : 0;
  const avg = n > 16 && secs > 0.1 ? (n - 1) / secs : 0;
  const peak = avg ? Math.max(avg, peakRate(stamps) * n / pieces) : 0;
  const ttftMs = pieces ? (stamps[0] - tSend) : 0;
  meterEnd(avg);
  $('sp_avg').textContent = avg ? fmt(Math.round(avg)) : '–';
  $('sp_peak').textContent = peak ? fmt(Math.round(peak)) : '–';
  $('sp_ttft').textContent = pieces ? (ttftMs / 1000).toFixed(2) : '–';
  $('sp_tok').textContent = pieces ? fmt(n) : '–';
  put('sp_state', failed || (avg ? t('sp_done', { s: ((stamps[pieces - 1] - tSend) / 1000).toFixed(1) }) : L.sp_short));
  if (n > 0) {
    const draftN = (timings && timings.draft_n) || 0, draftAcc = (timings && timings.draft_n_accepted) || 0;
    const passes = draftN > 0 ? Math.max(1, n - draftAcc) : ((timings && Number(timings.passes)) || 0);
    const timingTau = timings && typeof timings.tokens_per_pass === 'number' ? timings.tokens_per_pass : (timings && typeof timings.avg_tau === 'number' ? timings.avg_tau : null);
    const tau = (timingTau != null && timingTau > 0) ? timingTau : (passes > 0 ? n / passes : null);
    recordTelemetry({
      at: new Date().toLocaleTimeString(), model: activeModelLabel() + (editMode ? ' [edit]' : ' [bench]'), loop: Number(cfg.loop_passes) || 1,
      promptTok: usage ? (usage.prompt_tokens || 0) : 0, cachedTok: (usage && usage.prompt_tokens_details && usage.prompt_tokens_details.cached_tokens) || 0,
      genTok: n, ttftMs, tps: avg, draftN, draftAcc, acceptPct: draftN > 0 ? draftAcc / draftN * 100 : null, tau,
    });
  }
  refresh();
}
$('sp_go').addEventListener('click', () => { if (bench) bench.abort(); else measure(false); });
$('sp_edit').addEventListener('click', () => { if (!bench) measure(true); });

// ---- View 4: Agent / Tool-Use Playground (zero-eval safe arithmetic parser + mock tools) & External App Connect
function safeCalc(expr) {
  const s = String(expr || '').replace(/\s+/g, '');
  let pos = 0;
  function parseExpr() {
    let left = parseTerm();
    while (pos < s.length && (s[pos] === '+' || s[pos] === '-')) {
      const op = s[pos++]; const right = parseTerm();
      left = op === '+' ? left + right : left - right;
    }
    return left;
  }
  function parseTerm() {
    let left = parsePower();
    while (pos < s.length && (s[pos] === '*' || s[pos] === '/' || s[pos] === '%')) {
      const op = s[pos++]; const right = parsePower();
      if ((op === '/' || op === '%') && right === 0) throw new Error('division by zero');
      left = op === '*' ? left * right : op === '/' ? left / right : left % right;
    }
    return left;
  }
  function parsePower() {
    let base = parseUnary();
    if (pos < s.length && s[pos] === '^') { pos++; base = Math.pow(base, parsePower()); }
    return base;
  }
  function parseUnary() {
    if (s[pos] === '-') { pos++; return -parseUnary(); }
    if (s[pos] === '+') { pos++; return parseUnary(); }
    if (s[pos] === '(') {
      pos++; const v = parseExpr();
      if (s[pos] !== ')') throw new Error('unmatched parenthesis');
      pos++; return v;
    }
    const m = /^\d+(?:\.\d+)?/.exec(s.slice(pos));
    if (!m) throw new Error('unexpected token at ' + pos);
    pos += m[0].length;
    return Number(m[0]);
  }
  if (!s) throw new Error('empty expression');
  const out = parseExpr();
  if (pos !== s.length) throw new Error('trailing characters');
  return out;
}

const BUILTIN_TOOLS = [
  {
    enabled: true, builtin: true,
    def: { type: 'function', function: { name: 'calculator', description: 'Evaluate an arithmetic expression (+, -, *, /, ^, parentheses)', parameters: { type: 'object', properties: { expression: { type: 'string' } }, required: ['expression'] } } },
    run: args => { try { return { result: safeCalc(args.expression) }; } catch (e) { return { error: e.message }; } },
  },
  {
    enabled: true, builtin: true,
    def: { type: 'function', function: { name: 'get_current_time', description: 'Return the current local date and ISO timestamp', parameters: { type: 'object', properties: { timezone: { type: 'string' } } } } },
    run: args => ({ iso: new Date().toISOString(), local: new Date().toLocaleString(), timezone: args.timezone || Intl.DateTimeFormat().resolvedOptions().timeZone }),
  },
  {
    enabled: true, builtin: true,
    def: { type: 'function', function: { name: 'json_validator', description: 'Validate a JSON string and report top-level keys or syntax error', parameters: { type: 'object', properties: { json_string: { type: 'string' } }, required: ['json_string'] } } },
    run: args => { try { const o = JSON.parse(args.json_string || ''); return { valid: true, type: Array.isArray(o) ? 'array' : typeof o, keys: o && typeof o === 'object' ? Object.keys(o) : [] }; } catch (e) { return { valid: false, error: e.message }; } },
  },
];
let customTools = [];
let agMessages = [], agPendingCalls = [], agAbort = null;

function paintAgentChoice() {
  const sel = $('ag_choice');
  const prevChoice = sel.value;
  sel.textContent = '';
  for (const v of ['auto', 'required', 'none']) { const o = el('option', null, v); o.value = v; sel.appendChild(o); }
  const all = BUILTIN_TOOLS.concat(customTools);
  for (const item of all) {
    if (!item.enabled) continue;
    const fn = item.def.function;
    const opt = el('option', null, 'function: ' + fn.name); opt.value = 'fn:' + fn.name; sel.appendChild(opt);
  }
  sel.value = Array.from(sel.options).some(o => o.value === prevChoice) ? prevChoice : 'auto';
}
function paintAgentTools() {
  const box = $('ag_tools'); box.textContent = '';
  const all = BUILTIN_TOOLS.concat(customTools);
  all.forEach((item, idx) => {
    const fn = item.def.function;
    const row = el('div', 'tool-row');
    const lbl = el('label');
    const cb = el('input'); cb.type = 'checkbox'; cb.checked = item.enabled;
    cb.addEventListener('change', () => { item.enabled = cb.checked; paintAgentChoice(); });
    lbl.appendChild(cb);
    lbl.appendChild(el('strong', null, fn.name));
    lbl.appendChild(el('span', 'desc', fn.description || ''));
    row.appendChild(lbl);
    if (!item.builtin) {
      const rm = el('button', 'sb-act', '✕'); rm.type = 'button';
      rm.addEventListener('click', () => { customTools.splice(idx - BUILTIN_TOOLS.length, 1); paintAgentTools(); });
      row.appendChild(rm);
    }
    box.appendChild(row);
  });
  paintAgentChoice();
}
$('ag_add_tool').addEventListener('click', () => {
  put('ag_custom_err', '');
  try {
    const def = JSON.parse($('ag_custom_json').value.trim());
    if (!def || def.type !== 'function' || !def.function || !def.function.name) throw new Error('Need {"type":"function","function":{"name":"..."}}');
    customTools.push({ enabled: true, builtin: false, def, run: args => ({ mock: true, received: args }) });
    $('ag_custom_json').value = '';
    paintAgentTools();
  } catch (e) { put('ag_custom_err', e.message); }
});
function paintAgentTrace() {
  const box = $('ag_trace'); box.textContent = '';
  for (const m of agMessages) {
    const card = el('div', 'trace-entry');
    card.appendChild(el('div', 'tr-role', m.role + (m.name ? ' · ' + m.name : '')));
    if (m.content) card.appendChild(el('div', null, m.content));
    if (m.tool_calls && m.tool_calls.length) card.appendChild(codeBlock(JSON.stringify(m.tool_calls, null, 2), 'json'));
    box.appendChild(card);
  }
  $('ag_run_mock').hidden = !agPendingCalls.length;
}
async function runAgentTurn(appendUserPrompt) {
  if (!ready || busy || bench || agAbort) return;
  const activeTools = BUILTIN_TOOLS.concat(customTools).filter(x => x.enabled).map(x => x.def);
  if (appendUserPrompt) {
    const p = $('ag_prompt').value.trim();
    if (!p) return;
    agMessages = [{ role: 'user', content: p }];
    agPendingCalls = [];
  }
  const choiceVal = appendUserPrompt ? $('ag_choice').value : 'auto';
  const toolChoice = choiceVal.startsWith('fn:') ? { type: 'function', function: { name: choiceVal.slice(3) } } : choiceVal;
  const payload = {
    messages: agMessages, stream: false,
    temperature: Number($('ag_temp').value || 0),
    tools: activeTools.length ? activeTools : undefined,
    tool_choice: activeTools.length ? toolChoice : undefined,
  };
  agAbort = new AbortController();
  $('ag_send').disabled = true; $('ag_run_mock').disabled = true; $('ag_stop').hidden = false;
  put('ag_status', L.ag_running);
  try {
    const r = await fetch('/v1/chat/completions', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload), signal: agAbort.signal,
    });
    if (!r.ok) throw await refusal(r);
    const j = await r.json();
    const msg = j.choices && j.choices[0] && j.choices[0].message;
    if (msg) {
      agMessages.push(msg);
      agPendingCalls = Array.isArray(msg.tool_calls) ? msg.tool_calls : [];
    }
    put('ag_status', agPendingCalls.length ? t('ag_calls', { n: agPendingCalls.length }) : L.ag_done);
  } catch (e) {
    put('ag_status', e && e.name === 'AbortError' ? L.stopped : (e.message || L.gone));
  } finally {
    agAbort = null;
    $('ag_stop').hidden = true;
    $('ag_send').disabled = false; $('ag_run_mock').disabled = false;
    paintAgentTrace();
  }
}
$('ag_send').addEventListener('click', () => runAgentTurn(true));
$('ag_stop').addEventListener('click', () => { if (agAbort) agAbort.abort(); });
$('ag_run_mock').addEventListener('click', async () => {
  if (!agPendingCalls.length || agAbort) return;
  const all = BUILTIN_TOOLS.concat(customTools);
  for (const tc of agPendingCalls) {
    const name = tc.function && tc.function.name;
    let args = {};
    try { args = JSON.parse((tc.function && tc.function.arguments) || '{}'); } catch (e) {}
    const tool = all.find(x => x.def.function.name === name);
    const out = tool ? tool.run(args) : { error: 'unknown tool ' + name };
    agMessages.push({ role: 'tool', tool_call_id: tc.id || uid('tc'), name, content: JSON.stringify(out) });
  }
  agPendingCalls = [];
  paintAgentTrace();
  await runAgentTurn(false);
});
$('ag_clear').addEventListener('click', () => { if (agAbort) agAbort.abort(); agMessages = []; agPendingCalls = []; put('ag_status', ''); paintAgentTrace(); });

// ---- External App Connect Snippets
const ID_OK = /^[A-Za-z0-9][A-Za-z0-9._:\/@+-]{0,199}$/;
const BASE_OK = /^http:\/\/127\.0\.0\.1:\d{1,5}\/v1$/;
let apiShown = null, apiSnipTab = 'python';
function paintApi() {
  const base = typeof cfg.api_base === 'string' ? cfg.api_base : '', id = modelId();
  put('api_base', base || '–'); put('api_model', id || '–');
  $('c_base').disabled = !base; $('c_model').disabled = !id;
  put('api_note', waiting() ? L.api_wait : phase !== 'ready' && phase !== 'updating' ? L.api_off : !base ? L.api_none : '');
  const key = base + '\n' + id + '\n' + apiSnipTab + '\n' + langCode;
  if (key === apiShown) return;
  apiShown = key;
  const tbox = $('api_snippet_tabs'); tbox.textContent = '';
  const box = $('api_samples'); box.textContent = '';
  if (!base || !id) return;
  if (!BASE_OK.test(base)) { box.appendChild(el('p', 'hint', L.api_odd_base)); return; }
  if (!ID_OK.test(id)) { box.appendChild(el('p', 'hint', L.api_odd)); return; }

  const rootUrl = base.replace(/\/v1$/, '');
  const snippets = [
    { id: 'python', label: 'Python SDK', lang: 'python', code: [
      'from openai import OpenAI', '',
      'client = OpenAI(base_url="' + base + '", api_key="local")',
      'resp = client.chat.completions.create(',
      '    model="' + id + '",',
      '    messages=[{"role": "user", "content": "Hello from YASAKANI!"}],',
      ')',
      'print(resp.choices[0].message.content)',
    ].join('\n') },
    { id: 'powershell', label: 'PowerShell', lang: 'powershell', code: [
      '# Windows PowerShell (Invoke-RestMethod)',
      '$body = @{',
      '  model    = "' + id + '"',
      '  messages = @(@{ role = "user"; content = "Hello from YASAKANI!" })',
      '} | ConvertTo-Json -Depth 5',
      '$resp = Invoke-RestMethod -Method Post -Uri "' + base + '/chat/completions" `',
      '  -ContentType "application/json; charset=utf-8" -Body ([System.Text.Encoding]::UTF8.GetBytes($body))',
      '$resp.choices[0].message.content',
      '',
      '# PowerShell (curl.exe)',
      'curl.exe -s "' + base + '/chat/completions" `',
      '  -H "Content-Type: application/json" `',
      '  -d "{\\"model\\":\\"' + id + '\\",\\"messages\\":[{\\"role\\":\\"user\\",\\"content\\":\\"Hello!\\"}]}"',
    ].join('\n') },
    { id: 'curl', label: 'bash (curl)', lang: 'bash', code: [
      '# Linux / macOS / Git Bash',
      'curl -s ' + base + '/chat/completions \\',
      '  -H "Content-Type: application/json" \\',
      "  -d '{\"model\":\"" + id + "\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello from YASAKANI!\"}]}'",
      '',
      '# Streaming SSE',
      'curl -N ' + base + '/chat/completions \\',
      '  -H "Content-Type: application/json" \\',
      "  -d '{\"model\":\"" + id + "\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}]}'",
    ].join('\n') },
    { id: 'claude', label: 'Claude Code / Env', lang: 'bash', code: [
      '# bash / zsh',
      'export OPENAI_BASE_URL="' + base + '"',
      'export OPENAI_API_KEY="local"',
      'export OPENAI_MODEL="' + id + '"',
      '',
      '# PowerShell',
      '# $env:OPENAI_BASE_URL = "' + base + '"',
      '# $env:OPENAI_API_KEY  = "local"',
      '# $env:OPENAI_MODEL    = "' + id + '"',
      '',
      '# Health & Prometheus telemetry',
      'curl ' + rootUrl + '/health',
      'curl ' + rootUrl + '/metrics',
    ].join('\n') },
    { id: 'ide', label: 'Continue / Cursor / Open WebUI', lang: 'yaml', code: [
      '# VS Code Continue (config.yaml)',
      'models:',
      '  - name: YASAKANI (' + id + ')',
      '    provider: openai',
      '    model: ' + id,
      '    apiBase: ' + base,
      '    apiKey: local',
      '    roles: [chat, edit, apply]',
      '',
      '# Cursor / Cline / Roo Code / Open WebUI',
      '# Provider : OpenAI Compatible',
      '# Base URL : ' + base,
      '# API Key  : local',
      '# Model ID : ' + id,
    ].join('\n') },
  ];
  for (const s of snippets) {
    const b = el('button', 'btn2' + (apiSnipTab === s.id ? ' on' : ''), s.label);
    b.type = 'button'; b.style.fontSize = '12px';
    b.addEventListener('click', () => { apiSnipTab = s.id; paintApi(); });
    tbox.appendChild(b);
  }
  const active = snippets.find(s => s.id === apiSnipTab) || snippets[0];
  box.appendChild(codeBlock(active.code, active.lang));
}

// ---- LOOPthinking Depth (T=1..3) & Model Drawer
let modelsShown = null, loopShown = null;
function isLoopQwen4() { return cfg.loop_arch === 'qwen4' || qwen4(); }
function loopLayers(T) { return ((typeof isLoopQwen4 === 'function' && isLoopQwen4()) ? 40 : 64) + 16 * Math.max(0, Number(T) - 1); }
function loopLayersFor(T, forQwen4) { return (forQwen4 ? 40 : 64) + 16 * Math.max(0, Number(T) - 1); }
function loopModeLabel(T, forQwen4) { const q4 = forQwen4 === undefined ? isLoopQwen4() : !!forQwen4; return t('lp_lbl_' + T, { l: loopLayersFor(T, q4) }); }
$('loop_pill').addEventListener('click', () => {
  const open = $('loop_pop').hidden;
  $('loop_pop').hidden = !open;
  $('loop_pill').setAttribute('aria-expanded', open ? 'true' : 'false');
});

function paintLoop(can, custom) {
  const q4 = isLoopQwen4();
  const show = cfg.loop_supported === true && (!custom || q4);
  const lp = Number(cfg.loop_passes) || 1;
  const shownLp = phase === 'switching' && switchLoop ? switchLoop : lp;
  $('loop_pill_wrap').hidden = !show;
  put('loop_pill_txt', 'T=' + shownLp + ' · ' + loopLayersFor(shownLp, q4) + 'L');
  $('loop_pill').classList.toggle('active', shownLp > 1);

  $('wrap_loop').hidden = !(show && controls);
  const sel = $('loop_sel');
  for (const o of sel.options) o.textContent = loopModeLabel(Number(o.value), q4);
  sel.disabled = !can;
  if (sel.value !== String(shownLp) && shownLp <= 3) sel.value = String(shownLp);
  $('row_loop').hidden = !show;
  if (!show) return;
  put('lp_pop_title', q4 ? L.lp_pop_title_q4 : L.lp_pop_title);
  put('lp_pop_note', q4 ? (cfg.loop_installed ? L.lp_pop_note_q4 : (L.lp_pop_note_q4 + ' ' + L.lp_pop_note_q4_dl)) : L.lp_pop_note);
  put('loop_hint', q4 ? (cfg.loop_installed ? L.lp_hint_ok_q4 : L.lp_hint_dl_q4) : (cfg.loop_installed ? L.lp_hint_ok : L.lp_hint_dl));
  const key = JSON.stringify([shownLp, can, !!cfg.loop_installed, q4, langCode]);
  if (key === loopShown) return;
  loopShown = key;
  const dlTip = !cfg.loop_installed
    ? (q4 ? '+48.9 MB (MIT: sliderforthewin/Looped-Qwen4-35B-A3B)' : '+251 MB (MIT: sliderforthewin/Looped-Qwen3.8-27B)')
    : '';
  const qbox = $('lp_quick'); qbox.textContent = '';
  const box = $('loop_btns'); box.textContent = '';
  for (const n of [1, 2, 3]) {
    const b = el('button', 'btn2' + (n === shownLp ? ' on' : ''), loopModeLabel(n, q4));
    b.type = 'button'; b.dataset.loop = String(n);
    b.setAttribute('aria-pressed', n === shownLp ? 'true' : 'false');
    if (n > 1 && dlTip) b.title = dlTip;
    b.disabled = n === shownLp ? false : !can;
    box.appendChild(b);

    const qb = el('button', n === shownLp ? 'on' : '', 'T=' + n + '\n' + loopLayersFor(n, q4) + 'L');
    qb.type = 'button'; qb.disabled = n === shownLp ? false : !can;
    if (n > 1 && dlTip) qb.title = dlTip;
    qb.addEventListener('click', () => { $('loop_pop').hidden = true; switchLoopMode(n); });
    qbox.appendChild(qb);
  }
}

function buildDrawerModels() {
  const byKey = new Map();
  const addItem = raw => {
    if (!raw || typeof raw !== 'object') return;
    const key = String(raw.key || raw.name || '');
    if (!key) return;
    const prev = byKey.get(key) || { key };
    const installed = (raw.installed === true || raw.downloaded === true) ? true
      : (raw.installed === false || raw.downloaded === false) ? false
      : (prev.installed !== undefined ? prev.installed : true);
    const fits = raw.fits === false ? false : (prev.fits === false && raw.fits === undefined ? false : true);
    const gb = typeof raw.net_download_gib === 'number' && !installed ? raw.net_download_gib.toFixed(1)
      : (typeof raw.size_gb === 'number' ? raw.size_gb.toFixed(1)
      : (typeof raw.weights_gib === 'number' ? raw.weights_gib.toFixed(1)
      : (raw.gb ? String(raw.gb) : (prev.gb || ''))));
    byKey.set(key, Object.assign({}, prev, raw, {
      key,
      name: key,
      current: !!(raw.current || prev.current || key === cfg.model),
      installed,
      fits,
      gb,
      vision: !!(raw.vision || prev.vision),
      weights_generation: raw.weights_generation !== undefined ? raw.weights_generation : prev.weights_generation,
      v2_upgrade_available: raw.v2_upgrade_available !== undefined ? !!raw.v2_upgrade_available : !!prev.v2_upgrade_available,
      v2_upgrade_gib: typeof raw.v2_upgrade_gib === 'number' ? raw.v2_upgrade_gib : (typeof prev.v2_upgrade_gib === 'number' ? prev.v2_upgrade_gib : null),
    }));
  };
  if (wizData && Array.isArray(wizData.models)) {
    for (const m of wizData.models) addItem(m);
  }
  const srcList = Array.isArray(cfg.models_available) && cfg.models_available.length ? cfg.models_available
                : (Array.isArray(cfg.models_installed) ? cfg.models_installed : []);
  for (const m of srcList) addItem(m);
  const rows = Array.from(byKey.values());
  if (!rows.some(m => m.current) && cfg.model) {
    rows.unshift({ key: cfg.model, name: cfg.model, current: true, installed: true, fits: true, gb: '', vision: !!vision });
  }
  return rows;
}

function activeSwitchProgress() {
  if (liveStatusProgress) return liveStatusProgress;
  if (wizData && wizData.task && ['engine', 'venv', 'model_download', 'downloading', 'loop_download', 'verifying', 'linking', 'starting'].includes(wizData.task.phase)) {
    return normProgress(wizData.task);
  }
  return null;
}

function paintSwitchProgressInto(boxEl, msgId, barId, metaId, cancelBtnId, prog) {
  if (!boxEl) return;
  const show = !!(prog && (prog.switching || ['downloading', 'model_download', 'loop_download', 'verifying', 'linking', 'checking', 'starting'].includes(prog.phase)));
  boxEl.hidden = !show;
  if (!show) return;
  const stageLbl = prog.phase === 'verifying' ? L.wiz_phase_verify
    : prog.phase === 'linking' ? L.wiz_phase_link
    : prog.phase === 'loop_download' ? L.wiz_phase_loop_dl
    : (prog.phase === 'downloading' || prog.phase === 'model_download') ? L.wiz_phase_dl
    : prog.phase === 'ready' ? L.wiz_phase_ready : (prog.switchStage || prog.phase || '');
  put(msgId, prog.message || stageLbl);
  const pctVal = Math.max(0, Math.min(100, prog.percent != null ? prog.percent : 0));
  if ($(barId)) $(barId).style.width = pctVal.toFixed(1) + '%';
  const parts = [];
  if (prog.phase === 'verifying' && (prog.verifyFile || prog.verifyPct != null)) {
    parts.push((prog.verifyFile ? prog.verifyFile + ' ' : '') + (prog.verifyPct != null ? prog.verifyPct.toFixed(1) + '%' : ''));
  } else {
    if (prog.bytesTotal > 0) {
      if (prog.bytesTotal < 5e8) parts.push((prog.bytesDone / 1048576).toFixed(1) + ' / ' + (prog.bytesTotal / 1048576).toFixed(1) + ' MiB (' + pctVal.toFixed(1) + '%)');
      else parts.push((prog.bytesDone / 1e9).toFixed(2) + ' / ' + (prog.bytesTotal / 1e9).toFixed(2) + ' GB (' + pctVal.toFixed(1) + '%)');
    } else if (prog.percent != null) parts.push(pctVal.toFixed(0) + '%');
    const avg = prog.mbps > 0 ? smoothMbps(prog.mbps) : 0;
    if (avg > 0) parts.push(avg.toFixed(1) + ' MB/s');
    const eta = fmtEta(prog.etaSec);
    if (eta) parts.push('ETA ' + eta);
  }
  put(metaId, parts.join(' · '));
  if ($(cancelBtnId)) {
    $(cancelBtnId).hidden = !controls;
    $(cancelBtnId).disabled = !!prog.cancelRequested;
  }
}

function paintModel() {
  paintStorageReadout();
  const g = cfg.gpu && typeof cfg.gpu === 'object' ? cfg.gpu : {};
  put('gpu_name', g.name ? String(g.name) : L.unknown);
  put('gpu_drv', g.driver ? t('md_driver', { v: String(g.driver) }) : '');
  const total = typeof g.total_mib === 'number' ? g.total_mib : 0, used = typeof g.used_mib === 'number' ? g.used_mib : -1;
  const dead = over() || phase === 'gone';
  const known = !dead && total > 0 && used >= 0;
  $('mem_bar').hidden = !known;
  $('mem_fill').style.width = known ? Math.min(100, used / total * 100).toFixed(1) + '%' : '0';
  put('mem_text', known ? t('md_mem_v', { u: fmt(used), t: fmt(total) }) : dead ? '–' : L.unknown);
  const q4 = cfg.qwen4 && typeof cfg.qwen4 === 'object' ? cfg.qwen4 : null;
  const rm = cfg.ram && typeof cfg.ram === 'object' ? cfg.ram : null;
  const rowRam = $('row_ram');
  if (rowRam) {
    const showRam = !!(q4 || (rm && rm.total_mib));
    rowRam.hidden = !showRam;
    if (showRam) {
      const parts = [];
      if (rm && rm.total_mib) parts.push((rm.available_mib != null ? (rm.available_mib / 1024).toFixed(1) + ' / ' : '') + (rm.total_mib / 1024).toFixed(1) + ' GB');
      if (q4 && q4.ple_plan) parts.push('PLE ' + q4.ple_plan.file + ' (' + q4.ple_plan.mode + ', ' + Number(q4.ple_plan.host_gib).toFixed(2) + ' GB)');
      if (q4 && q4.profile) parts.push(q4.profile);
      put('ram_text', parts.join(' · ') || L.unknown);
    }
  }
  const ctx = ctxLimit();
  put('ctx_v', waiting() ? L.md_ctx_wait : phase !== 'ready' ? '–' : ctx ? t('md_ctx_v', { n: fmt(ctx) }) : L.unknown);
  put('ver_v', cfg.version ? String(cfg.version) : L.unknown);

  paintSwitchProgressInto($('md_sw_prog'), 'md_sw_msg', 'md_sw_pbar', 'md_sw_meta', 'md_sw_cancel', activeSwitchProgress());

  const drawerUnlocked = cfg.model_drawer_unlocked !== false && (!wizData || wizData.model_drawer_unlocked !== false);
  const custom = !isKnownModel(cfg.model);
  const lockedByCustom = custom && !drawerUnlocked;
  const rows = buildDrawerModels();
  const coming = downloading ? L.md_dl : checking ? L.md_check : L.md_wait;
  for (const m of rows) {
    m.mark = phase === 'ready' ? (m.current ? L.md_cur : '') : phase === 'loading' ? (m.current ? coming : '')
           : phase === 'switching' ? (m.key === switchTo ? coming : '') : '';
  }
  const can = controls && !lockedByCustom && (phase === 'ready' || phase === 'loading' || phase === 'setup') && !busy && !bench && !pending;
  paintLoop(can && (!custom || qwen4()), custom);
  const hasUninstalled = rows.some(r => !r.installed) || rows.length < Object.keys(KNOWN).length;
  put('m_hint', lockedByCustom ? L.md_custom : !controls ? L.md_old : busy || bench ? L.md_busy : custom && drawerUnlocked ? L.md_unlocked_hint : hasUninstalled && !dead ? L.md_hint : '');
  const key = JSON.stringify([rows.map(r => [r.key, r.current, r.installed, r.fits, r.gb, r.mark, r.vision, r.v2_upgrade_available, r.v2_upgrade_gib, r.weights_generation, modelUnfitText(r), modelSharedNote(r)]), can, langCode, highlightVisionInDrawer]);
  if (key === modelsShown) return;
  modelsShown = key;
  const list = $('m_list'); list.textContent = '';
  for (const m of rows) {
    const item = el('div', 'm-item' + (!m.fits ? ' unfit' : '') + (highlightVisionInDrawer && m.vision && m.fits ? ' vision-hi' : ''));
    const row = el('div', 'm-item-row');
    const left = el('div', 'line');
    left.appendChild(el('span', 'nm', modelName(m.key, m)));
    if (m.vision) left.appendChild(el('span', 'badge blue', 'Vision'));
    if (m.installed && !m.current) left.appendChild(el('span', 'badge green', L.wiz_inst));
    if (m.v2_upgrade_available) left.appendChild(el('span', 'badge yellow', L.v2_badge_cur));
    else if ((isQwen4Key(m.key) || m.is_qwen4) && m.installed && m.weights_generation === 'v2') left.appendChild(el('span', 'badge green', L.v2_badge_ready));
    if (!m.fits) left.appendChild(el('span', 'badge red', L.wiz_nofit));
    if (m.gb) left.appendChild(el('span', 'sz', typeof m.net_download_gib === 'number' && !m.installed ? t('wiz_dl_net', { g: m.net_download_gib.toFixed(1) }) : t('md_size', { g: m.gb })));
    row.appendChild(left);
    const acts = el('div', 'm-item-acts');
    if (m.v2_upgrade_available && m.fits && phase !== 'switching') {
      const ub = el('button', 'btn2 v2-upg-btn', v2UpgradeLabel(m));
      ub.type = 'button'; ub.dataset.upgradeV2 = m.key; ub.title = L.v2_upgrade_tip;
      ub.disabled = !can;
      acts.appendChild(ub);
    }
    if (m.mark) acts.appendChild(el('span', 'cur', m.mark));
    else if (!m.current) {
      const b = el('button', 'btn2', m.installed ? L.md_switch : L.md_dl_switch);
      b.type = 'button'; b.dataset.model = m.key;
      if (!m.installed) b.dataset.download = '1';
      b.disabled = !can || !m.fits;
      acts.appendChild(b);
    }
    if (acts.childNodes.length) row.appendChild(acts);
    item.appendChild(row);
    const shNote = modelSharedNote(m);
    if (shNote) item.appendChild(el('div', 'm-item-sub', shNote));
    if (!m.fits) item.appendChild(el('div', 'm-item-unfit', modelUnfitText(m)));
    list.appendChild(item);
  }
}

