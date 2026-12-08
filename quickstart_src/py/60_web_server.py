def port_is_free(port):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        s.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def port_answers(port, seconds=0.25):
    """True when something accepts a connection on 127.0.0.1:port.  On Windows a program that listens on every address (0.0.0.0)
    does not stop a bind to 127.0.0.1, so port_is_free passes there, but a server of ours could not listen on that port.  A
    listener answers at once; nothing there gives no answer within ``seconds`` (a refusal takes about two seconds on Windows)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(seconds)
    try:
        s.connect(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def pick_port(preferred, avoid=()):
    for p in [preferred] + list(range(preferred + 10, preferred + 60)):
        if p not in avoid and port_is_free(p) and not port_answers(p):      # the bind test first: it is quick for a port that cannot be bound
            return p
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
    finally:
        s.close()


class LocalServer(ThreadingHTTPServer):
    """Listens on 127.0.0.1 only and never shares its port.  It remembers the connections it accepted: browsers keep theirs open,
    and a thread of a stopped server would go on answering the page on such a connection.  close_connections() ends them (after a
    model switch the next server listens on the same port, and the page must reach that one)."""
    allow_reuse_address = False
    daemon_threads = True

    def __init__(self, *args, **kw):
        self._conns, self._conns_lock, self._closing = set(), threading.Lock(), False
        super().__init__(*args, **kw)

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def get_request(self):
        request, addr = super().get_request()
        with self._conns_lock:
            self._conns.add(request)
        return request, addr

    def shutdown_request(self, request):
        with self._conns_lock:
            self._conns.discard(request)
        super().shutdown_request(request)

    def close_connections(self):
        """Ends every connection that is still open (call it after shutdown() and server_close()).  The thread of each one sees the
        end of its connection and finishes."""
        self._closing = True
        with self._conns_lock:
            conns = list(self._conns)
        for c in conns:
            try:
                c.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass                                    # the other side closed it first

    def handle_error(self, request, client_address):
        # a connection that broke (the browser went away, or close_connections() above) is not worth a traceback in the console
        if self._closing or isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return
        super().handle_error(request, client_address)


class UpdateRequest:
    """The update button of the chat page.  It exists only when this launcher found a newer version.  The page gets the
    one-time ``token`` from /webchat/config (which only pages of this address can read) and sends it in the X-Yasakani-Token header
    of a POST to /webchat/update; the request must also name this address in Host and Origin.  The token works once.
    Made without ``rel`` it has no button until arm() (the page's "check for updates" found a newer version)."""

    HEADER = "X-Yasakani-Token"

    def __init__(self, rel=None):
        self.rel = rel
        self.token = hashlib.sha256(os.urandom(32)).hexdigest() if rel else None
        self.event = threading.Event()
        self._lock = threading.Lock()
        self._closed = False

    def arm(self, rel):
        """The button of ``rel`` from now on, as if the launcher had known it when the page was opened.  -> False when the
        launcher is leaving the page (close() came first)."""
        with self._lock:
            if self._closed:
                return False
            if self.rel is None:
                self.rel, self.token = rel, hashlib.sha256(os.urandom(32)).hexdigest()
            return True

    def take(self, token):
        with self._lock:
            if not self.token or not token or not hmac.compare_digest(self.token.encode(), token.encode("utf-8", "replace")):
                return False
            self.token = None
            return True

    def close(self):
        """From here on the update button is not taken (the launcher leaves the page for another reason: the quit button, a model
        switch, Enter, the end of the server).  -> False when the token was used or closed before."""
        with self._lock:
            was_open, self.token, self._closed = self.token is not None, None, True
            return was_open


class ControlRequest:
    """The quit button and the model switch of the chat page, made like UpdateRequest.  The page gets the one-time ``token`` from
    /webchat/config and sends it in the X-YASAKANI-Control header of a POST to /webchat/shutdown or /webchat/switch_model; the
    request must also name this address in Host and Origin.  The token works once, for one of the two requests.  After that this
    server of the page takes no control request any more (the server that comes after a model switch has a token of its own)."""

    HEADER = "X-YASAKANI-Control"

    def __init__(self):
        self.token = hashlib.sha256(os.urandom(32)).hexdigest()
        self.event = threading.Event()                  # set when the answer to the accepted request has been written
        self.action, self.model, self.download, self.loop_passes, self.upgrade_v2 = None, None, False, None, False
        self._lock = threading.Lock()

    def take(self, token, action, model=None, download=False, loop_passes=None, upgrade_v2=False):
        with self._lock:
            if not self.token or not token or not hmac.compare_digest(self.token.encode(), token.encode("utf-8", "replace")):
                return False
            self.token, self.action, self.model = None, action, model
            self.download, self.loop_passes, self.upgrade_v2 = bool(download), loop_passes, bool(upgrade_v2)
            return True

    def valid(self, token):
        """The token of the page, without using it up (the page's "check for updates" changes nothing that the token guards)."""
        with self._lock:
            return bool(self.token and token and hmac.compare_digest(self.token.encode(), token.encode("utf-8", "replace")))

    def close(self):
        """From here on no control request is accepted (the launcher leaves the page for another reason, e.g. Enter).  -> False
        when the token was used or closed before."""
        with self._lock:
            was_open, self.token = self.token is not None, None
            return was_open


class UpdateCheckNow:
    """The "check for updates" control of the chat page: POST /webchat/check_update with the page's control token runs ``check``
    (update_check with force=True, as menu item 7: one request to github.com) in a thread of its own, one at a time; a second
    press while it runs gets that check's answer.  A newer version arms ``update`` (an UpdateRequest), so the page's update
    button and POST /webchat/update work as when the launcher knew of it at the start.  The answer is JSON: {"state": "newer",
    "version"}, {"state": "latest", "version"} or {"state": "failed", "message"}; "busy" when the check did not end in ``wait``
    seconds (it goes on and arms the button if it finds a newer version)."""

    def __init__(self, check, update, wait=CHECK_NOW_WAIT):
        self.check, self.update, self.wait = check, update, wait
        self._lock = threading.Lock()
        self._box, self._thread, self._closed = None, None, False

    def _work(self, box):
        result = {}
        try:
            rel = self.check(result)
        except Exception as e:  # noqa: BLE001 - update_check does not raise; this is only a guard for the page's answer
            rel, result = None, {"state": "failed", "message": type(e).__name__}
        if rel and self.update.arm(rel):
            answer = {"state": "newer", "version": rel["version"]}
        elif rel:
            answer = {"state": "failed", "message": "the launcher is leaving the page"}
        elif result.get("state") in ("latest", "skipped"):
            answer = {"state": "latest", "version": QS_VERSION}
        else:
            answer = {"state": "failed", "message": " ".join(str(result.get("message") or "no answer").split())[:160]}
        box["answer"] = answer
        box["done"].set()

    def run(self):
        with self._lock:
            if self._closed:
                return {"state": "failed", "message": "the launcher is leaving the page"}
            if self.update.rel is not None:              # known already: the page's button is there, nothing to ask
                return {"state": "newer", "version": self.update.rel["version"]}
            box = self._box
            if box is None or box["done"].is_set():
                box = self._box = {"done": threading.Event(), "answer": None}
                self._thread = threading.Thread(target=self._work, args=(box,), daemon=True)
                self._thread.start()
        if not box["done"].wait(self.wait):
            return {"state": "busy", "message": "the check is still under way"}
        return dict(box["answer"])

    def close(self, wait=10.0):
        """No more checks; a check under way may end first (it writes the state file)."""
        with self._lock:
            self._closed, t = True, self._thread
        if t is not None:
            t.join(wait)


class WebSession:
    """What the chat page is told about this run of `yasakani serve`: GET /webchat/status, and the part of /webchat/config that
    the engine reports.  watch() asks the engine's /health in a thread of its own until the model is ready, so that neither a
    request of the page nor the Enter key in the console ever waits for the engine."""

    def __init__(self, model, proc=None, engine_port=None, installed=(), on_ready=None, clock=time.monotonic, available=(),
                 loop_passes=1, loop_installed=False, setup_mode=False, model_id=None, baseline_used_mib=None,
                 switch_stage=None, vision_enabled=False, is_qwen4=False):
        self.model, self.proc, self.engine_port = model, proc, engine_port
        self.installed = tuple(installed)               # the models the page can switch between (empty: no switching)
        self.available = tuple(available)               # compatible models for this GPU, downloaded or downloadable from the page
        self.loop_passes = int(loop_passes or 1)
        self.loop_installed = bool(loop_installed)
        self.setup_mode = bool(setup_mode)
        self.baseline_used_mib = baseline_used_mib
        self.switch_stage = switch_stage
        self.vision_enabled = bool(vision_enabled)
        self.is_qwen4 = bool(is_qwen4 or is_qwen4_model_key(model))
        self.on_ready, self._clock = on_ready, clock
        self.t0 = clock()                               # `yasakani serve` was started just before
        self.ready = False                              # /health said "ok" once
        default_mid = (MODELS.get(model) or {}).get("model_id", DEFAULT_MODEL_ID)
        self.model_id = model_id if (isinstance(model_id, str) and MODEL_ID_OK.fullmatch(model_id)) else default_mid
        self.max_context = None
        self.leaving = None                             # "stopping" or "switching": the launcher itself ends this run
        self.phase = None                               # "checking": the checks of a model switch run (open_check_server)
        self.progress = {}                              # optional live progress fields during switch download/verify/link
        self.told_failed = threading.Event()            # a page was told "failed"
        self._thread = None

    def set_progress(self, **kw):
        if "phase" in kw and kw["phase"]:
            self.phase = kw["phase"]
            self.switch_stage = kw["phase"]
        self.progress.update(kw)

    def elapsed(self):
        return round(max(0.0, self._clock() - self.t0), 1)

    def state(self):
        if self.leaving:
            return self.leaving
        if self.setup_mode:
            return "setup"
        if self.proc is not None and self.proc.poll() is not None:
            return "failed"                             # the server ended and the launcher did not ask for it
        return "ready" if self.ready else "loading"

    def status(self):
        st = self.state()
        s = {"state": st, "elapsed": self.elapsed(), "model": self.model}
        if self.loop_passes > 1:
            s["loop_passes"] = self.loop_passes
        if self.phase:
            s["phase"] = self.phase                     # only while there is something to add to the state
        if self.progress:
            s["switching"] = (st == "switching")
            s["switch_stage"] = self.switch_stage or self.phase
            for k in ("percent", "bytes_done", "bytes_total", "mbps", "speed_mbps",
                      "eta_sec", "eta_s", "verify_file", "verify_pct", "current_file",
                      "files_done", "files_total", "message"):
                if k in self.progress:
                    s[k] = self.progress[k]
        return s

    def leave(self, state):
        """The launcher stops `yasakani serve` now ("stopping") or changes the model ("switching").  The first call counts."""
        if self.leaving is None:
            self.leaving = state

    def probe(self):
        """Asks the engine once.  -> True when the model is ready; its context limit and its id are known then."""
        if self.ready:
            return True
        try:
            code, body, _ = get_json(self.engine_port, "/health")
        except (OSError, http.client.HTTPException):
            return False
        if code != 200 or not isinstance(body, dict) or body.get("status") != "ok":
            return False
        ctx = body.get("max_context_tokens")
        self.max_context = ctx if isinstance(ctx, int) and not isinstance(ctx, bool) and ctx > 0 else None
        try:
            code, body, _ = get_json(self.engine_port, "/v1/models")
            data = body.get("data") if code == 200 and isinstance(body, dict) else None
            first = data[0] if isinstance(data, list) and data else None
            # a model folder of the user's own can report any text; the page shows the id and puts it into the samples for other
            # programs (a command line among them), so only a plain name is passed on
            if isinstance(first, dict) and isinstance(first.get("id"), str) and MODEL_ID_OK.fullmatch(first["id"]):
                self.model_id = first["id"]
        except (OSError, http.client.HTTPException):
            pass                                        # the usual id stays
        self.ready = True
        return True

    def watch(self, poll=0.5):
        """Starts the thread that waits for the model (once).  It ends when the model is ready, when the server ended or when the
        launcher leaves."""
        if self._thread is not None or self.engine_port is None:
            return

        def run():
            while not self.leaving and (self.proc is None or self.proc.poll() is None):
                time.sleep(poll)                        # first too: a server that was just started does not listen yet
                if self.probe():
                    if self.on_ready is not None and not self.leaving:
                        self.on_ready(self.elapsed())
                    return

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()


def _smi_quick(cmd, **kw):
    kw["timeout"] = GPU_QUERY_TIMEOUT                   # a request of the page never waits a minute for nvidia-smi
    return subprocess.run(cmd, **kw)


class GpuWatch:
    """The GPU line of the chat page: name, driver and memory of the GPU the engine runs on (the one step 1 picked), read from
    nvidia-smi with the launcher's own parser, at most once in GPU_CACHE_SECONDS.  When nvidia-smi cannot be asked, the facts of
    step 1 stay and the memory in use is None: a request of the page never fails for it."""

    def __init__(self, gpu, query=None, ttl=GPU_CACHE_SECONDS, clock=time.monotonic):
        self.gpu = dict(gpu or {})
        self._query = query or (lambda: query_gpus(run=_smi_quick))
        self._ttl, self._clock = ttl, clock
        self._lock, self._at, self._value = threading.Lock(), None, None

    def _read(self):
        now = None
        try:
            for g in self._query():
                same = g.get("uuid") == self.gpu["uuid"] if self.gpu.get("uuid") else g.get("index") == self.gpu.get("index")
                if same:
                    now = g
                    break
        except Exception:  # noqa: BLE001 - nvidia-smi is gone, slow or prints something else: the memory in use is not known
            now = None
        g = now or self.gpu
        return {"name": g.get("name"), "driver": g.get("driver"), "total_mib": g.get("total"),
                "used_mib": now.get("used") if now else None}

    def get(self, fresh=False):
        with self._lock:                                # one nvidia-smi at a time; the other requests wait for its answer
            if fresh or self._at is None or self._clock() - self._at >= self._ttl:
                self._value = self._read()
                self._at = self._clock()
            return dict(self._value)


def planning_gpu_snapshot(gpu, live_gpu=None, session=None, baseline_used_mib=None):
    """Build ``(display_gpu, planning_gpu, eff_baseline_mib)`` without self-VRAM starvation.

    When YASAKANI's own ``yasakani serve`` holds GPU memory, ``display_gpu`` keeps the live
    ``used_mib`` for the VRAM meter while ``planning_gpu`` uses ``baseline_used_mib`` (pre-server
    VRAM) so other switchable models are never falsely blocked as "insufficient VRAM".
    """
    disp = dict(gpu or {})
    if live_gpu:
        if live_gpu.get("used_mib") is not None:
            disp["used"] = live_gpu["used_mib"]
            disp["used_mib"] = live_gpu["used_mib"]
        elif live_gpu.get("used") is not None:
            disp["used"] = live_gpu["used"]
            disp["used_mib"] = live_gpu["used"]
        if live_gpu.get("total_mib") is not None and disp.get("total") is None:
            disp["total"] = live_gpu["total_mib"]
        elif live_gpu.get("total") is not None and disp.get("total") is None:
            disp["total"] = live_gpu["total"]
        if live_gpu.get("name") and not disp.get("name"):
            disp["name"] = live_gpu["name"]
        if live_gpu.get("driver") and not disp.get("driver"):
            disp["driver"] = live_gpu["driver"]

    live_used = disp.get("used") if disp.get("used") is not None else disp.get("used_mib")
    sess_base = getattr(session, "baseline_used_mib", None) if session is not None else None
    base = sess_base if sess_base is not None else baseline_used_mib
    server_active = bool(
        session is not None
        and not getattr(session, "setup_mode", False)
        and getattr(session, "leaving", None) is None
        and (
            getattr(session, "engine_port", None) is not None
            or (getattr(session, "proc", None) is not None and session.proc.poll() is None)
        )
    )
    plan_gpu = dict(disp)
    if server_active:
        if base is not None:
            plan_used = min(int(live_used), int(base)) if live_used is not None else int(base)
        elif live_used is not None and int(live_used) > 4096:
            # No explicit pre-load baseline captured while our own server holds VRAM: assume typical desktop baseline.
            plan_used = 1024
        else:
            plan_used = live_used
        plan_gpu["used"] = plan_used
        plan_gpu["used_mib"] = plan_used
    eff_base = base if base is not None else (plan_gpu.get("used") if plan_gpu.get("used") is not None else live_used)
    return disp, plan_gpu, eff_base


def recommended_model(total_mib):
    """Best default model key for a GPU's total VRAM (MiB)."""
    if total_mib is not None and total_mib < MIN_TOTAL_MIB:
        return "light"
    if total_mib is not None and total_mib < QUALITY_MIN_TOTAL_MIB:
        return "speed"
    return "quality"


def model_est_context(model, gpu=None, home=None):
    """Estimated max context tokens for ``model`` given ``gpu`` info dict (total/used/cc)."""
    if is_qwen4_model_key(model):
        prof_key = MODELS[model]["profile"]
        if not gpu or gpu.get("total") is None:
            return QWEN4_PROFILES[prof_key]["target_ctx"]
        total = int(gpu["total"])
        default_used = min(800, int(total * 0.04))
        used = int(gpu["used"]) if gpu.get("used") is not None else default_used
        free = max(0, total - used)
        if total < MODELS[model].get("min_vram_mib", COMPACT_MIN_TOTAL_MIB):
            return 0
        return estimate_qwen4_context(free, prof_key, total_mib=total)
    if not gpu or gpu.get("total") is None:
        if model == "inkling2":
            return INK2_DEFAULT_CONTEXT
        if model == "gemma4":
            return GEMMA4_DEFAULT_CONTEXT
        return FULL_CONTEXT
    total = int(gpu["total"])
    used = int(gpu["used"]) if gpu.get("used") is not None else 800
    free = max(0, total - used)
    if model == "inkling2":
        if total < QUALITY_MIN_TOTAL_MIB:
            return 0
        mdir = os.path.join(home, "models", model) if home else ""
        vis = ink2_vision_planned(mdir, INK2_IMAGE) if mdir else bool(INK2_IMAGE and ENGINE_IMAGE)
        return estimate_ink2_context(free, fast=ink2_fast_expected(gpu.get("cc")), vision=vis)
    if model == "gemma4":
        if total < QUALITY_MIN_TOTAL_MIB:
            return 0
        return GEMMA4_DEFAULT_CONTEXT if total >= FULL_CONTEXT_MIN_TOTAL_MIB else estimate_gemma4_context(free)
    if total >= FULL_CONTEXT_MIN_TOTAL_MIB:
        return FULL_CONTEXT
    if model in ("quality", "max") and total < QUALITY_MIN_TOTAL_MIB:
        return 0
    if model == "speed" and total < MIN_TOTAL_MIB:
        return 0
    n_ctx, _ = estimate_context(free, model, tight=(total < MIN_TOTAL_MIB and model == "light"))
    return n_ctx


def build_hardware_info(gpu=None, cuda=None, home=None, lang="en", baseline_used_mib=None):
    """Hardware readiness payload for GET /webchat/setup/state and GET /webchat/state."""
    g = dict(gpu or {})
    total = g.get("total") if g.get("total") is not None else g.get("total_mib")
    used = g.get("used") if g.get("used") is not None else g.get("used_mib")
    cc = g.get("cc")
    driver = g.get("driver")
    dv = driver_verdict(driver, cuda)
    verdict = gpu_verdict({"name": g.get("name") or "", "cc": cc, "total": total}) if g.get("name") else "unknown"
    storage_root = os.path.abspath(home) if home else os.path.dirname(os.path.abspath(__file__))
    disk_free_gb = None
    free_gib = None
    try:
        free_b = shutil.disk_usage(storage_root).free
        disk_free_gb = round(free_b / 1e9, 1)
        free_gib = round(free_b / float(1 << 30), 2)
    except OSError:
        disk_free_gb = None
        free_gib = None
    ram = detect_host_ram()
    ple = plan_qwen4_ple(ram)
    plan_used = baseline_used_mib if baseline_used_mib is not None else used
    plan_free_mib = max(0, int(total) - int(plan_used)) if (total is not None and plan_used is not None) else None
    return {
        "os": "linux" if is_linux() else "windows",
        "platform": sys.platform,
        "python_version": sys.version.split()[0],
        "storage_dir": storage_root,
        "disk_free_gb": disk_free_gb,
        "free_gib": free_gib,
        "driver_verdict": dv,
        "driver_label": driver_label(driver, cuda, lang),
        "gpu": {
            "name": g.get("name"),
            "cc": ("%d.%d" % cc) if isinstance(cc, tuple) and len(cc) == 2 else (str(cc) if cc else None),
            "rocm_arch": g.get("rocm_arch"),
            "backend": "rocm" if _is_rocm_gpu(g) else "cuda",
            "total_mib": total,
            "used_mib": used,
            "baseline_used_mib": baseline_used_mib if baseline_used_mib is not None else used,
            "planning_free_mib": plan_free_mib,
            "driver": driver,
            "verdict": verdict,
        },
        "ram": {
            "total_mib": ram["total_mib"] if ram else None,
            "available_mib": ram["available_mib"] if ram else None,
            "total_gb": round(ram["total_mib"] / 1024.0, 1) if ram else None,
            "available_gb": round(ram["available_mib"] / 1024.0, 1) if ram else None,
            "total_gib": round(ram["total_mib"] / 1024.0, 2) if ram else None,
            "available_gib": round(ram["available_mib"] / 1024.0, 2) if ram else None,
            "ple_mode": ple["mode"],
            "ple_file": ple["file"],
            "ple_host_gib": ple["host_gib"],
        },
    }


def _model_installed_in_storage(storage_dir, key):
    if not storage_dir or not isinstance(key, str):
        return False
    mdir_key = os.path.join(storage_dir, "models", key)
    if os.path.isfile(os.path.join(mdir_key, "yasakani.json")):
        return True
    if is_qwen4_model_key(key):
        w_path, _ = qwen4_installed_weights(mdir_key, key)
        if w_path:
            q4_info = inspect_qwen4_folder(mdir_key)
            if q4_info and (q4_info.get("ple4") or q4_info.get("ple8")) and q4_info.get("has_tokenizer"):
                return True
    return False


def _scan_installed_models(storage_dir, total_mib=None):
    if not storage_dir:
        return ()
    return tuple(
        key for key in MODEL_ORDER
        if _model_installed_in_storage(storage_dir, key)
        and model_fits_vram(key, total_mib=total_mib)
    )


def _refresh_session_installed(session, storage_dir, total_mib=None, *, replace=False):
    if session is None or not storage_dir:
        return
    disk_inst = _scan_installed_models(storage_dir, total_mib=total_mib)
    if replace or getattr(session, "_storage_synced_dir", None) == storage_dir:
        session.installed = disk_inst
        session._storage_synced_dir = storage_dir
        if not session.available:
            session.available = tuple(compatible_models(
                model_fits_vram("quality", total_mib=total_mib),
                speed_fits=model_fits_vram("speed", total_mib=total_mib),
                max32_fits=model_fits_vram("max", total_mib=total_mib),
                total_mib=total_mib,
            ))
    elif disk_inst:
        merged = set(session.installed) | set(disk_inst)
        session.installed = (
            tuple(m for m in MODEL_ORDER if m in merged)
            + tuple(m for m in session.installed if m not in MODEL_ORDER)
        )


def build_setup_models(home=None, gpu=None, st=None, session=None, ram=None):
    """All models in MODEL_ORDER with fit, unfit_reason, shared_note, net_download_gib, context estimate, and status."""
    g = dict(gpu or {})
    total = g.get("total") if g.get("total") is not None else g.get("total_mib")
    used = g.get("used") if g.get("used") is not None else g.get("used_mib")
    default_q4_used = min(800, int(int(total) * 0.04)) if total is not None else 800
    free = max(0, int(total) - (int(used) if used is not None else 800)) if total is not None else None
    q4_free = max(0, int(total) - (int(used) if used is not None else default_q4_used)) if total is not None else None
    norm_gpu = {"name": g.get("name") or "", "cc": g.get("cc"), "total": total, "used": used}
    rec = recommended_model(total)
    r = detect_host_ram() if ram is None else ram
    ple = plan_qwen4_ple(r)
    q4_rec_prof = recommend_qwen4_profile(total, q4_free)
    downloaded = (st or {}).get("models_downloaded") or {}
    checked = (st or {}).get("models_ok") or {}
    sess_inst = set(session.installed) if session is not None else set()
    cur = session.model if session is not None else (st or {}).get("model")
    out = []
    for key in MODEL_ORDER:
        info = MODELS[key]
        is_q4 = is_qwen4_model_key(key)
        tier_fits = model_fits_vram(key, total_mib=total)
        est_ctx = model_est_context(key, norm_gpu, home=home) if tier_fits else 0
        min_ctx = INK2_MIN_CONTEXT if key == "inkling2" else MIN_CONTEXT
        if total is None:
            fits = True
        elif not tier_fits:
            fits = False
        elif is_q4:
            fits = est_ctx >= QWEN4_MIN_CONTEXT
        else:
            fits = est_ctx >= min_ctx
        if not fits:
            if is_q4:
                req_gb = info.get("target_vram_gb")
            elif key in ("quality", "max", "inkling2", "gemma4"):
                req_gb = 24
            elif key == "speed":
                req_gb = 16
            else:
                req_gb = 12
            unfit_en, unfit_ja = _unfit_reasons(key, total, free, min_vram_gb=req_gb)
        else:
            unfit_en, unfit_ja = "", ""
        mdir_key = os.path.join(home, "models", key) if home else None
        has_manifest = bool(mdir_key and os.path.isfile(os.path.join(mdir_key, "yasakani.json")))
        w_gen = None
        if is_q4 and mdir_key:
            w_path, w_gen = qwen4_installed_weights(mdir_key, key)
            q4_dir_info = inspect_qwen4_folder(mdir_key) if (w_path and not has_manifest) else None
            has_dir = has_manifest or bool(
                w_path and q4_dir_info and (q4_dir_info.get("ple4") or q4_dir_info.get("ple8")) and q4_dir_info.get("has_tokenizer")
            )
        else:
            has_dir = has_manifest
        inst = bool((key in sess_inst and home is None) or (downloaded.get(key) and has_dir) or has_dir)
        size_gb = float(MODEL_FILE_GB.get(key) or info.get("get_gb") or max(1, info["need_gb"] - 1))
        shared_note = ""
        shared_note_ja = ""
        v2_upgrade_available = False
        v2_upgrade_gib = None
        if is_q4:
            prof_key = info["profile"]
            if home:
                dl_plan = plan_qwen4_download(home, key, ram=r)
                net_gib = 0.0 if inst else dl_plan["net_download_gib"]
                shared_note = dl_plan["shared_note"]
                shared_note_ja = dl_plan["shared_note_ja"]
            else:
                ple_sz = QWEN4_PLE_FP8_GIB if ple["file"] == ".ple8" else QWEN4_PLE_Q4_GIB
                w_gib = QWEN4_PROFILES[prof_key]["weights_gib"]
                net_gib = 0.0 if inst else round(w_gib + ple_sz + QWEN4_DFLASH2_GIB + QWEN4_VISION_Q8_DISK_GIB, 2)
                shared_note = "Shared sidecars (PLE/DFlash2/Vision) stored once in qwen4_shared/ and reused across all Qwen4 tiers."
                shared_note_ja = "共通ファイル（PLE・DFlash2・Vision）は qwen4_shared/ に 1 回だけ保存され、他の Qwen4 ティアでも再利用されます。"
            v2_upgrade_available = bool(inst and w_gen == "v1")
            if v2_upgrade_available:
                v2_upgrade_gib = qwen4_v2_upgrade_gib(key)
                if v2_upgrade_gib is not None:
                    shared_note = (
                        "Legacy v1 installed (ready as-is). Upgrading to v2 downloads only the new weights (+%.2f GiB), "
                        "reusing qwen4_shared/ (0 B) and keeping v1 untouched." % v2_upgrade_gib
                    )
                    shared_note_ja = (
                        "現在 v1 が導入済み（そのまま起動可）。v2 更新は qwen4_shared/ を 0 B 再利用し、"
                        "旧 v1 を温存したまま新しい v2 重み（+%.2f GiB）のみ追加取得します。" % v2_upgrade_gib
                    )
        else:
            net_gib = 0.0 if inst else round(size_gb / 1.073741824, 2)
        lbl_ja = T.get("m_" + key, {}).get("ja", key)
        lbl_en = T.get("m_" + key, {}).get("en", key)
        lp_spec = loop_spec_for_model(key, is_qwen4=is_q4)
        lp_inst = loop_adapter_ready_for_model(home, key, model_dir=mdir_key, is_qwen4=is_q4) if lp_spec["supported"] else False
        out.append({
            "key": key,
            "repo": info["repo"],
            "model_id": info.get("model_id", DEFAULT_MODEL_ID),
            "arch": info.get("arch") or ("inkling2" if key == "inkling2" else ("gemma4" if key == "gemma4" else "qwen3.8")),
            "is_qwen4": is_q4,
            "profile": info.get("profile") if is_q4 else None,
            "weights_generation": w_gen if is_q4 else None,
            "v2_upgrade_available": v2_upgrade_available,
            "v2_upgrade_gib": v2_upgrade_gib,
            "label": lbl_en,
            "label_ja": lbl_ja,
            "size_gb": size_gb,
            "need_gb": info["need_gb"],
            "net_download_gib": net_gib,
            "fits": fits,
            "unfit_reason": unfit_en,
            "unfit_reason_ja": unfit_ja,
            "shared_note": shared_note,
            "shared_note_ja": shared_note_ja,
            "recommended": (key == rec),
            "qwen4_recommended": bool(is_q4 and info.get("profile") == q4_rec_prof),
            "installed": inst,
            "checked": bool(checked.get(key)),
            "current": (key == cur),
            "est_context": est_ctx if fits else 0,
            "vision": bool(is_q4 or (key == "inkling2" and bool(INK2_IMAGE and ENGINE_IMAGE))),
            "loop_supported": lp_spec["supported"],
            "loop_arch": lp_spec["arch"],
            "loop_layer_labels": lp_spec["layer_labels"],
            "loop_size_mb": lp_spec["size_mb"],
            "loop_repo": lp_spec["repo"],
            "loop_license": lp_spec["license"],
            "loop_default_omega": lp_spec["default_omega"],
            "loop_installed": lp_inst,
            "experimental": (key in ("inkling2", "gemma4")),
            "ple_mode": ple["mode"] if is_q4 else None,
            "ple_file": ple["file"] if is_q4 else None,
            "ple_host_gib": ple["host_gib"] if is_q4 else None,
        })
    return out


def _dir_bytes(path):
    total = 0
    if not os.path.isdir(path):
        return 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total


class SetupManager:
    """Browser-driven first-run setup & model installer with live progress, storage config, rescan, and safe cancellation."""

    def __init__(self, ui, a, home, state_path=None, st=None, save=None, gpu=None, gpu_watch=None, verdict="other",
                 cuda=None, pin=None, qs_dir=None, worker=None, baseline_used_mib=None, switch_cancel_cb=None):
        self.ui, self.a, self.home = ui, a, home
        self.state_path = state_path or os.path.join(home, "quickstart_state.json")
        self.st = st if st is not None else load_state(self.state_path)
        self.save = save or (lambda: save_state(self.state_path, self.st))
        self.storage_dir = get_storage_dir(home, self.st)
        self.gpu = dict(gpu or {})
        self.gpu_watch = gpu_watch
        self.verdict, self.cuda, self.pin = verdict, cuda, pin
        self.qs_dir = qs_dir or os.path.dirname(os.path.abspath(__file__))
        self._custom_worker = worker
        self.baseline_used_mib = (
            baseline_used_mib
            if baseline_used_mib is not None
            else (self.gpu.get("used") if self.gpu.get("used") is not None else self.gpu.get("used_mib"))
        )
        self._switch_cancel_cb = switch_cancel_cb
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._proc = None
        self._thread = None
        self.done_event = threading.Event()
        self.selected_model = None
        self.selected_loop = 1
        self._last_proc_detail = ""
        self._task = self._empty_task()

    def _empty_task(self):
        return {
            "phase": "idle",
            "failed_phase": None,
            "model": None,
            "install_loop": False,
            "upgrade_v2": False,
            "percent": 0.0,
            "bytes_done": 0,
            "bytes_total": 0,
            "speed_mbps": 0.0,
            "mbps": 0.0,
            "eta_s": None,
            "eta_sec": None,
            "verify_file": None,
            "verify_pct": 0.0,
            "current_file": None,
            "files_done": 0,
            "files_total": 0,
            "message": "",
            "checks": {"info": "pending", "verify": "pending", "selfcheck": "pending"},
            "cancel_requested": False,
            "error": None,
        }

    def needs_setup(self):
        if self.done_event.is_set():
            return False
        ok = self.st.get("models_ok") or {}
        if any(ok.values()):
            return False
        cur = self.st.get("model")
        if cur and os.path.isfile(os.path.join(self.storage_dir, "models", cur, "yasakani.json")):
            return False
        return True

    def _update(self, **kw):
        if "mbps" in kw and "speed_mbps" not in kw:
            kw["speed_mbps"] = kw["mbps"]
        elif "speed_mbps" in kw and "mbps" not in kw:
            kw["mbps"] = kw["speed_mbps"]
        if "eta_sec" in kw and "eta_s" not in kw:
            kw["eta_s"] = kw["eta_sec"]
        elif "eta_s" in kw and "eta_sec" not in kw:
            kw["eta_sec"] = kw["eta_s"]
        with self._lock:
            self._task.update(kw)

    def _set_check(self, name, status):
        with self._lock:
            self._task["checks"] = dict(self._task["checks"], **{name: status})

    def rescan(self, session=None):
        """Re-probe GPU VRAM, Host RAM, free disk space, and local models."""
        live = None
        if self.gpu_watch is not None:
            live = self.gpu_watch.get(fresh=True)
            if live.get("total_mib") is not None:
                self.gpu["total"] = live["total_mib"]
            if live.get("name"):
                self.gpu["name"] = live["name"]
            if live.get("driver"):
                self.gpu["driver"] = live["driver"]
            server_active = bool(
                session is not None
                and not getattr(session, "setup_mode", False)
                and getattr(session, "leaving", None) is None
                and getattr(session, "engine_port", None) is not None
            )
            if live.get("used_mib") is not None and not server_active:
                self.gpu["used"] = live["used_mib"]
                self.baseline_used_mib = live["used_mib"]
        _refresh_session_installed(session, self.storage_dir, total_mib=self.gpu.get("total"), replace=False)
        st_payload = self.state(session=session)
        st_payload["ok"] = True
        return st_payload

    def set_storage(self, path, session=None):
        """Validate & update the active storage directory for models, qwen4_shared, and downloads."""
        with self._lock:
            if self._task["phase"] in ("engine", "venv", "model_download", "downloading", "linking", "loop_download", "verifying", "starting"):
                return 409, {"ok": False, "error": "cannot change storage directory while a download/setup task is running"}
        ok_s, res = validate_and_set_storage_dir(path, st=self.st, save=self.save)
        if not ok_s:
            return 400, res
        self.storage_dir = res["storage_dir"]
        _refresh_session_installed(session, self.storage_dir, total_mib=self.gpu.get("total"), replace=True)
        full_state = self.state(session=session)
        res["state"] = full_state
        return 200, res

    def _shared_summary(self):
        sdir = qwen4_shared_dir(self.storage_dir)
        present = []
        total_b = 0
        if os.path.isdir(sdir):
            for fn in QWEN4_SHARED_ALL_FILES:
                p = os.path.join(sdir, fn)
                if os.path.isfile(p):
                    present.append(fn)
                    try:
                        total_b += os.path.getsize(p)
                    except OSError:
                        pass
        return {
            "dir": sdir,
            "files": present,
            "total_gib": round(total_b / float(1 << 30), 2),
        }

    def state(self, session=None):
        live = self.gpu_watch.get() if self.gpu_watch is not None else None
        disp_gpu, plan_gpu, eff_base = planning_gpu_snapshot(
            self.gpu, live_gpu=live, session=session, baseline_used_mib=self.baseline_used_mib,
        )
        with self._lock:
            task = dict(self._task)
            task["checks"] = dict(self._task["checks"])
        storage_root = self.storage_dir
        hw = build_hardware_info(disp_gpu, self.cuda, storage_root, self.ui.lang, baseline_used_mib=eff_base)
        ram_info = hw.get("ram") or {}
        ram_arg = {"total_mib": ram_info["total_mib"], "available_mib": ram_info["available_mib"]} if ram_info.get("total_mib") is not None else None
        cur_model = session.model if session is not None else self.st.get("model")
        is_q4_active = bool(
            (session is not None and getattr(session, "is_qwen4", False))
            or is_qwen4_model_key(cur_model)
            or (isinstance(cur_model, str) and cur_model.lower().startswith("qwen4"))
        )
        q38_env_vision = all(
            (os.environ.get(k) or "").strip()
            for k in ("YASAKANI_MMPROJ", "YASAKANI_LLAMA_DIR", "YASAKANI_VISION_MODEL")
        )
        vision_on = bool(
            (session is not None and getattr(session, "vision_enabled", False))
            or is_q4_active
            or (cur_model == "inkling2" and bool(INK2_IMAGE and ENGINE_IMAGE))
            or (cur_model in ("quality", "speed", "max", "light") and q38_env_vision)
        )
        vpy = venv_python(os.path.join(self.home, "venv"))
        pil_status = check_vision_pillow(vpy=vpy if os.path.isfile(vpy) else None, vision_enabled=vision_on)
        is_switching = bool(session is not None and session.state() == "switching")
        switch_stage = (getattr(session, "switch_stage", None) or getattr(session, "phase", None)) if is_switching else None
        q38_lp_inst = loop_adapter_ready(self.home)
        q4_lp_inst = qwen4_loop_adapter_ready(self.home)
        cur_lp_spec = loop_spec_for_model(cur_model, is_qwen4=is_q4_active)
        return {
            "ok": True,
            "needs_setup": self.needs_setup(),
            "model_drawer_unlocked": True,
            "storage_dir": storage_root,
            "free_gib": hw.get("free_gib"),
            "ram_gib": ram_info.get("total_gib"),
            "vision_enabled": vision_on,
            "vision_pillow": pil_status,
            "is_qwen4": is_q4_active,
            "switching": is_switching,
            "switch_stage": switch_stage,
            "qwen4_shared_dir": qwen4_shared_dir(storage_root),
            "qwen4_shared": self._shared_summary(),
            "hardware": hw,
            "models": build_setup_models(storage_root, plan_gpu, self.st, session=session, ram=ram_arg),
            "qwen4_profiles": build_qwen4_profiles(storage_root, plan_gpu, ram_arg),
            "qwen4_detected": discover_qwen4_folders(storage_root),
            "loop_installed": q4_lp_inst if is_q4_active else q38_lp_inst,
            "loop_installed_qwen38": q38_lp_inst,
            "loop_installed_qwen4": q4_lp_inst,
            "loop_size_mb": cur_lp_spec["size_mb"] if cur_lp_spec["supported"] else 251,
            "loop_max": LOOP_MAX,
            "loop_specs": {
                "qwen3.8": loop_spec_for_model("quality"),
                "qwen4": loop_spec_for_model(QWEN4_MODEL_ORDER[0]),
            },
            "task": task,
        }

    def start(self, model, install_loop=False, upgrade_v2=False):
        if not isinstance(model, str) or model not in MODELS:
            return 400, {"error": {"message": "invalid model: must be one of " + ", ".join(MODEL_ORDER), "type": "invalid_request_error"}}
        want_upg = bool(upgrade_v2)
        if want_upg and not is_qwen4_model_key(model):
            return 400, {"error": {"message": "v2 upgrade is supported for Qwen4-35B-A3B models only", "type": "invalid_request_error"}}
        total = self.gpu.get("total")
        if total is not None and not model_fits_vram(model, total_mib=total):
            req_gb = MODELS[model].get("target_vram_gb") if is_qwen4_model_key(model) else (24 if model in ("quality", "max", "inkling2", "gemma4") else 16)
            return 400, {"error": {"message": "this model requires %d GB or more GPU memory" % req_gb, "type": "invalid_request_error"}}
        with self._lock:
            if self._task["phase"] in ("engine", "venv", "model_download", "downloading", "linking", "loop_download", "verifying", "starting"):
                return 409, {"error": {"message": "setup is already running", "type": "conflict"}}
            self._cancel.clear()
            self._task = self._empty_task()
            self._task.update(phase="engine", model=model, install_loop=bool(install_loop and model in LOOP_MODELS),
                              upgrade_v2=want_upg,
                              message="Preparing v2 upgrade..." if want_upg else "Preparing engine...")
            self._thread = threading.Thread(target=self._run, args=(model, bool(install_loop and model in LOOP_MODELS), want_upg),
                                            daemon=True)
            self._thread.start()
        return 202, {"status": "started", "model": model, "install_loop": bool(install_loop and model in LOOP_MODELS), "upgrade_v2": want_upg}

    def cancel(self):
        self._cancel.set()
        if self._switch_cancel_cb is not None:
            try:
                self._switch_cancel_cb()
            except Exception:  # noqa: BLE001
                pass
        with self._lock:
            self._task["cancel_requested"] = True
            proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
        with self._lock:
            if self._task["phase"] not in ("idle", "ready", "error", "cancelled"):
                self._task["message"] = "Cancelling..."
            return dict(self._task)

    def _check_cancel(self):
        if self._cancel.is_set():
            raise SetupCancelled("cancelled by user")

    def _run(self, model, install_loop, upgrade_v2=False):
        try:
            if self._custom_worker is not None:
                if upgrade_v2:
                    import inspect as _inspect
                    try:
                        n_params = len(_inspect.signature(self._custom_worker).parameters)
                    except (TypeError, ValueError):
                        n_params = 3
                    if n_params >= 4:
                        self._custom_worker(self, model, install_loop, upgrade_v2)
                        return
                self._custom_worker(self, model, install_loop)
                return
            self._run_real(model, install_loop, upgrade_v2=upgrade_v2)
        except SetupCancelled:
            self._update(phase="cancelled", speed_mbps=0.0, mbps=0.0, eta_s=None, eta_sec=None,
                         message="Paused/cancelled. Partial files are kept and can be resumed.")
        except Exception as ex:  # noqa: BLE001
            with self._lock:
                prev_phase = self._task.get("phase")
            self._update(phase="error", failed_phase=prev_phase if prev_phase not in ("idle", "error", "cancelled", "ready") else None,
                         speed_mbps=0.0, mbps=0.0, eta_s=None, eta_sec=None,
                         error=str(ex) or type(ex).__name__, message=str(ex) or type(ex).__name__)

    def _run_real(self, model, install_loop, upgrade_v2=False):
        req = InstallRequest(
            home=Path(self.home),
            storage_dir=Path(self.storage_dir),
            model_key=model,
            engine_zip_override=(Path(self.a.engine_zip) if getattr(self.a, "engine_zip", None) else None),
            gpu_info=self.gpu,
            loop_passes=(2 if install_loop else 1),
            skip_checks=bool(getattr(self.a, "skip_checks", False)),
            is_linux=is_linux(),
            is_rocm=_is_rocm_gpu(self.gpu),
            qs_dir=Path(self.qs_dir),
            pin=self.pin,
            verdict=self.verdict,
            upgrade_v2=bool(upgrade_v2),
            write_env=False,
        )
        pipeline = InstallerPipeline(
            Path(self.state_path),
            WebInstallSink(self),
            state=self.st,
            save_fn=self.save,
        )
        res = pipeline.run(req)
        self.selected_model = model
        self.selected_loop = res.loop_passes
        self._update(phase="ready", failed_phase=None, percent=100.0, speed_mbps=0.0, mbps=0.0, eta_s=0.0, eta_sec=0.0,
                     verify_file=None, verify_pct=100.0, message="Setup complete!")
        self.done_event.set()

    def _run_proc(self, cmd, env=None, **kw):
        """Run a child command via Popen tracked in self._proc so cancel()/Quit terminates it cleanly."""
        self._check_cancel()
        self._last_proc_detail = ""
        capture = ("stdout" not in kw and "stderr" not in kw)
        popen_kw = dict(kw)
        if capture:
            popen_kw["stdout"] = subprocess.PIPE
            popen_kw["stderr"] = subprocess.STDOUT
        proc = subprocess.Popen(cmd, env=env, **popen_kw)
        with self._lock:
            if self._cancel.is_set():
                try:
                    proc.terminate()
                except OSError:
                    pass
                raise SetupCancelled("cancelled by user")
            self._proc = proc
        tail_lines = []
        reader = None
        p_out = getattr(proc, "stdout", None) if capture else None
        if p_out is not None and callable(getattr(p_out, "readline", None)):
            def _drain():
                try:
                    while True:
                        raw = p_out.readline()
                        if not raw:
                            break
                        text = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
                        try:
                            sys.stdout.write(text)
                            sys.stdout.flush()
                        except OSError:
                            pass
                        s = text.strip()
                        if s:
                            tail_lines.append(s)
                            if len(tail_lines) > 40:
                                del tail_lines[:-40]
                except Exception:  # noqa: BLE001
                    pass
            reader = threading.Thread(target=_drain, daemon=True)
            reader.start()
        try:
            while proc.poll() is None:
                if self._cancel.is_set():
                    stop_process(proc, seconds=5)
                    raise SetupCancelled("cancelled by user")
                time.sleep(0.2)
            self._check_cancel()
            if reader is not None:
                reader.join(timeout=2.0)
            if proc.returncode != 0 and tail_lines:
                picked = ""
                for ln in reversed(tail_lines):
                    if any(tok in ln for tok in ("PROBLEM:", "NOT FOUND:", "Error:", "error:", "Exception:", "MISSING", "ModuleNotFoundError", "FileNotFoundError")):
                        picked = ln
                        break
                if not picked:
                    picked = tail_lines[-1]
                self._last_proc_detail = picked[:240]
            return proc.returncode
        finally:
            if p_out is not None:
                try:
                    p_out.close()
                except OSError:
                    pass
            with self._lock:
                if self._proc is proc:
                    self._proc = None

    def _run_download_proc(self, cmd, env, mdir, est_total):
        proc = subprocess.Popen(cmd, env=env)
        with self._lock:
            self._proc = proc
        tracker = MovingSpeedTracker()
        tracker.reset(_dir_bytes(mdir))
        try:
            while proc.poll() is None:
                if self._cancel.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    raise SetupCancelled("cancelled during model download")
                cur = _dir_bytes(mdir)
                mbps, eta = tracker.update(cur, est_total)
                pct = min(99.5, (cur / est_total * 100.0)) if est_total > 0 else 0.0
                self._update(bytes_done=cur, bytes_total=est_total, percent=round(pct, 1),
                             speed_mbps=round(mbps, 2), mbps=round(mbps, 2),
                             eta_s=(round(eta, 1) if eta is not None else None),
                             eta_sec=(round(eta, 1) if eta is not None else None))
                time.sleep(0.4)
            return proc.returncode
        finally:
            with self._lock:
                self._proc = None


def run_diagnostics(engine_port=None, session=None, gpu=None, conf=None, home=None):
    """Lightweight CPU/HTTP-only diagnostics for POST /webchat/diag/run. Never opens CUDA/engine DLL directly."""
    checks = []
    t_now = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())

    # 1. Engine health + ping latency
    health_data = {}
    if engine_port is None:
        checks.append({"id": "engine_health", "label": "Engine Health", "status": "yellow",
                       "detail": "No engine process active (setup or model switch in progress)."})
    else:
        t0 = time.perf_counter()
        try:
            code, body, _ = get_json(engine_port, "/health", timeout=3)
            ping_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if code == 200 and isinstance(body, dict) and body.get("status") == "ok":
                health_data = body
                checks.append({"id": "engine_health", "label": "Engine Health", "status": "green",
                               "detail": "OK (%s ms loopback ping, version %s)" % (ping_ms, body.get("version") or "local")})
            else:
                checks.append({"id": "engine_health", "label": "Engine Health", "status": "yellow",
                               "detail": "HTTP %d (%s ms): %s" % (code, ping_ms, (body or {}).get("status") or "loading")})
        except Exception as ex:  # noqa: BLE001
            checks.append({"id": "engine_health", "label": "Engine Health", "status": "red",
                           "detail": "Unreachable on 127.0.0.1:%d (%s)" % (engine_port, type(ex).__name__)})

    # 2. GPU & Driver
    ginfo = gpu.get(fresh=True) if gpu is not None else {}
    gname = ginfo.get("name")
    gdrv = ginfo.get("driver")
    gtotal = ginfo.get("total_mib")
    gused = ginfo.get("used_mib")
    if gname:
        dv = driver_verdict(gdrv)
        pct = round(gused / gtotal * 100.0, 1) if (gtotal and gused is not None) else None
        vram_txt = ("%d / %d MiB (%.1f%%)" % (gused, gtotal, pct)) if pct is not None else ("%s MiB" % (gtotal or "?"))
        if dv == "old":
            st_g = "red"
        elif dv == "unknown" or (pct is not None and pct >= 95.0):
            st_g = "yellow"
        else:
            st_g = "green"
        checks.append({"id": "gpu_driver", "label": "GPU & Driver", "status": st_g,
                       "detail": "%s | driver %s (%s) | VRAM %s" % (gname, gdrv or "?", dv, vram_txt)})
    else:
        checks.append({"id": "gpu_driver", "label": "GPU & Driver", "status": "yellow",
                       "detail": "GPU telemetry unavailable in this session."})

    # 3. Context capacity & model status
    ctx = (session.max_context if session is not None else None) or health_data.get("max_context_tokens")
    model_name = (session.model if session is not None else None) or (conf or {}).get("model") or "unknown"
    loop_t = session.loop_passes if session is not None else 1
    if isinstance(ctx, int) and ctx >= MIN_CONTEXT:
        checks.append({"id": "context_capacity", "label": "Context Capacity", "status": "green",
                       "detail": "model=%s | LOOPthinking T=%d | max_context=%s tokens"
                       % (model_name, loop_t, "{:,}".format(ctx))})
    else:
        checks.append({"id": "context_capacity", "label": "Context Capacity", "status": "yellow",
                       "detail": "model=%s | LOOPthinking T=%d | context limit pending model load" % (model_name, loop_t)})

    # 4. API loopback security
    checks.append({"id": "loopback_security", "label": "API Loopback Security", "status": "green",
                   "detail": "Bound to 127.0.0.1 only | CSP default-src 'none' | Host/Origin/Token verified"})

    # 5. Prometheus /metrics probe
    if engine_port is not None:
        conn = http.client.HTTPConnection("127.0.0.1", engine_port, timeout=2)
        try:
            conn.request("GET", "/metrics")
            resp = conn.getresponse()
            resp.read(4096)
            if resp.status == 200:
                checks.append({"id": "metrics_endpoint", "label": "Telemetry /metrics", "status": "green",
                               "detail": "Live Prometheus /metrics endpoint active (HTTP 200)"})
            else:
                checks.append({"id": "metrics_endpoint", "label": "Telemetry /metrics", "status": "yellow",
                               "detail": "Engine returned HTTP %d for /metrics (using SSE usage telemetry)" % resp.status})
        except Exception:  # noqa: BLE001
            checks.append({"id": "metrics_endpoint", "label": "Telemetry /metrics", "status": "yellow",
                           "detail": "/metrics unavailable; SSE usage telemetry active"})
        finally:
            conn.close()

    statuses = [c["status"] for c in checks]
    overall = "red" if "red" in statuses else ("yellow" if "yellow" in statuses else "green")
    lines = [
        "## YASAKANI Diagnostic Report",
        "- Timestamp: " + t_now,
        "- Quickstart Version: " + QS_VERSION,
        "- OS / Python: %s / %s" % (sys.platform, sys.version.split()[0]),
        "- Model: %s (LOOPthinking T=%d)" % (model_name, loop_t),
    ]
    for c in checks:
        lines.append("- [%s] %s: %s" % (c["status"].upper(), c["label"], c["detail"]))
    return {"timestamp": t_now, "overall": overall, "checks": checks, "summary": "\n".join(lines)}


def make_web_handler(page, conf, engine_port, web_port, update=None, control=None, session=None, gpu=None, checknow=None,
                     setup=None, diag_fn=None, dsh=None, switch_cancel_cb=None):
    """The handler of the browser chat: the page, its settings, and paths passed on to `yasakani serve`.

    Like `yasakani serve`, it answers only requests that name this address in ``Host`` and, if they carry an ``Origin``, come from
    this address - so a web page of another site that is open in the browser cannot talk to the model through it.  With ``update``
    (an UpdateRequest) it also answers POST /webchat/update; without it that path does not exist.  In the same way ``control`` (a
    ControlRequest) brings POST /webchat/shutdown and /webchat/switch_model (plus /webchat/diag/run and /webchat/setup/* when
    ``setup`` is attached), and ``session`` (a WebSession) GET /webchat/status.
    ``gpu`` (a GpuWatch) gives the GPU line of /webchat/config.  ``engine_port`` None means that no `yasakani serve` runs now (the
    checks of a model switch, open_check_server, or setup wizard): api_base is null and the paths that are passed on answer 503.
    ``checknow`` (an UpdateCheckNow, only together with ``control``) brings POST /webchat/check_update, the page's "check for updates"."""
    own = ("127.0.0.1:%d" % web_port, "localhost:%d" % web_port)
    origins = tuple("http://" + h for h in own)
    if control is None:
        checknow = None                                 # it takes the control token of the page
    if control is not None and session is None:
        session = WebSession(conf.get("model"))         # a control request is checked against the session's models
    # the address of `yasakani serve` for other programs on this computer
    api_base = "http://127.0.0.1:%d/v1" % engine_port if engine_port is not None else None

    def config_bytes():
        # built for every request: the tokens, the GPU memory and what the engine reported change while the page is open
        conf_mid = conf.get("model_id")
        initial_mid = conf_mid if (isinstance(conf_mid, str) and MODEL_ID_OK.fullmatch(conf_mid)) else DEFAULT_MODEL_ID
        storage_root = setup.storage_dir if setup is not None else conf.get("storage_dir")
        free_gib = None
        if storage_root:
            try:
                free_gib = round(shutil.disk_usage(storage_root).free / float(1 << 30), 2)
            except OSError:
                free_gib = None
        ram_now = detect_host_ram()
        ram_gib = round(ram_now["total_mib"] / 1024.0, 2) if ram_now else None
        cur_m = session.model if session is not None else conf.get("model")
        is_q4 = bool(
            conf.get("is_qwen4")
            or conf.get("qwen4")
            or (session is not None and getattr(session, "is_qwen4", False))
            or is_qwen4_model_key(cur_m)
            or (isinstance(initial_mid, str) and initial_mid.lower().startswith("qwen4"))
        )
        vis_on = bool(
            conf.get("vision_enabled")
            or (session is not None and getattr(session, "vision_enabled", False))
            or is_q4
            or (cur_m == "inkling2" and bool(INK2_IMAGE and ENGINE_IMAGE))
        )
        is_switching = bool(session is not None and session.state() == "switching")
        sw_stage = (getattr(session, "switch_stage", None) or getattr(session, "phase", None)) if is_switching else None
        c = dict(conf, api_base=api_base, model_id=initial_mid, max_context_tokens=None, models_installed=[],
                 control_token=control.token if control is not None else None,
                 gpu=gpu.get() if gpu is not None else {"name": None, "driver": None, "total_mib": None, "used_mib": None},
                 os="linux" if is_linux() else "windows",
                 setup_available=(setup is not None),
                 needs_setup=bool(setup is not None and setup.needs_setup()),
                 model_drawer_unlocked=True,
                 storage_dir=storage_root,
                 free_gib=free_gib,
                 ram_gib=ram_gib,
                 vision_enabled=vis_on,
                 is_qwen4=is_q4,
                 switching=is_switching,
                 switch_stage=sw_stage,
                 diag_available=(control is not None),
                 dsh_available=(dsh is not None))
        rel = update.rel if update is not None else None
        if rel is not None:                             # known at the start, or found by the page's "check for updates"
            c["update"] = {"version": rel["version"], "page": rel["page"]}
            c["update_token"] = update.token            # null once it was used or the launcher is leaving the page
        if checknow is not None:
            c["update_check_now"] = True                # the page shows its "check for updates"
        if session is not None:
            eff_mid = session.model_id
            if not session.ready and eff_mid == DEFAULT_MODEL_ID and initial_mid != DEFAULT_MODEL_ID:
                eff_mid = initial_mid
            lp_spec = loop_spec_for_model(session.model, is_qwen4=is_q4)
            c.update(model_id=eff_mid, max_context_tokens=session.max_context,
                     models_installed=[{"name": m, "current": m == session.model} for m in session.installed],
                     loop_passes=session.loop_passes,
                     loop_installed=session.loop_installed,
                     loop_supported=lp_spec["supported"],
                     loop_max=LOOP_MAX,
                     loop_arch=lp_spec["arch"],
                     loop_base_layers=lp_spec["base_layers"],
                     loop_core_layers=lp_spec["core_layers"],
                     loop_layer_labels=lp_spec["layer_labels"],
                     loop_mode_labels=lp_spec["mode_labels"],
                     loop_size_mb=lp_spec["size_mb"],
                     loop_repo=lp_spec["repo"],
                     loop_filename=lp_spec["filename"],
                     loop_license=lp_spec["license"],
                     loop_default_omega=lp_spec["default_omega"])
            if session.available:
                inst = set(session.installed)
                c["models_available"] = [{"name": m, "installed": m in inst, "current": m == session.model,
                                          "gb": MODEL_FILE_GB.get(m, "")} for m in session.available]
        return json.dumps(c).encode("utf-8")

    def setup_state_dict(fresh_gpu=False):
        if setup is not None:
            return setup.rescan(session=session) if fresh_gpu else setup.state(session=session)
        live = gpu.get(fresh=fresh_gpu) if gpu is not None else {}
        disp_gpu, plan_gpu, eff_base = planning_gpu_snapshot(
            live, live_gpu=live, session=session,
            baseline_used_mib=getattr(session, "baseline_used_mib", None) if session is not None else None,
        )
        storage_root = conf.get("storage_dir") or os.path.dirname(os.path.abspath(__file__))
        hw = build_hardware_info(disp_gpu, None, storage_root, conf.get("lang") or "en", baseline_used_mib=eff_base)
        ram_info = hw.get("ram") or {}
        ram_arg = {"total_mib": ram_info["total_mib"], "available_mib": ram_info["available_mib"]} if ram_info.get("total_mib") is not None else None
        cur_m = session.model if session is not None else conf.get("model")
        is_q4 = bool(
            conf.get("is_qwen4")
            or conf.get("qwen4")
            or (session is not None and getattr(session, "is_qwen4", False))
            or is_qwen4_model_key(cur_m)
        )
        vis_on = bool(
            conf.get("vision_enabled")
            or (session is not None and getattr(session, "vision_enabled", False))
            or is_q4
            or (cur_m == "inkling2" and bool(INK2_IMAGE and ENGINE_IMAGE))
        )
        is_switching = bool(session is not None and session.state() == "switching")
        sw_stage = (getattr(session, "switch_stage", None) or getattr(session, "phase", None)) if is_switching else None
        lp_spec_fb = loop_spec_for_model(cur_m, is_qwen4=is_q4)
        lp_inst_fb = bool(session.loop_installed) if session is not None else False
        return {
            "ok": True,
            "needs_setup": False,
            "model_drawer_unlocked": True,
            "storage_dir": storage_root,
            "free_gib": hw.get("free_gib"),
            "ram_gib": ram_info.get("total_gib"),
            "vision_enabled": vis_on,
            "vision_pillow": check_vision_pillow(vision_enabled=vis_on),
            "is_qwen4": is_q4,
            "switching": is_switching,
            "switch_stage": sw_stage,
            "qwen4_shared_dir": qwen4_shared_dir(storage_root),
            "hardware": hw,
            "models": build_setup_models(None, plan_gpu, None, session=session, ram=ram_arg),
            "qwen4_profiles": build_qwen4_profiles(None, plan_gpu, ram_arg),
            "qwen4_detected": [],
            "loop_installed": lp_inst_fb,
            "loop_installed_qwen38": lp_inst_fb if not is_q4 else False,
            "loop_installed_qwen4": lp_inst_fb if is_q4 else False,
            "loop_size_mb": lp_spec_fb["size_mb"] if lp_spec_fb["supported"] else 251,
            "loop_max": LOOP_MAX,
            "loop_specs": {
                "qwen3.8": loop_spec_for_model("quality"),
                "qwen4": loop_spec_for_model(QWEN4_MODEL_ORDER[0]),
            },
            "task": {"phase": "idle", "model": None, "install_loop": False, "percent": 0.0,
                     "bytes_done": 0, "bytes_total": 0, "speed_mbps": 0.0, "mbps": 0.0,
                     "eta_s": None, "eta_sec": None, "verify_file": None, "verify_pct": 0.0,
                     "current_file": None, "files_done": 0, "files_total": 0, "message": "",
                     "checks": {"info": "pending", "verify": "pending", "selfcheck": "pending"},
                     "cancel_requested": False, "error": None},
        }

    def setup_state_bytes():
        return json.dumps(setup_state_dict(fresh_gpu=False)).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 300
        server_version = "yasakani-quickstart/" + QS_VERSION
        sys_version = ""

        def log_message(self, *args):
            pass

        def _refused(self):
            if (self.headers.get("Host") or "").lower() not in own:
                return "host"
            origin = self.headers.get("Origin")
            if origin is not None and origin.lower() not in origins:
                return "origin"
            if (self.headers.get("Sec-Fetch-Site") or "none").lower() not in ("same-origin", "none"):
                return "site"
            return None

        def _send(self, code, ctype, body, extra=(), close=False):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")     # the page and its answers are never shown inside another page
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Referrer-Policy", "no-referrer")
            for k, v in extra:
                self.send_header(k, v)
            if close:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(body)

        def _error(self, code, message, kind, close=False):
            self._send(code, "application/json; charset=utf-8",
                       json.dumps({"error": {"message": message, "type": kind}}).encode("utf-8"), close=close)

        def _relay(self, method, path, body=None):
            if engine_port is None:                     # no `yasakani serve` now (the checks of a model switch)
                return self._error(503, "the model is being changed", "unavailable", close=True)
            conn = http.client.HTTPConnection("127.0.0.1", engine_port, timeout=900)
            started = False
            try:
                headers = {"Accept": "*/*"}
                if body is not None:
                    headers["Content-Type"] = "application/json"
                conn.request(method, path, body=body, headers=headers)
                resp = conn.getresponse()
                ctype = resp.getheader("Content-Type") or "application/octet-stream"
                if ctype.lower().startswith("text/event-stream"):
                    started = True
                    self.send_response(resp.status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    while True:
                        chunk = resp.read1(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                else:
                    data = resp.read()
                    started = True
                    self._send(resp.status, ctype, data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.close_connection = True      # the browser went away; closing the connection below stops the generation
            except (OSError, http.client.HTTPException) as ex:
                self.close_connection = True
                if not started:
                    try:
                        self._error(502, "the YASAKANI server did not answer (%s)" % type(ex).__name__, "upstream", close=True)
                    except OSError:
                        pass
            finally:
                conn.close()

        def do_GET(self):
            why = self._refused()
            if why:
                return self._error(403, "forbidden: " + why, "forbidden", close=True)
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                return self._send(200, "text/html; charset=utf-8", page, (("Content-Security-Policy", PAGE_CSP),))
            if path == "/webchat/config":
                return self._send(200, "application/json; charset=utf-8", config_bytes())
            if path in ("/webchat/setup/state", "/webchat/state"):
                return self._send(200, "application/json; charset=utf-8", setup_state_bytes())
            if path == "/webchat/dsh/state" and dsh is not None:
                return self._send(200, "application/json; charset=utf-8", json.dumps(dsh.state()).encode("utf-8"))
            if path == "/webchat/status" and session is not None:
                status = session.status()
                self._send(200, "application/json; charset=utf-8", json.dumps(status).encode("utf-8"))
                if status["state"] == "failed":
                    session.told_failed.set()           # run_web keeps this server until a page has heard it (or FAIL_GRACE)
                return None
            if path in ("/health", "/v1/models", "/metrics"):
                return self._relay("GET", path)
            if path == "/favicon.ico":
                return self._send(404, "text/plain; charset=utf-8", b"")
            return self._error(404, "not found", "not_found")

        def _drain_post(self):
            try:
                n = int(self.headers.get("Content-Length", "0") or 0)
            except ValueError:
                n = 0
            if 0 < n <= MAX_BODY:
                try:
                    self.rfile.read(n)
                except OSError:
                    pass

        def do_POST(self):
            why = self._refused()
            if why:
                self._drain_post()
                return self._error(403, "forbidden: " + why, "forbidden", close=True)
            path = self.path.split("?", 1)[0]
            if update is not None and update.rel is not None and path == "/webchat/update":
                return self._update()
            if checknow is not None and path == "/webchat/check_update":
                return self._check_now()
            if control is not None and path == "/webchat/diag/run":
                return self._diag_run()
            if control is not None and path == "/webchat/setup/rescan":
                return self._setup_rescan()
            if control is not None and path == "/webchat/setup/storage":
                return self._setup_storage()
            if control is not None and path == "/webchat/setup/switch_cancel":
                return self._setup_switch_cancel()
            if control is not None and setup is not None and path == "/webchat/setup/start":
                return self._setup_start()
            if control is not None and setup is not None and path == "/webchat/setup/cancel":
                return self._setup_cancel()
            if control is not None and dsh is not None and path == "/webchat/dsh/start":
                return self._dsh_start()
            if control is not None and dsh is not None and path == "/webchat/dsh/stop":
                return self._dsh_stop()
            if control is not None and path == "/webchat/loop":
                return self._control_loop()
            if control is not None and path in ("/webchat/shutdown", "/webchat/switch_model"):
                return self._control(path == "/webchat/switch_model")
            if path != "/v1/chat/completions":
                return self._error(404, "not found", "not_found", close=True)
            try:
                n = int(self.headers.get("Content-Length", "") or -1)
            except ValueError:
                n = -1
            if n < 0 or n > MAX_BODY:
                return self._error(413, "request body too large or length missing", "invalid_request_error", close=True)
            self._relay("POST", "/v1/chat/completions", self.rfile.read(n))

        def _read_control_body(self):
            if (self.headers.get("Origin") or "").lower() not in origins:
                self._error(403, "forbidden: origin", "forbidden", close=True)
                return None
            try:
                n = int(self.headers.get("Content-Length", "") or 0)
            except ValueError:
                n = -1
            if n < 0 or n > CONTROL_MAX_BODY:
                self._error(413, "request body too large", "invalid_request_error", close=True)
                return None
            return self.rfile.read(n) if n else b""

        def _update(self):
            if (self.headers.get("Origin") or "").lower() not in origins:      # browsers send Origin with every POST of fetch()
                return self._error(403, "forbidden: origin", "forbidden", close=True)
            try:
                n = int(self.headers.get("Content-Length", "") or 0)
            except ValueError:
                n = -1
            if n < 0 or n > 4096:
                return self._error(413, "request body too large", "invalid_request_error", close=True)
            if n:
                self.rfile.read(n)
            if not update.take(self.headers.get(UpdateRequest.HEADER)):
                return self._error(403, "forbidden: token", "forbidden", close=True)
            self._send(202, "application/json; charset=utf-8",
                       json.dumps({"status": "updating", "version": update.rel["version"]}).encode("utf-8"), close=True)
            self.wfile.flush()
            update.event.set()

        def _check_now(self):
            # as _control: Origin, the size, then the token (not used up: nothing that the token guards changes here)
            if self._read_control_body() is None:
                return
            if not control.valid(self.headers.get(ControlRequest.HEADER)):
                return self._error(403, "forbidden: token", "forbidden", close=True)
            self._send(200, "application/json; charset=utf-8", json.dumps(checknow.run()).encode("utf-8"))

        def _diag_run(self):
            if self._read_control_body() is None:
                return
            if not control.valid(self.headers.get(ControlRequest.HEADER)):
                return self._error(403, "forbidden: token", "forbidden", close=True)
            res = diag_fn() if diag_fn is not None else run_diagnostics(engine_port, session=session, gpu=gpu, conf=conf)
            self._send(200, "application/json; charset=utf-8", json.dumps(res).encode("utf-8"))

        def _setup_start(self):
            body = self._read_control_body()
            if body is None:
                return
            if not control.valid(self.headers.get(ControlRequest.HEADER)):
                return self._error(403, "forbidden: token", "forbidden", close=True)
            try:
                j = json.loads(body.decode("utf-8")) if body else None
            except (ValueError, RecursionError):
                j = None
            if not isinstance(j, dict):
                return self._error(400, "body must be JSON object with \"model\"", "invalid_request_error", close=True)
            model = j.get("model")
            install_loop = bool(j.get("install_loop") is True)
            upgrade_v2 = bool(j.get("upgrade_v2") is True)
            code, payload = setup.start(model, install_loop=install_loop, upgrade_v2=upgrade_v2)
            self._send(code, "application/json; charset=utf-8", json.dumps(payload).encode("utf-8"))

        def _setup_cancel(self):
            if self._read_control_body() is None:
                return
            if not control.valid(self.headers.get(ControlRequest.HEADER)):
                return self._error(403, "forbidden: token", "forbidden", close=True)
            task = setup.cancel()
            self._send(200, "application/json; charset=utf-8", json.dumps({"status": "cancelling", "task": task}).encode("utf-8"))

        def _setup_rescan(self):
            if self._read_control_body() is None:
                return
            if not control.valid(self.headers.get(ControlRequest.HEADER)):
                return self._error(403, "forbidden: token", "forbidden", close=True)
            res = setup_state_dict(fresh_gpu=True)
            self._send(200, "application/json; charset=utf-8", json.dumps(res).encode("utf-8"))

        def _setup_storage(self):
            body = self._read_control_body()
            if body is None:
                return
            if not control.valid(self.headers.get(ControlRequest.HEADER)):
                return self._error(403, "forbidden: token", "forbidden", close=True)
            try:
                j = json.loads(body.decode("utf-8")) if body else None
            except (ValueError, RecursionError):
                j = None
            if not isinstance(j, dict) or not isinstance(j.get("path"), str):
                return self._send(400, "application/json; charset=utf-8",
                                  json.dumps({"ok": False, "error": "body must be JSON object with \"path\""}).encode("utf-8"), close=True)
            if setup is not None:
                code, payload = setup.set_storage(j["path"], session=session)
            else:
                ok_s, payload = validate_and_set_storage_dir(j["path"])
                code = 200 if ok_s else 400
                if ok_s:
                    conf["storage_dir"] = payload["storage_dir"]
                    _refresh_session_installed(session, payload["storage_dir"], replace=True)
            self._send(code, "application/json; charset=utf-8", json.dumps(payload).encode("utf-8"))

        def _setup_switch_cancel(self):
            if self._read_control_body() is None:
                return
            if not control.valid(self.headers.get(ControlRequest.HEADER)):
                return self._error(403, "forbidden: token", "forbidden", close=True)
            if switch_cancel_cb is not None:
                try:
                    switch_cancel_cb()
                except Exception:  # noqa: BLE001
                    pass
            task = setup.cancel() if setup is not None else None
            if session is not None:
                session.switch_stage = "cancelled"
            payload = {"ok": True, "status": "cancelling", "switching": False, "switch_stage": "cancelled"}
            if task is not None:
                payload["task"] = task
            self._send(200, "application/json; charset=utf-8", json.dumps(payload).encode("utf-8"))

        def _dsh_start(self):
            body = self._read_control_body()
            if body is None:
                return
            if not control.valid(self.headers.get(ControlRequest.HEADER)):
                return self._error(403, "forbidden: token", "forbidden", close=True)
            try:
                j = json.loads(body.decode("utf-8")) if body else {}
            except (ValueError, RecursionError):
                j = None
            if not isinstance(j, dict):
                return self._error(400, "body must be JSON object", "invalid_request_error", close=True)
            thinking = j.get("thinking") or "high"
            workspace = j.get("workspace") or None
            code, payload = dsh.start(thinking=thinking, workspace=workspace)
            self._send(code, "application/json; charset=utf-8", json.dumps(payload).encode("utf-8"))

        def _dsh_stop(self):
            if self._read_control_body() is None:
                return
            if not control.valid(self.headers.get(ControlRequest.HEADER)):
                return self._error(403, "forbidden: token", "forbidden", close=True)
            self._send(200, "application/json; charset=utf-8", json.dumps(dsh.stop()).encode("utf-8"))

        def _control_loop(self):
            body = self._read_control_body()
            if body is None:
                return
            try:
                j = json.loads(body.decode("utf-8")) if body else None
            except (ValueError, RecursionError):
                j = None
            raw_loop = j.get("loop") if isinstance(j, dict) else None
            if isinstance(raw_loop, bool) or not isinstance(raw_loop, int) or not (1 <= raw_loop <= LOOP_MAX):
                return self._error(400, "\"loop\" must be an integer between 1 and %d" % LOOP_MAX,
                                   "invalid_request_error", close=True)
            name = j.get("model") if isinstance(j, dict) and j.get("model") is not None else session.model
            is_custom_q4 = bool(name == "custom" and session.model == "custom" and getattr(session, "is_qwen4", False))
            if not is_custom_q4 and (not isinstance(name, str) or name not in MODELS):
                return self._error(400, "the body must be JSON with a supported \"model\" or active session",
                                   "invalid_request_error", close=True)
            target_is_q4 = bool(is_qwen4_model_key(name) or (name == session.model and getattr(session, "is_qwen4", False)))
            spec = loop_spec_for_model(name, is_qwen4=target_is_q4)
            if raw_loop > 1 and not spec["supported"]:
                return self._error(400, "looped reasoning is supported for Qwen4-35B-A3B and Qwen3.8 models only",
                                   "invalid_request_error", close=True)
            if name == session.model and raw_loop == session.loop_passes:
                return self._error(409, "that LOOPthinking mode is in use already", "conflict", close=True)
            if not control.take(self.headers.get(ControlRequest.HEADER), "switch", name, False, raw_loop, upgrade_v2=False):
                return self._error(403, "forbidden: token", "forbidden", close=True)
            session.leave("switching")
            answer = {
                "status": "switching",
                "model": name,
                "loop": raw_loop,
                "arch": spec["arch"],
                "layer_label": (spec["layer_labels"] or {}).get(str(raw_loop)),
                "default_omega": loop_default_omega(raw_loop, model=name, is_qwen4=target_is_q4) if spec["supported"] else 0.0,
            }
            try:
                self._send(202, "application/json; charset=utf-8", json.dumps(answer).encode("utf-8"), close=True)
                self.wfile.flush()
            finally:
                control.event.set()

        def _control(self, switch):
            # the order: Origin, the size, the request itself (a refused request leaves the token valid), then the token
            body = self._read_control_body()
            if body is None:
                return
            name, want_dl, want_loop, want_upgrade_v2 = None, False, None, False
            if switch:
                try:
                    j = json.loads(body.decode("utf-8"))
                except (ValueError, RecursionError):
                    j = None
                name = j.get("model") if isinstance(j, dict) else None
                want_dl = bool(isinstance(j, dict) and j.get("download") is True)
                want_upgrade_v2 = bool(isinstance(j, dict) and j.get("upgrade_v2") is True)
                raw_loop = j.get("loop") if isinstance(j, dict) else None
                if raw_loop is not None:
                    if isinstance(raw_loop, bool) or not isinstance(raw_loop, int) or not (1 <= raw_loop <= LOOP_MAX):
                        return self._error(400, "\"loop\" must be an integer between 1 and %d" % LOOP_MAX,
                                           "invalid_request_error", close=True)
                    want_loop = raw_loop
                is_custom_q4_loop = bool(
                    name == "custom" and session.model == "custom" and getattr(session, "is_qwen4", False)
                    and want_loop is not None and not want_dl and not want_upgrade_v2
                )
                if not is_custom_q4_loop and (not isinstance(name, str) or name not in MODELS):
                    return self._error(400, "the body must be JSON with \"model\": one of " + ", ".join(MODEL_ORDER),
                                       "invalid_request_error", close=True)
                if want_upgrade_v2 and not is_qwen4_model_key(name):
                    return self._error(400, "v2 upgrade is supported for Qwen4-35B-A3B models only",
                                       "invalid_request_error", close=True)
                target_is_q4 = bool(is_qwen4_model_key(name) or (name == session.model and getattr(session, "is_qwen4", False)))
                if want_loop is not None and want_loop > 1 and not is_loop_supported_model(name, is_qwen4=target_is_q4):
                    return self._error(400, "looped reasoning is supported for Qwen4-35B-A3B and Qwen3.8 models only",
                                       "invalid_request_error", close=True)
                if name == session.model and not want_upgrade_v2 and (want_loop is None or want_loop == session.loop_passes):
                    return self._error(409, "that model is in use already", "conflict", close=True)
                if setup is not None:
                    _refresh_session_installed(session, setup.storage_dir, total_mib=setup.gpu.get("total"), replace=False)
                elif conf.get("storage_dir"):
                    _refresh_session_installed(session, conf.get("storage_dir"), replace=False)
                drawer_allowed = False
                if setup is not None:
                    has_local = _model_installed_in_storage(setup.storage_dir, name)
                    fits_gpu = model_fits_vram(name, total_mib=setup.gpu.get("total"))
                    if fits_gpu and has_local:
                        drawer_allowed = True
                    elif (session.model == "custom" or want_upgrade_v2) and fits_gpu and (want_dl or want_upgrade_v2):
                        drawer_allowed = True
                if (name != session.model and name not in session.installed
                        and not ((want_dl or want_upgrade_v2) and name in session.available)
                        and not drawer_allowed):
                    return self._error(409, "that model is not downloaded on this computer", "conflict", close=True)
            if not control.take(self.headers.get(ControlRequest.HEADER), "switch" if switch else "shutdown",
                                name, want_dl or want_upgrade_v2, want_loop, upgrade_v2=want_upgrade_v2):
                return self._error(403, "forbidden: token", "forbidden", close=True)
            session.leave("switching" if switch else "stopping")       # /webchat/status says so from now on
            answer = {"status": "switching", "model": name} if switch else {"status": "stopping"}
            if switch and want_loop is not None:
                answer["loop"] = want_loop
            if switch and want_upgrade_v2:
                answer["upgrade_v2"] = True
            try:
                self._send(202, "application/json; charset=utf-8", json.dumps(answer).encode("utf-8"), close=True)
                self.wfile.flush()
            finally:
                control.event.set()                     # also when the page went away before it read the answer

    return Handler


def get_json(port, path, headers=None, timeout=5):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", path, headers=headers or {})
        r = conn.getresponse()
        data = r.read()
        try:
            return r.status, json.loads(data or b"{}"), r
        except ValueError:
            return r.status, {}, r
    finally:
        conn.close()


def wait_ready(port, proc, seconds=900):
    t0 = time.time()
    while time.time() - t0 < seconds:
        if proc.poll() is not None:
            return False
        try:
            code, body, _ = get_json(port, "/health")
            if code == 200 and body.get("status") == "ok":
                return True
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(1.0)
    return False


def web_selftest(web_port):
    """Checks the browser chat once, through the same address the browser uses.  Prints one line per check."""
    results = []

    def line(name, good, extra=""):
        results.append(bool(good))
        print("  %-46s %s%s" % (name, "PASS" if good else "FAIL", ("   " + extra) if extra else ""), flush=True)

    def raw(method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", web_port, timeout=600)
        try:
            h = dict(headers or {})
            if body is not None:
                h.setdefault("Content-Type", "application/json")
            conn.request(method, path, body=body, headers=h)
            r = conn.getresponse()
            return r.status, r.getheader("Content-Type") or "", r.getheader("Content-Security-Policy") or "", r.read()
        finally:
            conn.close()

    print("\nbrowser chat self-test (http://127.0.0.1:%d/)" % web_port, flush=True)
    try:
        code, ctype, csp, data = raw("GET", "/")
        line("the page is served", code == 200 and ctype.startswith("text/html") and b"YASAKANI" in data and "default-src 'none'" in csp,
             "%d bytes" % len(data))
        code, ctype, _, data = raw("GET", "/webchat/config")
        conf = json.loads(data) if code == 200 else {}
        line("the settings of the page", code == 200 and conf.get("version") == QS_VERSION)
        line("the address for other programs",
             re.fullmatch(r"http://127\.0\.0\.1:\d{1,5}/v1", str(conf.get("api_base"))) is not None
             and isinstance(conf.get("model_id"), str) and isinstance(conf.get("gpu"), dict)
             and isinstance(conf.get("models_installed"), list) and "control_token" in conf, str(conf.get("api_base")))
        code, ctype, _, data = raw("GET", "/health")
        h = json.loads(data) if code == 200 else {}
        line("the model is ready", h.get("status") == "ok", "context %s tokens" % h.get("max_context_tokens"))
        code, _, _, data = raw("GET", "/webchat/status")
        s = json.loads(data) if code == 200 else {}
        line("the page is told so", s.get("state") == "ready", "%s after %s s" % (s.get("state"), s.get("elapsed")))
        code, _, _, _ = raw("GET", "/health", headers={"Origin": "http://example.com"})
        line("a page of another site is refused", code == 403, "HTTP %d" % code)
        code, _, _, _ = raw("GET", "/health", headers={"Host": "example.com"})
        line("another host name is refused", code == 403, "HTTP %d" % code)
        code, _, _, _ = raw("POST", "/v1/chat/completions", body=b"{}", headers={"Sec-Fetch-Site": "cross-site"})
        line("a cross-site request is refused", code == 403, "HTTP %d" % code)
        # the two control paths, without anything that could stop this server: no token, and a request of another site
        code, _, _, _ = raw("POST", "/webchat/shutdown", body=b"", headers={"Origin": "http://127.0.0.1:%d" % web_port})
        line("quitting needs the token of the page", code in (403, 404), "HTTP %d" % code)
        code, _, _, _ = raw("POST", "/webchat/switch_model", body=b'{"model": "speed"}',
                            headers={"Origin": "http://example.com", ControlRequest.HEADER: "0" * 64})
        line("a model switch from another site is refused", code == 403, "HTTP %d" % code)
        code, _, _, _ = raw("GET", "/yasakani_env.cmd")
        line("other files are not served", code == 404, "HTTP %d" % code)
        body = json.dumps({"messages": [{"role": "user", "content": "Write the numbers from 1 to 120, separated by spaces."}],
                           "stream": True, "stream_options": {"include_usage": True}, "temperature": 0, "max_tokens": 480,
                           "chat_template_kwargs": {"enable_thinking": False}}).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", web_port, timeout=600)
        try:
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            n, text, usage, t_first, t_last, buf = 0, [], None, 0.0, 0.0, b""
            while True:
                chunk = r.read1(65536)
                if not chunk:
                    break
                buf += chunk
                while b"\n\n" in buf:
                    ev, buf = buf.split(b"\n\n", 1)
                    if not ev.startswith(b"data:"):
                        continue
                    d = ev[5:].strip()
                    if d == b"[DONE]":
                        continue
                    o = json.loads(d)
                    if o.get("usage"):
                        usage = o["usage"]
                    for c in o.get("choices") or []:
                        piece = (c.get("delta") or {}).get("content")
                        if piece:
                            n += 1
                            text.append(piece)
                            t_last = time.perf_counter()
                            t_first = t_first or t_last
            secs = t_last - t_first
            got = usage["completion_tokens"] if usage else n
            rate = (got - 1) / secs if got > 16 and secs > 0.1 else 0.0
            answer = "".join(text)
            line("an answer arrives as a stream", r.status == 200 and n > 16 and " 20 " in answer,
                 "%d tokens, %.0f tokens/s" % (got, rate))
        finally:
            conn.close()
    except Exception as ex:  # noqa: BLE001 - any failure is a failed self-test
        line("self-test ran to the end", False, "%s: %s" % (type(ex).__name__, ex))
    good = all(results)
    print("browser chat self-test: %s" % ("PASS" if good else "FAIL"), flush=True)
    return good


def wait_for_stop(proc, update, poll=0.2, control=None, session=None):
    """Waits until Enter is pressed in this window (-> "enter"), the server ends ("ended"), the page asked for the update
    ("update"), or the page's quit button or model switch was accepted (``control``: "shutdown" or "switch").  Enter is read
    with msvcrt on Windows (or select on Linux), not input(): a thread left waiting in input() would take the first line typed
    into the next quickstart.py.  Nothing in this loop waits for the engine: ``session`` asks it in a thread of its own and tells
    the page whether the model is loading, ready or failed, so Enter is seen within ``poll`` seconds also while the model loads."""
    try:
        import msvcrt
    except ImportError:
        msvcrt = None
    sel = None
    if msvcrt is None:
        try:
            import select as _select
            sel = _select
        except ImportError:
            sel = None
    tty = sys.stdin is not None and sys.stdin.isatty()
    if session is not None:
        session.watch()
    while True:
        if update is not None and update.event.is_set():
            return "update"
        if control is not None and control.event.is_set():
            return control.action
        if proc is not None and proc.poll() is not None:
            return "ended"
        if tty and msvcrt is not None:
            while msvcrt.kbhit():
                if msvcrt.getwch() in ("\r", "\n"):
                    return "enter"
        elif tty and sel is not None:
            try:
                r, _, _ = sel.select([sys.stdin], [], [], 0)
                if r:
                    ch = sys.stdin.readline()
                    if ch:
                        return "enter"
            except (OSError, ValueError):
                pass
        time.sleep(poll)


def remove_tree(path, seconds=60.0, say=None, sleep=time.sleep, clock=time.monotonic):
    """Removes the folder ``path``.  -> True when it is gone, False when a file in it stayed in use for ``seconds``.
    Right after an update the server of the version before can still be ending (the launcher ended the process it started, and
    the real interpreter and its GPU memory go a moment later).  Until then Windows refuses to delete the engine library, so the
    removal is tried again twice a second.  ``say`` is called once, before the first wait."""
    end, told = clock() + seconds, False
    while True:
        try:
            shutil.rmtree(path)
            return True
        except FileNotFoundError:
            return True
        except OSError:
            if clock() >= end:
                return False
            if not told and say is not None:
                say()
            told = True
            sleep(0.5)


def wait_released(path, seconds=15.0, sleep=time.sleep, clock=time.monotonic):
    """-> True when no process has the file ``path`` loaded any more (it can be opened for writing), False after ``seconds``.
    A missing file and a file that is write-protected anyway count as free."""
    end = clock() + seconds
    while True:
        try:
            if not os.access(path, os.W_OK):
                return True
            with open(path, "r+b"):
                return True
        except FileNotFoundError:
            return True
        except OSError:
            if clock() >= end:
                return False
            sleep(0.2)


def stop_process(proc, seconds=30, lib=None):
    """Stops `yasakani serve`: terminate, wait up to ``seconds``, then kill.  (python.exe of the private environment starts the real
    interpreter as its child inside a job object that ends with it, so ending the one we started leaves nothing behind.)
    The real interpreter can take a moment longer to go, and until then Windows keeps the engine library ``lib`` (and sibling
    Inkling-2 / Qwen4 DLLs in the same folder) locked.  With ``lib`` given this waits (see wait_released) until they are free, so
    that whatever comes next - an update, a rollback, also a launcher of a version before this one - can replace the engine folder."""
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
    if lib:
        raw = [lib] if isinstance(lib, (str, os.PathLike)) else list(lib)
        siblings = (("yskn.dll", "yskn_inkling2.dll", "yskn_qwen4.dll") if is_windows()
                    else ("libyskn.so", "libyskn_inkling2.so", "libyskn_qwen4.so"))
        seen, to_wait = set(), []
        for item in raw:
            if not item:
                continue
            p = os.fspath(item)
            k = os.path.normcase(os.path.abspath(p))
            if k not in seen:
                seen.add(k)
                to_wait.append(p)
            parent = os.path.dirname(os.path.abspath(p))
            if os.path.isdir(parent):
                for sib in siblings:
                    sp = os.path.join(parent, sib)
                    if os.path.isfile(sp):
                        sk = os.path.normcase(os.path.abspath(sp))
                        if sk not in seen:
                            seen.add(sk)
                            to_wait.append(sp)
        for p in to_wait:
            wait_released(p)


def wait_gpu_free(read_used, before, seconds=GPU_SETTLE_SECONDS, margin=GPU_SETTLE_MIB, sleep=time.sleep, clock=time.monotonic):
    """After `yasakani serve` was stopped for a model switch: waits until the GPU memory in use is back near ``before`` (the MiB
    in use before that server loaded its model), at most ``seconds``.  The next server chooses its context from the memory that is
    free when it starts, and the driver can take a moment to give the memory of the stopped one back.  -> True when the memory is
    back; False when the time is over or the memory cannot be read (the caller goes on either way)."""
    if before is None:
        return False
    end = clock() + seconds
    while True:
        used = read_used()
        if used is None:
            return False
        if used <= before + margin:
            return True
        if clock() >= end:
            return False
        sleep(0.5)


def open_page_server(make_handler, port, seconds=0.0, sleep=time.sleep, clock=time.monotonic):
    """A LocalServer on exactly ``port`` (``make_handler(port)`` gives its handler); None when the port cannot be had.  With
    ``seconds`` it tries again for that long: after a model switch the server of the model before has just closed on this port."""
    end = clock() + seconds
    while True:
        try:
            return LocalServer(("127.0.0.1", port), make_handler(port))
        except OSError:
            if clock() >= end:
                return None
            sleep(0.2)


def close_page_server(httpd):
    """Closes a LocalServer that serves in a thread, and the connections it accepted."""
    httpd.shutdown()
    httpd.server_close()
    httpd.close_connections()


def read_page():
    """chat.html next to this file.  -> (its bytes, its path); the bytes are None when the file is not there."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat.html")
    if not os.path.isfile(path):
        return None, path
    with open(path, "rb") as f:
        return f.read(), path


def page_settings(ui, name):
    """The part of /webchat/config that does not change while the page is open."""
    return {"lang": ui.lang, "model": name, "version": QS_VERSION, "repo": REPO_URL, "support": SUPPORT_URL}


def open_check_server(ui, port, model, installed=(), gpu=None, phase="checking", available=(),
                      cancel_event=None, setup=None, is_qwen4=False):
    """A model switch to a model that is being downloaded or never passed the checks runs those steps first.  No `yasakani serve`
    runs during that time, and a page that waits at its address could not know why nothing answers.  This minimal server takes the
    page's port for that time: GET /webchat/status answers state "switching" with "phase" ("downloading" or "checking"), the seconds
    since that step began and the new model's name.  It has no engine behind it (the paths that are passed on answer 503).
    When ``cancel_event`` is omitted, control_token is null and control paths do not exist; when ``cancel_event`` is given,
    POST /webchat/setup/switch_cancel is enabled to cancel the in-flight switch cleanly."""
    page = read_page()[0]
    if page is None or not port:
        return None
    eff_q4 = bool(is_qwen4 or is_qwen4_model_key(model))
    session = WebSession(model, installed=installed, available=available, switch_stage=phase, is_qwen4=eff_q4)
    session.leave("switching")
    session.phase = phase
    ctrl = ControlRequest() if cancel_event is not None else None
    cb = cancel_event.set if cancel_event is not None else None
    conf_p = page_settings(ui, model)
    conf_p["is_qwen4"] = eff_q4
    httpd = open_page_server(
        lambda p: make_web_handler(page, conf_p, None, p, None, ctrl, session, gpu,
                                   setup=setup, switch_cancel_cb=cb),
        port, REOPEN_SECONDS,
    )
    if httpd is not None:
        httpd._web_session = session
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def stay_for_the_page(session, since, clock=time.monotonic, sleep=time.sleep):
    """After Enter in the console, or after `yasakani serve` ended by itself: the page's server goes on answering /webchat/status
    ("stopping" or "failed") until END_GRACE seconds after ``since``, so that an open page can show the end instead of 'cannot be
    reached'.  After a server that ended by itself it first waits until a page has asked, at most FAIL_GRACE seconds.
    `yasakani serve` is stopped before this is called, so nothing is left behind when Ctrl+C ends the wait."""
    try:
        if session.state() == "failed":
            session.told_failed.wait(FAIL_GRACE)
        rest = END_GRACE - (clock() - since)
        if rest > 0:
            sleep(rest)
    except KeyboardInterrupt:
        pass


def run_setup_wizard(ui, a, setup, gpu=None):
    """Zero-terminal browser setup wizard: serves chat.html on localhost, opens #setup, and waits until setup completes or stops."""
    page, page_path = read_page()
    if page is None:
        ui.say("web_nopage", p=page_path)
        return 7, None, 1, None
    wanted = getattr(a, "web_port", None) or WEB_PORT
    wport = pick_port(wanted)
    control = ControlRequest()
    session = WebSession(None, None, None, setup_mode=True)
    conf = page_settings(ui, "custom")
    handler = make_web_handler(page, conf, None, wport, None, control, session, gpu, None, setup=setup)
    httpd = LocalServer(("127.0.0.1", wport), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:%d/#setup" % wport
    ui.say("setup_open", u=url)
    if not getattr(a, "no_browser", False):
        open_browser(url)
    flush_keys()
    try:
        try:
            import msvcrt
        except ImportError:
            msvcrt = None
        sel = None
        if msvcrt is None:
            try:
                import select as _select
                sel = _select
            except ImportError:
                sel = None
        tty = sys.stdin is not None and sys.stdin.isatty()
        while True:
            if setup.done_event.is_set():
                ui.say("setup_done", m=ui.t("m_" + (setup.selected_model or "quality")))
                return 0, setup.selected_model, setup.selected_loop, wport
            if control.event.is_set() and control.action == "shutdown":
                setup.cancel()
                ui.say("web_quit")
                return QUIT_RC, None, 1, wport
            if tty and msvcrt is not None:
                while msvcrt.kbhit():
                    if msvcrt.getwch() in ("\r", "\n"):
                        setup.cancel()
                        return QUIT_RC, None, 1, wport
            elif tty and sel is not None:
                try:
                    r, _, _ = sel.select([sys.stdin], [], [], 0)
                    if r and sys.stdin.readline():
                        setup.cancel()
                        return QUIT_RC, None, 1, wport
                except (OSError, ValueError):
                    pass
            time.sleep(0.2)
    except KeyboardInterrupt:
        setup.cancel()
        return QUIT_RC, None, 1, wport
    finally:
        control.close()
        close_page_server(httpd)


def build_serve_command_and_env(vpy, env, mdir, dll, model, eport, home=None, qs_dir=None,
                                loop_passes=1, loop_adapter=None, gpu=None, planner=None):
    """Build ``(serve_cmd, serve_env, eff_loop, q4_info, is_q4, ctx_plan)`` for ``yasakani serve``.

    For Qwen4 models with ``loop_passes > 1``, recalculates safe max context via ``plan_qwen4_safe_context``
    and exports ``YSKN_LOOP_ADAPTER``, ``YSKN_LOOP_PASSES`` and ``YSKN_LOOP_OMEGA="0.0"``.
    When ``loop_passes == 1``, clears ``YSKN_LOOP_*`` cleanly to return to standard 40L / 64L mode.
    """
    q4_info = inspect_qwen4_folder(mdir) if mdir else None
    is_q4 = bool(q4_info is not None or is_qwen4_model_key(model))
    eff_dll = resolve_command_dll(mdir, dll, home=home, qs_dir=qs_dir, environ=env)
    serve_cmd = [vpy, "-m", "yasakani", "serve", "--model-dir", mdir]
    if eff_dll:
        serve_cmd += ["--dll", eff_dll]
    serve_cmd += ["--port", str(eport)]
    if q4_info is not None:
        serve_cmd += qwen4_ple_cli_args(mdir, environ=env)
    loop_ok = is_loop_supported_model(model, is_qwen4=is_q4, mdir=mdir)
    eff_loop = int(loop_passes or 1) if (loop_ok and loop_adapter) else 1
    ctx_plan = None
    safe_ctx = None
    if is_q4 and eff_loop > 1:
        ctx_plan = plan_qwen4_safe_context(model, gpu=gpu, mdir=mdir, loop_passes=eff_loop, planner=planner)
        if ctx_plan and ctx_plan.get("max_ctx", 0) >= QWEN4_MIN_CONTEXT:
            safe_ctx = int(ctx_plan["max_ctx"])
            serve_cmd += ["--max-ctx", str(safe_ctx)]
    serve_env = apply_loop_env(
        env, model, eff_loop, loop_adapter=loop_adapter, is_qwen4=is_q4, mdir=mdir, max_ctx=safe_ctx,
    )
    if eff_loop > 1:
        abs_lp = os.path.abspath(str(loop_adapter))
        serve_cmd += ["--loop", str(eff_loop), "--loop-adapter", abs_lp]
        if is_q4:
            serve_cmd += ["--loop-omega", serve_env["YSKN_LOOP_OMEGA"]]
    return serve_cmd, serve_env, eff_loop, q4_info, is_q4, ctx_plan


def run_web(ui, a, vpy, env, mdir, dll, model, update_rel=None, gpu=None, installed=(), reopen=None, check_now=None, available=(),
            loop_passes=1, loop_adapter=None, loop_installed=False, setup=None):
    """The page in the browser.  Starts `yasakani serve`, opens the page at once (it shows the loading and goes on when the model
    is ready), then waits for Enter, a button of the page or the end of the server.  -> 0, 7 (the server did not start, or it
    ended by itself with an error), 8 (--web-test failed), UPDATE_RC, QUIT_RC, or SWITCH_RC with the model's name in a.web_switch.
    ``gpu`` is a GpuWatch and ``installed`` the models the page can switch between.  ``reopen`` is the port of a page that waits
    after a model switch: the page's server comes back on that port and no browser window is opened.  On every way out
    `yasakani serve` is stopped and the page's server is closed; the tokens of the page's buttons end with the wait (if the update
    button and a control request were both taken within one look of the wait, the update counts).  ``check_now`` (a function of a
    result dict -> the newer release or None: update_check with force=True) is the page's "check for updates"; the release that
    the page's update button stands for, known at the start or found by it, is left in a.web_update."""
    a.web_update = None
    page, page_path = read_page()
    if page is None:
        ui.say("web_nopage", p=page_path)
        return 7
    wanted = reopen or getattr(a, "web_port", None) or WEB_PORT
    eport = pick_port(ENGINE_PORT, avoid=(wanted,))
    control = None if a.web_test else ControlRequest()  # --web-test only looks: no quit button, no model switch
    update = UpdateRequest(update_rel) if update_rel or (check_now and control) else None
    checknow = UpdateCheckNow(check_now, update) if check_now and control else None
    gpu_live = gpu.get(fresh=True) if gpu is not None else None
    before = gpu_live["used_mib"] if isinstance(gpu_live, dict) else None     # the GPU memory in use before this model is loaded
    if setup is not None and before is not None:
        setup.baseline_used_mib = before
    ui.say("web_boot")
    qs_dir = os.path.dirname(os.path.abspath(__file__))
    dsh_home = os.path.abspath(a.home) if getattr(a, "home", None) else qs_dir
    plan_gpu_snap = dict(gpu_live) if isinstance(gpu_live, dict) else None
    if plan_gpu_snap is not None and before is not None:
        plan_gpu_snap["used"] = before
        plan_gpu_snap["used_mib"] = before
    eff_dll = resolve_command_dll(mdir, dll, home=dsh_home, qs_dir=qs_dir, environ=env)
    serve_cmd, serve_env, eff_loop, q4_info, is_q4, _ctx_plan = build_serve_command_and_env(
        vpy, env, mdir, dll, model, eport, home=dsh_home, qs_dir=qs_dir,
        loop_passes=loop_passes, loop_adapter=loop_adapter, gpu=plan_gpu_snap,
    )
    proc = subprocess.Popen(serve_cmd, env=serve_env)
    name = "custom" if a.model_dir else model
    q4_mid = q4_info["model_id"] if (q4_info is not None and MODEL_ID_OK.fullmatch(q4_info["model_id"])) else None
    q38_env_vis = (
        not is_q4
        and model not in ("inkling2", "gemma4")
        and all((serve_env.get(k) or "").strip() for k in ("YASAKANI_MMPROJ", "YASAKANI_LLAMA_DIR", "YASAKANI_VISION_MODEL"))
    )
    vis_on = bool(
        (q4_info is not None and q4_info.get("vision"))
        or (model == "inkling2" and ink2_has_image(mdir))
        or q38_env_vis
    )
    session = WebSession(name, proc, eport, () if a.model_dir else installed,
                         on_ready=lambda seconds: ui.say("web_loaded", s="%.0f" % seconds),
                         available=() if a.model_dir else available,
                         loop_passes=eff_loop, loop_installed=bool(loop_installed),
                         model_id=q4_mid, baseline_used_mib=before,
                         vision_enabled=vis_on, is_qwen4=is_q4)
    conf = page_settings(ui, name)
    conf["is_qwen4"] = is_q4
    conf["vision_enabled"] = vis_on
    if setup is not None:
        conf["storage_dir"] = setup.storage_dir
    if q4_info is not None:
        conf["qwen4"] = q4_info
        if q4_mid:
            conf["model_id"] = q4_mid
        ram_now = detect_host_ram()
        if ram_now:
            conf["ram"] = ram_now
    dsh_mgr = None if a.web_test else DshManager(
        dsh_home, qs_dir, eport, name, mdir, session=session,
        harness_zip=getattr(a, "harness_zip", None), avoid_ports=(eport, wanted),
    )

    def handler(port):
        return make_web_handler(page, conf, eport, port, update, control, session, gpu, checknow, setup=setup, dsh=dsh_mgr)

    httpd, why = None, None
    try:
        if reopen:
            httpd = open_page_server(handler, reopen, REOPEN_SECONDS)
            if httpd is None:
                ui.say("web_moved")
        if httpd is None:
            wport = pick_port(wanted, avoid=(eport,))
            httpd = LocalServer(("127.0.0.1", wport), handler(wport))
        wport = httpd.server_address[1]
        a.web_port_used = wport
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        url = "http://127.0.0.1:%d/" % wport
        if a.web_test:
            if not wait_ready(eport, proc):
                ui.say("web_fail")
                return 7
            session.probe()                             # /webchat/status says "ready" for the self-test
            return 0 if web_selftest(wport) else 8
        kept = wport == reopen                          # the page that asked for the switch is open at this address
        ui.say("web_again" if kept else "web_ready_manual" if a.no_browser else "web_ready", u=url)
        if not kept and not a.no_browser:
            open_browser(url)
        flush_keys()                                    # a key typed during the steps before must not end the page at once
        try:
            why = wait_for_stop(proc, update, control=control, session=session)
        except KeyboardInterrupt:
            why = "enter"
        # Whatever ended the wait: the page's buttons are not taken any more.  A button that was taken in the same moment (its
        # token is used and the page has its 202) counts.
        # (an update button that was never armed has no token either: not pressed)
        pressed = update is not None and not update.close() and update.rel is not None
        asked = not control.close()
        if pressed:
            why = "update"
        elif asked and control.action and why in ("enter", "ended"):
            why = control.action
        if why == "update":
            ui.say("upd_web")
            return UPDATE_RC
        if why == "shutdown":
            ui.say("web_quit")
            return QUIT_RC
        if why == "switch":
            a.web_switch = control.model
            a.web_switch_dl = control.download
            a.web_switch_loop = control.loop_passes
            a.web_switch_upgrade_v2 = bool(getattr(control, "upgrade_v2", False))
            if control.model == name and control.loop_passes is not None and not a.web_switch_upgrade_v2:
                ui.say("web_loop_switch", t=control.loop_passes)
            else:
                ui.say("web_dl_switch" if control.download else "web_switch", m=ui.t("m_" + control.model))
            return SWITCH_RC
        if why == "ended" and not session.ready:        # it never loaded the model: the failure of `yasakani serve` is above
            ui.say("web_fail")
            return 7
        if why == "ended" and proc.poll():              # it ended by itself with an error after it had been ready.  Not 0, so
            ui.say("web_died")                          # that START.cmd keeps the window with the server's messages open
            return 7
        return 0
    finally:
        # `yasakani serve` is stopped first, so nothing is left behind whatever happens after that.  The page's server is closed
        # last, so that the page hears what happens ("stopping", "switching", "failed").
        if control is not None:
            control.close()
        if update is not None:
            update.close()
        if checknow is not None:
            checknow.close()
        if update is not None and update.rel is not None:
            a.web_update = update.rel
        t_end = time.monotonic()
        if dsh_mgr is not None:
            dsh_mgr.stop()
        if proc.poll() is None:
            session.leave("stopping")
            stop_process(proc, lib=[p for p in (eff_dll, dll) if p])
            if why == "switch":
                wait_gpu_free(lambda: gpu.get(fresh=True)["used_mib"] if gpu is not None else None, before)
        try:
            if why != "switch":
                ui.say("web_end")
            if httpd is not None and why in ("enter", "ended"):
                stay_for_the_page(session, t_end)       # an open page gets the time to ask and to show the end
        finally:
            if httpd is not None:
                close_page_server(httpd)

