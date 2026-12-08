class UpdateError(Exception):
    pass


class UpdateSource:
    """Where updates come from: GitHub's API for the latest release and this repository's download URLs.  ``dev_base`` (development
    only, --update-dev-base) points both at a server on this computer, e.g. http://127.0.0.1:8900, for testing an update end to end."""

    def __init__(self, dev_base=None):
        self.dev = bool(dev_base)
        if dev_base:
            m = re.fullmatch(r"http://(127\.0\.0\.1|localhost|\[::1\]):(\d{1,5})/?", dev_base)
            if not m:
                raise UpdateError("--update-dev-base must be http://127.0.0.1:<port> (a server on this computer)")
            base = "http://%s:%s/" % (m.group(1), m.group(2))
            self.api = base + "repos/yasakani-dev/yasakani/releases/latest"
            self.download = base + "yasakani-dev/yasakani/releases/download/"
            self.base = base.rstrip("/")
        else:
            self.api, self.download, self.base = UPDATE_API, UPDATE_DOWNLOAD, None


def parse_version(s):
    """(0, 1, 10) from "0.1.10" or "v0.1.10"; None for anything else (pre-release tags such as v0.1.7-test1 included)."""
    m = re.fullmatch(r"v?(\d{1,4})\.(\d{1,4})\.(\d{1,4})", str(s or "").strip())
    return tuple(int(x) for x in m.groups()) if m else None


def is_newer(new, old):
    a, b = parse_version(new), parse_version(old)
    return a is not None and b is not None and a > b


class _Redirects(urllib.request.HTTPRedirectHandler):
    """Release downloads redirect to GitHub's file host; follow https redirects only (http only to this computer in development)."""

    def __init__(self, dev):
        self.dev = dev

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not (newurl.startswith("https://") or (self.dev and re.match(r"http://(127\.0\.0\.1|localhost|\[::1\]):\d+/", newurl))):
            raise UpdateError("refused a redirect to " + newurl.split("?", 1)[0])
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_bytes(url, limit, timeout, dev=False):
    """GET ``url`` with a generic User-Agent and nothing else about this computer; at most ``limit`` bytes."""
    req = urllib.request.Request(url, headers={"User-Agent": UPDATE_UA, "Accept": "application/vnd.github+json, */*"})
    opener = urllib.request.build_opener(_Redirects(dev))
    with opener.open(req, timeout=timeout) as r:
        data = r.read(limit + 1)
    if len(data) > limit:
        raise UpdateError("the answer is larger than %d bytes" % limit)
    return data


def fetch_latest(src, timeout=5):
    """The latest release: {"version", "tag", "page", "assets"}; raises on any problem.  Drafts and pre-releases are refused."""
    try:
        j = json.loads(fetch_bytes(src.api, MAX_API, timeout, src.dev).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise UpdateError("the answer of the release API is not JSON")
    if not isinstance(j, dict):
        raise UpdateError("the answer of the release API is not a release")
    tag = j.get("tag_name")
    if j.get("draft") or j.get("prerelease"):
        raise UpdateError("the latest release is a pre-release")
    v = parse_version(tag)
    if not (isinstance(tag, str) and tag.startswith("v") and v):
        raise UpdateError("the latest release has an unexpected tag")
    assets = {}
    for x in j.get("assets") or []:
        if isinstance(x, dict) and isinstance(x.get("name"), str) and isinstance(x.get("browser_download_url"), str):
            assets[x["name"]] = x["browser_download_url"]
    version = "%d.%d.%d" % v
    return {"version": version, "tag": tag, "page": REPO_URL + "/releases/tag/" + tag, "assets": assets}


def release_url(src, rel, name):
    """The download URL of ``name`` in that release.  Only URLs under this repository's download path of that tag are used."""
    base = src.download + rel["tag"] + "/"
    url = (rel.get("assets") or {}).get(name) or base + name
    if url != base + name:
        raise UpdateError("refused a download URL outside %s: %s" % (base, url))
    return url


def parse_sums(text):
    out = {}
    for line in text.splitlines():
        m = re.fullmatch(r"([0-9a-fA-F]{64}) [ *](\S+)", line.strip())
        if m:
            out[m.group(2)] = m.group(1).lower()
    return out


def check_start_zip(data, version):
    """The members of a quickstart zip -> {name: bytes}.  Refused: anything but plain files at the top whose names are START_FILES
    (no folders, no paths), duplicates, encrypted or too large members, a zip without quickstart.py and START.cmd, or a quickstart.py
    of another version."""
    if len(data) > MAX_START_ZIP:
        raise UpdateError("the zip is too large")
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise UpdateError("not a zip file")
    out = {}
    with z:
        infos = z.infolist()
        if len(infos) > len(START_FILES):
            raise UpdateError("the zip has too many members")
        for m in infos:
            if m.filename not in START_FILES or m.filename in out:
                raise UpdateError("unexpected member in the zip: %r" % m.filename)
            if m.is_dir() or m.flag_bits & 0x1 or m.file_size > MAX_START_FILE:
                raise UpdateError("member not allowed: %r" % m.filename)
            with z.open(m) as f:
                b = f.read(MAX_START_FILE + 1)
            if len(b) > MAX_START_FILE or len(b) != m.file_size:
                raise UpdateError("member not allowed: %r" % m.filename)
            out[m.filename] = b
    for need in ("quickstart.py", "START.cmd"):
        if need not in out:
            raise UpdateError("the zip has no " + need)
    if ('QS_VERSION = "%s"' % version).encode("ascii") not in out["quickstart.py"]:
        raise UpdateError("quickstart.py in the zip is not version " + version)
    return out


def download_update(ui, src, rel):
    """Downloads and checks the start files of ``rel`` -> {name: bytes}.  Nothing on disk changes."""
    zname = "yasakani-quickstart-%s.zip" % rel["version"]
    zurl, surl = release_url(src, rel, zname), release_url(src, rel, "SHA256SUMS.txt")
    ui.say("upd_get", u=surl)
    sums = parse_sums(fetch_bytes(surl, MAX_SUMS, 30, src.dev).decode("ascii", "replace"))
    if zname not in sums:
        raise UpdateError("SHA256SUMS.txt of %s does not list %s" % (rel["tag"], zname))
    ui.say("upd_get", u=zurl)
    data = fetch_bytes(zurl, MAX_START_ZIP, 60, src.dev)
    got = hashlib.sha256(data).hexdigest()
    if got != sums[zname]:
        raise UpdateError("the SHA-256 of %s differs from SHA256SUMS.txt (expected %s, got %s)" % (zname, sums[zname], got))
    ui.say("upd_sha_ok")
    return check_start_zip(data, rel["version"])


def _write_files(folder, files):
    """Writes every file as <name>.new first, then renames them over the old ones.  START.cmd may be the batch file that is running:
    START.cmd runs this script from inside one ( ... ) block, which cmd.exe has read completely before it runs it, so a new START.cmd
    does not change what the running one does after this script ends."""
    for n, b in files.items():
        with open(os.path.join(folder, n + ".new"), "wb") as f:
            f.write(b)
    for n in files:
        os.replace(os.path.join(folder, n + ".new"), os.path.join(folder, n))


def install_start_files(folder, files, old_version=None, before_replace=None):
    """Copies the current start files to backup/<old_version>/ and puts ``files`` in their place.  -> the backup folder.  If a file
    cannot be replaced, the files of the backup are put back.  ``before_replace`` is called once the backup is complete and before
    the first file is replaced (apply_update saves the pointer to the backup there, so --action rollback works after an
    interrupted update)."""
    old_version = old_version or QS_VERSION
    if not parse_version(old_version):
        raise UpdateError("bad version " + old_version)
    bdir = os.path.join(folder, "backup", old_version)
    tmp = bdir + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    kept = []
    for n in START_FILES:
        p = os.path.join(folder, n)
        if os.path.isfile(p):
            shutil.copy2(p, os.path.join(tmp, n))
            kept.append(n)
    with open(os.path.join(tmp, "backup.json"), "w", encoding="utf-8") as f:
        json.dump({"version": old_version, "files": kept, "made": int(time.time())}, f, indent=1)
    if os.path.isdir(bdir):
        shutil.rmtree(bdir)
    os.replace(tmp, bdir)
    if before_replace is not None:
        before_replace(bdir)
    try:
        _write_files(folder, files)
    except OSError as e:
        restore = {}
        for n in kept:
            with open(os.path.join(bdir, n), "rb") as f:
                restore[n] = f.read()
        _write_files(folder, restore)
        e.restored = True                               # the old start files are back in place
        raise
    return bdir


def read_backup(folder, version):
    """The files of backup/<version>/ -> {name: bytes}; raises when there is no usable backup."""
    if not parse_version(version):
        raise UpdateError("bad version")
    bdir = os.path.join(folder, "backup", version)
    try:
        with open(os.path.join(bdir, "backup.json"), encoding="utf-8") as f:
            man = json.load(f)
    except (OSError, ValueError):
        raise UpdateError("no backup of " + version)
    out = {}
    for n in man.get("files") or []:
        if n not in START_FILES:
            raise UpdateError("unexpected file in the backup: %r" % n)
        p = os.path.join(bdir, n)
        if os.path.getsize(p) > MAX_START_FILE:
            raise UpdateError("file too large in the backup: %r" % n)
        with open(p, "rb") as f:
            out[n] = f.read()
    if "quickstart.py" not in out or "START.cmd" not in out:
        raise UpdateError("the backup of %s is not complete" % version)
    return out


def check_disabled(a, st, environ=None):
    env = os.environ if environ is None else environ
    return bool(getattr(a, "no_update_check", False)) or env.get("YASAKANI_NO_UPDATE_CHECK", "") not in ("", "0") \
        or st.get("update_check") is False


def update_check(ui, st, save, src, force=False, now=None, disabled=False, result=None):
    """The check of the menu (at most once an hour) or, with ``force``, of the menu item, --action update and the page's "check for
    updates".  -> the newer release or None.  Never raises: a failed check prints one line and goes on.  ``result`` (a dict), when
    given, gets "state" ("newer", "latest", "skipped" or "failed") and for a failure "message", for a check that asked.
    A state value "update_checked" that is not a number (a damaged state file) counts as never checked.  A clock set back
    (now earlier than the last check) asks once and stores the new time, so the hour counts from then on."""
    result = {} if result is None else result
    now = time.time() if now is None else now
    if disabled and not force:
        return None
    last = st.get("update_checked")
    if isinstance(last, bool) or not isinstance(last, (int, float)) or last != last:
        last = 0                                        # missing or damaged (text, list, NaN, ...): never checked
    if not force and 0 <= now - last < CHECK_EVERY:
        c = st.get("update_latest")
        if isinstance(c, dict) and is_newer(c.get("version"), QS_VERSION) and c.get("version") != st.get("update_skip") \
                and parse_version(c.get("tag")):
            return {"version": c["version"], "tag": c["tag"], "page": REPO_URL + "/releases/tag/" + c["tag"], "assets": {}}
        return None
    print(ui.t("upd_line"), flush=True)
    st["update_checked"] = now
    try:
        rel = fetch_latest(src)
    except Exception as e:  # noqa: BLE001 - offline, timeout, refused, rate limit, ...: never stop the launcher for it
        if hasattr(e, "close"):
            e.close()                                   # an HTTPError holds the answer
        save()
        result.update(state="failed", message=str(e) if isinstance(e, UpdateError) else type(e).__name__)
        ui.say("upd_fail", e=result["message"])
        return None
    st["update_latest"] = {"version": rel["version"], "tag": rel["tag"]}
    save()
    if not is_newer(rel["version"], QS_VERSION) or (not force and rel["version"] == st.get("update_skip")):
        result["state"] = "latest" if not is_newer(rel["version"], QS_VERSION) else "skipped"
        if force or not is_newer(rel["version"], QS_VERSION):
            ui.say("upd_latest", v=QS_VERSION)
        return None
    result["state"] = "newer"
    return rel


def run_quickstart(folder, args):
    """Runs the quickstart.py of ``folder`` (the new one after an update) with the system Python that runs this one."""
    print(flush=True)
    return subprocess.call([sys.executable, os.path.join(folder, "quickstart.py")] + list(args))


def apply_update(ui, folder, rel, src, yes, after_args, st, save):
    """Asks (unless ``yes``), downloads, checks, backs up, replaces, then runs the new quickstart.py.  -> its exit code, 9 when the
    update failed (nothing changed), None when the answer was no."""
    ui.say("upd_found", o=QS_VERSION, n=rel["version"], u=rel["page"])
    if not yes and ask(ui.t("upd_ask"), "n").lower() not in ("y", "yes"):
        ui.say("upd_later")
        return None
    had, before = "update_backup" in st, st.get("update_backup")

    def keep_pointer(bdir):
        # saved before the first start file is replaced: if the update stops halfway, --action rollback finds the backup
        st["update_backup"] = {"version": QS_VERSION, "from": rel["version"]}
        save()

    try:
        files = download_update(ui, src, rel)
        bdir = install_start_files(folder, files, before_replace=keep_pointer)
    except Exception as e:  # noqa: BLE001 - network, checksum, zip, disk: the current version stays
        if st.get("update_backup") != before and getattr(e, "restored", False):   # the old files are back: keep the earlier pointer
            if had:
                st["update_backup"] = before
            else:
                st.pop("update_backup", None)
            save()
        ui.say("upd_bad", e=str(e) if isinstance(e, UpdateError) else "%s: %s" % (type(e).__name__, e))
        return 9
    st.pop("update_skip", None)
    save()
    ui.say("upd_backup", p=bdir)
    ui.say("upd_done", n=rel["version"])
    return run_quickstart(folder, after_args)


def update_answered(a):
    """--yes answers the update question only together with --action update.  The automatic check at the menu and the menu item
    always ask, also when the launcher runs with --yes (for example after an update, which passes --yes on)."""
    return bool(getattr(a, "yes", False)) and getattr(a, "action", None) == "update"


def apply_rollback(ui, folder, st, save, yes, after_args):
    b = st.get("update_backup") or {}
    try:
        files = read_backup(folder, b.get("version", ""))
    except UpdateError:
        ui.say("rb_none")
        return 1
    if not yes and ask(ui.t("rb_ask", o=b["version"]), "n").lower() not in ("y", "yes"):
        ui.say("stopped")
        return 1
    _write_files(folder, files)
    st.pop("update_backup", None)
    if b.get("from"):
        st["update_skip"] = b["from"]                 # the automatic check does not offer that version again (the menu item still does)
    m = st.get("model")
    if isinstance(m, str) and ("\"m_%s\"" % m).encode("utf-8") not in files["quickstart.py"]:
        # the launcher that came back has no such model (it would stop on the name): forget the choice and let the user start it
        st.pop("model", None)
        save()
        ui.say("rb_done_model", o=b["version"], m=ui.t("m_" + m) if ("m_" + m) in T else m)
        return 0
    save()
    ui.say("rb_done", o=b["version"])
    return run_quickstart(folder, after_args)


# ---- Unified InstallerPipeline (shared by SetupManager Web Wizard and CLI)
InstallCancelled = SetupCancelled


class InstallSink(Protocol):
    def on_step(self, index: int, total: int, key: str) -> None: ...
    def on_message(self, key: str, **kwargs: Any) -> None: ...
    def on_progress(self, stage: str, done_bytes: int, total_bytes: int, **extra: Any) -> None: ...
    def is_cancelled(self) -> bool: ...
    def confirm(self, key: str, *, default: bool = True) -> bool: ...


@dataclass
class InstallRequest:
    home: Path
    storage_dir: Path
    model_key: str
    model_dir_override: Optional[Path] = None
    engine_zip_override: Optional[Path] = None
    gpu_info: Optional[Dict[str, Any]] = None
    context_tokens: int = 0
    loop_passes: int = 1
    with_image_sidecar: bool = False
    skip_checks: bool = False
    is_linux: bool = False
    is_rocm: bool = False
    qs_dir: Optional[Path] = None
    pin: Optional[str] = None
    verdict: str = "tested"
    upgrade_v2: bool = False
    write_env: bool = True


@dataclass
class InstallResult:
    ok: bool
    exit_code: int
    dll_path: str
    qwen4_dll_path: Optional[str]
    model_dir: Path
    venv_python: Path
    env: Dict[str, str]
    env_file: Path
    selfcheck_status: str  # "pass" | "close" | "skipped" | "failed"
    loop_passes: int = 1
    error_key: Optional[str] = None


def write_yasakani_env_file(envfile, dll, mdir, vdir, model, env, *, pin=None, loop_passes=1, loop_path=None):
    """Write ``yasakani_env.sh`` (Linux) or ``yasakani_env.cmd`` (Windows) for interactive shell usage."""
    q4_env = is_qwen4_model_dir(mdir) or is_qwen4_model_key(model)
    lp_ok_env = is_loop_supported_model(model, is_qwen4=q4_env, mdir=mdir)
    if is_linux():
        with open(envfile, "w", encoding="utf-8", newline="\n") as f:
            f.write("#!/usr/bin/env bash\n# Source this in a shell, then run: yasakani chat   (or serve, bench, info ...)\n")
            if dll and not os.path.basename(dll).startswith(("libyskn_qwen4", "yskn_qwen4")) and (not q4_env or os.path.isfile(dll)):
                f.write('export YASAKANI_DLL="%s"\n' % dll)
            f.write('export YASAKANI_MODEL_DIR="%s"\nexport PATH="%s:$PATH"\n'
                    % (mdir, venv_bin_dir(vdir)))
            if q4_env:
                if env.get("YASAKANI_QWEN4_DLL"):
                    f.write('export YASAKANI_QWEN4_DLL="%s"\n' % env["YASAKANI_QWEN4_DLL"])
                if qwen4_ple_cli_args(mdir, environ=env):
                    f.write('export YASAKANI_Q4_PLE_MODE="mmap"\n')
            if pin:
                f.write('export CUDA_VISIBLE_DEVICES="%s"\n' % pin)
            if loop_passes > 1 and loop_path and lp_ok_env:
                f.write('export YASAKANI_LOOP="%d"\nexport YASAKANI_LOOP_ADAPTER="%s"\n' % (loop_passes, loop_path))
                if q4_env:
                    f.write('export YASAKANI_LOOP_OMEGA="0.0"\nexport YSKN_LOOP_ADAPTER="%s"\nexport YSKN_LOOP_PASSES="%d"\nexport YSKN_LOOP_OMEGA="0.0"\n'
                            % (loop_path, loop_passes))
        try:
            os.chmod(envfile, 0o755)
        except OSError:
            pass
        return envfile
    with open(envfile, "w", encoding="ascii", newline="\r\n") as f:
        f.write("@echo off\nrem Run this in a command prompt, then type: yasakani chat   (or serve, bench, info ...)\n")
        f.write('set "YASAKANI_DLL=%s"\nset "YASAKANI_MODEL_DIR=%s"\nset "PATH=%s;%%PATH%%"\n'
                % (dll, mdir, os.path.join(vdir, "Scripts")))
        if q4_env:
            if env.get("YASAKANI_QWEN4_DLL"):
                f.write('set "YASAKANI_QWEN4_DLL=%s"\n' % env["YASAKANI_QWEN4_DLL"])
            if qwen4_ple_cli_args(mdir, environ=env):
                f.write('set "YASAKANI_Q4_PLE_MODE=mmap"\n')
        if pin:
            f.write('set "CUDA_VISIBLE_DEVICES=%s"\n' % pin)
        if loop_passes > 1 and loop_path and lp_ok_env:
            f.write('set "YASAKANI_LOOP=%d"\nset "YASAKANI_LOOP_ADAPTER=%s"\n' % (loop_passes, loop_path))
            if q4_env:
                f.write('set "YASAKANI_LOOP_OMEGA=0.0"\nset "YSKN_LOOP_ADAPTER=%s"\nset "YSKN_LOOP_PASSES=%d"\nset "YSKN_LOOP_OMEGA=0.0"\n'
                        % (loop_path, loop_passes))
    return envfile


class ConsoleInstallSink:
    """``InstallSink`` backed by terminal ``Ui`` output and optional ``--yes`` auto-confirm."""

    def __init__(self, ui, *, yes: bool = False):
        self.ui = ui
        self.yes = bool(yes)
        self.cancel_event = None

    def on_step(self, index: int, total: int, key: str) -> None:
        self.ui.step(index, total, key)

    def on_message(self, key: str, **kwargs: Any) -> None:
        if key in T:
            self.ui.say(key, **kwargs)
        elif kwargs.get("message"):
            print(str(kwargs["message"]), flush=True)

    def on_progress(self, stage: str, done_bytes: int, total_bytes: int, **extra: Any) -> None:
        _ = (stage, done_bytes, total_bytes, extra)

    def on_check(self, name: str, status: str) -> None:
        _ = (name, status)

    def is_cancelled(self) -> bool:
        return bool(self.cancel_event is not None and self.cancel_event.is_set())

    def confirm(self, key: str, *, default: bool = True) -> bool:
        if self.yes:
            return default
        ans = ask(self.ui.t(key) if key in T else key, "y" if default else "n")
        return ans.lower() in ("y", "yes")

    def run_proc(self, cmd, env=None, **kw):
        return subprocess.call(cmd, env=env, **kw)

    def run_download_proc(self, cmd, env, mdir, est_total):
        _ = (mdir, est_total)
        return subprocess.call(cmd, env=env)


class WebInstallSink:
    """``InstallSink`` bridging ``InstallerPipeline`` to ``SetupManager`` JSON progress and cancel state."""

    def __init__(self, mgr):
        self.mgr = mgr
        self.ui = mgr.ui
        self.cancel_event = mgr._cancel

    def on_step(self, index: int, total: int, key: str) -> None:
        _ = (index, total, key)

    def on_message(self, key: str, **kwargs: Any) -> None:
        msg = kwargs.get("message")
        if not msg and key in T:
            msg = self.ui.t(key, **{k: v for k, v in kwargs.items() if k != "message"})
        if msg:
            self.mgr._update(message=msg)

    def on_progress(self, stage: str, done_bytes: int = 0, total_bytes: int = 0, **extra: Any) -> None:
        payload = dict(extra)
        if stage:
            payload.setdefault("phase", stage)
        if done_bytes or total_bytes or "bytes_done" in extra:
            payload.setdefault("bytes_done", done_bytes)
            payload.setdefault("bytes_total", total_bytes)
        elif stage in ("engine", "venv", "verifying", "linking", "ready"):
            payload.setdefault("bytes_done", 0)
            payload.setdefault("bytes_total", 0)
        self.mgr._update(**payload)

    @property
    def last_proc_detail(self) -> str:
        return str(getattr(self.mgr, "_last_proc_detail", "") or "")

    def on_check(self, name: str, status: str) -> None:
        self.mgr._set_check(name, status)

    def is_cancelled(self) -> bool:
        return self.mgr._cancel.is_set()

    def confirm(self, key: str, *, default: bool = True) -> bool:
        _ = key
        return default

    def run_proc(self, cmd, env=None, **kw):
        return self.mgr._run_proc(cmd, env=env, **kw)

    def run_download_proc(self, cmd, env, mdir, est_total):
        return self.mgr._run_download_proc(cmd, env, mdir, est_total)


class InstallerPipeline:
    """Unified 6-stage installer pipeline shared by ``SetupManager`` (Web) and CLI tooling."""

    def __init__(self, state_path: Path, sink: Any, *, state: Optional[Dict[str, Any]] = None, save_fn: Any = None):
        self.state_path = Path(state_path)
        self.sink = sink
        self.st = state if state is not None else load_state(str(self.state_path))
        self._save_fn = save_fn

    def _save(self) -> None:
        if self._save_fn is not None:
            self._save_fn()
        else:
            save_state(str(self.state_path), self.st)

    def _check_cancel(self) -> None:
        if self.sink.is_cancelled():
            raise InstallCancelled("cancelled by user")

    def run(self, req: InstallRequest) -> InstallResult:
        home = os.path.abspath(str(req.home))
        storage_root = os.path.abspath(str(req.storage_dir))
        qs_dir = os.path.abspath(str(req.qs_dir)) if req.qs_dir else home
        model = req.model_key
        mdir = os.path.abspath(str(req.model_dir_override)) if req.model_dir_override else os.path.join(storage_root, "models", model)
        edir = os.path.join(home, "engine")
        vdir = os.path.join(home, "venv")
        vpy = venv_python(vdir)
        dl_env = prepare_download_env(os.environ, storage_root)
        prefer_hip = bool(req.is_rocm or _is_rocm_gpu(req.gpu_info))
        cancel_ev = getattr(self.sink, "cancel_event", None)
        ui = getattr(self.sink, "ui", None) or Ui("en")

        # 1. Engine
        self._check_cancel()
        self.sink.on_step(1, 6, "s_engine")
        self.sink.on_progress("engine", 0, 0, percent=5.0, message="Checking engine...")
        q4_only_so = None
        if req.is_linux or is_linux():
            dll = find_linux_engine_lib(home, qs_dir, prefer_hip=prefer_hip)
            pkg_dir = find_linux_package_dir(home, qs_dir)
            if not os.path.isfile(dll):
                q4_so = find_qwen4_engine_lib(home, qs_dir=qs_dir, prefer_hip=prefer_hip) if is_qwen4_model_key(model) else None
                if q4_so and os.path.isfile(q4_so):
                    q4_only_so = q4_so
                else:
                    raise RuntimeError(ui.t("linux_engine_missing", p=dll))
        else:
            dll = os.path.join(edir, "yskn.dll")
            pkg_dir = edir
            if not (self.st.get("engine_sha") == ENGINE_SHA256 and os.path.isfile(dll)
                    and os.path.isfile(os.path.join(edir, "pyproject.toml"))):
                local = str(req.engine_zip_override) if req.engine_zip_override else os.path.join(home, ENGINE_ZIP)
                if os.path.isfile(local):
                    zpath, fetched = local, False
                else:
                    try:
                        free_gb = shutil.disk_usage(storage_root).free / 1e9
                    except OSError:
                        free_gb = None
                    if free_gb is not None and free_gb < 2:
                        raise RuntimeError(ui.t("disk_short", n=2))
                    os.makedirs(os.path.join(storage_root, "downloads"), exist_ok=True)
                    zpath, fetched = os.path.join(storage_root, "downloads", ENGINE_ZIP), True
                    self.sink.on_message("engine_get", message="Downloading engine...")

                    def on_eng_prog(done, total, mbps, eta):
                        pct = (done / total * 100.0) if total else 0.0
                        self.sink.on_progress(
                            "engine", done, total, percent=round(pct, 1),
                            speed_mbps=round(mbps, 2), mbps=round(mbps, 2),
                            eta_s=(round(eta, 1) if eta is not None else None),
                            eta_sec=(round(eta, 1) if eta is not None else None),
                        )

                    download(ENGINE_URL, zpath, progress=on_eng_prog, cancel_event=cancel_ev)
                self._check_cancel()
                got_sha = sha256_of(zpath)
                if got_sha != ENGINE_SHA256:
                    if fetched:
                        os.remove(zpath)
                    raise RuntimeError("Engine SHA-256 mismatch")
                if os.path.isdir(edir) and not remove_tree(edir):
                    raise RuntimeError("Engine folder is busy: " + edir)
                safe_extract(zpath, edir)
                self.st["engine_sha"], self.st["venv_ok"] = ENGINE_SHA256, False
                self._save()

        # 2. Python environment
        self._check_cancel()
        self.sink.on_step(2, 6, "s_venv")
        self.sink.on_progress(
            "venv", 0, 0, percent=15.0, speed_mbps=0.0, mbps=0.0,
            eta_s=None, eta_sec=None, message="Preparing Python environment...",
        )
        linux_fp = ""
        if req.is_linux or is_linux():
            need_venv, linux_fp = linux_venv_needs_update(vpy, pkg_dir, self.st)
        else:
            need_venv = not (self.st.get("venv_ok") and os.path.isfile(vpy))
        if need_venv:
            if not os.path.isfile(vpy):
                rc_v = self.sink.run_proc([sys.executable, "-m", "venv", vdir], env=dl_env)
                if rc_v != 0:
                    raise RuntimeError("Failed to create Python venv (exit code %d)" % rc_v)
            self._check_cancel()
            extras = install_package(ui, vpy, pkg_dir, call=self.sink.run_proc, env=dl_env)
            if extras is None:
                raise RuntimeError("Failed to install yasakani package")
            self.st["venv_ok"] = True
            if (req.is_linux or is_linux()) and linux_fp:
                self.st["linux_pkg_fp"] = linux_fp
            self._save()
        elif (req.is_linux or is_linux()) and linux_fp and self.st.get("linux_pkg_fp") != linux_fp:
            self.st["linux_pkg_fp"] = linux_fp
            self._save()

        env = dict(dl_env)
        if not (req.is_linux or is_linux()) or os.path.isfile(dll):
            env["YASAKANI_DLL"] = dll
        elif os.path.basename(env.get("YASAKANI_DLL") or "").startswith(("libyskn_qwen4", "yskn_qwen4")):
            env.pop("YASAKANI_DLL", None)
        env["YASAKANI_MODEL_DIR"] = mdir
        if q4_only_so and not (env.get("YASAKANI_QWEN4_DLL") or "").strip():
            env["YASAKANI_QWEN4_DLL"] = q4_only_so
        if req.pin:
            env["CUDA_VISIBLE_DEVICES"] = req.pin

        # 3. Model download (including Qwen4 shared sidecars & 1-click v1 -> v2 upgrade)
        self._check_cancel()
        self.sink.on_step(3, 6, "s_dl")
        got_models = self.st.setdefault("models_downloaded", {})
        have_model = os.path.isfile(os.path.join(mdir, "yasakani.json"))
        did_v2_upgrade = False

        def _sink_update_cb(**kw):
            stage = kw.pop("phase", "")
            done = kw.pop("bytes_done", 0)
            total = kw.pop("bytes_total", 0)
            self.sink.on_progress(stage, done, total, **kw)

        if is_qwen4_model_key(model):
            need_v2_upgrade = bool(req.upgrade_v2 and not _qwen4_v2_weights_ready(mdir, model))
            if need_v2_upgrade or not ((got_models.get(model) and have_model) or qwen4_folder_bootable(mdir, model)):
                fetch_qwen4_model(
                    ui, storage_root, model, mdir,
                    progress_cb=_sink_update_cb, cancel_event=cancel_ev,
                    upgrade_v2=need_v2_upgrade,
                )
                did_v2_upgrade = need_v2_upgrade
            if not got_models.get(model) and os.path.isfile(os.path.join(mdir, "yasakani.json")):
                got_models[model] = True
                self._save()
            if model == "inkling2" and INK2_IMAGE and ink2_has_image(mdir) and os.path.isfile(vpy) and not pillow_ok(vpy):
                add_pillow(vpy, call=self.sink.run_proc, env=env)
            if did_v2_upgrade:
                self.st.setdefault("models_ok", {}).pop(model, None)
                self._save()
            q4_info = inspect_qwen4_folder(mdir)
            if q4_info and q4_info.get("vision") and os.path.isfile(vpy) and not pillow_ok(vpy):
                add_pillow(vpy, call=self.sink.run_proc, env=env)
        else:
            est_total = int(float(MODEL_FILE_GB.get(model) or (MODELS[model]["need_gb"] - 1)) * 1e9)
            if not (got_models.get(model) and have_model):
                self.sink.on_progress(
                    "model_download", _dir_bytes(mdir), est_total,
                    percent=0.0, speed_mbps=0.0, mbps=0.0, eta_s=None, eta_sec=None,
                    message="Downloading " + MODELS[model]["repo"] + "...",
                )
                var = TEST_MODEL_SRC + model.upper()
                src = os.environ.get(var)
                if src:
                    copy_model_files(src, mdir)
                else:
                    need_gb = MODELS[model]["need_gb"]
                    try:
                        free_gb = shutil.disk_usage(storage_root).free / 1e9
                    except OSError:
                        free_gb = None
                    if free_gb is not None and free_gb < need_gb:
                        raise RuntimeError(ui.t("disk_short", n=need_gb))
                    os.makedirs(mdir, exist_ok=True)
                    cmd = download_command(vpy, model, mdir)
                    rc = self.sink.run_download_proc(cmd, env, mdir, est_total)
                    if rc != 0:
                        self._check_cancel()
                        env2 = dict(env, HF_HUB_DISABLE_XET="1")
                        rc = self.sink.run_download_proc(cmd, env2, mdir, est_total)
                    if rc != 0:
                        raise RuntimeError("Model download failed (exit code %d)" % rc)
                got_models[model] = True
                self._save()
            if model == "inkling2" and INK2_IMAGE and ink2_has_image(mdir) and os.path.isfile(vpy) and not pillow_ok(vpy):
                add_pillow(vpy, call=self.sink.run_proc, env=env)

        q4_lib = None
        if is_qwen4_model_dir(mdir) and not (env.get("YASAKANI_QWEN4_DLL") or "").strip():
            q4_lib = find_qwen4_engine_lib(home, dll=dll, qs_dir=qs_dir, environ=env, prefer_hip=prefer_hip)
            if q4_lib:
                env["YASAKANI_QWEN4_DLL"] = q4_lib
        else:
            q4_lib = (env.get("YASAKANI_QWEN4_DLL") or "").strip() or None

        # 4. Optional LOOPthinking adapter
        loop_passes = 1
        loop_path = None
        want_loop = int(req.loop_passes or 1) > 1
        if want_loop and is_loop_supported_model(model, is_qwen4=is_qwen4_model_key(model), mdir=mdir):
            self._check_cancel()
            self.sink.on_step(4, 6, "s_loop")
            if is_qwen4_model_key(model) or is_qwen4_model_dir(mdir):
                loop_path, ok_lp, _lp_err = ensure_qwen4_loop_adapter(
                    ui, home=home, model_dir=mdir, fetch=download,
                    progress_cb=_sink_update_cb, cancel_event=cancel_ev,
                )
            else:
                self.sink.on_progress(
                    "loop_download", 0, 251 * 1024 * 1024,
                    percent=0.0, speed_mbps=0.0, mbps=0.0, eta_s=None, eta_sec=None,
                    message="Downloading Looped reasoning adapter (~251 MB)...",
                )

                def fetch_loop(url, dst):
                    def on_lp(done, total, mbps, eta):
                        pct = (done / total * 100.0) if total else 0.0
                        self.sink.on_progress(
                            "loop_download", done, total, percent=round(pct, 1),
                            speed_mbps=round(mbps, 2), mbps=round(mbps, 2),
                            eta_s=(round(eta, 1) if eta is not None else None),
                            eta_sec=(round(eta, 1) if eta is not None else None),
                        )

                    download(url, dst, progress=on_lp, cancel_event=cancel_ev)

                loop_path, ok_lp = ensure_loop_adapter(ui, home, fetch=fetch_loop)
            if ok_lp:
                loop_passes = min(LOOP_MAX, max(2, int(req.loop_passes)))

        # 5. Verification (info, verify, selfcheck)
        self._check_cancel()
        self.sink.on_step(5, 6, "s_verify")
        self.sink.on_progress(
            "verifying", 0, 0, percent=90.0, bytes_done=0, bytes_total=0,
            verify_file=None, verify_pct=None, speed_mbps=0.0, mbps=0.0,
            eta_s=None, eta_sec=None, message="Running verification checks...",
        )
        ok_map = self.st.setdefault("models_ok", {})
        q4_dir = is_qwen4_model_dir(mdir)
        selfcheck_status = "pass"
        if req.skip_checks or ok_map.get(model):
            for c in ("info", "verify", "selfcheck"):
                self.sink.on_check(c, "pass")
            if req.skip_checks:
                selfcheck_status = "skipped"
        else:
            ple_args = qwen4_ple_cli_args(mdir, environ=env) if q4_dir else []
            for idx, cmd in enumerate(("info", "verify", "selfcheck")):
                self._check_cancel()
                self.sink.on_check(cmd, "running")
                self.sink.on_progress(
                    "verifying", 0, 0, percent=90.0 + idx * 3.0,
                    bytes_done=0, bytes_total=0, verify_file=None, verify_pct=None,
                    message="Running yasakani " + cmd + "...",
                )
                args = [vpy, "-m", "yasakani", cmd, "--model-dir", mdir]
                if cmd != "verify":
                    eff_dll = resolve_command_dll(mdir, dll, home=home, qs_dir=qs_dir, environ=env)
                    if eff_dll:
                        args += ["--dll", eff_dll]
                if cmd in ("info", "selfcheck") and ple_args:
                    args += ple_args
                rc = self.sink.run_proc(args, env=env)
                if rc == 2 and q4_dir and cmd in ("verify", "selfcheck"):
                    self.sink.on_check(cmd, "skipped")
                    if cmd == "selfcheck":
                        selfcheck_status = "skipped"
                elif rc == 3 and cmd == "selfcheck" and req.verdict != "tested":
                    self.sink.on_check(cmd, "warn")
                    selfcheck_status = "close"
                elif rc != 0:
                    self.sink.on_check(cmd, "fail")
                    detail = str(getattr(self.sink, "last_proc_detail", "") or "").strip()
                    suffix = (": " + detail) if detail else ""
                    raise RuntimeError("yasakani %s failed (exit code %d)%s" % (cmd, rc, suffix))
                else:
                    self.sink.on_check(cmd, "pass")
            ok_map[model] = True

        # 6. Persist state & optional env helper script
        self.st["model"] = model
        self.st["loop_passes"] = loop_passes
        self._save()
        envfile = os.path.join(home, "yasakani_env.sh" if (req.is_linux or is_linux()) else "yasakani_env.cmd")
        if req.write_env:
            write_yasakani_env_file(
                envfile, dll, mdir, vdir, model, env,
                pin=req.pin, loop_passes=loop_passes, loop_path=loop_path,
            )
        return InstallResult(
            ok=True,
            exit_code=0,
            dll_path=dll,
            qwen4_dll_path=q4_lib,
            model_dir=Path(mdir),
            venv_python=Path(vpy),
            env=env,
            env_file=Path(envfile),
            selfcheck_status=selfcheck_status,
            loop_passes=loop_passes,
        )



