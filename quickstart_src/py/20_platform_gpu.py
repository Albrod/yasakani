def is_windows(plat=None):
    return (sys.platform if plat is None else plat) == "win32"


def is_linux(plat=None):
    return (sys.platform if plat is None else plat).startswith("linux")


def platform_supported(plat=None):
    return is_windows(plat) or is_linux(plat)


def venv_bin_dir(vdir, plat=None):
    return os.path.join(vdir, "Scripts" if is_windows(plat) else "bin")


def venv_python(vdir, plat=None):
    return os.path.join(venv_bin_dir(vdir, plat), "python.exe" if is_windows(plat) else "python")


def engine_lib_name(plat=None):
    return "yskn.dll" if is_windows(plat) else "libyskn.so"


def qwen4_engine_lib_name(plat=None):
    return "yskn_qwen4.dll" if is_windows(plat) else "libyskn_qwen4.so"


def find_linux_engine_lib(home, qs_dir=None, environ=None, prefer_hip=None):
    """Locate libyskn.so on Linux: YASAKANI_DLL, engine/, repo build/ or build_hip/, or system lib dirs."""
    env = os.environ if environ is None else environ
    hip_first = _is_rocm_env(env) if prefer_hip is None else bool(prefer_hip)
    cands = []
    env_dll = (env.get("YASAKANI_DLL") or "").strip()
    if env_dll and not os.path.basename(env_dll).startswith(("libyskn_qwen4", "yskn_qwen4")):
        cands.append(env_dll)
    cands.append(os.path.join(home, "engine", "libyskn.so"))
    cands.append(os.path.join(home, "libyskn.so"))
    base = qs_dir or os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(base, ".."))
    hip_cands = [
        os.path.join(repo_root, "build_hip", "bin", "libyskn.so"),
        os.path.join(repo_root, "build_hip", "libyskn.so"),
        os.path.join(repo_root, "build_rocm", "bin", "libyskn.so"),
        os.path.join(repo_root, "build_hip", "bin", "libyskn_hip.so"),
    ]
    std_cands = [
        os.path.join(repo_root, "build", "bin", "libyskn.so"),   # where CMake writes it (CMakeLists.txt: build/bin)
        os.path.join(repo_root, "build", "bin", "Release", "libyskn.so"),
        os.path.join(repo_root, "build", "libyskn.so"),
        os.path.join(repo_root, "build", "release", "libyskn.so"),
        os.path.join(repo_root, "libyskn.so"),
    ]
    cands.extend((hip_cands + std_cands) if hip_first else (std_cands + hip_cands))
    cands.extend(["/usr/local/lib/libyskn.so", "/usr/lib/libyskn.so"])
    for p in cands:
        if p and os.path.isfile(p):
            return os.path.abspath(p)
    return os.path.join(home, "engine", "libyskn.so")


def find_qwen4_engine_lib(home=None, dll=None, qs_dir=None, environ=None, plat=None, prefer_hip=None):
    """Locate yskn_qwen4.dll / libyskn_qwen4.so (CUDA or ROCm HIP) via YASAKANI_QWEN4_DLL, sibling of dll, engine/, or repo build dirs."""
    env = os.environ if environ is None else environ
    is_lin = is_linux(plat)
    hip_first = (is_lin and _is_rocm_env(env)) if prefer_hip is None else bool(prefer_hip and is_lin)
    lib_name = qwen4_engine_lib_name(plat)
    lib_names = ("libyskn_qwen4_hip.so", "libyskn_qwen4.so") if hip_first else ((lib_name, "libyskn_qwen4_hip.so") if is_lin else (lib_name,))
    cands = []
    q4_env = (env.get("YASAKANI_QWEN4_DLL") or "").strip()
    if q4_env:
        if os.path.isdir(q4_env):
            for ln in lib_names:
                cands.append(os.path.join(q4_env, ln))
        else:
            cands.append(q4_env)
    if dll:
        dp = os.path.abspath(dll)
        ddir = dp if os.path.isdir(dp) else os.path.dirname(dp)
        for ln in lib_names:
            cands.append(os.path.join(ddir, ln))
    if home:
        for ln in lib_names:
            cands.append(os.path.join(home, "engine", ln))
            cands.append(os.path.join(home, ln))
    base = qs_dir or os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(base, ".."))
    hip_dirs = [
        os.path.join(repo_root, "build_qwen4_hip", "bin"),
        os.path.join(repo_root, "build_qwen4_hip"),
        os.path.join(repo_root, "build_hip", "bin"),
        os.path.join(repo_root, "build_hip", "Release"),
        os.path.join(repo_root, "build_hip"),
        os.path.join(repo_root, "build_rocm", "bin"),
    ]
    std_dirs = [
        os.path.join(repo_root, "build", "bin"),
        os.path.join(repo_root, "build", "bin", "Release"),
        os.path.join(repo_root, "build", "Release"),
        os.path.join(repo_root, "build"),
        os.path.join(repo_root, "build_qwen4", "bin"),
        os.path.join(repo_root, "build_qwen4", "Release"),
        repo_root,
    ]
    dirs = (hip_dirs + std_dirs) if hip_first else (std_dirs + (hip_dirs if is_lin else []))
    for d in dirs:
        for ln in lib_names:
            cands.append(os.path.join(d, ln))
    if is_lin:
        for ln in lib_names:
            cands.extend(["/usr/local/lib/" + ln, "/usr/lib/" + ln])
    for p in cands:
        if p and os.path.isfile(p):
            return os.path.abspath(p)
    return None


def resolve_command_dll(mdir, dll, home=None, qs_dir=None, environ=None, plat=None):
    """DLL/SO path to pass via --dll for ``mdir`` (None omits --dll so the package resolves YASAKANI_QWEN4_DLL itself)."""
    if not is_qwen4_model_dir(mdir):
        if is_linux(plat) and dll and (
            os.path.basename(dll).startswith(("libyskn_qwen4", "yskn_qwen4"))
            or (not os.path.isfile(dll) and home)
        ):
            found = find_linux_engine_lib(home or "", qs_dir=qs_dir, environ=environ)
            if found and os.path.isfile(found):
                return found
        return dll
    env = os.environ if environ is None else environ
    if (env.get("YASAKANI_QWEN4_DLL") or "").strip():
        return None
    return find_qwen4_engine_lib(home=home, dll=dll, qs_dir=qs_dir, environ=env, plat=plat)


def linux_pkg_source_info(pkg_dir):
    """Version and content fingerprint of the local Python package source (pyproject.toml + yasakani/**/*.{py,json})."""
    want_ver = QS_VERSION
    h = hashlib.sha256()
    found = False
    rels = ["pyproject.toml"]
    pkg_sub = os.path.join(pkg_dir, "yasakani") if pkg_dir else ""
    if pkg_sub and os.path.isdir(pkg_sub):
        extra_rels = []
        for root_d, dirs, files in os.walk(pkg_sub):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            for fn in sorted(files):
                if fn.endswith((".py", ".json")):
                    full = os.path.join(root_d, fn)
                    rel_p = os.path.relpath(full, pkg_dir).replace("\\", "/")
                    extra_rels.append(rel_p)
        rels.extend(sorted(extra_rels))
    else:
        rels.append(os.path.join("yasakani", "__init__.py"))
    for rel in rels:
        p = os.path.join(pkg_dir, rel) if pkg_dir else ""
        if p and os.path.isfile(p):
            try:
                with open(p, "rb") as f:
                    data = f.read()
            except OSError:
                continue
            found = True
            h.update(rel.replace("\\", "/").encode("utf-8") + b"\0" + data + b"\0")
            if rel.replace("\\", "/") == "yasakani/__init__.py":
                m = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', data.decode("utf-8", "replace"), re.M)
                if m:
                    want_ver = m.group(1).strip()
    return want_ver, (h.hexdigest() if found else "")


def linux_venv_needs_update(vpy, pkg_dir, st, run=subprocess.run):
    """On Linux, decide whether an existing venv needs `pip install` refreshed (version, pyproject.toml hash, or tiktoken)."""
    want_ver, fp = linux_pkg_source_info(pkg_dir)
    if not (st.get("venv_ok") and os.path.isfile(vpy)):
        return True, fp
    prev_fp = st.get("linux_pkg_fp")
    if fp and prev_fp == fp:
        return False, fp
    if fp and prev_fp and prev_fp != fp:
        return True, fp
    try:
        r = run([vpy, "-c", "import tiktoken, yasakani; print(getattr(yasakani, '__version__', ''))"],
                capture_output=True, text=True, timeout=15)
        installed_ver = (r.stdout or "").strip() if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        installed_ver = ""
    if installed_ver != want_ver:
        return True, fp
    return False, fp


def find_linux_package_dir(home, qs_dir=None):
    """Locate the Python package source folder (pyproject.toml) on Linux."""
    edir = os.path.join(home, "engine")
    if os.path.isfile(os.path.join(edir, "pyproject.toml")):
        return edir
    base = qs_dir or os.path.dirname(os.path.abspath(__file__))
    repo_py = os.path.abspath(os.path.join(base, "..", "python"))
    if os.path.isfile(os.path.join(repo_py, "pyproject.toml")):
        return repo_py
    return edir


def ensure_linux_start_sh(folder):
    """When run standalone on Linux (no START.sh beside quickstart.py or in parent repo root), write a small executable helper."""
    if not folder or not os.path.isdir(folder):
        return None
    here = os.path.join(folder, "START.sh")
    parent = os.path.join(os.path.dirname(os.path.abspath(folder)), "START.sh")
    if os.path.isfile(here) or os.path.isfile(parent):
        return here if os.path.isfile(here) else parent
    body = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "DIR=\"$(cd \"$(dirname \"${BASH_SOURCE[0]}\")\" && pwd)\"\n"
        "exec python3 \"${DIR}/quickstart.py\" \"$@\"\n"
    )
    try:
        with open(here, "w", encoding="utf-8", newline="\n") as f:
            f.write(body)
        os.chmod(here, 0o755)
        return here
    except OSError:
        return None


def open_browser(url, plat=None, environ=None):
    """Open ``url`` in the user's browser on Windows or Linux (webbrowser first, falling back to xdg-open on Linux desktop)."""
    try:
        if webbrowser.open(url):
            return True
    except Exception:  # noqa: BLE001 - fall back to xdg-open or print the address in the console
        pass
    if is_linux(plat):
        env = os.environ if environ is None else environ
        if (env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")) and shutil.which("xdg-open"):
            try:
                subprocess.Popen(["xdg-open", url], stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return True
            except OSError:
                pass
    return False


def ui_language(environ=None):
    if is_windows():
        try:
            import ctypes
            lid = ctypes.windll.kernel32.GetUserDefaultUILanguage()
            return "ja" if (lid & 0x3FF) == 0x11 else "en"
        except Exception:
            return "en"
    env = os.environ if environ is None else environ
    for var in ("LC_ALL", "LC_MESSAGES", "LANG"):
        val = (env.get(var) or "").lower()
        if val:
            return "ja" if val.startswith("ja") else "en"
    return "en"


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class SetupCancelled(Exception):
    """Raised when a browser-initiated download or setup task is cancelled cleanly."""


class MovingSpeedTracker:
    """Sliding-window throughput (MB/s) and ETA estimator for smooth download progress."""

    def __init__(self, window_sec=6.0, clock=time.monotonic):
        self.window_sec = max(0.5, float(window_sec))
        self._clock = clock
        self._samples = []  # list of (t, bytes_done)

    def reset(self, bytes_done=0, now=None):
        t = self._clock() if now is None else float(now)
        self._samples = [(t, int(bytes_done))]

    def update(self, bytes_done, bytes_total=0, now=None):
        t = self._clock() if now is None else float(now)
        cur = int(bytes_done)
        if not self._samples:
            self._samples.append((t, cur))
            return 0.0, None
        # Keep the last sample just outside the window as anchor so dt spans up to window_sec.
        cutoff = t - self.window_sec
        keep_from = 0
        for i in range(len(self._samples) - 1):
            if self._samples[i + 1][0] <= cutoff:
                keep_from = i + 1
            else:
                break
        if keep_from > 0:
            self._samples = self._samples[keep_from:]
        self._samples.append((t, cur))
        t0, b0 = self._samples[0]
        dt = max(0.05, t - t0)
        delta = max(0, cur - b0)
        bps = delta / dt
        mbps = bps / float(1024 * 1024)
        tot = int(bytes_total or 0)
        if tot > 0 and cur >= tot:
            eta = 0.0
        elif tot > cur and bps > 0.0:
            eta = (tot - cur) / bps
        else:
            eta = None
        return mbps, eta


def sha256_of_progress(path, progress=None, cancel_event=None, filename=None, chunk_size=4 << 20):
    """Compute SHA-256 of ``path`` with periodic progress callbacks and cancellation checks."""
    h = hashlib.sha256()
    total = os.path.getsize(path)
    done = 0
    fname = filename or os.path.basename(path)
    last_cb = 0.0
    if progress is not None:
        progress(0, total, 0.0 if total > 0 else 100.0, fname)
    with open(path, "rb") as f:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise SetupCancelled("cancelled during verification")
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
            done += len(b)
            now = time.monotonic()
            if progress is not None and (now - last_cb >= 0.2 or done >= total):
                pct = (done * 100.0 / total) if total > 0 else 100.0
                progress(done, total, min(100.0, pct), fname)
                last_cb = now
    if progress is not None and total == 0:
        progress(0, 0, 100.0, fname)
    return h.hexdigest()


def windows_short_path(path, get_short=None, plat=None):
    """Return Windows 8.3 ASCII short path for ``path`` when available, else None."""
    if not path or not is_windows(plat):
        return None
    if get_short is not None:
        try:
            res = get_short(path)
            if res:
                res.encode("ascii")
                return res
        except (OSError, UnicodeEncodeError, ValueError):
            return None
        return None
    try:
        import ctypes
        # Resolve existing prefix if the leaf does not exist yet
        target = os.path.abspath(path)
        tail = []
        probe = target
        while probe and not os.path.exists(probe):
            parent, part = os.path.split(probe)
            if not part or parent == probe:
                break
            tail.append(part)
            probe = parent
        if not probe or not os.path.exists(probe):
            return None
        buf_len = ctypes.windll.kernel32.GetShortPathNameW(probe, None, 0)
        if buf_len <= 0:
            return None
        buf = ctypes.create_unicode_buffer(buf_len + 1)
        got = ctypes.windll.kernel32.GetShortPathNameW(probe, buf, buf_len + 1)
        if got <= 0:
            return None
        cand = os.path.join(buf.value, *reversed(tail)) if tail else buf.value
        cand.encode("ascii")
        return cand
    except Exception:  # noqa: BLE001
        return None


def ascii_runtime_staging_dir(base_name="yasakani_runtime", environ=None, plat=None):
    """Find a writable ASCII staging directory on Windows when 8.3 short paths are disabled."""
    env = os.environ if environ is None else environ
    cands = []
    if is_windows(plat):
        for var in ("YASAKANI_ASCII_STAGE", "LOCALAPPDATA", "PROGRAMDATA", "PUBLIC"):
            v = (env.get(var) or "").strip()
            if v:
                cands.append(v if var == "YASAKANI_ASCII_STAGE" else os.path.join(v, base_name))
        sys_drive = (env.get("SystemDrive") or "C:").rstrip("\\/") + "\\"
        cands.append(os.path.join(sys_drive, base_name))
    else:
        cands.append(os.path.join("/tmp", base_name))
    for cand in cands:
        try:
            cand.encode("ascii")
        except UnicodeEncodeError:
            continue
        return cand
    return None


def resolve_ascii_runtime_path(path, fallback_root=None, get_short=None, environ=None, plat=None):
    """Resolve ``path`` to an ASCII-safe runtime path on Windows (8.3 short path, else ASCII staging).

    Returns ``(resolved_path, mode)`` where ``mode`` is:
      - ``"ascii"``: path was already plain ASCII
      - ``"short"``: converted via Windows 8.3 short path
      - ``"staged"``: relocated under an ASCII staging directory
      - ``"failed"``: non-ASCII and no ASCII fallback was available
    """
    abs_p = os.path.abspath(path)
    try:
        abs_p.encode("ascii")
        return abs_p, "ascii"
    except UnicodeEncodeError:
        pass
    if is_windows(plat):
        short = windows_short_path(abs_p, get_short=get_short, plat=plat)
        if short:
            return short, "short"
        stage = fallback_root or ascii_runtime_staging_dir(environ=environ, plat=plat)
        if stage:
            try:
                stage.encode("ascii")
                tag = hashlib.sha256(abs_p.encode("utf-8")).hexdigest()[:10]
                return os.path.join(stage, "run_" + tag), "staged"
            except UnicodeEncodeError:
                pass
    return abs_p, "failed"


def prepare_download_env(base_env, storage_dir):
    """Direct HF_HUB_CACHE, PIP_CACHE_DIR, and TEMP/TMP under ``<storage_dir>/downloads/``."""
    env = dict(base_env if base_env is not None else os.environ)
    dl_root = os.path.join(os.path.abspath(storage_dir), "downloads")
    hf_cache = os.path.join(dl_root, "hf_cache")
    pip_cache = os.path.join(dl_root, "pip_cache")
    tmp_dir = os.path.join(dl_root, "tmp")
    for d in (dl_root, hf_cache, pip_cache, tmp_dir):
        os.makedirs(d, exist_ok=True)
    env["HF_HUB_CACHE"] = hf_cache
    env["PIP_CACHE_DIR"] = pip_cache
    env["TEMP"] = tmp_dir
    env["TMP"] = tmp_dir
    return env


def get_storage_dir(home, st=None):
    """Active storage root for models/, qwen4_shared/, and downloads/ (defaults to ``home``)."""
    custom = (st or {}).get("storage_dir") if isinstance(st, dict) else None
    if isinstance(custom, str) and custom.strip():
        cand = os.path.abspath(custom.strip())
        if os.path.isdir(cand):
            return cand
    return os.path.abspath(home)


def validate_and_set_storage_dir(path, st=None, save=None, plat=None, get_short=None):
    """Validate that ``path`` is a writable directory, persist ``storage_dir`` into ``st``, and report free space."""
    if not isinstance(path, str) or not path.strip():
        return False, {"ok": False, "error": "storage path must be a non-empty directory path"}
    raw = os.path.abspath(os.path.expanduser(path.strip()))
    if os.path.exists(raw) and not os.path.isdir(raw):
        return False, {"ok": False, "error": "path exists and is not a directory: " + raw}
    try:
        os.makedirs(raw, exist_ok=True)
    except OSError as ex:
        return False, {"ok": False, "error": "cannot create storage directory: %s" % ex}
    resolved = raw
    if is_windows(plat):
        try:
            raw.encode("ascii")
        except UnicodeEncodeError:
            short = windows_short_path(raw, get_short=get_short, plat=plat)
            if short:
                resolved = short
            else:
                return False, {
                    "ok": False,
                    "error": "storage path contains non-ASCII characters and Windows 8.3 short paths are disabled: " + raw,
                }
    probe = os.path.join(resolved, ".yasakani_write_test_%d_%d" % (os.getpid(), threading.get_ident()))
    try:
        with open(probe, "wb") as f:
            f.write(b"ok")
        os.remove(probe)
    except OSError as ex:
        try:
            if os.path.exists(probe):
                os.remove(probe)
        except OSError:
            pass
        return False, {"ok": False, "error": "storage directory is not writable: %s" % ex}
    try:
        free_bytes = shutil.disk_usage(resolved).free
    except OSError as ex:
        return False, {"ok": False, "error": "cannot query disk space: %s" % ex}
    if isinstance(st, dict):
        st["storage_dir"] = resolved
        if save is not None:
            save()
    return True, {
        "ok": True,
        "storage_dir": resolved,
        "free_bytes": free_bytes,
        "free_gib": round(free_bytes / float(1 << 30), 2),
        "free_gb": round(free_bytes / 1e9, 1),
        "models_dir": os.path.join(resolved, "models"),
        "qwen4_shared_dir": qwen4_shared_dir(resolved),
        "downloads_dir": os.path.join(resolved, "downloads"),
    }


def download(url, dst, progress=None, cancel_event=None):
    tmp = dst + ".part"
    existing = os.path.getsize(tmp) if (progress is not None or cancel_event is not None) and os.path.isfile(tmp) else 0
    headers = {"User-Agent": "yasakani-quickstart/" + QS_VERSION}
    if existing > 0:
        headers["Range"] = "bytes=%d-" % existing
    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code == 416 and existing > 0:
            existing = 0
            req = urllib.request.Request(url, headers={"User-Agent": "yasakani-quickstart/" + QS_VERSION})
            resp = urllib.request.urlopen(req, timeout=60)
        else:
            raise
    with resp as r:
        resumed = existing > 0 and getattr(r, "status", 200) == 206
        mode = "ab" if resumed else "wb"
        offset = existing if resumed else 0
        clen = int(r.headers.get("Content-Length") or 0)
        total = (offset + clen) if clen else 0
        done, shown = offset, -1
        tracker = MovingSpeedTracker()
        tracker.reset(offset)
        last_cb = 0.0
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        with open(tmp, mode) as f:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise SetupCancelled("cancelled")
                b = r.read(1 << 18)
                if not b:
                    break
                f.write(b)
                done += len(b)
                now = time.monotonic()
                if progress is not None and (now - last_cb >= 0.25 or (total and done >= total)):
                    mbps, eta = tracker.update(done, total, now=now)
                    progress(done, total, mbps, eta)
                    last_cb = now
                pct = int(done * 100 / total) if total else -1
                if pct != shown and (pct % 5 == 0 or pct < 0):
                    shown = pct
                    if total:
                        print("  %3d%%  %.1f / %.1f MB" % (pct, done / 1e6, total / 1e6), flush=True)
    os.replace(tmp, dst)


def loop_arch_for_model(model=None, is_qwen4=False, mdir=None):
    """Return 'qwen4', 'qwen3.8', or None depending on whether LOOPthinking is supported for ``model``."""
    if is_qwen4 or is_qwen4_model_key(model) or (mdir and is_qwen4_model_dir(mdir)):
        return "qwen4"
    if isinstance(model, str) and model.lower().startswith("qwen4"):
        return "qwen4"
    if model in QWEN38_LOOP_MODELS:
        return "qwen3.8"
    return None


def is_loop_supported_model(model=None, is_qwen4=False, mdir=None):
    """True when LOOPthinking (T=1..3) is supported for ``model`` (all 4 Qwen4 tiers + legacy v1 folders + Qwen3.8)."""
    return loop_arch_for_model(model=model, is_qwen4=is_qwen4, mdir=mdir) is not None


def loop_default_omega(passes, model=None, is_qwen4=False, mdir=None):
    """Recommended default LoopCD-Hidden weight: 0.0 for Qwen4-35B-A3B, 0.15 (T>=3) / 0.0 (T<=2) for Qwen3.8-27B."""
    arch = loop_arch_for_model(model=model, is_qwen4=is_qwen4, mdir=mdir)
    if arch == "qwen4":
        return float(QWEN4_LOOP_DEFAULT_OMEGA)
    return 0.15 if int(passes or 1) >= 3 else 0.0


def loop_spec_for_model(model=None, is_qwen4=False, mdir=None):
    """Model-specific LOOPthinking metadata (effective layer labels, adapter repo/size/license, default omega)."""
    arch = loop_arch_for_model(model=model, is_qwen4=is_qwen4, mdir=mdir)
    if arch == "qwen4":
        return {
            "arch": "qwen4",
            "supported": True,
            "repo": QWEN4_LOOP_REPO_ID,
            "version": QWEN4_LOOP_VERSION,
            "filename": QWEN4_LOOP_FILENAME,
            "meta_filename": QWEN4_LOOP_META_FILENAME,
            "sha256": QWEN4_LOOP_SHA256,
            "bytes": QWEN4_LOOP_BYTES,
            "size_mb": QWEN4_LOOP_SIZE_MB,
            "license": QWEN4_LOOP_LICENSE,
            "url": QWEN4_LOOP_URL,
            "meta_url": QWEN4_LOOP_META_URL,
            "base_layers": 40,
            "core_layers": 16,
            "default_omega": float(QWEN4_LOOP_DEFAULT_OMEGA),
            "layer_labels": {"1": "40L", "2": "56L", "3": "72L"},
            "mode_labels": {
                "ja": {"1": "標準 (T=1 / 40L)", "2": "LOOPthinking (T=2 / 56L)", "3": "LOOPthinking+ (T=3 / 72L)"},
                "en": {"1": "Standard (T=1 / 40L)", "2": "LOOPthinking (T=2 / 56L)", "3": "LOOPthinking+ (T=3 / 72L)"},
            },
        }
    if arch == "qwen3.8":
        return {
            "arch": "qwen3.8",
            "supported": True,
            "repo": LOOP_REPO,
            "version": LOOP_VERSION,
            "filename": LOOP_FILE,
            "meta_filename": LOOP_META,
            "sha256": LOOP_SHA256,
            "bytes": 251 * 1024 * 1024,
            "size_mb": 251.0,
            "license": "MIT",
            "url": LOOP_URL,
            "meta_url": LOOP_META_URL,
            "base_layers": 64,
            "core_layers": 16,
            "default_omega": 0.15,
            "layer_labels": {"1": "64L", "2": "80L", "3": "96L"},
            "mode_labels": {
                "ja": {"1": "標準 (T=1 / 64L)", "2": "LOOPthinking (T=2 / 80L)", "3": "LOOPthinking+ (T=3 / 96L)"},
                "en": {"1": "Standard (T=1 / 64L)", "2": "LOOPthinking (T=2 / 80L)", "3": "LOOPthinking+ (T=3 / 96L)"},
            },
        }
    return {
        "arch": None,
        "supported": False,
        "repo": None,
        "version": None,
        "filename": None,
        "meta_filename": None,
        "sha256": None,
        "bytes": 0,
        "size_mb": None,
        "license": None,
        "url": None,
        "meta_url": None,
        "base_layers": None,
        "core_layers": None,
        "default_omega": None,
        "layer_labels": None,
        "mode_labels": None,
    }


def loop_adapter_path(home):
    return os.path.join(home, "loop_adapter", LOOP_VERSION, LOOP_FILE)


def loop_adapter_ready(home):
    p = loop_adapter_path(home)
    return os.path.isfile(p) and os.path.getsize(p) > 0


def qwen4_loop_cache_dir(cache_dir=None):
    """Local cache directory for the Qwen4 LOOPthinking adapter (~/.cache/yasakani/loop_adapters/qwen4_v1.0)."""
    if cache_dir:
        return os.path.abspath(os.path.expanduser(str(cache_dir)))
    base = (os.environ.get("YASAKANI_CACHE_DIR") or "").strip()
    if base:
        return os.path.abspath(os.path.join(os.path.expanduser(base), "loop_adapters", QWEN4_LOOP_VERSION))
    return os.path.abspath(os.path.join(os.path.expanduser("~"), ".cache", "yasakani", "loop_adapters", QWEN4_LOOP_VERSION))


def find_qwen4_loop_adapter(model_dir=None, home=None, cache_dir=None):
    """Search local paths for ``ckpt_best.safetensors`` (<model_dir>/loop_adapter/ then ~/.cache/yasakani/loop_adapters/qwen4_v1.0/)."""
    cands = []
    if model_dir:
        cands.append(os.path.join(model_dir, "loop_adapter", QWEN4_LOOP_FILENAME))
        cands.append(os.path.join(model_dir, QWEN4_LOOP_FILENAME))
    cands.append(os.path.join(qwen4_loop_cache_dir(cache_dir), QWEN4_LOOP_FILENAME))
    if home:
        cands.append(os.path.join(home, "loop_adapter", QWEN4_LOOP_VERSION, QWEN4_LOOP_FILENAME))
    for p in cands:
        if p and os.path.isfile(p) and os.path.getsize(p) > 0:
            return os.path.abspath(p)
    return None


def qwen4_loop_adapter_path(home=None, model_dir=None, cache_dir=None):
    found = find_qwen4_loop_adapter(model_dir=model_dir, home=home, cache_dir=cache_dir)
    if found:
        return found
    return os.path.join(qwen4_loop_cache_dir(cache_dir), QWEN4_LOOP_FILENAME)


def qwen4_loop_adapter_ready(home=None, model_dir=None, cache_dir=None):
    return find_qwen4_loop_adapter(model_dir=model_dir, home=home, cache_dir=cache_dir) is not None


def find_loop_adapter_for_model(home, model=None, model_dir=None, is_qwen4=False, cache_dir=None):
    """Locate the architecture-appropriate local LOOPthinking adapter for ``model`` (or None if not installed)."""
    arch = loop_arch_for_model(model=model, is_qwen4=is_qwen4, mdir=model_dir)
    if arch == "qwen4":
        return find_qwen4_loop_adapter(model_dir=model_dir, home=home, cache_dir=cache_dir)
    if arch == "qwen3.8":
        cands = []
        if model_dir:
            cands.append(os.path.join(model_dir, "loop_adapter", LOOP_FILE))
        if home:
            cands.append(loop_adapter_path(home))
        for p in cands:
            if p and os.path.isfile(p) and os.path.getsize(p) > 0:
                return os.path.abspath(p)
    return None


def loop_adapter_ready_for_model(home, model=None, model_dir=None, is_qwen4=False, cache_dir=None):
    return find_loop_adapter_for_model(home, model=model, model_dir=model_dir, is_qwen4=is_qwen4, cache_dir=cache_dir) is not None


def _invoke_fetch(fetch, url, dst, progress=None, cancel_event=None):
    """Call ``fetch(url, dst, ...)`` while tolerating test mocks that accept only ``(url, dst)``."""
    kw = {}
    try:
        sig = inspect.signature(fetch)
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if progress is not None and (has_varkw or "progress" in sig.parameters):
            kw["progress"] = progress
        if cancel_event is not None and (has_varkw or "cancel_event" in sig.parameters):
            kw["cancel_event"] = cancel_event
    except (TypeError, ValueError):
        pass
    if kw:
        try:
            return fetch(url, dst, **kw)
        except TypeError:
            pass
    return fetch(url, dst)


def _safe_unlink(path):
    try:
        if path and os.path.isfile(path):
            os.remove(path)
    except OSError:
        pass


def ensure_qwen4_loop_adapter(ui, home=None, model_dir=None, fetch=download,
                              progress_cb=None, cancel_event=None, cache_dir=None):
    """Ensure the MIT-licensed Looped-Qwen4-35B-A3B adapter exists locally with strict SHA-256 verification.

    Search order:
      1. ``<model_dir>/loop_adapter/ckpt_best.safetensors`` (and ``<model_dir>/ckpt_best.safetensors``)
      2. ``~/.cache/yasakani/loop_adapters/qwen4_v1.0/ckpt_best.safetensors`` (respects ``YASAKANI_CACHE_DIR``)
      3. ``<home>/loop_adapter/qwen4_v1.0/ckpt_best.safetensors``

    When missing, downloads ``ckpt_best.json`` and ``ckpt_best.safetensors`` (~99.8 MiB) from
    ``sliderforthewin/Looped-Qwen4-35B-A3B`` into temporary files, verifies SHA-256 strictly, removes
    temporary files on mismatch, and returns ``(path, True, None)`` or ``(None, False, error_message)``.
    """
    want_sha = str(QWEN4_LOOP_SHA256 or "").strip().lower()
    if model_dir:
        for cand in (
            os.path.join(model_dir, "loop_adapter", QWEN4_LOOP_FILENAME),
            os.path.join(model_dir, QWEN4_LOOP_FILENAME),
        ):
            if os.path.isfile(cand) and os.path.getsize(cand) > 0:
                return os.path.abspath(cand), True, None

    cache_root = qwen4_loop_cache_dir(cache_dir)
    cache_cands = [os.path.join(cache_root, QWEN4_LOOP_FILENAME)]
    if home:
        home_cand = os.path.join(home, "loop_adapter", QWEN4_LOOP_VERSION, QWEN4_LOOP_FILENAME)
        if os.path.abspath(home_cand) != os.path.abspath(cache_cands[0]):
            cache_cands.append(home_cand)

    for cand in cache_cands:
        if os.path.isfile(cand) and os.path.getsize(cand) > 0:
            got = sha256_of(cand).lower()
            if got == want_sha:
                meta_sib = os.path.join(os.path.dirname(cand), QWEN4_LOOP_META_FILENAME)
                if not os.path.isfile(meta_sib):
                    tmp_m = meta_sib + ".tmp"
                    try:
                        _invoke_fetch(fetch, QWEN4_LOOP_META_URL, tmp_m, cancel_event=cancel_event)
                        if os.path.isfile(tmp_m):
                            os.replace(tmp_m, meta_sib)
                    except Exception:  # noqa: BLE001
                        _safe_unlink(tmp_m)
                return os.path.abspath(cand), True, None
            # Cached file is corrupt: remove before re-downloading cleanly.
            _safe_unlink(cand)

    target_dir = cache_root
    try:
        os.makedirs(target_dir, exist_ok=True)
    except OSError:
        if home:
            target_dir = os.path.abspath(os.path.join(home, "loop_adapter", QWEN4_LOOP_VERSION))
            os.makedirs(target_dir, exist_ok=True)
        else:
            raise

    dst = os.path.join(target_dir, QWEN4_LOOP_FILENAME)
    meta = os.path.join(target_dir, QWEN4_LOOP_META_FILENAME)
    tmp_dst = dst + ".tmp"
    tmp_meta = meta + ".tmp"
    if ui is not None:
        ui.say("loop_dl_qwen4")
    if progress_cb is not None:
        progress_cb(
            phase="loop_download",
            current_file=QWEN4_LOOP_FILENAME,
            bytes_done=0,
            bytes_total=QWEN4_LOOP_BYTES,
            percent=0.0,
            speed_mbps=0.0,
            mbps=0.0,
            eta_s=None,
            eta_sec=None,
            message="Downloading Qwen4 LOOPthinking adapter (+%.1f MB, MIT: %s)..." % (QWEN4_LOOP_SIZE_MB, QWEN4_LOOP_REPO_ID),
        )

    def _on_prog(done, total, mbps, eta):
        if progress_cb is None:
            return
        eff_total = total or QWEN4_LOOP_BYTES
        pct = min(100.0, (done / float(eff_total) * 100.0)) if eff_total else 0.0
        progress_cb(
            phase="loop_download",
            current_file=QWEN4_LOOP_FILENAME,
            bytes_done=int(done),
            bytes_total=int(eff_total),
            percent=round(pct, 1),
            speed_mbps=round(float(mbps or 0.0), 2),
            mbps=round(float(mbps or 0.0), 2),
            eta_s=(round(float(eta), 1) if eta is not None else None),
            eta_sec=(round(float(eta), 1) if eta is not None else None),
        )

    try:
        _invoke_fetch(fetch, QWEN4_LOOP_META_URL, tmp_meta, cancel_event=cancel_event)
        _invoke_fetch(fetch, QWEN4_LOOP_URL, tmp_dst, progress=_on_prog, cancel_event=cancel_event)
        if not os.path.isfile(tmp_dst):
            raise RuntimeError("downloaded adapter file missing: %s" % QWEN4_LOOP_FILENAME)
        if progress_cb is not None:
            progress_cb(
                phase="verifying",
                verify_file=QWEN4_LOOP_FILENAME,
                verify_pct=0.0,
                message="Verifying SHA-256: %s..." % QWEN4_LOOP_FILENAME,
            )
        got = sha256_of(tmp_dst).lower()
        if got != want_sha:
            _safe_unlink(tmp_dst)
            _safe_unlink(tmp_dst + ".part")
            _safe_unlink(tmp_meta)
            _safe_unlink(tmp_meta + ".part")
            err = "SHA-256 mismatch for %s (got %s, expected %s)" % (QWEN4_LOOP_FILENAME, got[:16], want_sha[:16])
            if ui is not None:
                ui.say("loop_dl_fail", e=err)
            return None, False, err
        os.replace(tmp_dst, dst)
        if os.path.isfile(tmp_meta):
            os.replace(tmp_meta, meta)
        if progress_cb is not None:
            progress_cb(
                phase="verifying",
                verify_file=QWEN4_LOOP_FILENAME,
                verify_pct=100.0,
                percent=100.0,
                message="Verified %s" % QWEN4_LOOP_FILENAME,
            )
        return os.path.abspath(dst), True, None
    except SetupCancelled:
        _safe_unlink(tmp_dst)
        _safe_unlink(tmp_dst + ".part")
        _safe_unlink(tmp_meta)
        _safe_unlink(tmp_meta + ".part")
        raise
    except Exception as ex:  # noqa: BLE001
        _safe_unlink(tmp_dst)
        _safe_unlink(tmp_dst + ".part")
        _safe_unlink(tmp_meta)
        _safe_unlink(tmp_meta + ".part")
        err = str(ex) or type(ex).__name__
        if ui is not None:
            ui.say("loop_dl_fail", e=err)
        return None, False, err


def ensure_loop_adapter(ui, home, fetch=download, model=None, model_dir=None, is_qwen4=False,
                        progress_cb=None, cancel_event=None, cache_dir=None):
    """Ensure the optional LOOPthinking adapter (Qwen3.8-27B or Qwen4-35B-A3B) exists locally with verified SHA-256."""
    if loop_arch_for_model(model=model, is_qwen4=is_qwen4, mdir=model_dir) == "qwen4":
        p, ok, _err = ensure_qwen4_loop_adapter(
            ui, home=home, model_dir=model_dir, fetch=fetch,
            progress_cb=progress_cb, cancel_event=cancel_event, cache_dir=cache_dir,
        )
        return p, ok
    dst = loop_adapter_path(home)
    meta = os.path.join(os.path.dirname(dst), LOOP_META)
    if os.path.isfile(dst) and sha256_of(dst).lower() == LOOP_SHA256:
        if not os.path.isfile(meta):
            try:
                os.makedirs(os.path.dirname(meta), exist_ok=True)
                _invoke_fetch(fetch, LOOP_META_URL, meta, cancel_event=cancel_event)
            except Exception:
                pass
        return dst, True
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    ui.say("loop_dl")
    try:
        _invoke_fetch(fetch, LOOP_META_URL, meta, cancel_event=cancel_event)
        _invoke_fetch(fetch, LOOP_URL, dst, cancel_event=cancel_event)
        got = sha256_of(dst)
        if got.lower() != LOOP_SHA256:
            _safe_unlink(dst)
            raise RuntimeError("SHA-256 mismatch: %s" % got[:16])
        return dst, True
    except Exception as ex:  # noqa: BLE001
        ui.say("loop_dl_fail", e=str(ex) or type(ex).__name__)
        return None, False


def apply_loop_env(env, model, loop_passes, loop_adapter=None, is_qwen4=False, mdir=None, omega=None, max_ctx=None):
    """Return a copy of ``env`` with LOOPthinking variables applied for T>1 or cleanly cleared for T=1."""
    out = dict(env or {})
    arch = loop_arch_for_model(model=model, is_qwen4=is_qwen4, mdir=mdir)
    try:
        eff_loop = int(loop_passes or 1)
    except (TypeError, ValueError):
        eff_loop = 1
    if eff_loop <= 1 or not loop_adapter or arch is None:
        for k in (
            "YSKN_LOOP_ADAPTER",
            "YSKN_Q4_LOOP_ADAPTER",
            "YSKN_LOOP_PASSES",
            "YSKN_LOOP_OMEGA",
            "YSKN_LOOP_THINK_ONLY",
            "YASAKANI_LOOP",
            "YASAKANI_LOOP_ADAPTER",
            "YASAKANI_LOOP_OMEGA",
        ):
            out.pop(k, None)
        if arch == "qwen4":
            out.pop("YSKN_Q4_MAX_CTX", None)
        return out
    abs_adapter = os.path.abspath(str(loop_adapter))
    eff_omega = float(omega) if omega is not None else loop_default_omega(eff_loop, model=model, is_qwen4=(arch == "qwen4"), mdir=mdir)
    omega_str = "0.0" if eff_omega == 0.0 else ("%g" % eff_omega)
    out["YSKN_LOOP_ADAPTER"] = abs_adapter
    out["YSKN_LOOP_PASSES"] = str(eff_loop)
    out["YSKN_LOOP_OMEGA"] = omega_str
    out["YASAKANI_LOOP"] = str(eff_loop)
    out["YASAKANI_LOOP_ADAPTER"] = abs_adapter
    out["YASAKANI_LOOP_OMEGA"] = omega_str
    if arch == "qwen4":
        if max_ctx is not None and int(max_ctx) > 0:
            out["YSKN_Q4_MAX_CTX"] = str(int(max_ctx))
    else:
        out["YSKN_LOOP_THINK_ONLY"] = "1"
    return out


def safe_extract(zip_path, dst):
    root = os.path.abspath(dst)
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            p = os.path.abspath(os.path.join(root, m.filename))
            if not (p == root or p.startswith(root + os.sep)):
                raise RuntimeError("unsafe path in zip: " + m.filename)
        z.extractall(root)


def load_state(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


_STATE_LOCK = threading.Lock()          # the page's "check for updates" saves from a thread of its own


def save_state(path, st):
    """Writes the state file through a temporary file.  One writer at a time (two threads sharing the temporary file could make
    os.replace fail on Windows), and a short wait when another program has the file open at that moment (Windows refuses to
    replace an open file: a reader, a virus scanner)."""
    with _STATE_LOCK:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(dict(st), f, indent=1, sort_keys=True)
        for left in range(39, -1, -1):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if not left:
                    raise
                time.sleep(0.05)


def ask(prompt, default="", eof=None):
    """One typed line; Enter alone is ``default``.  At the end of the input (no keyboard: the input is closed, or a file that has
    ended) it is ``eof`` when that is given, else ``default``."""
    try:
        s = input(prompt).strip()
    except EOFError:
        return default if eof is None else eof
    return s or default


def menu_prompt(ui):
    m = ui.t("menu", d=MENU_DEFAULT)
    i = m.rfind("\n")                                   # the update item goes after the last item, above the prompt line
    return m[:i + 1] + ui.t("menu_update") + m[i + 1:]


def menu_choice(ui):
    """Shows the menu.  -> "web", "bench", "compare", "chat", "serve", "update", or None for quit.  Enter alone is the first item;
    the end of the input (no keyboard) is quit: otherwise the page and the server would be started again and again."""
    return MENU.get(ask(menu_prompt(ui), MENU_DEFAULT, eof="6"))


def flush_keys():
    """Drops the keys that wait in the console.  Before the page's wait starts: a key typed during the steps before must not end the
    page at once.  Before the menu comes back after the page: Enter alone is the first item of the menu, so a second Enter left over
    would open the page again at once.  It is not called where this script ends, so keys typed for the next program stay."""
    if sys.stdin is None or not sys.stdin.isatty():
        return
    try:
        import msvcrt
    except ImportError:
        msvcrt = None
    if msvcrt is not None:
        while msvcrt.kbhit():
            msvcrt.getwch()
        return
    try:
        import select
        fd = sys.stdin.fileno()
        try:
            import termios
            termios.tcflush(fd, termios.TCIFLUSH)
        except Exception:
            pass
        while True:
            r, _, _ = select.select([fd], [], [], 0)
            if not r:
                break
            if not os.read(fd, 1024):
                break
    except Exception:
        pass


def direct_start(action, model, checked, model_dir=None):
    """--action auto: True when the launcher opens the page in the browser at once, without the model question and the menu.  That
    is when the chosen model passed the checks on this computer in an earlier run (``checked`` is models_ok of the saved state, read
    before this run changes it) and no --model-dir is given.  Otherwise auto behaves as the menu: the first run, a model that was
    never checked, a model folder of the user's own."""
    return action == "auto" and not model_dir and model in MODELS and bool((checked or {}).get(model))


DOWNLOAD_CODE = ("import sys\nfrom huggingface_hub import snapshot_download\n"
                 "kw = {\"revision\": sys.argv[3]} if len(sys.argv) > 3 else {}\n"
                 "snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2], **kw)\n")


def download_command(vpy, model, mdir):
    """The command that downloads ``model`` from Hugging Face into ``mdir``, with the Python of the private environment.  A model
    with a pinned revision (Inkling-2 Mini) gets it as a third argument; the Qwen models download the main branch, as before."""
    m = MODELS[model]
    return [vpy, "-c", DOWNLOAD_CODE, m["repo"], mdir] + ([m["revision"]] if m.get("revision") else [])


def copy_model_files(src, dst):
    """Tests only (TEST_MODEL_SRC): the regular files at the top of the folder ``src`` -> ``dst``, as a hard link where the drive
    allows it, else as a copy.  -> the number of files; raises OSError."""
    os.makedirs(dst, exist_ok=True)
    n = 0
    for name in sorted(os.listdir(src)):
        s, d = os.path.join(src, name), os.path.join(dst, name)
        if name.startswith(".") or not os.path.isfile(s):
            continue
        if os.path.lexists(d):
            os.remove(d)
        try:
            os.link(s, d)
        except OSError:
            shutil.copy2(s, d)
        n += 1
    if not n:
        raise OSError("no files in " + src)
    return n


def package_commands(vpy, edir):
    """Step 4: the pip command that installs the engine folder ``edir`` with its extras (ENGINE_EXTRAS) and huggingface_hub, and
    the command of 0.3.4 (without the extras) that is tried when the first one fails."""
    pip = [vpy, "-m", "pip", "install", "--disable-pip-version-check"]
    return pip + ["%s[%s]" % (edir, ENGINE_EXTRAS), "huggingface_hub"], pip + [edir, "huggingface_hub"]


def install_package(ui, vpy, edir, call=subprocess.call, env=None):
    """Step 4: the package into the environment of ``vpy``, with its extras; when that fails, once more without them (text works,
    one line says how to add Pillow later).  -> True (with the extras), False (without), None (both failed: pip_fail)."""
    full, plain = package_commands(vpy, edir)
    kw = {"env": env} if env is not None else {}
    if call(full, **kw) == 0:
        return True
    if call(plain, **kw) != 0:
        return None
    ui.say("pillow_none", p=vpy)
    return False


def pillow_ok(vpy, call=subprocess.call):
    """True when the Python of the environment can import what image input imports from Pillow (one short run of it)."""
    try:
        return call([vpy, "-c", PILLOW_CHECK], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL) == 0
    except OSError:
        return False


def add_pillow(vpy, call=subprocess.call, env=None):
    """Adds PILLOW_REQ to the environment of ``vpy`` (the image file was asked for).  -> the exit code of pip."""
    try:
        kw = {"env": env} if env is not None else {}
        return call([vpy, "-m", "pip", "install", "--disable-pip-version-check", PILLOW_REQ], **kw)
    except OSError:
        return 1


def check_vision_pillow(vpy=None, call=subprocess.call, vision_enabled=False):
    """Check Pillow (PIL) availability when Vision is enabled without crashing non-vision flows."""
    if vpy and os.path.isfile(vpy):
        ok = pillow_ok(vpy, call=call)
        cmd = '"%s" -m pip install Pillow' % vpy
    else:
        try:
            import importlib.util as _ilu
            ok = _ilu.find_spec("PIL") is not None
        except Exception:  # noqa: BLE001
            ok = False
        cmd = "python -m pip install Pillow"
    if not vision_enabled or ok:
        return {
            "vision_enabled": bool(vision_enabled),
            "pillow_ok": bool(ok),
            "status": "ok",
            "install_cmd": cmd,
            "message": "",
            "message_ja": "",
        }
    return {
        "vision_enabled": True,
        "pillow_ok": False,
        "status": "missing_pillow",
        "install_cmd": cmd,
        "message": "Pillow (PIL) is required for image input (text works without it). Run: " + cmd,
        "message_ja": "画像入力には Pillow (PIL) が必要です（テキスト会話はそのまま使えます）。次を実行してください: " + cmd,
    }



def installed_models(home, downloaded, quality_fits, isfile=os.path.isfile, speed_fits=True, max32_fits=True, total_mib=None):
    """The models the page can switch between: those the quickstart downloaded into this home (models_downloaded of the state, and
    the folder is still there) that fit this GPU, in the order of the model question."""
    return [name for name in MODEL_ORDER
            if (downloaded or {}).get(name)
            and model_fits_vram(name, total_mib=total_mib, quality_fits=quality_fits, speed_fits=speed_fits, max32_fits=max32_fits)
            and isfile(os.path.join(home, "models", name, "yasakani.json"))]


def compatible_models(quality_fits, speed_fits=True, max32_fits=True, total_mib=None):
    """The models of MODEL_ORDER that fit this GPU (whether downloaded already or not)."""
    return [name for name in MODEL_ORDER
            if model_fits_vram(name, total_mib=total_mib, quality_fits=quality_fits, speed_fits=speed_fits, max32_fits=max32_fits)]


def parse_gpus(text, fields=GPU_FIELDS):
    """Lines of ``nvidia-smi --query-gpu=... --format=csv,noheader,nounits`` -> dicts (index, uuid, name, cc, total, used,
    driver).  Values nvidia-smi could not give are None; lines without one value per field are skipped."""
    def val(s):
        s = s.strip()
        return None if (not s or s.startswith("[") or s.upper() == "N/A") else s

    def num(s):
        try:
            return int(round(float(s))) if s is not None else None
        except ValueError:
            return None
    out = []
    for n, line in enumerate(ln for ln in text.splitlines() if ln.strip()):
        parts = line.split(",")
        if len(parts) != len(fields):
            continue
        v = {k: val(p) for k, p in zip(fields, parts)}
        cc = None
        if v.get("compute_cap"):
            try:
                major, minor = v["compute_cap"].split(".")
                cc = (int(major), int(minor))
            except ValueError:
                cc = None
        index = num(v.get("index")) if "index" in v else n
        if not v.get("name") or index is None:
            continue
        out.append(dict(index=index, uuid=v.get("uuid"), name=v["name"], cc=cc, total=num(v.get("memory.total")),
                        used=num(v.get("memory.used")), driver=v.get("driver_version")))
    return out


_ROCM_GFX_RE = re.compile(r"\b(gfx[0-9a-f]{3,5})\b", re.IGNORECASE)


def _is_rocm_gpu(g):
    if not isinstance(g, dict):
        return False
    drv = g.get("driver")
    return bool(
        g.get("backend") == "rocm"
        or g.get("rocm_arch")
        or (isinstance(drv, str) and drv.strip().lower().startswith("rocm"))
    )


def _is_rocm_env(environ=None):
    env = os.environ if environ is None else environ
    for var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        if var in env and (env.get(var) or "").strip():
            return True
    for var in ("YASAKANI_ROCM_SMI", "YASAKANI_AMD_SMI"):
        v = (env.get(var) or "").strip()
        if v and v.lower() != "none":
            return True
    if not shutil.which("nvidia-smi") and (shutil.which("rocm-smi") or shutil.which("amd-smi") or os.path.isdir("/opt/rocm")):
        return True
    return False


def infer_rocm_arch(name, hint=None):
    for raw in (hint, name):
        if not raw:
            continue
        m = _ROCM_GFX_RE.search(str(raw))
        if m:
            return m.group(1).lower()
    low = (name or "").lower()
    if any(k in low for k in ("rx 9070", "rx 9060", "r9700", "rdna 4", "rdna4", "navi 48")):
        return "gfx1201"
    if any(k in low for k in ("rx 7900", "w7900", "navi 31", "rdna 3", "rdna3")):
        return "gfx1100"
    if any(k in low for k in ("rx 7800", "rx 7700", "w7800", "navi 32")):
        return "gfx1101"
    if any(k in low for k in ("rx 7600", "w7600", "navi 33")):
        return "gfx1102"
    if any(k in low for k in ("mi300", "mi308", "mi325")):
        return "gfx942"
    if any(k in low for k in ("mi250", "mi210", "mi200")):
        return "gfx90a"
    return None


def rocm_smi_path(environ=None):
    env = os.environ if environ is None else environ
    if "YASAKANI_ROCM_SMI" in env:
        p = (env.get("YASAKANI_ROCM_SMI") or "").strip()
        return p if p and p.lower() != "none" else None
    p = shutil.which("rocm-smi")
    if p:
        return p
    if os.path.isfile("/opt/rocm/bin/rocm-smi"):
        return "/opt/rocm/bin/rocm-smi"
    return None


def amd_smi_path(environ=None):
    env = os.environ if environ is None else environ
    if "YASAKANI_AMD_SMI" in env:
        p = (env.get("YASAKANI_AMD_SMI") or "").strip()
        return p if p and p.lower() != "none" else None
    p = shutil.which("amd-smi")
    if p:
        return p
    if os.path.isfile("/opt/rocm/bin/amd-smi"):
        return "/opt/rocm/bin/amd-smi"
    return None


def _rocm_mem_mib(val, unit=None):
    if isinstance(val, dict):
        return _rocm_mem_mib(val.get("value"), val.get("unit"))
    if val is None or isinstance(val, bool):
        return None
    s = str(val).strip()
    if not s or s.startswith("[") or s.upper() == "N/A":
        return None
    m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]*)", s)
    if not m:
        return None
    num = float(m.group(1))
    u = (unit or m.group(2) or "").strip().lower()
    if u in ("", "mb", "mib"):
        return int(round(num))
    if u in ("b", "byte", "bytes"):
        return int(num // (1 << 20))
    if u in ("kb", "kib"):
        return int(round(num / 1024.0))
    if u in ("gb", "gib"):
        return int(round(num * 1024.0))
    return int(round(num))


def parse_rocm_smi_json(text):
    """Parse ``rocm-smi --showproductname --showmeminfo vram --json`` -> list of GPU dicts."""
    try:
        raw = json.loads(text)
    except (ValueError, TypeError):
        return []
    if not isinstance(raw, dict):
        return []
    cards = []
    for k, v in raw.items():
        if not isinstance(v, dict):
            continue
        m = re.fullmatch(r"card(\d+)", str(k).strip().lower())
        if m:
            cards.append((int(m.group(1)), v))
    cards.sort(key=lambda item: item[0])
    out = []
    for idx, info in cards:
        def _v(s):
            s = str(s or "").strip()
            return None if (not s or s.startswith("[") or s.upper() == "N/A") else s

        name = (
            _v(info.get("Card Series"))
            or _v(info.get("Card Model"))
            or _v(info.get("Card series"))
            or _v(info.get("Market Name"))
            or ("AMD Radeon GPU %d" % idx)
        )
        total = _rocm_mem_mib(info.get("VRAM Total Memory (B)"), "B")
        used = _rocm_mem_mib(info.get("VRAM Total Used Memory (B)"), "B")
        if total is None:
            for k_t in ("VRAM Total Memory (MiB)", "VRAM Total Memory (MB)", "VRAM Total"):
                if info.get(k_t) is not None:
                    total = _rocm_mem_mib(info.get(k_t), "MiB")
                    if total is not None:
                        break
        if used is None:
            for k_u in ("VRAM Total Used Memory (MiB)", "VRAM Total Used Memory (MB)", "VRAM Used"):
                if info.get(k_u) is not None:
                    used = _rocm_mem_mib(info.get(k_u), "MiB")
                    if used is not None:
                        break
        if total is not None and total <= 0:
            total = None
        if used is not None and used < 0:
            used = None
        arch_hint = (
            _v(info.get("GFX Version"))
            or _v(info.get("Target Graphics Version"))
            or _v(info.get("gfx_version"))
            or _v(info.get("Architecture"))
            or _v(info.get("Card SKU"))
        )
        out.append(dict(
            index=idx,
            uuid=_v(info.get("Unique ID") or info.get("UUID")),
            name=name,
            cc=None,
            rocm_arch=infer_rocm_arch(name, arch_hint),
            total=total,
            used=used,
            driver="ROCm",
            backend="rocm",
        ))
    return out


def parse_amd_smi_json(text):
    """Parse ``amd-smi static --asic --vram --json`` / ``amd-smi list --json`` -> list of GPU dicts."""
    try:
        raw = json.loads(text)
    except (ValueError, TypeError):
        return []
    entries = []
    if isinstance(raw, list):
        entries = [e for e in raw if isinstance(e, dict)]
    elif isinstance(raw, dict):
        if isinstance(raw.get("gpu_data"), list):
            entries = [e for e in raw["gpu_data"] if isinstance(e, dict)]
        elif isinstance(raw.get("gpus"), list):
            entries = [e for e in raw["gpus"] if isinstance(e, dict)]
        else:
            for k, v in sorted(raw.items()):
                if isinstance(v, dict) and re.fullmatch(r"(?:gpu|card)\d+", str(k).strip().lower()):
                    item = dict(v)
                    if "gpu" not in item:
                        item["gpu"] = int(re.sub(r"[^0-9]", "", str(k)) or "0")
                    entries.append(item)
    out = []
    for n, item in enumerate(entries):
        def _v(s):
            s = str(s or "").strip()
            return None if (not s or s.startswith("[") or s.upper() == "N/A") else s

        try:
            idx = int(item.get("gpu") if item.get("gpu") is not None else item.get("index", n))
        except (TypeError, ValueError):
            idx = n
        asic = item.get("asic") if isinstance(item.get("asic"), dict) else {}
        vram = item.get("vram") if isinstance(item.get("vram"), dict) else {}
        mem = item.get("mem_usage") if isinstance(item.get("mem_usage"), dict) else {}
        name = (
            _v(asic.get("market_name"))
            or _v(asic.get("asic_name"))
            or _v(item.get("market_name"))
            or _v(item.get("name"))
            or ("AMD Radeon GPU %d" % idx)
        )
        arch_hint = (
            _v(asic.get("target_graphics_version"))
            or _v(asic.get("gfx_target_version"))
            or _v(item.get("target_graphics_version"))
            or _v(item.get("gfx_target_version"))
            or _v(item.get("gfx_version"))
        )
        total = (
            _rocm_mem_mib(vram.get("size"))
            or _rocm_mem_mib(mem.get("total_vram"))
            or _rocm_mem_mib(item.get("vram_total_mb"), "MiB")
            or _rocm_mem_mib(item.get("vram_total_bytes"), "B")
        )
        used = _rocm_mem_mib(vram.get("used"))
        if used is None:
            used = _rocm_mem_mib(mem.get("used_vram"))
        if used is None:
            used = _rocm_mem_mib(item.get("vram_used_mb"), "MiB")
        if used is None:
            used = _rocm_mem_mib(item.get("vram_used_bytes"), "B")
        if total is not None and total <= 0:
            total = None
        if used is not None and used < 0:
            used = None
        out.append(dict(
            index=idx,
            uuid=_v(item.get("uuid") or asic.get("asic_serial")),
            name=name,
            cc=None,
            rocm_arch=infer_rocm_arch(name, arch_hint),
            total=total,
            used=used,
            driver="ROCm",
            backend="rocm",
        ))
    out.sort(key=lambda g: g["index"])
    return out


_AMD_PCI_DEVICES = {
    "0x7550": ("AMD Radeon RX 9070", "gfx1201"),
    "0x7551": ("AMD Radeon AI PRO R9700", "gfx1201"),
    "0x7590": ("AMD Radeon RX 9060 XT", "gfx1200"),
    "0x744c": ("AMD Radeon RX 7900 Series", "gfx1100"),
    "0x7448": ("AMD Radeon PRO W7900", "gfx1100"),
    "0x744a": ("AMD Radeon PRO W7800", "gfx1100"),
    "0x747e": ("AMD Radeon RX 7800 XT", "gfx1101"),
    "0x7480": ("AMD Radeon RX 7600", "gfx1102"),
    "0x74a0": ("AMD Instinct MI300A", "gfx942"),
    "0x74a1": ("AMD Instinct MI300X", "gfx942"),
    "0x74a5": ("AMD Instinct MI325X", "gfx942"),
    "0x7408": ("AMD Instinct MI250X", "gfx90a"),
    "0x740c": ("AMD Instinct MI250", "gfx90a"),
    "0x740f": ("AMD Instinct MI210", "gfx90a"),
}


def rocm_sysfs_root(environ=None):
    """Linux DRM sysfs root for offline AMD GPU fallback.  ``YASAKANI_ROCM_SYSFS=none`` disables it."""
    env = os.environ if environ is None else environ
    if "YASAKANI_ROCM_SYSFS" in env:
        p = (env.get("YASAKANI_ROCM_SYSFS") or "").strip()
        return p if p and p.lower() != "none" else None
    return "/sys/class/drm"


def _read_sysfs_text(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read().strip()
    except OSError:
        return None


def _parse_sysfs_uevent(text):
    out = {}
    if not text:
        return out
    for ln in text.splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            k = k.strip()
            if k:
                out[k] = v.strip()
    return out


def _sysfs_clean(text):
    if text is None:
        return None
    s = str(text).strip()
    if not s or s.lower() in ("n/a", "na", "none", "unknown", "[n/a]", "[not supported]"):
        return None
    return s


def _sysfs_int(text):
    s = _sysfs_clean(text)
    if s is None:
        return None
    try:
        return int(s)
    except ValueError:
        return None


def query_rocm_sysfs(environ=None, drm_root=None):
    """Read-only Linux ``/sys/class/drm/card*/device/`` fallback for AMD GPUs when rocm-smi and amd-smi are absent."""
    root = drm_root if drm_root is not None else rocm_sysfs_root(environ)
    if not root or not os.path.isdir(root):
        return []
    try:
        names = os.listdir(root)
    except OSError:
        return []
    cards = []
    for entry in names:
        m = re.fullmatch(r"card(\d+)", entry)
        if m:
            cards.append((int(m.group(1)), os.path.join(root, entry, "device")))
    cards.sort(key=lambda item: item[0])
    out = []
    mib = 1 << 20
    for idx, dev_dir in cards:
        vendor = (_read_sysfs_text(os.path.join(dev_dir, "vendor")) or "").lower()
        if vendor != "0x1002":
            continue
        uevent = _parse_sysfs_uevent(_read_sysfs_text(os.path.join(dev_dir, "uevent")))
        tot_b = _sysfs_int(_read_sysfs_text(os.path.join(dev_dir, "mem_info_vram_total")))
        used_b = _sysfs_int(_read_sysfs_text(os.path.join(dev_dir, "mem_info_vram_used")))
        driver_name = (uevent.get("DRIVER") or "").lower()
        if tot_b is None and driver_name != "amdgpu":
            continue
        total_mib = (tot_b // mib) if (tot_b is not None and tot_b > 0) else None
        used_mib = (used_b // mib) if (used_b is not None and used_b >= 0) else None

        dev_id = (_read_sysfs_text(os.path.join(dev_dir, "device")) or "").lower()
        if not dev_id:
            pci_id = uevent.get("PCI_ID") or ""
            if ":" in pci_id:
                _, raw_did = pci_id.split(":", 1)
                raw_did = raw_did.strip().lower()
                if raw_did:
                    dev_id = raw_did if raw_did.startswith("0x") else ("0x" + raw_did)
        known_name, known_arch = _AMD_PCI_DEVICES.get(dev_id, (None, None))
        if dev_id == "0x7550" and total_mib is not None and total_mib >= 28000:
            known_name = "AMD Radeon AI PRO R9700"

        product = _sysfs_clean(_read_sysfs_text(os.path.join(dev_dir, "product_name")))
        name = product or known_name or (("AMD Radeon GPU (%s)" % dev_id) if dev_id else ("AMD Radeon GPU %d" % idx))
        arch_hint = (
            _sysfs_clean(_read_sysfs_text(os.path.join(dev_dir, "gfx_target_version")))
            or known_arch
            or uevent.get("PCI_ID")
        )
        uid = _sysfs_clean(_read_sysfs_text(os.path.join(dev_dir, "unique_id")))
        out.append(dict(
            index=idx,
            uuid=uid,
            name=name,
            cc=None,
            rocm_arch=infer_rocm_arch(name, arch_hint),
            total=total_mib,
            used=used_mib,
            driver="ROCm",
            backend="rocm",
        ))
    return out


def query_rocm_gpus(run=subprocess.run, environ=None):
    """Query AMD ROCm GPUs via rocm-smi, amd-smi, or Linux DRM sysfs ([] when none found)."""
    exe = rocm_smi_path(environ)
    if exe:
        try:
            out = run([exe, "--showproductname", "--showmeminfo", "vram", "--json"],
                      capture_output=True, text=True, timeout=60)
            if out.returncode == 0:
                gs = parse_rocm_smi_json(out.stdout or "")
                if gs:
                    return gs
        except (OSError, subprocess.SubprocessError):
            pass
    aexe = amd_smi_path(environ)
    if aexe:
        for args in ([aexe, "static", "--asic", "--vram", "--json"], [aexe, "list", "--json"]):
            try:
                out = run(args, capture_output=True, text=True, timeout=60)
            except (OSError, subprocess.SubprocessError):
                break
            if out.returncode == 0:
                gs = parse_amd_smi_json(out.stdout or "")
                if gs:
                    return gs
    return query_rocm_sysfs(environ=environ)


def query_gpus(run=subprocess.run, environ=None):
    """Every GPU nvidia-smi (or rocm-smi / amd-smi / Linux sysfs on AMD ROCm) lists ([] for none).  Raises OSError when no SMI tool can be run."""
    env = os.environ if environ is None else environ
    # When a caller passes a custom ``run`` without ``environ`` (e.g. unit tests mocking nvidia-smi),
    # ignore ambient YASAKANI_NVIDIA_SMI=none so mocked nvidia-smi tests always exercise the fallback path.
    honor_nv_env = (environ is not None) or (run is subprocess.run)
    nv_disabled = bool(
        honor_nv_env
        and "YASAKANI_NVIDIA_SMI" in env
        and (env.get("YASAKANI_NVIDIA_SMI") or "").strip().lower() in ("", "none")
    )
    nv_exe = (
        (env.get("YASAKANI_NVIDIA_SMI") or "").strip()
        if (honor_nv_env and "YASAKANI_NVIDIA_SMI" in env and not nv_disabled)
        else "nvidia-smi"
    )
    nv_err = None
    if not nv_disabled:
        fallback = tuple(f for f in GPU_FIELDS if f != "compute_cap")
        for fields in (GPU_FIELDS, fallback):
            try:
                out = run([nv_exe, "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, timeout=60)
            except OSError as ex:
                nv_err = ex
                break
            if out.returncode == 0:
                gs = parse_gpus(out.stdout or "", fields)
                if gs:
                    return gs
                break
    # Honor YASAKANI_NVIDIA_SMI=none test isolation unless ROCm SMI/sysfs is explicitly enabled.
    if (
        nv_disabled
        and "YASAKANI_ROCM_SMI" not in env
        and "YASAKANI_AMD_SMI" not in env
        and "YASAKANI_ROCM_SYSFS" not in env
    ):
        return []
    rocm_gs = query_rocm_gpus(run=run, environ=env)
    if rocm_gs:
        return rocm_gs
    if nv_err is not None:
        raise nv_err
    return []


def gpu_verdict(g):
    """"tested" (the RTX 5090), "other" (runs, not optimized or tested), "small" (under 12 GB), "old" (compute capability below 8.6 except 7.0 Volta)
    or "nocode" (9.x to 11.x, 13 and newer: the engine has no code for it)."""
    cc = g.get("cc")
    if cc is not None and cc != (7, 0) and cc < (8, 6):
        return "old"
    if cc is not None and cc != (7, 0) and not (cc < (9, 0) or cc[0] == 12):
        return "nocode"
    if re.search(r"(^|\s)RTX 5090$", g["name"].strip()) and cc in (None, (12, 0)):
        return "tested"
    if g.get("total") is not None and g["total"] < COMPACT_MIN_TOTAL_MIB:
        return "small"
    return "other"


def pick_gpu(gpus, environ=None):
    """The GPU to use: the one CUDA_VISIBLE_DEVICES (or ROCR/HIP_VISIBLE_DEVICES on AMD ROCm) names first, else the best usable one
    (the RTX 5090 first, then the one with the most memory).  -> (gpu, verdict, pin): ``pin`` is the GPU's UUID to put in
    CUDA_VISIBLE_DEVICES when the PC has more than one NVIDIA GPU (None for single GPU or AMD ROCm)."""
    env = os.environ if environ is None else environ
    rank = {"tested": 0, "other": 1, "small": 2, "nocode": 3, "old": 4}
    if gpus and all(_is_rocm_gpu(g) for g in gpus):
        vis = list(gpus)
        for var in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
            if var not in env:
                continue
            entries = [e.strip() for e in (env.get(var) or "").split(",") if e.strip()]
            nxt = []
            for e in entries:
                if e.isdigit():
                    idx = int(e)
                    if 0 <= idx < len(vis):
                        nxt.append(vis[idx])
                    else:
                        m = [g for g in vis if g["index"] == idx]
                        if len(m) == 1:
                            nxt.append(m[0])
            if nxt:
                vis = nxt
        best = min(vis, key=lambda g: (rank[gpu_verdict(g)], -(g.get("total") or 0), -((g.get("total") or 0) - (g.get("used") or 0))))
        return best, gpu_verdict(best), None
    if "CUDA_VISIBLE_DEVICES" in env:
        first = (env.get("CUDA_VISIBLE_DEVICES") or "").split(",")[0].strip()
        pci = env.get("CUDA_DEVICE_ORDER", "PCI_BUS_ID").strip().upper() == "PCI_BUS_ID"   # the package sets it when not set (0.1.5)
        named = [g for g in gpus if (first.upper().startswith("GPU-") and (g.get("uuid") or "").lower().startswith(first.lower()))
                 or (first.isdigit() and (len(gpus) == 1 or pci) and g["index"] == int(first))]
        if len(named) == 1:
            return named[0], gpu_verdict(named[0]), None
        worst = max(gpus, key=lambda g: (rank[gpu_verdict(g)], -(g.get("total") or 0)))   # not known which: the least able one
        return worst, gpu_verdict(worst), None
    best = min(gpus, key=lambda g: (rank[gpu_verdict(g)], -(g.get("total") or 0), -((g.get("total") or 0) - (g.get("used") or 0))))
    pin = best.get("uuid") if len(gpus) > 1 else None
    return best, gpu_verdict(best), pin


def estimate_context(free_mib, model, tight=False):
    """The context the package will choose (yasakani/gpu.py, choose()): (tokens, head_off); tokens 0 = it does not fit."""
    w, d, h = MODEL_BYTES[model]
    mib = float(1 << 20)
    over = TIGHT_OVERHEAD_MIB if tight else OVERHEAD_MIB[model]
    kv_b = KV5_BYTES_PER_TOKEN if tight else KV_BYTES_PER_TOKEN

    def ctx(files):
        room = free_mib - files / mib - over - MARGIN_MIB
        n = max(0, int(room * mib // kv_b))
        return FULL_CONTEXT if n >= FULL_CONTEXT else (n // CONTEXT_STEP) * CONTEXT_STEP

    with_head = ctx(w + d + h)
    if with_head >= HEAD_OFF_BELOW:
        return with_head, False
    without = ctx(w + d)
    return (without, True) if without > with_head else (with_head, False)


def estimate_gemma4_context(free_mib):
    """The context the package will choose for Gemma 4 31B Dense (yasakani/gpu.py, gemma4_context()): tokens (0 = does not fit)."""
    mib = float(1 << 20)
    room = free_mib - sum(GEMMA4_FILES_BYTES) / mib - GEMMA4_OVERHEAD_MIB - MARGIN_MIB
    n = max(0, int(room * mib // GEMMA4_KV_BYTES_PER_TOKEN))
    return GEMMA4_DEFAULT_CONTEXT if n >= GEMMA4_DEFAULT_CONTEXT else (n // CONTEXT_STEP) * CONTEXT_STEP


# A copy of FAST_AUTO_CAPS of the package (python/yasakani/inkling2.py): auto turns the fast path on for V100 (7.0), RTX 30 (8.6),



def ink2_fast_expected(cc, environ=None):
    """Does the package expect the fast path for a GPU of compute capability ``cc`` ((major, minor) or None)?  As inkling2.py
    fast_expected(): YASAKANI_INK2_FAST on / off, else auto = on for INK2_FAST_AUTO_CAPS (unknown: off)."""
    env = os.environ if environ is None else environ
    mode = (env.get(INK2_FAST_ENV) or "auto").strip().lower()
    return mode == "on" or (mode == "auto" and tuple(cc or ()) in INK2_FAST_AUTO_CAPS)


def ink2_vision_mib():
    """GPU memory (MiB) of the image part with the defaults of chat and serve (yasakani/gpu.py ink2_vision_mib)."""
    n = INK2_VISION_WEIGHTS_BYTES + INK2_VISION_SCRATCH_BYTES + INK2_VISION_SCRATCH_BYTES_PER_TOKEN * INK2_VISION_IMAGE_TOKENS
    n += INK2_VISION_FEATURE_BYTES_PER_ROW * INK2_VISION_REQUEST_FACTOR * INK2_VISION_IMAGE_TOKENS
    return n / float(1 << 20)


def ink2_vision_planned(mdir, image=None, environ=None, engine=None):
    """Will chat and serve load the image part of the Inkling-2 Mini folder ``mdir``?  When the folder has it (ink2_has_image), or
    when the folder is not there yet and the switch ``image`` (INK2_IMAGE) is on (a new download brings it); never when
    YASAKANI_INK2_VISION is off, and with auto (the default) only when the engine library reads images (``engine``; None =
    ENGINE_IMAGE, the engine zip the launcher installs), as yasakani/inkling2.py vision_plan_mib()."""
    env = os.environ if environ is None else environ
    mode = (env.get(INK2_VISION_ENV) or "auto").strip().lower()
    if mode == "off" or (mode != "on" and not (ENGINE_IMAGE if engine is None else engine)):
        return False
    return ink2_has_image(mdir) or bool(image and not os.path.isfile(os.path.join(mdir, "yasakani.json")))


def estimate_ink2_context(free_mib, fast=False, vision=False):
    """The context the package will choose for the Inkling-2 Mini folder (yasakani/gpu.py, ink2_context()); 0 = it does not fit.
    ``fast``: planned for the fast path (chat and serve on an RTX 30, 40 or 50 card); without it the standard path, which
    `yasakani selfcheck` plans with since 0.3.3.  ``vision``: the image part is loaded too (ink2_vision_planned)."""
    over = INK2_OVERHEAD_MIB + (INK2_FAST_OVERHEAD_MIB if fast else 0)
    room = free_mib - sum(INK2_FILES_BYTES) / float(1 << 20) - over - INK2_ROLLBACK_MIB - MARGIN_MIB
    if vision:
        room -= ink2_vision_mib()
    n = max(0, int(room * (1 << 20) // (INK2_FAST_BYTES_PER_POSITION if fast else INK2_BYTES_PER_POSITION)))
    if n >= INK2_DEFAULT_CONTEXT:
        return INK2_DEFAULT_CONTEXT
    n = (n // INK2_CONTEXT_STEP) * INK2_CONTEXT_STEP
    return n if n >= INK2_MIN_CONTEXT else 0


def detect_host_ram():
    """Detect total and available physical Host RAM in MiB without external packages (Windows + Linux/POSIX)."""
    mib = 1 << 20
    if sys.platform == "win32":
        try:
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return {"total_mib": int(st.ullTotalPhys // mib), "available_mib": int(st.ullAvailPhys // mib)}
        except Exception:
            pass
    if os.path.isfile("/proc/meminfo"):
        try:
            vals = {}
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) >= 2 and parts[0].endswith(":"):
                        k = parts[0][:-1]
                        if k in ("MemTotal", "MemAvailable", "MemFree"):
                            vals[k] = int(parts[1])
            if "MemTotal" in vals:
                tot = vals["MemTotal"] // 1024
                avail = vals.get("MemAvailable", vals.get("MemFree", vals["MemTotal"] // 2)) // 1024
                return {"total_mib": tot, "available_mib": avail}
        except Exception:
            pass
    try:
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            psz = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and psz > 0:
                tot = int((pages * psz) // mib)
                return {"total_mib": tot, "available_mib": int(tot * 0.72)}
    except Exception:
        pass
    return None


def plan_qwen4_ple(ram=None, available_ple_files=None):
    """Select Layer-1 PLE N-gram Host RAM tier (.ple8 19.07 GiB / .ple4 9.84 GiB / NVMe mmap).

    - Total RAM >= 30 GiB and available >= 22 GiB (with .ple8): fp8_pinned (.ple8)
    - Total RAM >= 22 GiB and available >= 12 GiB (with .ple4): q4_pinned (.ple4)
    - Total RAM < 22 GiB (e.g. 16 GB PCs) or available < 12 GiB: mmap with smaller .ple4 (10.56 GB)
      so 16 GB RAM PCs never download 20.5 GB .ple8 or OOM.
    """
    r = detect_host_ram() if ram is None else ram
    tot_gib = (r["total_mib"] / 1024.0) if (isinstance(r, dict) and r.get("total_mib") is not None) else None
    avail_gib = (r["available_mib"] / 1024.0) if (isinstance(r, dict) and r.get("available_mib") is not None) else None
    if avail_gib is None and tot_gib is not None:
        avail_gib = tot_gib * 0.72
    has_ple8 = available_ple_files is None or any(str(f).endswith(".ple8") for f in available_ple_files)
    has_ple4 = available_ple_files is None or any(str(f).endswith(".ple4") for f in available_ple_files)
    if avail_gib is None:
        return {"mode": "q4_pinned" if has_ple4 else "mmap",
                "file": ".ple4" if has_ple4 else ".ple8",
                "host_gib": QWEN4_PLE_Q4_GIB if has_ple4 else QWEN4_PLE_MMAP_GIB,
                "pinned": bool(has_ple4)}
    if tot_gib is not None and tot_gib < QWEN4_PLE_FP8_MIN_AVAIL_GIB:
        return {"mode": "mmap", "file": ".ple4" if has_ple4 else ".ple8", "host_gib": QWEN4_PLE_MMAP_GIB, "pinned": False}
    if has_ple8 and avail_gib >= QWEN4_PLE_FP8_MIN_AVAIL_GIB and (tot_gib is None or tot_gib >= 30.0):
        return {"mode": "fp8_pinned", "file": ".ple8", "host_gib": QWEN4_PLE_FP8_GIB, "pinned": True}
    if has_ple4 and avail_gib >= QWEN4_PLE_Q4_MIN_AVAIL_GIB:
        return {"mode": "q4_pinned", "file": ".ple4", "host_gib": QWEN4_PLE_Q4_GIB, "pinned": True}
    return {"mode": "mmap", "file": ".ple4" if has_ple4 else ".ple8", "host_gib": QWEN4_PLE_MMAP_GIB, "pinned": False}


def qwen4_loop_vram_overhead_mib(loop_passes=1):
    """Fixed GPU VRAM overhead (MiB) for Qwen4 LOOPthinking extra passes (adapter + scratch + GDN state + verify)."""
    extra = max(0, int(loop_passes or 1) - 1)
    if extra <= 0:
        return 0.0
    return (
        QWEN4_LOOP_ADAPTER_VRAM_MIB
        + QWEN4_LOOP_SCRATCH_VRAM_MIB
        + extra * (QWEN4_LOOP_FIXED_PER_PASS_MIB + QWEN4_LOOP_VERIFY_PER_PASS_MIB)
    )


def estimate_qwen4_context(free_mib, profile_key, total_mib=None, dflash2=False, vision_q8=False,
                           kv_mode="rotg4", loop_passes=1, os_name=None):
    """Estimate largest Qwen4 RotG4/BF16 context tier fitting ``free_mib`` (mirrors yasakani/qwen4_gpu_plan.py)."""
    prof = QWEN4_PROFILES.get(profile_key)
    if prof is None:
        return 0
    plat = os.name if os_name is None else os_name
    tight_12 = total_mib is not None and total_mib < 14500
    tight_16 = total_mib is not None and 14500 <= total_mib < 22000
    if tight_12:
        overhead = QWEN4_TIGHT_12GB_OVERHEAD_MIB
        margin = QWEN4_TIGHT_12GB_MARGIN_MIB
    elif tight_16:
        overhead = QWEN4_TIGHT_16GB_OVERHEAD_MIB
        extra = QWEN4_LINUX_16GB_EXTRA_MARGIN_MIB if plat != "nt" else 0
        margin = QWEN4_TIGHT_16GB_MARGIN_MIB + extra
    else:
        overhead = QWEN4_OVERHEAD_MIB
        margin = MARGIN_MIB
    extra_passes = max(0, int(loop_passes or 1) - 1)
    is_rotg4 = str(kv_mode or "rotg4").strip().lower() != "bf16"
    per_tok = (
        (QWEN4_ROTG4_BYTES_PER_TOKEN + extra_passes * QWEN4_LOOP_ROTG4_EXTRA_B_PER_TOK)
        if is_rotg4
        else (QWEN4_BF16_BYTES_PER_TOKEN + extra_passes * QWEN4_LOOP_BF16_EXTRA_B_PER_TOK)
    )
    sidecar = QWEN4_ROTG4_SIDECAR_MIB if is_rotg4 else 0.0
    addon_mib = ((QWEN4_DFLASH2_GIB if dflash2 else 0.0) + (QWEN4_VISION_Q8_GIB if vision_q8 else 0.0)) * 1024.0
    loop_fixed_mib = qwen4_loop_vram_overhead_mib(loop_passes)
    fixed = prof["weights_gib"] * 1024.0 + QWEN4_FIXED_STATE_MIB + sidecar + addon_mib + loop_fixed_mib + overhead + margin
    room_mib = float(free_mib) - fixed
    if room_mib <= 0:
        return 0
    raw = int((room_mib * float(1 << 20)) // per_tok)
    if raw < QWEN4_MIN_CONTEXT:
        return 0
    for tier in QWEN4_CONTEXT_TIERS:
        if tier <= raw:
            return tier
    return (raw // QWEN4_CONTEXT_STEP) * QWEN4_CONTEXT_STEP


def plan_qwen4_safe_context(model=None, gpu=None, mdir=None, loop_passes=1, kv_mode="rotg4",
                            dflash2=None, vision_q8=False, ram=None, planner=None):
    """Recalculate safe Qwen4 max_ctx with ``loop_passes=T``.

    Uses ``yasakani.qwen4_gpu_plan.plan_qwen4(..., loop_passes=T)`` when available and accepting
    ``loop_passes``, falling back safely to local ``estimate_qwen4_context(..., loop_passes=T)``
    on standalone branches where ``plan_qwen4`` does not yet expose ``loop_passes``.
    """
    t_passes = max(1, min(LOOP_MAX, int(loop_passes or 1)))
    extra_passes = max(0, t_passes - 1)
    is_rotg4 = str(kv_mode or "rotg4").strip().lower() != "bf16"
    per_tok = (
        (QWEN4_ROTG4_BYTES_PER_TOKEN + extra_passes * QWEN4_LOOP_ROTG4_EXTRA_B_PER_TOK)
        if is_rotg4
        else (QWEN4_BF16_BYTES_PER_TOKEN + extra_passes * QWEN4_LOOP_BF16_EXTRA_B_PER_TOK)
    )
    q4_info = inspect_qwen4_folder(mdir) if mdir else None
    prof_key = None
    if isinstance(model, str) and model in QWEN4_PROFILES:
        prof_key = model
    elif is_qwen4_model_key(model):
        prof_key = MODELS[model]["profile"]
    elif q4_info and q4_info.get("profile"):
        prof_key = q4_info["profile"]

    g = dict(gpu or {})
    total = g.get("total") if g.get("total") is not None else g.get("total_mib")
    used = g.get("used") if g.get("used") is not None else g.get("used_mib")
    default_used = min(800, int(int(total) * 0.04)) if total is not None else 800
    free = max(0, int(total) - (int(used) if used is not None else default_used)) if total is not None else None
    if prof_key is None:
        prof_key = recommend_qwen4_profile(total, free) or "p1_max32"

    weights_bytes = None
    if mdir:
        w_path, _gen = qwen4_installed_weights(mdir, model if is_qwen4_model_key(model) else None)
        if w_path and os.path.isfile(w_path):
            try:
                sz = os.path.getsize(w_path)
                if sz >= (1 << 30):
                    weights_bytes = sz
            except OSError:
                pass

    if dflash2 is None:
        want_df = bool(q4_info and q4_info.get("draft"))
    else:
        want_df = bool(dflash2)
    df_key = "dflash2_q8" if want_df else "off"
    vis_key = "q8" if vision_q8 else "off"

    r = ram if isinstance(ram, dict) else detect_host_ram()
    ram_total = r.get("total_mib") if isinstance(r, dict) else None
    ram_avail = r.get("available_mib") if isinstance(r, dict) else None

    if planner is None:
        try:
            from yasakani.qwen4_gpu_plan import plan_qwen4 as _pkg_plan_qwen4
            planner = _pkg_plan_qwen4
        except Exception:  # noqa: BLE001
            planner = None

    if planner is not None and free is not None:
        supports_lp = False
        try:
            sig = inspect.signature(planner)
            supports_lp = (
                "loop_passes" in sig.parameters
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            )
        except (TypeError, ValueError):
            supports_lp = True
        if supports_lp:
            auto_tight_cushion = (
                QWEN4_AUTO_DRAFT_16GB_CUSHION_MIB
                if (dflash2 is None and total is not None and int(total) < QWEN4_AUTO_DRAFT_TIGHT_MAX_TOTAL_MIB)
                else 0
            )
            for try_df in ((df_key, "off") if df_key != "off" else ("off",)):
                try:
                    try_free = float(free) - (auto_tight_cushion if try_df != "off" else 0)
                    if try_free <= 0:
                        if try_df != "off":
                            continue
                        break
                    plan = planner(
                        vram_total_mib=int(total) if total is not None else None,
                        vram_free_mib=try_free,
                        profile=prof_key,
                        weights_bytes=weights_bytes,
                        kv_mode=kv_mode,
                        drafter=try_df,
                        vision=vis_key,
                        ram_total_mib=ram_total,
                        ram_avail_mib=ram_avail,
                        loop_passes=t_passes,
                    )
                    return {
                        "profile": prof_key,
                        "loop_passes": t_passes,
                        "max_ctx": int(getattr(plan, "max_ctx", 0) or 0),
                        "drafter": try_df,
                        "kv_mode": kv_mode,
                        "kv_bytes_per_tok": int(getattr(plan, "kv_bytes_per_tok", per_tok) or per_tok),
                        "loop_vram_overhead_mib": round(qwen4_loop_vram_overhead_mib(t_passes), 2),
                        "used_planner": True,
                    }
                except TypeError:
                    break
                except Exception:  # noqa: BLE001
                    if try_df == "off":
                        break

    # Standalone-branch safe fallback VRAM context planner (mirrors design_looped_qwen4_ja.md Sec 6.3).
    if free is None:
        ctx = QWEN4_PROFILES.get(prof_key, {}).get("target_ctx", 65536)
        eff_df = df_key
    else:
        eff_df = df_key
        df_free = (
            max(0.0, float(free) - QWEN4_AUTO_DRAFT_16GB_CUSHION_MIB)
            if (want_df and dflash2 is None and total is not None and int(total) < QWEN4_AUTO_DRAFT_TIGHT_MAX_TOTAL_MIB)
            else free
        )
        ctx = estimate_qwen4_context(
            df_free, prof_key, total_mib=total, dflash2=want_df, vision_q8=bool(vision_q8),
            kv_mode=kv_mode, loop_passes=t_passes,
        )
        if ctx < QWEN4_MIN_CONTEXT and want_df:
            eff_df = "off"
            ctx = estimate_qwen4_context(
                free, prof_key, total_mib=total, dflash2=False, vision_q8=bool(vision_q8),
                kv_mode=kv_mode, loop_passes=t_passes,
            )
    return {
        "profile": prof_key,
        "loop_passes": t_passes,
        "max_ctx": int(ctx),
        "drafter": eff_df,
        "kv_mode": kv_mode,
        "kv_bytes_per_tok": int(per_tok),
        "loop_vram_overhead_mib": round(qwen4_loop_vram_overhead_mib(t_passes), 2),
        "used_planner": False,
    }


def recommend_qwen4_profile(total_mib, free_mib=None, dflash2=False, vision_q8=False):
    """Auto-select best Qwen4 production profile (p1_max32 / p2_lnord4 / p3_lnord3 / p4_lnord2) for this GPU."""
    if total_mib is None and free_mib is None:
        return "p1_max32"
    free = float(free_mib) if free_mib is not None else float(total_mib) * 0.95
    ctxs = {k: estimate_qwen4_context(free, k, total_mib=total_mib, dflash2=dflash2, vision_q8=vision_q8)
            for k in QWEN4_PROFILE_ORDER}
    if ctxs["p1_max32"] >= 1048576:
        return "p1_max32"
    if ctxs["p2_lnord4"] >= 262144:
        return "p2_lnord4"
    if ctxs["p3_lnord3"] >= QWEN4_MIN_CONTEXT:
        return "p3_lnord3"
    if ctxs["p4_lnord2"] >= QWEN4_MIN_CONTEXT:
        return "p4_lnord2"
    best = max(QWEN4_PROFILE_ORDER, key=lambda k: ctxs[k])
    return best if ctxs[best] >= QWEN4_MIN_CONTEXT else None


def driver_major(text):
    """616 from nvidia-smi's driver_version "616.92" (580 from "580.65.06"); None when there is no usable value."""
    m = re.fullmatch(r"\s*(\d+)(?:\.\d+)*\s*", text or "")
    return int(m.group(1)) if m else None


def cuda_driver_version(load=None):
    """The newest CUDA version the installed driver supports, from cuDriverGetVersion() of nvcuda.dll / libcuda.so.1
    (13040 = CUDA 13.4); None when it cannot be read.  This only asks the driver library for a number: nothing is started
    on the GPU.  ``load`` (for the tests) returns the library object."""
    try:
        import ctypes
        if load is None:
            if is_windows():
                lib = ctypes.WinDLL(os.path.join(os.environ.get("SystemRoot") or r"C:\Windows", "System32", "nvcuda.dll"))
            elif is_linux():
                lib = None
                for so in ("libcuda.so.1", "libcuda.so"):
                    try:
                        lib = ctypes.CDLL(so)
                        break
                    except OSError:
                        continue
                if lib is None:
                    return None
            else:
                return None
        else:
            lib = load()
        v = ctypes.c_int(0)
        if lib.cuDriverGetVersion(ctypes.byref(v)) != 0 or v.value <= 0:
            return None
        return int(v.value)
    except Exception:  # noqa: BLE001 - no driver library, unsupported platform, ...: not known
        return None


def driver_label(driver, cuda, lang="en"):
    """What the messages show: the driver version and the newest CUDA version the driver supports (not the engine's), e.g.
    "616.92, supports up to CUDA 13.4" / "616.92、CUDA 13.4 まで対応", "ROCm", "supports up to CUDA 12.8" or "?"."""
    if isinstance(driver, str) and driver.strip().lower().startswith("rocm"):
        return driver.strip()
    parts = [driver] if driver else []
    if cuda:
        v = "%d.%d" % (cuda // 1000, (cuda % 1000) // 10)
        parts.append(("CUDA %s まで対応" if lang == "ja" else "supports up to CUDA %s") % v)
    return ("、" if lang == "ja" else ", ").join(parts) or "?"


def driver_verdict(driver, cuda=None):
    """"ok", "old" (older than the R580 branch, or a driver for CUDA 12 or older: the engine cannot start on it) or "unknown" (neither
    nvidia-smi's driver_version nor cuDriverGetVersion() gave a number).  AMD ROCm drivers always return "ok"."""
    if isinstance(driver, str) and driver.strip().lower().startswith("rocm"):
        return "ok"
    checks = []
    major = driver_major(driver)
    if major is not None:
        checks.append(major >= MIN_DRIVER)
    if cuda:
        checks.append(cuda >= MIN_CUDA_DRIVER_API)
    if not checks:
        return "unknown"
    return "ok" if all(checks) else "old"


