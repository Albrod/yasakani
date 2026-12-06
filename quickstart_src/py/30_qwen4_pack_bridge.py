# ---- Qwen4 pack runtime delegation (single source: python/yasakani/qwen4_pack.py)
# @EMBEDDED_QWEN4_PACK@
try:
    from yasakani import qwen4_pack as _qp
except ImportError:
    _qp = _load_embedded_module("_yasakani_embedded_qwen4_pack", _EMBEDDED_QWEN4_PACK_SOURCE)


def is_qwen4_model_key(model):
    """True when ``model`` is one of the 4 registered Qwen4-35B-A3B tiers in MODELS."""
    return isinstance(model, str) and model in MODELS and MODELS[model].get("arch") == QWEN4_ARCH


def model_fits_vram(model, total_mib=None, quality_fits=None, speed_fits=None, max32_fits=None):
    """VRAM tier check for all registered models (including the 4 Qwen4-35B-A3B tiers)."""
    if model not in MODELS:
        return False
    if total_mib is not None:
        if quality_fits is None:
            quality_fits = total_mib >= QUALITY_MIN_TOTAL_MIB
        if speed_fits is None:
            speed_fits = total_mib >= MIN_TOTAL_MIB
        if max32_fits is None:
            max32_fits = total_mib >= FULL_CONTEXT_MIN_TOTAL_MIB
    else:
        if quality_fits is None:
            quality_fits = True
        if speed_fits is None:
            speed_fits = True
        if max32_fits is None:
            max32_fits = True
    if is_qwen4_model_key(model):
        req = MODELS[model].get("min_vram_mib", COMPACT_MIN_TOTAL_MIB)
        if total_mib is not None:
            return total_mib >= req
        if req >= FULL_CONTEXT_MIN_TOTAL_MIB:
            return bool(max32_fits and quality_fits)
        if req >= 19000:
            return bool(quality_fits)
        if req >= MIN_TOTAL_MIB:
            return bool(speed_fits)
        return True
    return bool(quality_fits or (speed_fits and model == "speed") or model == "light")


def qwen4_v2_upgrade_gib(model_key):
    """Exact GiB of the standalone v2 weights file (*-v2.yskn) required to upgrade a legacy v1 Qwen4 tier."""
    if not is_qwen4_model_key(model_key):
        return None
    m = MODELS[model_key]
    wb = m.get("weights_bytes")
    if isinstance(wb, (int, float)) and wb > 0:
        return round(float(wb) / float(1 << 30), 2)
    prof = QWEN4_PROFILES.get(m.get("profile") or "")
    return round(float(prof["weights_gib"]), 2) if prof else None


def _qwen4_v2_weights_ready(mdir, model_key):
    """True when ``mdir`` already contains the target tier's v2 weights file (``*-v2.yskn``)."""
    if not mdir or not is_qwen4_model_key(model_key):
        return False
    wf = MODELS[model_key].get("weights_file")
    if not wf:
        return False
    dst = os.path.join(mdir, wf)
    if _qwen4_file_size_ok(dst, wf):
        return True
    return os.path.isfile(dst) and _read_magic4(dst) in QWEN4_CONTAINER_MAGICS


def qwen4_shared_dir(storage_dir):
    """Shared Qwen4 sidecars directory strictly outside ``<storage_dir>/models/``."""
    return _qp.qwen4_shared_dir(storage_dir)


def select_qwen4_ple_file(ram=None):
    """Pick ``qwen4.ple8`` (20.5 GB) only when Host RAM supports fp8_pinned (>=22 GiB avail & >=30 GiB total); else ``qwen4.ple4`` (10.6 GB)."""
    ple = plan_qwen4_ple(ram=ram)
    return QWEN4_ADDON_FILES["ple8"] if ple.get("file") == ".ple8" else QWEN4_ADDON_FILES["ple4"]


def qwen4_ple_cli_args(mdir=None, ram=None, environ=None):
    """Return ``["--ple-mode", "mmap"]`` when Host RAM requires mmap (e.g. <22 GiB total RAM), unless overridden by env."""
    env = os.environ if environ is None else environ
    if (env.get("YASAKANI_Q4_PLE_MODE") or "").strip():
        return []
    avail_ple = None
    if mdir and os.path.isdir(mdir):
        qinfo = inspect_qwen4_folder(mdir)
        if qinfo:
            files = [f for f in (qinfo.get("ple8"), qinfo.get("ple4")) if f]
            if files:
                avail_ple = files
    ple = plan_qwen4_ple(ram=ram, available_ple_files=avail_ple)
    if ple.get("mode") == "mmap":
        return ["--ple-mode", "mmap"]
    return []


def _qwen4_file_size_ok(path, filename):
    return _qp.qwen4_file_size_ok(path, filename, hf_files=QWEN4_HF_FILES)


def reverse_seed_qwen4_shared(storage_dir, target_files=None, verify_sha=True, progress=None, cancel_event=None, link_fn=os.link):
    """Scan existing folders under ``<storage_dir>/models/*`` and seed matching Qwen4 sidecars into ``<storage_dir>/qwen4_shared/``."""
    return _qp.reverse_seed_qwen4_shared(
        storage_dir,
        target_files=target_files,
        verify_sha=verify_sha,
        progress=progress,
        cancel_event=cancel_event,
        link_fn=link_fn,
        cancel_exc=SetupCancelled,
        hf_files=QWEN4_HF_FILES,
        shared_all_files=QWEN4_SHARED_ALL_FILES,
    )


def _find_reverse_seed_candidate(storage_dir, filename):
    """Return an existing file under ``<storage_dir>/models/*`` matching ``filename`` and expected byte size, or None."""
    return _qp.find_reverse_seed_candidate(storage_dir, filename, hf_files=QWEN4_HF_FILES)


def _existing_qwen4_sidecar_present(storage_dir, mdir, filename):
    """True when ``filename`` already exists in ``qwen4_shared/``, ``mdir``, or any local ``models/*`` folder."""
    return _qp._existing_sidecar_present(storage_dir, mdir, filename, hf_files=QWEN4_HF_FILES)


def plan_qwen4_download(storage_dir, model_key, ram=None, include_dflash2=True, include_vision=True, upgrade_v2=False):
    """Compute exact files to download, reverse-seed, or reuse from ``qwen4_shared/`` for a Qwen4 tier."""
    return _qp.plan_qwen4_download(
        storage_dir,
        model_key,
        ram=ram,
        ple_selector=select_qwen4_ple_file,
        include_dflash2=include_dflash2,
        include_vision=include_vision,
        upgrade_v2=upgrade_v2,
        models=MODELS,
        hf_files=QWEN4_HF_FILES,
        addon_files=QWEN4_ADDON_FILES,
        shared_base_files=QWEN4_SHARED_BASE_FILES,
    ).to_dict()


def link_qwen4_sidecars(storage_dir, mdir, filenames, link_fn=os.link):
    """Hardlink shared Qwen4 files from ``<storage_dir>/qwen4_shared/`` into ``mdir``."""
    return _qp.link_qwen4_sidecars(
        storage_dir,
        mdir,
        filenames,
        link_fn=link_fn,
        large_shared_files=QWEN4_LARGE_SHARED_FILES,
    )


def write_qwen4_manifest(mdir, model_key, rel_paths=None, sha256_map=None, ple_file=None, dflash2_file=None,
                         vision_file=None, selfcheck_src=None, storage_dir=None):
    """Write a complete ``yasakani.json`` manifest for a Qwen4-35B-A3B tier folder (and copy ``selfcheck.json`` if present)."""
    return _qp.write_qwen4_manifest(
        mdir,
        model_key,
        rel_paths=rel_paths,
        sha256_map=sha256_map,
        ple_file=ple_file,
        dflash2_file=dflash2_file,
        vision_file=vision_file,
        selfcheck_src=selfcheck_src,
        storage_dir=storage_dir,
        models=MODELS,
        hf_files=QWEN4_HF_FILES,
        addon_files=QWEN4_ADDON_FILES,
        shared_all_files=QWEN4_SHARED_ALL_FILES,
        arch=QWEN4_ARCH,
    )


def qwen4_hf_file_url(filename, repo=QWEN4_HF_REPO):
    return "https://huggingface.co/%s/resolve/main/%s" % (repo, filename)


def fetch_qwen4_model(ui, storage_dir, model, mdir, ram=None, include_dflash2=True, include_vision=True,
                      fetch=None, progress_cb=None, cancel_event=None, link_fn=os.link, verify_sha=True,
                      environ=None, upgrade_v2=False):
    """Download a Qwen4-35B-A3B tier with zero-duplicate shared sidecars, reverse-seeding, disk check, and SHA-256 verification."""
    fetch_fn = download if fetch is None else fetch
    env_map = os.environ if environ is None else environ
    var_exact = TEST_MODEL_SRC + model.upper()
    var_norm = TEST_MODEL_SRC + re.sub(r"[^A-Z0-9]+", "_", model.upper())
    src = env_map.get(var_exact) or env_map.get(var_norm)
    if src:
        used_var = var_exact if env_map.get(var_exact) else var_norm
        ui.say("model_test_src", p=src, v=used_var)
        copy_model_files(src, mdir)
        if not os.path.isfile(os.path.join(mdir, "yasakani.json")) or upgrade_v2:
            write_qwen4_manifest(mdir, model, storage_dir=storage_dir)
        return 0

    def emit(**kw):
        if progress_cb is not None:
            progress_cb(**kw)

    def on_verify_prog(done, total, pct, fname):
        emit(phase="verifying", verify_file=fname, verify_pct=round(pct, 1),
             bytes_done=done, bytes_total=total, percent=round(pct, 1),
             mbps=0.0, speed_mbps=0.0, eta_sec=None, eta_s=None,
             message="Verifying %s (%.0f%%)..." % (fname, pct))

    # 1. Reverse-seed any existing sidecars from local <storage_dir>/models/* into <storage_dir>/qwen4_shared/
    emit(phase="linking", percent=0.0, message="Scanning local Qwen4 folders for reusable shared files...")
    reverse_seed_qwen4_shared(storage_dir, verify_sha=verify_sha, progress=on_verify_prog,
                              cancel_event=cancel_event, link_fn=link_fn)

    # 2. Plan net download & check free disk space BEFORE downloading anything
    plan = plan_qwen4_download(storage_dir, model, ram=ram,
                               include_dflash2=include_dflash2, include_vision=include_vision,
                               upgrade_v2=upgrade_v2)
    to_dl = plan["files_to_download"]
    net_total = plan["net_download_bytes"]
    try:
        free_bytes = shutil.disk_usage(storage_dir).free
    except OSError:
        free_bytes = None
    if free_bytes is not None and free_bytes < plan["required_free_bytes"]:
        need_gb = max(1, int(round(plan["required_free_bytes"] / 1e9)))
        raise RuntimeError(
            self_or_ui_disk_msg(ui, need_gb, free_bytes, plan["required_free_bytes"])
        )

    # 3. Download missing files (shared sidecars -> qwen4_shared/, weights -> mdir/)
    os.makedirs(mdir, exist_ok=True)
    os.makedirs(plan["shared_dir"], exist_ok=True)
    tracker = MovingSpeedTracker()
    tracker.reset(0)
    completed_bytes = 0
    files_total = len(to_dl)
    downloaded_items = []
    if to_dl:
        ui.say("model_get", r=plan["repo"], g="%.1f" % (net_total / 1e9))
    for idx, item in enumerate(to_dl):
        if cancel_event is not None and cancel_event.is_set():
            raise SetupCancelled("cancelled")
        fn = item["filename"]
        dst = item["dest"]
        url = qwen4_hf_file_url(fn, repo=plan["repo"])
        base_done = completed_bytes

        def on_file_prog(fdone, ftotal, _fmbps, _feta, _fn=fn, _base=base_done, _idx=idx):
            agg_done = _base + fdone
            mbps, eta = tracker.update(agg_done, net_total)
            pct = min(99.9, (agg_done * 100.0 / net_total)) if net_total > 0 else 100.0
            emit(
                phase="downloading",
                current_file=_fn,
                files_done=_idx,
                files_total=files_total,
                bytes_done=agg_done,
                bytes_total=net_total,
                percent=round(pct, 1),
                mbps=round(mbps, 2),
                speed_mbps=round(mbps, 2),
                eta_sec=(round(eta, 1) if eta is not None else None),
                eta_s=(round(eta, 1) if eta is not None else None),
                verify_file=None,
                verify_pct=0.0,
                message="Downloading %s (%d/%d)..." % (_fn, _idx + 1, files_total),
            )

        emit(phase="downloading", current_file=fn, files_done=idx, files_total=files_total,
             bytes_done=completed_bytes, bytes_total=net_total,
             percent=round((completed_bytes * 100.0 / net_total) if net_total > 0 else 0.0, 1),
             message="Downloading %s (%d/%d)..." % (fn, idx + 1, files_total))
        fetch_fn(url, dst, progress=on_file_prog, cancel_event=cancel_event)
        completed_bytes += os.path.getsize(dst) if os.path.isfile(dst) else item["size_bytes"]
        downloaded_items.append(item)

    # 4. SHA-256 verification of downloaded files with live progress
    verified_shas = {}
    if verify_sha and downloaded_items:
        for item in downloaded_items:
            fn = item["filename"]
            dst = item["dest"]
            want_sha = item["sha256"]
            got_sha = sha256_of_progress(dst, progress=on_verify_prog, cancel_event=cancel_event, filename=fn)
            if want_sha and got_sha.lower() != want_sha.lower():
                try:
                    os.remove(dst)
                except OSError:
                    pass
                raise RuntimeError("SHA-256 mismatch for %s (expected %s, got %s)" % (fn, want_sha[:16], got_sha[:16]))
            verified_shas[fn] = got_sha.lower()

    # 5. Link shared sidecars into mdir (hardlink, falling back to ../../qwen4_shared/<file> for large sidecars)
    emit(phase="linking", percent=98.0, mbps=0.0, speed_mbps=0.0, eta_sec=0.0, eta_s=0.0,
         verify_file=None, verify_pct=100.0, message="Linking shared Qwen4 sidecars...")
    rel_paths = link_qwen4_sidecars(storage_dir, mdir, plan["shared_files"], link_fn=link_fn)

    # 6. Generate valid yasakani.json (and copy selfcheck.json if available)
    write_qwen4_manifest(
        mdir, model, rel_paths=rel_paths, sha256_map=verified_shas,
        ple_file=plan["ple_file"], dflash2_file=plan["dflash2_file"],
        vision_file=plan["vision_file"], storage_dir=storage_dir,
    )
    return 0


def self_or_ui_disk_msg(ui, need_gb, free_bytes, req_bytes):
    free_gib = free_bytes / float(1 << 30)
    req_gib = req_bytes / float(1 << 30)
    base = ui.t("disk_short", n=need_gb) if ui is not None else ("Not enough free disk space (need %d GB)." % need_gb)
    return "%s (free %.1f GiB, required %.1f GiB)" % (base, free_gib, req_gib)


def fetch_model(ui, vpy, env, model, mdir, call=subprocess.call, environ=None, storage_dir=None, ram=None,
                progress_cb=None, cancel_event=None, fetch=None, upgrade_v2=False):
    """Step 5: downloads ``model`` into ``mdir`` (once more without Xet when the first try fails).  -> 0, or the exit code of the
    download.  Tests only: when the environment has TEST_MODEL_SRC + the model's name in capitals, the files of that folder are
    linked or copied instead and Hugging Face is not asked."""
    if is_qwen4_model_key(model):
        sdir = storage_dir or os.path.dirname(os.path.dirname(os.path.abspath(mdir)))
        try:
            return fetch_qwen4_model(
                ui, sdir, model, mdir, ram=ram, fetch=(download if fetch is None else fetch),
                progress_cb=progress_cb, cancel_event=cancel_event, environ=environ,
                upgrade_v2=upgrade_v2,
            )
        except SetupCancelled:
            raise
        except Exception as e:  # noqa: BLE001
            print("%s: %s" % (type(e).__name__, e), flush=True)
            return 1
    var = TEST_MODEL_SRC + model.upper()
    src = (os.environ if environ is None else environ).get(var)
    if src:
        ui.say("model_test_src", p=src, v=var)
        try:
            copy_model_files(src, mdir)
        except OSError as e:
            print("%s: %s" % (type(e).__name__, e), flush=True)
            return 1
        return 0
    m = MODELS[model]
    ui.say("model_get", r=m["repo"], g=m.get("get_gb") or m["need_gb"] - 1)
    os.makedirs(mdir, exist_ok=True)
    cmd = download_command(vpy, model, mdir)
    rc = call(cmd, env=env)
    if rc != 0:
        ui.say("retry_dl")
        env2 = dict(env)
        env2["HF_HUB_DISABLE_XET"] = "1"
        rc = call(cmd, env=env2)
    return rc


def is_inkling2_dir(mdir):
    """True when the model folder is an Inkling-2 folder of the package ("architecture": "inkling2" in its yasakani.json)."""
    try:
        with open(os.path.join(mdir, "yasakani.json"), encoding="utf-8") as f:
            return json.load(f).get("architecture") == "inkling2"
    except (OSError, ValueError, AttributeError):
        return False


def read_manifest(mdir):
    """yasakani.json of ``mdir`` as a dict ({} when it is missing or not a JSON object)."""
    try:
        with open(os.path.join(mdir, "yasakani.json"), encoding="utf-8") as f:
            m = json.load(f)
        return m if isinstance(m, dict) else {}
    except (OSError, ValueError):
        return {}


def ink2_has_image(mdir):
    """True when the folder's yasakani.json names an image file ("vision") and that file is there with its size."""
    v = read_manifest(mdir).get("vision")
    if not isinstance(v, dict) or not isinstance(v.get("file"), str) or os.path.basename(v["file"]) != v["file"]:
        return False
    try:
        return os.path.getsize(os.path.join(mdir, v["file"])) == v.get("size")
    except OSError:
        return False


IMAGE_CODE = ("import sys\nfrom huggingface_hub import hf_hub_download\n"
              "for name in sys.argv[4:]:\n"
              "    hf_hub_download(repo_id=sys.argv[1], filename=name, revision=sys.argv[3], local_dir=sys.argv[2])\n")


def image_files_command(vpy, image, ddir):
    """The command that downloads the files of ``image`` (INK2_IMAGE) at its revision into ``ddir``."""
    return [vpy, "-c", IMAGE_CODE, MODELS["inkling2"]["repo"], ddir, image["revision"]] + sorted(image["files"])


def check_image_files(ddir, image, mdir):
    """The files of ``image`` in ``ddir``: each has the pinned size and SHA-256, the new yasakani.json names the image file with
    its pinned values, and its text weights and drafter are those of the folder ``mdir`` (compared in the two yasakani.json files;
    the weights are not read).  -> None, or what is wrong."""
    for name, (size, sha) in sorted(image["files"].items()):
        p = os.path.join(ddir, name)
        if not os.path.isfile(p):
            return "%s: missing" % name
        if os.path.getsize(p) != size:
            return "%s: %d bytes, expected %d" % (name, os.path.getsize(p), size)
        got = sha256_of(p)
        if got != sha:
            return "%s: SHA-256 %s, expected %s" % (name, got, sha)
    new, old = read_manifest(ddir), read_manifest(mdir)
    v, (size, sha) = new.get("vision") or {}, image["files"][INK2_IMAGE_FILE]
    if not isinstance(v, dict) or (v.get("file"), v.get("size"), v.get("sha256")) != (INK2_IMAGE_FILE, size, sha):
        return "yasakani.json: the image file is not listed as expected"
    for key in ("weights", "drafter"):
        a, b = new.get(key) or {}, old.get(key) or {}
        if not isinstance(a, dict) or not isinstance(b, dict) or not a.get("sha256") \
                or (a.get("file"), a.get("size"), a.get("sha256")) != (b.get("file"), b.get("size"), b.get("sha256")):
            return "yasakani.json: the %s differ from this folder's" % key
    return None


def fetch_image_files(ui, vpy, env, image, ddir, call=subprocess.call, environ=None):
    """Downloads the files of ``image`` into the empty folder ``ddir`` (once more without Xet when the first try fails).  -> 0, or
    the exit code.  Tests only: TEST_MODEL_SRC + "INKLING2" names a folder the files are copied from (Hugging Face is not asked)."""
    var = TEST_MODEL_SRC + "INKLING2"
    src = (os.environ if environ is None else environ).get(var)
    os.makedirs(ddir, exist_ok=True)
    if src:
        ui.say("model_test_src", p=src, v=var)
        try:
            for name in sorted(image["files"]):
                shutil.copyfile(os.path.join(src, name), os.path.join(ddir, name))
        except OSError as e:
            print("%s: %s" % (type(e).__name__, e), flush=True)
            return 1
        return 0
    cmd = image_files_command(vpy, image, ddir)
    rc = call(cmd, env=env)
    if rc != 0:
        ui.say("retry_dl")
        env2 = dict(env)
        env2["HF_HUB_DISABLE_XET"] = "1"
        rc = call(cmd, env=env2)
    return rc


IMAGE_OLD_SUFFIX = ".before-image"                     # a copy of a file of the folder while install_image_files() replaces it


def image_download_dir(home):
    """The download folder of the files of INK2_IMAGE (offer_image_part()): removed after each install and by the repair."""
    return os.path.join(home, "downloads", "inkling2_image")


def image_install_order(image):
    """The files of ``image`` in the order install_image_files() handles them: the image file first (the old yasakani.json does
    not name it), then the other files, yasakani.json last."""
    files = image["files"]
    first = [INK2_IMAGE_FILE] if INK2_IMAGE_FILE in files else []
    last = ["yasakani.json"] if "yasakani.json" in files else []
    return first + sorted(n for n in files if n not in first + last) + last


def install_image_files(ddir, image, mdir, replace=os.replace, copy=shutil.copy2, remove=os.remove):
    """Puts the checked files of ``image`` from ``ddir`` into ``mdir``, all or nothing.  Every file keeps its real name at every
    instant: yasakani.json is never missing, also when the process is stopped between two steps.

    1. Each file the folder already has is copied to its backup name (name + IMAGE_OLD_SUFFIX, through a temporary name + ".tmp"),
       in the order of image_install_order(): the backup of yasakani.json is made last.  No file of the folder changes here.
    2. Each new file replaces the file of the folder with one os.replace (atomic on NTFS and on Linux), in the same order: the
       image file first (the old yasakani.json does not name it), then NOTICE and README.md, yasakani.json last.  Only between
       the first and the last of these three replaces (the time of two renames) are NOTICE or README.md new while yasakani.json
       is old: the folder loads as before, and a ``yasakani verify`` in that moment would call NOTICE or README.md different.
    3. The backup of yasakani.json is removed: from here the install counts as done (see repair_image_install()).  Then the
       other backups and the download notes of Hugging Face for the replaced files are removed (a later download of the folder
       then fetches only those again).

    When a step before 3 fails or is interrupted (any exception, Ctrl+C too), every old file is put back straight from its
    backup with one os.replace, the new files that had no old file go back to ``ddir``, and the exception goes on.  Once the
    new yasakani.json is in, the old one comes back first (copied from its backup, which stays until the end), and only then do
    the new files leave.  A file that cannot be put back is named in an OSError ("; not put back: ..."); the backup of
    yasakani.json is then kept, so that the next start puts the folder back (repair_image_install()).  When the new
    yasakani.json stays so, the new files stay with it (named too): the manifest never names a file that is not there.  ``replace``, ``copy``, ``remove``: os.replace, shutil.copy2 and
    os.remove (tests: stand-ins that fail)."""
    done = []                                           # [name, backed up, moved in]
    try:
        for name in image_install_order(image):
            dst = os.path.join(mdir, name)
            done.append([name, False, False])
            if os.path.isfile(dst):
                copy(dst, dst + IMAGE_OLD_SUFFIX + ".tmp")
                replace(dst + IMAGE_OLD_SUFFIX + ".tmp", dst + IMAGE_OLD_SUFFIX)
                done[-1][1] = True
        for entry in done:
            replace(os.path.join(ddir, entry[0]), os.path.join(mdir, entry[0]))
            entry[2] = True
        if done and done[-1][:2] == ["yasakani.json", True]:
            remove(os.path.join(mdir, "yasakani.json" + IMAGE_OLD_SUFFIX))
    except BaseException as e:
        left, new = [], []
        last = done.pop() if done and done[-1][0] == "yasakani.json" else None
        swap = last is not None and last[1] and last[2]                  # the new yasakani.json is in, its backup is there
        for name, had, moved in reversed(done):
            if swap and moved and not had:              # a file the old yasakani.json does not name: after it
                new.append(name)
            elif not _put_back(ddir, mdir, name, had, moved, replace, remove):
                left.append(name)
        if swap:
            man = os.path.join(mdir, last[0])
            if left:
                left.insert(0, last[0])
            else:                                       # the old one back by a copy: its backup stays the mark until the end
                try:
                    copy(man + IMAGE_OLD_SUFFIX, man + IMAGE_OLD_SUFFIX + ".tmp")
                    replace(man + IMAGE_OLD_SUFFIX + ".tmp", man)
                except OSError:
                    left.insert(0, last[0])
            if left:                                    # the new yasakani.json stays: so do the files it names
                left += new
            else:
                left += [n for n in new if not _put_back(ddir, mdir, n, False, True, replace, remove)]
                if not left:
                    _put_back(ddir, mdir, last[0], True, False, replace, remove)     # removes the backup: done
        elif last is not None and (left or not _put_back(ddir, mdir, last[0], last[1], last[2], replace, remove)):
            if last[2]:                                 # its backup stays: the next start puts the whole folder back
                left.insert(0, last[0])
        if left and isinstance(e, OSError):
            raise OSError("%s; not put back: %s" % (e, ", ".join(left))) from e
        raise
    for name, had, _moved in done:
        old = [os.path.join(mdir, name + IMAGE_OLD_SUFFIX)] if had and name != "yasakani.json" else []
        for p in old + [os.path.join(mdir, ".cache", "huggingface", "download", name + ".metadata")]:
            try:
                if os.path.isfile(p):
                    remove(p)
            except OSError:
                pass


def _put_back(ddir, mdir, name, had, moved, replace, remove):
    """install_image_files(), one file on the way back: the old file straight from its backup (one os.replace over the new one),
    or the new file back to ``ddir`` when the folder had no old one.  -> False when the file could not be put back."""
    dst = os.path.join(mdir, name)
    if moved:
        try:
            if had:
                replace(dst + IMAGE_OLD_SUFFIX, dst)
            else:
                replace(dst, os.path.join(ddir, name))
        except OSError:
            return False
    for p in ([dst + IMAGE_OLD_SUFFIX] if had and not moved else []) + [dst + IMAGE_OLD_SUFFIX + ".tmp"]:
        try:                                            # the file itself is unchanged: a backup left is removed at the next start
            if os.path.isfile(p):
                remove(p)
        except OSError:
            pass
    return True


def repair_image_install(mdir, image=None, ddir=None, replace=os.replace, remove=os.remove):
    """At each start, for the Inkling-2 Mini folder of the home: finishes what an install_image_files() that was stopped (the
    window closed, the power lost) left behind.  The backup of yasakani.json decides:
    - It is there: the install had not reached its step 3.  It is undone: every backup is put back over its file (yasakani.json
      last, so that a repair that is stopped too is done again at the next start), then an image file without a backup (one the
      install moved in) is removed.  The folder is the old one again (text only), and the question comes again.  Undoing is
      the safe way: the backups are whole copies (they get their name only once complete), while the new NOTICE and README.md
      may be gone with the download folder.
    - It is not there: nothing had changed yet, or the install was done.  The backups left are removed (one whose file is
      missing, as an earlier candidate of 0.3.5 could leave, is put back instead).
    Temporary copies (+ ".tmp") are removed in both cases.  Only the backup and temporary names of the files of ``image``
    (INK2_IMAGE) are looked at: any other file of the folder is never touched.  When something was left, the download folder
    ``ddir`` of that install (image_download_dir()) is removed too.  -> "undone", "cleaned", "left" (a backup could not be put
    back or removed: it stays for the next start, and no image question is asked in this run), or None when nothing was left
    (also when the switch is off).  No OSError is raised."""
    image = INK2_IMAGE if image is None else image
    own = image_install_order(image) if image else []
    tmps = [n for n in own if os.path.isfile(os.path.join(mdir, n + IMAGE_OLD_SUFFIX + ".tmp"))]
    backups = [n for n in own if os.path.isfile(os.path.join(mdir, n + IMAGE_OLD_SUFFIX))]     # yasakani.json last
    if not tmps and not backups:
        return None
    for n in tmps:
        try:
            remove(os.path.join(mdir, n + IMAGE_OLD_SUFFIX + ".tmp"))
        except OSError:
            pass
    undo = "yasakani.json" in backups
    got = "undone" if undo else "cleaned"
    for name in backups:
        dst = os.path.join(mdir, name)
        try:
            if undo or not os.path.isfile(dst):
                replace(dst + IMAGE_OLD_SUFFIX, dst)
            else:
                remove(dst + IMAGE_OLD_SUFFIX)
        except OSError:
            got = "left"
            break
    if got == "undone" and INK2_IMAGE_FILE not in backups:
        try:
            if os.path.isfile(os.path.join(mdir, INK2_IMAGE_FILE)):
                remove(os.path.join(mdir, INK2_IMAGE_FILE))
        except OSError:
            pass
    if ddir and os.path.isdir(ddir):                    # up to 0.64 GB of the stopped install: not needed any more
        shutil.rmtree(ddir, ignore_errors=True)
    return got


def offer_image_part(ui, st, save, vpy, env, home, mdir, ask_now, forced, image=None, call=subprocess.call, environ=None,
                     yes=False):
    """Step 5 for an Inkling-2 Mini folder without the image file while the switch is on: asks once whether to get it, Enter
    alone is yes (``forced``: START.cmd --image-file, no question; ``yes``: --yes answers it).  A no is kept in the state: later
    starts say one line.  When the question cannot be asked (``ask_now`` False, or no keyboard) the line is said and nothing is
    kept.  Keys typed before the question and still waiting in the console are dropped first (flush_keys()): an Enter pressed
    during the long steps before must not answer yes to a download.  A failed download or check leaves the folder as it was
    (text only); a failed or interrupted install puts back the old files (install_image_files()), and what it could not put back
    or what a stopped process left is put back at the next start (repair_image_install()).  -> True when the image file was put
    in place."""
    image = INK2_IMAGE if image is None else image
    if not image or not is_inkling2_dir(mdir):
        return False
    if ink2_has_image(mdir):
        if forced:
            ui.say("img_have")
        return False
    size = image["files"][INK2_IMAGE_FILE][0]
    gb = "%.2f" % (sum(s for s, _ in image["files"].values()) / 1e9)
    if not forced:
        if not ask_now or st.get("ink2_image_no") == image["revision"]:
            ui.say("img_later", g=gb)
            return False
        if not yes:
            flush_keys()
        ans = "y" if yes else ask(ui.t("img_ask", g=gb), "y", eof="")
        if not ans:
            ui.say("img_later", g=gb)
            return False
        if ans.lower() not in ("y", "yes"):
            st["ink2_image_no"] = image["revision"]
            save()
            ui.say("img_later", g=gb)
            return False
    st.pop("ink2_image_no", None)
    save()
    if shutil.disk_usage(home).free < size + (1 << 30):
        ui.say("img_disk", g=gb)
        return False
    ddir = image_download_dir(home)
    if os.path.isdir(ddir):
        shutil.rmtree(ddir, ignore_errors=True)
    try:
        ui.say("img_get", g=gb)
        rc = fetch_image_files(ui, vpy, env, image, ddir, call=call, environ=environ)
        if rc != 0:
            ui.say("img_fail", e="exit code %d" % rc)
            return False
        bad = check_image_files(ddir, image, mdir)
        if bad:
            ui.say("img_bad", e=bad)
            return False
        install_image_files(ddir, image, mdir)
    except OSError as e:
        ui.say("img_fail", e="%s: %s" % (type(e).__name__, e))
        return False
    finally:
        shutil.rmtree(ddir, ignore_errors=True)
    ui.say("img_done")
    return True


def _read_magic4(path):
    return _qp.read_magic4(path)


def is_qwen4_model_dir(path):
    """True when ``path`` is a Qwen4-35B-A3B model folder (yasakani.json, config.json, or ``YQK4``/``YQ4\\0`` container)."""
    return _qp.is_qwen4_model_dir(path, arch=QWEN4_ARCH)


def _is_v2_qwen4_weights_name(name):
    return _qp.is_v2_qwen4_weights_name(name)


def _qwen4_weights_sort_key(fn):
    return _qp.qwen4_weights_sort_key(fn)


def _infer_qwen4_profile_key(meta, weights_path):
    return _qp.infer_qwen4_profile_key(meta, weights_path, profiles=QWEN4_PROFILES, profile_order=QWEN4_PROFILE_ORDER)


def inspect_qwen4_folder(path):
    """Inspect a local Qwen4-35B-A3B model folder (weights profile, .ple8/.ple4, DFlash2, Vision YQV4, tokenizer)."""
    return _qp.inspect_qwen4_folder(
        path,
        ple_planner=plan_qwen4_ple,
        profiles=QWEN4_PROFILES,
        profile_order=QWEN4_PROFILE_ORDER,
        arch=QWEN4_ARCH,
    )


def qwen4_installed_weights(mdir, model_key=None):
    """Return ``(weights_path, generation)`` for an installed Qwen4 folder (preferring v2 over preserved legacy v1)."""
    return _qp.qwen4_installed_weights(
        mdir,
        model_key,
        models=MODELS,
        ple_planner=plan_qwen4_ple,
        profiles=QWEN4_PROFILES,
        profile_order=QWEN4_PROFILE_ORDER,
        arch=QWEN4_ARCH,
    )


def qwen4_folder_bootable(mdir, model_key=None):
    """True when ``mdir`` already has a runnable Qwen4 install (v2 or preserved legacy v1) with ``yasakani.json``."""
    return _qp.qwen4_folder_bootable(
        mdir,
        model_key,
        models=MODELS,
        ple_planner=plan_qwen4_ple,
        profiles=QWEN4_PROFILES,
        profile_order=QWEN4_PROFILE_ORDER,
        arch=QWEN4_ARCH,
    )


def discover_qwen4_folders(home):
    """Scan ``<home>/models/*`` for locally present Qwen4-35B-A3B model folders."""
    return _qp.discover_qwen4_folders(
        home,
        ple_planner=plan_qwen4_ple,
        profiles=QWEN4_PROFILES,
        profile_order=QWEN4_PROFILE_ORDER,
        arch=QWEN4_ARCH,
    )


def _unfit_reasons(model_key, total_mib, free_mib, min_vram_gb=None):
    """Return ``(unfit_reason_en, unfit_reason_ja)`` explaining why a model does not fit this GPU."""
    tot_gb = (total_mib / 1024.0) if total_mib is not None else None
    free_gib = (free_mib / 1024.0) if free_mib is not None else None
    if min_vram_gb is not None and total_mib is not None:
        if tot_gb < min_vram_gb - 1.5:
            return (
                "Requires %d GB GPU VRAM (this GPU has %.1f GB)." % (min_vram_gb, tot_gb),
                "%d GB 以上の GPU VRAM が必要です（この GPU は %.1f GB）。" % (min_vram_gb, tot_gb),
            )
    if free_gib is not None:
        return (
            "Not enough free GPU VRAM now (%.1f GiB free; close other GPU apps and click Re-scan)." % free_gib,
            "現在の GPU 空きメモリが不足しています（空き %.1f GiB。他の GPU アプリを閉じて再スキャンしてください）。" % free_gib,
        )
    return (
        "Does not fit available GPU VRAM.",
        "利用可能な GPU VRAM に収まりません。",
    )


def build_qwen4_profiles(home=None, gpu=None, ram=None):
    """Build the 4 production Qwen4-35B-A3B profiles (32/24/16/12 GB) with VRAM+Host RAM auto-planning & folder detection."""
    g = dict(gpu or {})
    total = g.get("total") if g.get("total") is not None else g.get("total_mib")
    used = g.get("used") if g.get("used") is not None else g.get("used_mib")
    default_used = min(800, int(int(total) * 0.04)) if total is not None else 800
    free = max(0, int(total) - (int(used) if used is not None else default_used)) if total is not None else None
    r = detect_host_ram() if ram is None else ram
    ple = plan_qwen4_ple(r)
    rec = recommend_qwen4_profile(total, free)
    detected = discover_qwen4_folders(home)
    by_prof = {}
    for d in detected:
        if d.get("profile") and d["profile"] not in by_prof:
            by_prof[d["profile"]] = d
    out = []
    for key in QWEN4_PROFILE_ORDER:
        p = QWEN4_PROFILES[key]
        mkey = p.get("model_key") or QWEN4_PROFILE_TO_MODEL.get(key)
        if free is not None:
            est_ctx = estimate_qwen4_context(free, key, total_mib=total)
            addons_ctx = estimate_qwen4_context(free, key, total_mib=total, dflash2=True, vision_q8=True)
            fits = est_ctx >= QWEN4_MIN_CONTEXT
        else:
            est_ctx = p["target_ctx"]
            addons_ctx = p["target_ctx"]
            fits = True
        local = by_prof.get(key)
        if not fits:
            unfit_en, unfit_ja = _unfit_reasons(mkey or key, total, free, min_vram_gb=p["target_vram_gb"])
        else:
            unfit_en, unfit_ja = "", ""
        if home and mkey:
            dl_plan = plan_qwen4_download(home, mkey, ram=r)
            net_gib = 0.0 if local is not None else dl_plan["net_download_gib"]
            sh_note = dl_plan["shared_note"]
            sh_note_ja = dl_plan["shared_note_ja"]
        else:
            ple_sz = QWEN4_PLE_FP8_GIB if ple["file"] == ".ple8" else QWEN4_PLE_Q4_GIB
            net_gib = 0.0 if local is not None else round(p["weights_gib"] + ple_sz + QWEN4_DFLASH2_GIB + QWEN4_VISION_Q8_DISK_GIB, 2)
            sh_note = "Shared sidecars (PLE/DFlash2/Vision) stored once in qwen4_shared/ and reused across tiers."
            sh_note_ja = "共通ファイル（PLE・DFlash2・Vision）は qwen4_shared/ に 1 回だけ保存され、他のティアで再利用されます。"
        out.append({
            "key": key,
            "model_key": mkey,
            "code": p["code"],
            "repo": p["repo"],
            "file": p["file"],
            "addon_files": dict(QWEN4_ADDON_FILES),
            "weights_gib": p["weights_gib"],
            "base_vram_gib": p["base_vram_gib"],
            "vram_1m_df_gib": p["vram_1m_df_gib"],
            "target_vram_gb": p["target_vram_gb"],
            "moe": p["moe"],
            "core": p["core"],
            "fits": fits,
            "unfit_reason": unfit_en,
            "unfit_reason_ja": unfit_ja,
            "shared_note": sh_note,
            "shared_note_ja": sh_note_ja,
            "net_download_gib": net_gib,
            "recommended": (key == rec),
            "est_context": est_ctx if fits else 0,
            "addons_context": addons_ctx if fits else 0,
            "addons_fit": addons_ctx >= QWEN4_MIN_CONTEXT,
            "ple_mode": ple["mode"],
            "ple_file": ple["file"],
            "ple_host_gib": ple["host_gib"],
            "dflash2_gib": QWEN4_DFLASH2_GIB,
            "vision_q8_disk_gib": QWEN4_VISION_Q8_DISK_GIB,
            "vision_q8_gib": QWEN4_VISION_Q8_GIB,
            "installed": local is not None,
            "weights_generation": local.get("weights_generation") if local is not None else None,
            "v2_upgrade_available": bool(local is not None and local.get("weights_generation") == "v1"),
            "v2_upgrade_gib": qwen4_v2_upgrade_gib(mkey) if (local is not None and local.get("weights_generation") == "v1") else None,
            "local_dir": local["name"] if local is not None else None,
            "has_dflash2": bool(local and local.get("draft")),
            "has_vision": bool(local and local.get("vision")),
            "loop_supported": True,
            "loop_arch": "qwen4",
            "loop_layer_labels": {"1": "40L", "2": "56L", "3": "72L"},
            "loop_size_mb": QWEN4_LOOP_SIZE_MB,
            "loop_repo": QWEN4_LOOP_REPO_ID,
            "loop_license": QWEN4_LOOP_LICENSE,
            "loop_default_omega": float(QWEN4_LOOP_DEFAULT_OMEGA),
        })
    return out

