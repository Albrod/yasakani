def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="YASAKANI quickstart")
    ap.add_argument("--model", choices=sorted(MODELS),
                    help="skip the question: quality, speed, max, light, inkling2 (Inkling-2 Mini, experimental), "
                         "gemma4 (Gemma 4 31B, 3-bit, experimental), or Qwen4-35B-A3B tiers "
                         "(qwen4-35b-a3b-max-quality-32gb / quality-24gb / balanced-16gb / compact-12gb)")
    ap.add_argument("--model-dir", help="use this model folder instead of downloading one")
    ap.add_argument("--engine-zip", help="use this engine zip instead of downloading it (its SHA-256 is still checked)")
    ap.add_argument("--harness-zip", help="use this DeepSeek Harness zip when starting the integrated agent screen")
    ap.add_argument("--home", help="where to keep everything (default: the folder of this file)")
    ap.add_argument("--action", choices=ACTIONS, default="auto",
                    help="what to do after the checks.  auto (default): open the page in the browser at once when the chosen "
                         "model passed the checks in an earlier run, else show the menu; menu = always show the menu; "
                         "web = the page in the browser (chat, speed test, API address, model switch, quit button); "
                         "compare = look-ahead on and off; update = look for a new version now and install it after a yes "
                         "(with --yes without asking); rollback = put back the start files of the version before the last update")
    ap.add_argument("--menu", action="store_true",
                    help="show the menu instead of opening the page in the browser at once (the same as --action menu; "
                         "an --action given as well wins)")
    ap.add_argument("--no-update-check", action="store_true",
                    help="turn the automatic check for a new version off (kept in quickstart_state.json)")
    ap.add_argument("--update-check", action="store_true", help="turn the automatic check for a new version on again")
    ap.add_argument("--update-dev-base", metavar="URL",
                    help="development only: look for updates at http://127.0.0.1:<port> (a test server on this computer) "
                         "instead of GitHub")
    ap.add_argument("--web-port", type=int,
                    help="with the page in the browser: the port to try first (an update keeps the page's port)")
    ap.add_argument("--no-browser", action="store_true",
                    help="with the page in the browser: do not open a browser window (the address is printed)")
    ap.add_argument("--web-test", action="store_true",
                    help="start the page in the browser, wait for the model, check the page once and stop")
    ap.add_argument("--lang", choices=("ja", "en"), help="language of the messages (default: the Windows display language)")
    ap.add_argument("--yes", action="store_true", help="answer yes to questions (the update question only with --action update)"
                    + ("; also the question about the image file of Inkling-2 Mini" if INK2_IMAGE else ""))
    ap.add_argument("--skip-checks", action="store_true", help="do not run info / verify / selfcheck")
    ap.add_argument("--skip-driver-check", action="store_true",
                    help="do not stop when the NVIDIA driver is older than 580 (the engine will most likely not start)")
    ap.add_argument("--loop", type=int, choices=tuple(range(1, LOOP_MAX + 1)), metavar="1..3", default=None,
                    help="LOOPthinking mode passes (Qwen4 40L/56L/72L & Qwen3.8 64L/80L/96L): 1 (standard, default), 2 (balanced), or 3 (accurate)")
    if INK2_IMAGE:                                      # only while the switch is on: the help of 0.3.4 stays as it was
        ap.add_argument("--image-file", action="store_true",
                        help="Inkling-2 Mini: download the one more file for image input now (also after a no to the question)")
    a = ap.parse_args(argv)
    a.image_file = bool(getattr(a, "image_file", False))
    if a.web_test:
        a.action = "web"
    elif a.menu and a.action == "auto":
        a.action = "menu"
    return a


def main(argv=None):
    a = parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="replace")
        except Exception:
            pass
    ui = Ui(a.lang or ui_language())
    print()
    ui.say("banner", v=QS_VERSION)
    print(REPO_URL)

    if not platform_supported():
        ui.say("not_windows")
        return 2
    if sys.version_info < (3, 10):
        ui.say("old_python", v=sys.version.split()[0])
        return 2
    home = os.path.abspath(a.home or os.path.dirname(os.path.abspath(__file__)))
    home_ascii, home_mode = resolve_ascii_runtime_path(home)
    if home_mode == "short":
        ui.say("path_short_ok", p=home_ascii)
        home = home_ascii
    elif home_mode != "ascii":
        ui.say("bad_path", p=home)
        return 2
    os.makedirs(home, exist_ok=True)
    state_path = os.path.join(home, "quickstart_state.json")
    st = load_state(state_path)
    storage_dir = get_storage_dir(home, st)
    n = 7

    def save():
        save_state(state_path, st)

    # updates: the folder of the start files, where they come from, and the arguments the next quickstart.py gets
    qs_dir = os.path.dirname(os.path.abspath(__file__))
    if is_linux():
        ensure_linux_start_sh(qs_dir)
    st["quickstart_dir"] = qs_dir                       # `yasakani update` finds the launcher through this
    if a.no_update_check or a.update_check:
        st["update_check"] = not a.no_update_check
        ui.say("upd_off" if a.no_update_check else "upd_on")
    save()
    try:
        src = UpdateSource(a.update_dev_base)
    except UpdateError as e:
        print(e)
        return 2
    if src.dev:
        ui.say("upd_dev", u=src.base)

    def after_args(action, web_port=None):
        out = ["--action", action, "--lang", ui.lang]
        for flag, val in (("--home", a.home), ("--model-dir", a.model_dir), ("--update-dev-base", a.update_dev_base)):
            if val:
                out += [flag, val]
        for flag, on in (("--skip-checks", a.skip_checks), ("--skip-driver-check", a.skip_driver_check), ("--yes", a.yes),
                         ("--no-browser", a.no_browser or action == "web")):
            if on:
                out.append(flag)
        if web_port:
            out += ["--web-port", str(web_port)]
        return out

    if a.action == "update":                            # before the checks of this computer: they are the new version's job
        rel = update_check(ui, st, save, src, force=True)
        if not rel:
            return 0
        rc = apply_update(ui, qs_dir, rel, src, update_answered(a), after_args("none"), st, save)
        return 0 if rc is None else rc
    if a.action == "rollback":
        return apply_rollback(ui, qs_dir, st, save, a.yes, after_args("none"))

    # 1. this computer
    ui.step(1, n, "s_check")
    print("Python %s" % sys.version.split()[0])
    try:
        gpus = query_gpus()
    except (OSError, subprocess.SubprocessError):
        ui.say("no_smi")
        return 2
    if not gpus:
        ui.say("no_gpu")
        return 2
    for g in gpus:
        arch_s = ("%d.%d" % g["cc"]) if g.get("cc") else (g.get("rocm_arch") or ("ROCm" if _is_rocm_gpu(g) else "?"))
        ui.say("gpu_is", g=g["name"], c=arch_s, t=g["total"] if g["total"] is not None else "?")
    gpu, verdict, pin = pick_gpu(gpus)
    is_rocm = _is_rocm_gpu(gpu)
    if len(gpus) > 1:
        ui.say("gpu_pick", n=len(gpus), g=gpu["name"])
    if verdict == "old":
        ui.say("gpu_old", c="%d.%d" % gpu["cc"])
        return 2
    if verdict == "nocode":
        ui.say("gpu_nocode", c="%d.%d" % gpu["cc"])
        return 2
    if verdict == "small":
        ui.say("gpu_small", t=gpu["total"])
        return 2
    ui.say("gpu_tested" if verdict == "tested" else "gpu_other")
    cuda = None if is_rocm else cuda_driver_version()
    dv, dlabel = driver_verdict(gpu["driver"], cuda), driver_label(gpu["driver"], cuda, ui.lang)
    if dv == "old":                                     # before anything is downloaded: the engine cannot start on this driver
        if not a.skip_driver_check:
            ui.say("driver_old", d=dlabel)
            return 2
        ui.say("driver_skip", d=dlabel)
    elif dv == "unknown":
        ui.say("driver_unknown")
    else:
        ui.say("driver_ok", d=dlabel)
    speed_fits = gpu["total"] is None or gpu["total"] >= MIN_TOTAL_MIB
    quality_fits = gpu["total"] is None or gpu["total"] >= QUALITY_MIN_TOTAL_MIB
    max32_fits = gpu["total"] is None or gpu["total"] >= FULL_CONTEXT_MIN_TOTAL_MIB
    gpu_watch = GpuWatch(gpu)                           # the page shows this GPU's memory while it is open

    # 2. model
    ui.step(2, n, "s_model")
    ok = st.setdefault("models_ok", {})
    model = a.model
    if not speed_fits and not a.model_dir:
        if model in MODELS and not model_fits_vram(model, total_mib=gpu["total"]):
            ui.say("light_no")
            return 2
        if not model:
            model = "light"
            ui.say("light_only")
    elif not quality_fits and not a.model_dir:
        if model in MODELS and not model_fits_vram(model, total_mib=gpu["total"]):
            ui.say("quality_no")
            return 2
        if not model:
            model = "speed"
            ui.say("speed_only")
    elif not max32_fits and not a.model_dir:
        if model in MODELS and not model_fits_vram(model, total_mib=gpu["total"]):
            ui.say("q4_vram_32")
            return 2
    # --action auto: straight to the page in the browser when this model passed the checks in an earlier run, else as the menu
    was_auto = (a.action == "auto")
    direct = direct_start(a.action, model or st.get("model"), ok, a.model_dir)
    if a.action == "auto":
        a.action = "web" if direct else "menu"
    setup_reopen = None
    if (was_auto and not direct and not a.yes and not a.no_browser and not a.model and not a.model_dir
            and not st.get("model") and not ok
            and (sys.stdin is not None and sys.stdin.isatty())
            and read_page()[0] is not None):
        wiz = SetupManager(ui, a, home, state_path, st, save, gpu, gpu_watch, verdict, cuda, pin, qs_dir)
        wrc, wmodel, wloop, wport = run_setup_wizard(ui, a, wiz, gpu_watch)
        if wrc == QUIT_RC:
            return 0
        if wrc != 0 or not wmodel:
            return wrc or 1
        st = load_state(state_path)
        ok = st.setdefault("models_ok", {})
        model = wmodel
        if wloop and wloop > 1:
            st["loop_passes"] = wloop
        a.action = "web"
        setup_reopen = wport
    if not model:
        prev = st.get("model") or "quality"
        if a.yes or a.model_dir or a.action != "menu":
            model = prev
        else:
            d = {name: key for key, name in MODEL_KEYS.items()}.get(prev, "1")
            model = MODEL_KEYS.get(ask(ui.t("pick", d=d), d), "quality")

    def context_note(used, quiet=None):
        """On cards that do not keep the full context: the context the package will choose with ``used`` MiB in use.  Inkling-2
        Mini on every card, when its context would be shorter than the folder's 32,768 tokens or it does not fit.  -> the context
        of Inkling-2 Mini (``quiet`` = that one: said only when it differs), else None."""
        if gpu["total"] is None or used is None or a.model_dir:
            return None
        if model == "inkling2":                 # the context of chat and serve: the fast path on RTX 30 / 40 / 50 cards (0.3.4)
            n_ctx = estimate_ink2_context(gpu["total"] - used, fast=ink2_fast_expected(gpu.get("cc")),
                                          vision=ink2_vision_planned(os.path.join(storage_dir, "models", model), INK2_IMAGE))
            if n_ctx == quiet:
                pass
            elif n_ctx <= 0:
                ui.say("ctx_short", u=used)
            elif n_ctx < INK2_DEFAULT_CONTEXT:
                ui.say("ctx_ink", n="{:,}".format(n_ctx))
            return n_ctx
        if is_qwen4_model_key(model):
            prof_k = MODELS[model]["profile"]
            n_ctx = estimate_qwen4_context(gpu["total"] - used, prof_k, total_mib=gpu["total"])
            if n_ctx < MIN_CONTEXT:
                ui.say("ctx_short", u=used)
            elif n_ctx < QWEN4_PROFILES[prof_k]["target_ctx"]:
                ui.say("ctx_qwen4", n="{:,}".format(n_ctx))
            return n_ctx
        if gpu["total"] >= FULL_CONTEXT_MIN_TOTAL_MIB:
            return
        if model == "gemma4":
            n_ctx = estimate_gemma4_context(gpu["total"] - used)
            if n_ctx < MIN_CONTEXT:
                ui.say("ctx_short", u=used)
            elif n_ctx < GEMMA4_DEFAULT_CONTEXT:
                ui.say("ctx_gemma4", n="{:,}".format(n_ctx))
            return
        n_ctx, head_off = estimate_context(gpu["total"] - used, model, tight=(gpu["total"] < MIN_TOTAL_MIB and model == "light"))
        if n_ctx < MIN_CONTEXT:
            ui.say("ctx_short", u=used)
        else:
            ui.say("ctx_auto", n="{:,}".format(n_ctx))
            if head_off:
                ui.say("ctx_head")

    storage_dir = get_storage_dir(home, st)
    mdir = os.path.abspath(a.model_dir) if a.model_dir else os.path.join(storage_dir, "models", model)
    mdir_ascii, mdir_mode = resolve_ascii_runtime_path(mdir)
    if mdir_mode == "short":
        mdir = mdir_ascii
    elif mdir_mode != "ascii":
        ui.say("bad_path", p=mdir)
        return 2
    q4_picked = inspect_qwen4_folder(mdir) if a.model_dir else None
    ui.say("picked", m=q4_picked["model_id"] if q4_picked else ui.t("m_" + model))
    # an install of the image file of Inkling-2 Mini that was stopped (window closed, power lost): finished or undone first,
    # so that the note below counts the folder as the repair leaves it
    fixed = repair_image_install(mdir, ddir=image_download_dir(home)) if model == "inkling2" and not a.model_dir else None
    if fixed == "undone":
        ui.say("img_undone")
    noted = context_note(gpu["used"])
    have_model = os.path.isfile(os.path.join(mdir, "yasakani.json"))
    if a.model_dir or have_model:
        need = 2
    elif is_qwen4_model_key(model):
        q4_dl_plan = plan_qwen4_download(storage_dir, model)
        need = max(2, int(round(q4_dl_plan["required_free_bytes"] / 1e9)))
    else:
        need = MODELS[model]["need_gb"]
    free = shutil.disk_usage(storage_dir).free / 1e9
    ui.say("disk", f=free, n=need)
    if free < need:
        ui.say("disk_short", n=need)
        return 2
    if not a.model_dir:
        st["model"] = model
        save_state(state_path, st)

    # 3. engine
    ui.step(3, n, "s_engine")
    edir = os.path.join(home, "engine")
    q4_only_so = None
    if is_linux():
        dll = find_linux_engine_lib(home, qs_dir, prefer_hip=is_rocm)
        pkg_dir = find_linux_package_dir(home, qs_dir)
        if os.path.isfile(dll):
            ui.say("engine_have")
        elif is_qwen4_model_dir(mdir) or is_qwen4_model_key(model):
            q4_so = find_qwen4_engine_lib(home, qs_dir=qs_dir, prefer_hip=is_rocm)
            if q4_so and os.path.isfile(q4_so):
                q4_only_so = q4_so
                ui.say("engine_have")
            else:
                ui.say("linux_engine_missing", p=dll)
                return 3
        else:
            ui.say("linux_engine_missing", p=dll)
            return 3
    else:
        dll = os.path.join(edir, "yskn.dll")
        pkg_dir = edir
        if st.get("engine_sha") == ENGINE_SHA256 and os.path.isfile(dll) and os.path.isfile(os.path.join(edir, "pyproject.toml")):
            ui.say("engine_have")
        else:
            local = a.engine_zip or os.path.join(home, ENGINE_ZIP)
            if os.path.isfile(local):
                ui.say("engine_local", z=os.path.basename(local))
                zpath, fetched = local, False
            else:
                os.makedirs(os.path.join(home, "downloads"), exist_ok=True)
                zpath, fetched = os.path.join(home, "downloads", ENGINE_ZIP), True
                ui.say("engine_get", u=ENGINE_URL)
                try:
                    download(ENGINE_URL, zpath)
                except Exception as e:  # network errors of any kind
                    ui.say("dl_fail", e="%s: %s" % (type(e).__name__, e))
                    return 3
            got = sha256_of(zpath)
            if got != ENGINE_SHA256:
                if fetched:
                    os.remove(zpath)
                ui.say("sha_bad", e=ENGINE_SHA256, a=got)
                return 3
            ui.say("sha_ok")
            if os.path.isdir(edir) and not remove_tree(edir, say=lambda: ui.say("engine_wait")):
                ui.say("engine_busy", p=edir)        # the state still names the engine before: the next start tries again
                return 3
            safe_extract(zpath, edir)
            st["engine_sha"], st["venv_ok"] = ENGINE_SHA256, False
            save_state(state_path, st)

    # 4. environment
    ui.step(4, n, "s_venv")
    vdir = os.path.join(home, "venv")
    vpy = venv_python(vdir)
    extras = None                       # True / False: installed now with / without ENGINE_EXTRAS (install_package)
    linux_fp = ""
    if is_linux():
        need_venv, linux_fp = linux_venv_needs_update(vpy, pkg_dir, st)
    else:
        need_venv = not (st.get("venv_ok") and os.path.isfile(vpy))
    if not need_venv:
        if is_linux() and linux_fp and st.get("linux_pkg_fp") != linux_fp:
            st["linux_pkg_fp"] = linux_fp
            save_state(state_path, st)
        ui.say("venv_have")
    else:
        if not os.path.isfile(vpy):
            subprocess.check_call([sys.executable, "-m", "venv", vdir])
        extras = install_package(ui, vpy, pkg_dir, call=subprocess.call)
        if extras is None:
            ui.say("pip_fail")
            return 4
        st["venv_ok"] = True
        if is_linux() and linux_fp:
            st["linux_pkg_fp"] = linux_fp
        save_state(state_path, st)

    env = prepare_download_env(os.environ, storage_dir)
    if not is_linux() or os.path.isfile(dll):
        env["YASAKANI_DLL"] = dll
    elif os.path.basename(env.get("YASAKANI_DLL") or "").startswith(("libyskn_qwen4", "yskn_qwen4")):
        env.pop("YASAKANI_DLL", None)
    env["YASAKANI_MODEL_DIR"] = mdir
    if q4_only_so and not (env.get("YASAKANI_QWEN4_DLL") or "").strip():
        env["YASAKANI_QWEN4_DLL"] = q4_only_so
    elif (is_qwen4_model_dir(mdir) or is_qwen4_model_key(model)) and not (env.get("YASAKANI_QWEN4_DLL") or "").strip():
        q4_lib = find_qwen4_engine_lib(home, dll=dll, qs_dir=qs_dir, environ=env, prefer_hip=is_rocm)
        if q4_lib:
            env["YASAKANI_QWEN4_DLL"] = q4_lib
    if pin:
        env["CUDA_VISIBLE_DEVICES"] = pin            # more than one GPU: the engine runs on the GPU checked in step 1

    # 5. model files
    ui.step(5, n, "s_dl")
    got = st.setdefault("models_downloaded", {})
    fresh = not (
        a.model_dir
        or (got.get(model) and have_model)
        or (is_qwen4_model_key(model) and qwen4_folder_bootable(mdir, model))
    )
    if not fresh:
        if not a.model_dir and not got.get(model) and have_model:
            got[model] = True
            save_state(state_path, st)
        ui.say("model_have", p=mdir)
    else:
        rc = fetch_model(ui, vpy, env, model, mdir, storage_dir=storage_dir)
        if rc != 0:
            ui.say("dl_fail", e="exit code %d" % rc)
            return 5
        got[model] = True
        save_state(state_path, st)
    if is_qwen4_model_dir(mdir) and not (env.get("YASAKANI_QWEN4_DLL") or "").strip():
        q4_lib = find_qwen4_engine_lib(home, dll=dll, qs_dir=qs_dir, environ=env, prefer_hip=is_rocm)
        if q4_lib:
            env["YASAKANI_QWEN4_DLL"] = q4_lib
    asked = False                       # the image file was asked for and is there (offer_image_part, or --image-file)
    if a.image_file and (a.model_dir or model != "inkling2"):
        ui.say("img_not_dir" if a.model_dir else "img_not_model")
    elif model == "inkling2" and INK2_IMAGE and not a.model_dir and (a.image_file or not fresh) and fixed != "left":
        # a folder of 0.3.2 to 0.3.4: the image file is offered once (not when the page's update started this run: the
        # page waits for the server and nobody looks at this window)
        asked = offer_image_part(ui, st, save, vpy, env, home, mdir, ask_now=not (a.action == "web" and a.web_port),
                                 forced=a.image_file, yes=a.yes) or a.image_file
    if model == "inkling2" and INK2_IMAGE:
        # image input needs Pillow in the environment (ENGINE_EXTRAS): not checked when step 4 installed it just now.  The image
        # file was asked for (the yes answer, or --image-file): one try to add Pillow.  Without Pillow, one line says so here,
        # after the downloads (a line of step 4 has scrolled away by now)
        if extras is not True and ink2_has_image(mdir) and not pillow_ok(vpy, call=subprocess.call):
            added = False
            if asked:
                ui.say("pillow_add")
                added = add_pillow(vpy, call=subprocess.call) == 0
            if not added:
                ui.say("pillow_need", p=vpy)
        # once the image file is in place (the install above, or a download of the image revision into a folder that step 2
        # counted without it: the state file was lost) the server loads it too: the note of step 2 is said again when it changes
        context_note(gpu["used"], quiet=noted)
    elif is_qwen4_model_dir(mdir):
        q4_cur = inspect_qwen4_folder(mdir)
        if extras is not True and q4_cur and q4_cur.get("vision") and not pillow_ok(vpy, call=subprocess.call):
            ui.say("pillow_add")
            if add_pillow(vpy, call=subprocess.call, env=env) != 0:
                ui.say("pillow_need", p=vpy)

    def yk(cmd, *extra):
        args = [vpy, "-m", "yasakani", cmd, "--model-dir", mdir]
        if cmd != "verify":
            eff_dll = resolve_command_dll(mdir, dll, home=home, qs_dir=qs_dir, environ=env)
            if eff_dll:
                args += ["--dll", eff_dll]
        if cmd in ("serve", "chat", "bench", "selfcheck") and is_qwen4_model_dir(mdir) and "--ple-mode" not in extra:
            args += qwen4_ple_cli_args(mdir, environ=env)
        args += list(extra)
        print()
        ui.say("run", c=cmd)
        return subprocess.call(args, env=env)

    def checks_done():
        return bool(a.skip_checks or (ok.get(model) and not a.model_dir))

    def run_checks():
        """info, verify and selfcheck for the model in use, unless it passed them before.  -> 0, or the exit code to end with."""
        if checks_done():
            ui.say("checks_skipped" if a.skip_checks else "checks_done")     # #18: --skip-checks never ran them
            return 0
        q4_dir = is_qwen4_model_dir(mdir)
        differs = False
        skipped = []
        for cmd in ("info", "verify", "selfcheck"):
            if cmd == "selfcheck":
                ui.say("load_note")
            rc = yk(cmd)
            if rc == 2 and q4_dir and cmd in ("verify", "selfcheck"):
                skipped.append(cmd)
                ui.say("q4_check_skip", c=cmd)
                continue
            if rc == 3 and cmd == "selfcheck" and verdict != "tested":
                differs = True
            elif rc == 1 and cmd == "selfcheck" and verdict != "tested":   # 0.1.4: the predictions or the self-consistency failed
                ui.say("selfcheck_fail_other", rc=rc, r=REPO_URL)
                return 6
            elif rc != 0:
                ui.say("check_fail", c=cmd, rc=rc, r=REPO_URL)
                return 6
        print()
        if differs:
            ui.say("checks_other")
        if skipped:
            ui.say("q4_checks_partial", s=", ".join(skipped))
        elif not differs:
            ui.say("checks_ok")
        if not a.model_dir:
            ok[model] = True
            save_state(state_path, st)
        return 0

    envfile = os.path.join(home, "yasakani_env.sh" if is_linux() else "yasakani_env.cmd")

    def write_env():
        write_yasakani_env_file(
            envfile, dll, mdir, vdir, model, env,
            pin=pin, loop_passes=loop_passes, loop_path=loop_path,
        )

    cur_is_q4 = bool(is_qwen4_model_key(model) or is_qwen4_model_dir(mdir))
    cur_loop_ok = is_loop_supported_model(model, is_qwen4=cur_is_q4, mdir=mdir) and (not a.model_dir or cur_is_q4)
    loop_passes = int(a.loop if a.loop is not None else (st.get("loop_passes") or 1))
    if not (1 <= loop_passes <= LOOP_MAX) or not cur_loop_ok:
        loop_passes = 1
    loop_path = find_loop_adapter_for_model(home, model=model, model_dir=mdir, is_qwen4=cur_is_q4) if cur_loop_ok else None
    if loop_passes > 1 and not loop_path:
        loop_path, ok_lp = ensure_loop_adapter(ui, home, model=model, model_dir=mdir, is_qwen4=cur_is_q4)
        if not ok_lp:
            loop_passes = 1

    # 6. checks
    ui.step(6, n, "s_verify")
    rc = run_checks()
    if rc:
        return rc
    write_env()

    # 7. use it
    ui.step(7, n, "s_menu")
    print(ui.t("support", u=SUPPORT_URL, r=REPO_URL))
    action = a.action
    pending = None                                      # a newer release this launcher knows of (offered once, then in the chat page)

    def check_now(result):                              # the page's "check for updates": as menu item 7, also with --no-update-check
        rel = update_check(ui, st, save, src, force=True, result=result)
        if rel:
            ui.say("upd_page", o=QS_VERSION, n=rel["version"])
        return rel

    if action == "menu" or direct:
        print()
        pending = update_check(ui, st, save, src, disabled=check_disabled(a, st))
        if pending and action == "menu":
            rc = apply_update(ui, qs_dir, pending, src, update_answered(a), after_args("menu"), st, save)
            if rc is not None:
                return rc
        elif pending:                                   # the direct start asks nothing here: the page shows its update button
            ui.say("upd_page", o=QS_VERSION, n=pending["version"])
    if direct:
        ui.say("direct", m=ui.t("m_" + model))
    while True:
        if action == "menu":
            cmd = menu_choice(ui)
        else:
            cmd = None if action == "none" else action
        if not cmd:
            break
        if cmd == "update":
            rel = update_check(ui, st, save, src, force=True)
            if rel:
                rc = apply_update(ui, qs_dir, rel, src, update_answered(a), after_args("menu"), st, save)
                if rc is not None:
                    return rc
            continue
        if cmd == "web":
            reopen = setup_reopen
            setup_reopen = None
            while True:                                 # once more for every model or loop mode the page switches to
                storage_dir = get_storage_dir(home, st)
                inst = [] if a.model_dir else installed_models(storage_dir, got, quality_fits, speed_fits=speed_fits, max32_fits=max32_fits, total_mib=gpu["total"])
                avail = [] if a.model_dir else compatible_models(quality_fits, speed_fits=speed_fits, max32_fits=max32_fits, total_mib=gpu["total"])
                cur_is_q4 = bool(is_qwen4_model_key(model) or is_qwen4_model_dir(mdir))
                cur_lp_ok = is_loop_supported_model(model, is_qwen4=cur_is_q4, mdir=mdir) and (not a.model_dir or cur_is_q4)
                loop_path = find_loop_adapter_for_model(home, model=model, model_dir=mdir, is_qwen4=cur_is_q4) if cur_lp_ok else None
                eff_lp = loop_passes if (cur_lp_ok and loop_path) else 1
                live_setup = SetupManager(ui, a, home, state_path, st, save, gpu, gpu_watch, verdict, cuda, pin, qs_dir,
                                          baseline_used_mib=gpu.get("used"))
                rc = run_web(ui, a, vpy, env, mdir, dll, model, pending, gpu_watch, inst, reopen, check_now, available=avail,
                             loop_passes=eff_lp, loop_adapter=loop_path, loop_installed=bool(loop_path), setup=live_setup)
                pending = getattr(a, "web_update", None) or pending     # also a release the page's "check for updates" found
                if rc != SWITCH_RC:
                    break
                # The page waits at its address.  What the steps above did for the first model, for this one: download it if not
                # downloaded yet, run the checks if it never passed them, then remember it and write the settings file.  Then
                # `yasakani serve` again, on the page's port.  While downloading or checking, open_check_server tells the page so.
                back, reopen = (model, mdir, loop_passes, a.model_dir), a.web_port_used
                storage_dir = get_storage_dir(home, st)
                next_model = a.web_switch
                req_loop = getattr(a, "web_switch_loop", None)
                want_upgrade_v2 = bool(getattr(a, "web_switch_upgrade_v2", False))
                same_custom_q4 = bool(a.model_dir and next_model == "custom" and is_qwen4_model_dir(mdir) and not want_upgrade_v2)
                same_model = same_custom_q4 or (not a.model_dir and next_model == model and not want_upgrade_v2)
                if not same_custom_q4:
                    a.model_dir = None
                    model = next_model
                    mdir = os.path.join(storage_dir, "models", model)
                next_is_q4 = bool(is_qwen4_model_key(model) or is_qwen4_model_dir(mdir))
                next_lp_ok = is_loop_supported_model(model, is_qwen4=next_is_q4, mdir=mdir)
                if req_loop is not None:
                    next_loop = int(req_loop) if next_lp_ok else 1
                else:
                    next_loop = loop_passes if next_lp_ok else 1
                env = prepare_download_env(env, storage_dir)
                env["YASAKANI_MODEL_DIR"] = mdir
                next_lp_path = find_loop_adapter_for_model(home, model=model, model_dir=mdir, is_qwen4=next_is_q4) if next_lp_ok else None
                if next_loop > 1 and not next_lp_path:
                    lp_cancel = threading.Event()
                    told_lp = open_check_server(ui, reopen, next_model, inst, gpu_watch, phase="loop_download", available=avail,
                                                cancel_event=lp_cancel, setup=live_setup, is_qwen4=next_is_q4)
                    lp_sess = getattr(told_lp, "_web_session", None) if told_lp is not None else None

                    def _lp_prog(**kw):
                        live_setup._update(**kw)
                        if lp_sess is not None:
                            lp_sess.set_progress(**kw)

                    ok_lp = False
                    try:
                        loop_path, ok_lp = ensure_loop_adapter(
                            ui, home, model=model, model_dir=mdir, is_qwen4=next_is_q4,
                            progress_cb=_lp_prog, cancel_event=lp_cancel,
                        )
                    except SetupCancelled:
                        loop_path, ok_lp = None, False
                    finally:
                        if told_lp is not None:
                            close_page_server(told_lp)
                    if not ok_lp:
                        model, mdir, loop_passes, a.model_dir = back
                        env["YASAKANI_MODEL_DIR"] = mdir
                        continue
                else:
                    loop_path = next_lp_path
                if same_model:
                    loop_passes = next_loop
                    st["loop_passes"] = loop_passes
                    save_state(state_path, st)
                    write_env()
                    continue
                loop_passes = next_loop
                print()
                ui.say("picked", m=ui.t("m_" + model))
                if want_upgrade_v2 and is_qwen4_model_key(model):
                    already_have = _qwen4_v2_weights_ready(mdir, model)
                else:
                    already_have = (
                        (got.get(model) and os.path.isfile(os.path.join(mdir, "yasakani.json")))
                        or (is_qwen4_model_key(model) and qwen4_folder_bootable(mdir, model))
                    )
                if not already_have:
                    if is_qwen4_model_key(model):
                        q4_plan = plan_qwen4_download(storage_dir, model, upgrade_v2=want_upgrade_v2)
                        need_gb = max(1, int(round(q4_plan["required_free_bytes"] / 1e9)))
                    else:
                        need_gb = MODELS[model]["need_gb"]
                    free_gb = shutil.disk_usage(storage_dir).free / 1e9
                    ui.say("disk", f=free_gb, n=need_gb)
                    if free_gb < need_gb:
                        ui.say("disk_short", n=need_gb)
                        ui.say("dl_switch_back", m=ui.t("m_" + model), o=ui.t("m_" + back[0]) if back[0] in MODELS else back[0])
                        model, mdir, loop_passes, a.model_dir = back
                        env["YASAKANI_MODEL_DIR"] = mdir
                        continue
                    sw_cancel = threading.Event()
                    told_dl = open_check_server(ui, reopen, model, inst, gpu_watch, phase="downloading", available=avail,
                                                cancel_event=sw_cancel, setup=live_setup)
                    sw_sess = getattr(told_dl, "_web_session", None) if told_dl is not None else None

                    def _sw_prog(**kw):
                        live_setup._update(**kw)
                        if sw_sess is not None:
                            sw_sess.set_progress(**kw)

                    dl_cancelled = False
                    try:
                        dl_rc = fetch_model(ui, vpy, env, model, mdir, storage_dir=storage_dir,
                                            progress_cb=_sw_prog, cancel_event=sw_cancel,
                                            upgrade_v2=want_upgrade_v2)
                        if dl_rc == 0 and model == "inkling2" and INK2_IMAGE and ink2_has_image(mdir) and not pillow_ok(vpy):
                            ui.say("pillow_add")
                            add_pillow(vpy)
                        elif dl_rc == 0 and is_qwen4_model_dir(mdir):
                            q4_i = inspect_qwen4_folder(mdir)
                            if q4_i and q4_i.get("vision") and not pillow_ok(vpy):
                                ui.say("pillow_add")
                                add_pillow(vpy, env=env)
                    except SetupCancelled:
                        dl_rc = 1
                        dl_cancelled = True
                    finally:
                        if told_dl is not None:
                            close_page_server(told_dl)
                    if dl_cancelled or dl_rc != 0 or not os.path.isfile(os.path.join(mdir, "yasakani.json")):
                        if not dl_cancelled:
                            ui.say("dl_fail", e="exit code %d" % dl_rc)
                        ui.say("dl_switch_back", m=ui.t("m_" + model), o=ui.t("m_" + back[0]) if back[0] in MODELS else back[0])
                        model, mdir, loop_passes, a.model_dir = back
                        env["YASAKANI_MODEL_DIR"] = mdir
                        continue
                    got[model] = True
                    if want_upgrade_v2:
                        ok.pop(model, None)
                    save_state(state_path, st)
                if is_qwen4_model_dir(mdir) and not (env.get("YASAKANI_QWEN4_DLL") or "").strip():
                    q4_lib = find_qwen4_engine_lib(home, dll=dll, qs_dir=qs_dir, environ=env, prefer_hip=is_rocm)
                    if q4_lib:
                        env["YASAKANI_QWEN4_DLL"] = q4_lib
                context_note(gpu_watch.get(fresh=True)["used_mib"])
                inst2 = installed_models(storage_dir, got, quality_fits, speed_fits=speed_fits, max32_fits=max32_fits, total_mib=gpu["total"])
                told = None if checks_done() else open_check_server(ui, reopen, model, inst2, gpu_watch, available=avail)
                try:
                    rc = run_checks()
                finally:
                    if told is not None:
                        close_page_server(told)
                if rc:
                    # The state file and the settings file name a model only after it passed the checks, so they still name the
                    # model before.  The page goes on with that one.
                    print()
                    ui.say("switch_back", m=ui.t("m_" + model), o=ui.t("m_" + back[0]) if back[0] in MODELS else back[0])
                    model, mdir, loop_passes, a.model_dir = back
                    env["YASAKANI_MODEL_DIR"] = mdir
                    continue
                st["model"] = model
                st["loop_passes"] = loop_passes
                save_state(state_path, st)
                write_env()
            if rc == QUIT_RC:                           # the quit button of the page ends the launcher, also from the menu
                break
            if rc == UPDATE_RC:                         # the button of the page: that is the yes
                rc = apply_update(ui, qs_dir, pending, src, True, after_args("web", a.web_port_used), st, save)
                if rc != 9:
                    return 0 if rc is None else rc
                if action != "menu":
                    return 9                            # the update failed and nothing changed: not 0, so that START.cmd keeps the window with the reason open
                pending, rc = None, 0                   # the update failed and nothing changed: back to the menu
            if rc and action != "menu":
                return rc
            if action == "menu":
                flush_keys()                            # an Enter typed twice must not open the page again from the menu
        elif cmd == "compare":
            script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lookahead_check.py")
            arch = str(read_manifest(mdir).get("architecture") or "").lower()
            if is_inkling2_dir(mdir) or is_qwen4_model_dir(mdir) or arch == "gemma4" or (not a.model_dir and model == "gemma4"):
                ui.say("cmp_qwen_only")
                rc = 0
            elif not os.path.isfile(script):
                ui.say("cmp_nofile", p=script)
                rc = 7
            else:
                print()
                rc = subprocess.call([vpy, script, "--model-dir", mdir, "--dll", dll, "--lang", ui.lang], env=env)
            if rc and action != "menu":
                return rc
        else:
            ui.say("load_note")
            cli_is_q4 = bool(is_qwen4_model_key(model) or is_qwen4_model_dir(mdir))
            cli_lp_ok = is_loop_supported_model(model, is_qwen4=cli_is_q4, mdir=mdir)
            extra_lp = ()
            if cmd in ("serve", "chat", "bench") and loop_passes > 1 and loop_path and cli_lp_ok:
                extra_lp = ("--loop", str(loop_passes), "--loop-adapter", loop_path)
                if cli_is_q4:
                    extra_lp += ("--loop-omega", "0.0")
                    ctx_p = plan_qwen4_safe_context(model, gpu=gpu, mdir=mdir, loop_passes=loop_passes)
                    if ctx_p and ctx_p.get("max_ctx", 0) >= QWEN4_MIN_CONTEXT:
                        extra_lp += ("--max-ctx", str(int(ctx_p["max_ctx"])))
                env = apply_loop_env(env, model, loop_passes, loop_adapter=loop_path, is_qwen4=cli_is_q4, mdir=mdir)
            else:
                env = apply_loop_env(env, model, 1, is_qwen4=cli_is_q4, mdir=mdir)
            yk(cmd, *extra_lp)
        if action != "menu":
            break
    print()
    # what the next double-click does: the page at once when the model of the state file has passed the checks, else the steps
    ui.say("again_direct" if direct_start("auto", st.get("model"), ok) else "again", f=envfile)
    print(ui.t("support", u=SUPPORT_URL, r=REPO_URL))
    ui.say("bye")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print()
        sys.exit(130)
