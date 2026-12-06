# ---- Harness HTTP relay delegation (single source: python/yasakani/harness_runtime.py)
# @EMBEDDED_HARNESS_RUNTIME@
try:
    from yasakani import harness_runtime as _hr
except ImportError:
    _hr = _load_embedded_module("_yasakani_embedded_harness_runtime", _EMBEDDED_HARNESS_RUNTIME_SOURCE)


def default_dsh_workspace(home, plat=None, user_home=None):
    """Choose a Windows AppContainer-friendly ASCII workspace path when home is outside user profile."""
    if not is_windows(plat):
        home_abs = os.path.abspath(home)
        return os.path.join(home_abs, "harness", "workspace")
    import ntpath
    home_abs = ntpath.normpath(home) if ntpath.isabs(home) else os.path.abspath(home)
    fallback = ntpath.join(home_abs, "harness", "workspace")
    try:
        raw_uhome = user_home if user_home is not None else os.path.expanduser("~")
        uhome = ntpath.normpath(raw_uhome) if ntpath.isabs(raw_uhome) else os.path.abspath(raw_uhome)
    except Exception:  # noqa: BLE001
        return fallback
    h_norm = home_abs.replace("/", "\\").lower()
    u_norm = uhome.replace("/", "\\").lower().rstrip("\\")
    if h_norm == u_norm or h_norm.startswith(u_norm + "\\"):
        return fallback
    cand = ntpath.join(uhome, "yasakani_workspace")
    try:
        cand.encode("ascii")
    except UnicodeEncodeError:
        return fallback
    return cand


def migrate_dsh_workspace_json(dsh_home, new_workspace, old_workspace=None):
    """Update stale or pre-migration workspace paths inside <dsh_home>/storages/workspace.json."""
    ws_json = os.path.join(dsh_home, "storages", "workspace.json")
    if not os.path.isfile(ws_json):
        return False
    try:
        with open(ws_json, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    tables = data.get("tables")
    workspaces = tables.get("workspaces") if isinstance(tables, dict) else None
    if not isinstance(workspaces, dict):
        return False
    new_abs = os.path.abspath(new_workspace)
    old_norm = os.path.normcase(os.path.abspath(old_workspace)).rstrip("\\/") if old_workspace else None
    new_norm = os.path.normcase(new_abs).rstrip("\\/")
    changed = False
    for entry in workspaces.values():
        if not isinstance(entry, dict):
            continue
        cur = entry.get("path")
        if not isinstance(cur, str) or not cur.strip():
            continue
        cur_norm = os.path.normcase(os.path.abspath(cur)).rstrip("\\/")
        if cur_norm == new_norm:
            continue
        if old_norm and old_norm != new_norm and (cur_norm == old_norm or cur_norm.startswith(old_norm + os.sep)):
            entry["path"] = new_abs
            changed = True
        elif not os.path.isdir(cur):
            entry["path"] = new_abs
            changed = True
    if not changed:
        return False
    tmp = ws_json + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, ws_json)
        return True
    except OSError:
        try:
            if os.path.isfile(tmp):
                os.remove(tmp)
        except OSError:
            pass
        return False


def detect_dsh_vision(mdir, engine_port=None):
    """True when the active model supports image input (/v1/models vision:true, Inkling-2 vision, or Qwen4 vision sidecar)."""
    if engine_port is not None:
        try:
            code, mbody, _ = get_json(engine_port, "/v1/models", timeout=5)
            data = mbody.get("data") if code == 200 and isinstance(mbody, dict) else None
            if isinstance(data, list) and data and isinstance(data[0], dict) and data[0].get("vision") is True:
                return True
        except (OSError, http.client.HTTPException):
            pass
    if mdir:
        if os.path.isfile(os.path.join(mdir, "inkling_2_mini_vision.yskn")):
            return True
        if os.path.isfile(os.path.join(mdir, "qwen4_vision_q8.yskn")):
            return True
        q4 = inspect_qwen4_folder(mdir)
        if q4 and q4.get("vision"):
            return True
    return False


def strip_dsh_web_search_tools(body_bytes):
    """Remove unregistered DeepSeek cloud `web_search` from OpenAI chat/completions tools while keeping `web_fetch` intact."""
    return _hr.strip_web_search_from_json_bytes(body_bytes, fallback_tool_choice="auto")


def _qs_client_disconnected(sock):
    return _hr.client_disconnected(sock)


def _qs_wait_backend_readable(back_sock, client_sock, deadline, poll_s=0.5):
    """Wait until back_sock is readable while watching client_sock for disconnect."""
    return _hr.wait_backend_readable_status(back_sock, client_sock, deadline, poll_interval=poll_s)


def _qs_resp_sock(conn, resp):
    return _hr.response_socket(conn, resp)


def _qs_resp_has_buffered(resp, back_sock=None):
    """True when `resp.fp` already has unread body bytes buffered without blocking on `back_sock`."""
    return _hr.response_has_buffered_data(resp, back_sock)


def open_dsh_relay(engine_port, preferred_port=None, avoid=()):
    """Start a tiny loopback relay between DeepSeek Harness and `yasakani serve` that strips `web_search` from tools.

    Enforces loopback ``Host`` (127.0.0.1 / localhost / [::1] on the bound port), same-origin ``Origin`` (when sent),
    and ``Sec-Fetch-Site`` (same-origin / none) to block DNS rebinding and cross-site CSRF.
    """
    port = pick_port(preferred_port or (int(engine_port) + 20), avoid=tuple(avoid) + (engine_port,))

    class RelayHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 300
        server_version = "yasakani-dsh-relay/" + QS_VERSION
        sys_version = ""

        def setup(self):
            super().setup()
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

        def log_message(self, *args):
            pass

        def _refused(self):
            bound_port = self.server.server_address[1]
            own_hosts = (
                "127.0.0.1:%d" % bound_port,
                "localhost:%d" % bound_port,
                "[::1]:%d" % bound_port,
            )
            host = (self.headers.get("Host") or "").strip().lower()
            if host not in own_hosts:
                return "host"
            origin = self.headers.get("Origin")
            if origin is not None:
                own_origins = tuple("http://" + h for h in own_hosts)
                if origin.strip().lower() not in own_origins:
                    return "origin"
            sfs = self.headers.get("Sec-Fetch-Site")
            if sfs is not None and sfs.strip().lower() not in ("same-origin", "none"):
                return "site"
            return None

        def _send_forbidden(self, why):
            try:
                n = int(self.headers.get("Content-Length", "0") or 0)
            except ValueError:
                n = 0
            if 0 < n <= MAX_BODY:
                try:
                    self.rfile.read(n)
                except OSError:
                    pass
            err = json.dumps({"error": {"message": "forbidden: " + why, "type": "forbidden"}}).encode("utf-8")
            self.send_response(403)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(err)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            self.wfile.write(err)

        def _send_err(self, code, message, kind="invalid_request_error"):
            err = json.dumps({"error": {"message": message, "type": kind}}).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            self.wfile.write(err)

        def _forward(self, method):
            why = self._refused()
            if why:
                return self._send_forbidden(why)
            body = None
            if method in ("POST", "PUT", "PATCH"):
                try:
                    body = _hr.read_http_body(self.rfile, self.headers, max_body=MAX_BODY)
                except _hr.BodyTooLargeError:
                    return self._send_err(413, "request body too large")
                except _hr.BadHttpRequestError as ex:
                    return self._send_err(400, str(ex))
                if self.path.split("?", 1)[0].endswith("/chat/completions"):
                    body = strip_dsh_web_search_tools(body)
            conn = _hr.NoDelayHTTPConnection("127.0.0.1", engine_port, timeout=900)
            resp = None
            started = False
            deadline = time.monotonic() + 900.0
            try:
                hdrs = {"Accept": self.headers.get("Accept") or "*/*"}
                if self.headers.get("Authorization"):
                    hdrs["Authorization"] = self.headers["Authorization"]
                if body is not None:
                    hdrs["Content-Type"] = self.headers.get("Content-Type") or "application/json"
                conn.request(method, self.path, body=body, headers=hdrs)
                st = _qs_wait_backend_readable(conn.sock, self.connection, deadline)
                if st == "client_gone":
                    self.close_connection = True
                    return
                if st == "timeout":
                    raise socket.timeout("upstream header timeout")
                resp = conn.getresponse()
                ctype = resp.getheader("Content-Type") or "application/octet-stream"
                if ctype.lower().startswith("text/event-stream"):
                    started = True
                    self.send_response(resp.status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    while True:
                        back_sock = _qs_resp_sock(conn, resp)
                        if back_sock is not None and not _qs_resp_has_buffered(resp, back_sock):
                            st = _qs_wait_backend_readable(back_sock, self.connection, deadline)
                            if st == "client_gone":
                                return
                            if st == "timeout":
                                raise socket.timeout("upstream stream timeout")
                        chunk = resp.read1(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                else:
                    data = resp.read()
                    started = True
                    self.send_response(resp.status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.close_connection = True
            except (OSError, http.client.HTTPException) as ex:
                self.close_connection = True
                if not started:
                    try:
                        self._send_err(502, "upstream error (%s)" % type(ex).__name__, kind="upstream")
                    except OSError:
                        pass
            finally:
                if resp is not None:
                    try:
                        resp.close()
                    except OSError:
                        pass
                try:
                    conn.close()
                except OSError:
                    pass

        def do_GET(self):
            self._forward("GET")

        def do_POST(self):
            self._forward("POST")

    httpd = LocalServer(("127.0.0.1", port), RelayHandler)
    threading.Thread(target=httpd.serve_forever, args=(0.05,), daemon=True).start()
    return httpd, httpd.server_address[1]


def build_dsh_patch(engine_port, model_id, model_name, context, workspace, thinking="high", has_vision=False, has_ja=False):
    """Builds the DeepSeek Harness overlay YAML pointing at the local YASAKANI server with ALL telemetry,
    feedback, session-log upload, plugin-manager npm ping, DeepSeek account, and DeepSeek cloud LLM/search plugins disabled."""
    ctx = max(8192, int(context or 32768))
    max_out = max(4096, min(DSH_MAX_OUTPUT, (ctx - min(DSH_COMPACT_HEADROOM, ctx // 2)) // 2))
    compact_block = ""
    if ctx <= 104025:
        headroom = min(DSH_COMPACT_HEADROOM, max(2048 if ctx <= 8192 else 4096, ctx // 4))
        compact_block = (
            "- id: compaction-basic\n"
            "  config:\n"
            "    headroomTokens: %d\n"
        ) % headroom
    inputs = "              - text\n              - image\n" if has_vision else "              - text\n"
    reasoning = "" if thinking == "off" else "        reasoning: %s\n" % thinking
    effort = "" if thinking == "off" else "    reasoningEffort: %s\n" % thinking
    ws_escaped = str(workspace).replace("'", "''")
    disabled_block = "".join("- id: %s\n  disabled: true\n" % pid for pid in DSH_DISABLED_PLUGINS)
    out = (
        "# Written by YASAKANI quickstart at every start - changes made here are lost.\n"
        "- id: llm-pi-ai\n"
        "  config:\n"
        "    providers:\n"
        "      yasakani:\n"
        "        displayName: YASAKANI (this PC)\n"
        "        api: openai-completions\n"
        "        baseURL: http://127.0.0.1:%d/v1\n"
        "        apiKeyEnv: YASAKANI_API_KEY\n"
        "        streamIdleTimeoutMs: 900000\n"
        "        compat:\n"
        "          supportsStore: false\n"
        "          supportsDeveloperRole: false\n"
        "          supportsReasoningEffort: true\n"
        "          supportsUsageInStreaming: true\n"
        "          maxTokensField: max_tokens\n"
        "          thinkingFormat: qwen\n"
        "%s"
        "        models:\n"
        "          - id: %s\n"
        "            name: %s\n"
        "            contextWindow: %d\n"
        "            maxTokens: %d\n"
        "            input:\n"
        "%s"
        "            reasoningEfforts:\n"
        "              'off':\n"
        "              low: low\n"
        "              medium: medium\n"
        "              high: xhigh\n"
        "- id: agent-default-model\n"
        "  config:\n"
        "    provider: yasakani\n"
        "    model: %s\n"
        "%s"
        "%s"
        "- id: session-title-llm\n"
        "  disabled: true\n"
        "# Complete telemetry, feedback, session-log upload, plugin-manager, and DeepSeek cloud/account opt-out\n"
        "%s"
        "- id: workspace-controller\n"
        "  config:\n"
        "    documentsDirectory: '%s'\n"
    ) % (engine_port, reasoning, model_id, model_name, ctx, max_out, inputs, model_id, effort, compact_block, disabled_block, ws_escaped)
    if has_ja:
        out += "- insert:\n    - id: yasakani-dsh-ja\n      name: yasakani-dsh-ja\n"
    return out


class DshManager:
    """Manages an optional local DeepSeek Harness browser agent connected to the already-running
    `yasakani serve` on 127.0.0.1, with all telemetry and DeepSeek cloud plugins disabled."""

    def __init__(self, home, qs_dir, engine_port, model_name, mdir, session=None, harness_zip=None, avoid_ports=()):
        self.home = os.path.abspath(home)
        self.qs_dir = os.path.abspath(qs_dir)
        self.engine_port = engine_port
        self.model_name = model_name
        self.mdir = mdir
        self.session = session
        self.harness_zip = os.path.abspath(harness_zip) if harness_zip else None
        self.avoid_ports = tuple(p for p in avoid_ports if p)
        self._lock = threading.Lock()
        self._log_lock = threading.Lock()
        self._install_lock = threading.Lock()
        self._cancel = threading.Event()
        self._gen = 0
        self._proc = None
        self._log_file = None
        self._relay = None
        self._thread = None
        self._status = "idle"
        self._phase = "idle"
        self._message = ""
        self._url = ""
        self._port = None
        self._thinking = "high"
        self._workspace = default_dsh_workspace(self.home)
        self._error = ""

    def _dsh_candidates(self):
        cands = []
        env_dir = os.environ.get("YASAKANI_DSH_DIR")
        if env_dir:
            cands.append(os.path.abspath(env_dir))
        for base in (self.home, self.qs_dir, os.path.dirname(self.home), os.path.dirname(self.qs_dir)):
            if not base:
                continue
            cands.append(os.path.join(base, "harness", "dsh"))
            cands.append(os.path.join(base, "dsh"))
        seen, out = set(), []
        for c in cands:
            k = os.path.normcase(os.path.abspath(c))
            if k not in seen:
                seen.add(k)
                out.append(c)
        return out

    def _find_dsh(self):
        for d in self._dsh_candidates():
            bin_js = os.path.join(d, "node_modules", "@deepseek-ai", "dsh", "lib", "bin.js")
            if os.path.isfile(bin_js):
                pkg = os.path.join(d, "node_modules", "@deepseek-ai", "dsh", "package.json")
                ver = "?"
                try:
                    with open(pkg, encoding="utf-8") as f:
                        ver = json.load(f).get("version") or "?"
                except (OSError, ValueError):
                    pass
                return d, bin_js, ver
        return None, None, None

    def _find_harness_files(self):
        cands = []
        for base in (self.home, self.qs_dir, os.path.dirname(self.home), os.path.dirname(self.qs_dir)):
            if not base:
                continue
            cands.append(os.path.join(base, "harness_files"))
            cands.append(os.path.join(base, "harness", "harness_files"))
        for c in cands:
            if os.path.isfile(os.path.join(c, "dsh.package-lock.json")):
                return c
        return None

    def _node_version(self, node_bin):
        if not node_bin:
            return None
        try:
            r = subprocess.run([node_bin, "-v"], capture_output=True, text=True, timeout=10)
            m = re.match(r"v?(\d+)\.(\d+)\.(\d+)", (r.stdout or "").strip())
            if m:
                return int(m.group(1)), (r.stdout or "").strip()
        except (OSError, subprocess.SubprocessError):
            pass
        return None

    def _find_node(self):
        sys_node = shutil.which("node")
        nv = self._node_version(sys_node)
        if nv and nv[0] >= DSH_NODE_MIN:
            return sys_node, nv[1]
        for base in (self.home, self.qs_dir, os.path.dirname(self.home)):
            if not base:
                continue
            nd = os.path.join(base, "harness", "node")
            if os.path.isdir(nd):
                for entry in sorted(os.listdir(nd)):
                    cand = os.path.join(nd, entry, "node.exe" if sys.platform == "win32" else os.path.join("bin", "node"))
                    if os.path.isfile(cand):
                        nv2 = self._node_version(cand)
                        if nv2 and nv2[0] >= DSH_NODE_MIN:
                            return cand, nv2[1]
        return None, None

    def _sync_ja_plugin(self, hfiles, dsh_parent):
        if not hfiles:
            return False
        src = os.path.join(hfiles, "plugins", "yasakani-dsh-ja")
        dst = os.path.join(dsh_parent, "node_modules", "yasakani-dsh-ja")
        if not os.path.isdir(src):
            return os.path.isfile(os.path.join(dst, "package.json"))
        os.makedirs(dst, exist_ok=True)
        for name in os.listdir(src):
            s, d = os.path.join(src, name), os.path.join(dst, name)
            if os.path.isfile(s):
                try:
                    same = os.path.isfile(d) and os.path.getsize(d) == os.path.getsize(s) and open(d, "rb").read() == open(s, "rb").read()
                except OSError:
                    same = False
                if not same:
                    shutil.copyfile(s, d)
        return os.path.isfile(os.path.join(dst, "package.json"))

    def _set_state(self, gen=None, **kw):
        with self._lock:
            if gen is not None and (self._cancel.is_set() or self._gen != gen):
                return False
            for k, v in kw.items():
                setattr(self, "_" + k, v)
            return True

    def _check_cancel(self, gen=None):
        if self._cancel.is_set():
            raise SetupCancelled("stopped")
        if gen is not None:
            with self._lock:
                if self._gen != gen:
                    raise SetupCancelled("stopped")

    @staticmethod
    def _kill_proc(proc):
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        except OSError:
            pass

    def _close_log(self, lf=None):
        with self._lock:
            target = self._log_file if lf is None else lf
            if target is self._log_file:
                self._log_file = None
        if target is not None:
            with self._log_lock:
                try:
                    target.close()
                except OSError:
                    pass

    def _close_relay(self, relay=None):
        with self._lock:
            target = self._relay if relay is None else relay
            if target is self._relay:
                self._relay = None
        if target is not None:
            try:
                close_page_server(target)
            except Exception:  # noqa: BLE001
                pass

    def state(self):
        with self._lock:
            if self._proc is not None and self._proc.poll() is not None and self._status == "running":
                self._status = "idle"
                self._phase = "stopped"
                self._url = ""
                self._port = None
            status, phase, message = self._status, self._phase, self._message
            url, port, thinking = self._url, self._port, self._thinking
            workspace, err = self._workspace, self._error
        dsh_dir, _, dsh_ver = self._find_dsh()
        _, node_ver = self._find_node()
        hfiles = self._find_harness_files()
        has_ja = bool(
            (hfiles and os.path.isdir(os.path.join(hfiles, "plugins", "yasakani-dsh-ja")))
            or os.path.isfile(os.path.join(self.home, "harness", "node_modules", "yasakani-dsh-ja", "package.json"))
            or (dsh_dir and os.path.isfile(os.path.join(os.path.dirname(dsh_dir), "node_modules", "yasakani-dsh-ja", "package.json")))
        )
        return {
            "status": status,
            "phase": phase,
            "message": message,
            "url": url,
            "port": port,
            "dsh_installed": bool(dsh_dir),
            "dsh_version": dsh_ver or DSH_VERSION,
            "node_version": node_ver or "",
            "has_ja": has_ja,
            "workspace": workspace,
            "telemetry_disabled": True,
            "disabled_plugins": list(DSH_DISABLED_PLUGINS),
            "disabled_count": len(DSH_DISABLED_PLUGINS),
            "thinking": thinking,
            "model": self.session.model if self.session is not None else self.model_name,
            "loop_passes": self.session.loop_passes if self.session is not None else 1,
            "error": err,
        }

    def _record_start_error(self, msg):
        with self._lock:
            self._error = msg
            if self._status in ("idle", "error"):
                self._status = "error"
                self._phase = "error"
                self._message = msg

    def start(self, thinking="high", workspace=None):
        if thinking not in ("off", "low", "medium", "high"):
            msg = "thinking must be off, low, medium, or high"
            self._record_start_error(msg)
            return 400, {"error": msg}
        if self.engine_port is None:
            msg = "model server is not ready yet"
            self._record_start_error(msg)
            return 503, {"error": msg}
        ws = os.path.abspath(workspace) if workspace else default_dsh_workspace(self.home)
        if is_windows():
            try:
                ws.encode("ascii")
            except UnicodeEncodeError:
                msg = "workspace path must use plain ASCII characters"
                self._record_start_error(msg)
                return 400, {"error": msg}
        with self._lock:
            if self._proc is not None and self._proc.poll() is None and self._status == "running" and self._url:
                return 200, {"status": "running", "url": self._url, "port": self._port}
            if self._status in ("installing", "starting"):
                return 202, {"status": self._status, "phase": self._phase, "message": self._message}
            self._cancel.clear()
            self._gen += 1
            gen = self._gen
            self._status = "starting"
            self._phase = "check"
            self._message = "Checking DeepSeek Harness environment..."
            self._error = ""
            self._url = ""
            self._thinking = thinking
            self._workspace = ws
            self._thread = threading.Thread(target=self._run, args=(thinking, ws, gen), daemon=True)
            self._thread.start()
        return 202, {"status": "starting", "phase": "check"}

    def _fetch_verified(self, url, dst, expected_sha256, label, gen=None):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        part = dst + ".part"
        req = urllib.request.Request(url, headers={"User-Agent": UPDATE_UA})
        h = hashlib.sha256()
        done = 0
        try:
            with urllib.request.urlopen(req, timeout=120) as resp, open(part, "wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                while True:
                    self._check_cancel(gen)
                    buf = resp.read(262144)
                    if not buf:
                        break
                    out.write(buf)
                    h.update(buf)
                    done += len(buf)
                    if total > 0:
                        self._set_state(gen=gen, message="%s (%.1f / %.1f MB)" % (label, done / 1e6, total / 1e6))
        except SetupCancelled:
            try:
                if os.path.isfile(part):
                    os.remove(part)
            except OSError:
                pass
            raise
        got = h.hexdigest()
        if expected_sha256 and got.lower() != expected_sha256.lower():
            try:
                os.remove(part)
            except OSError:
                pass
            raise RuntimeError("SHA-256 mismatch for %s (got %s)" % (label, got[:16]))
        os.replace(part, dst)

    def _ensure_harness_files(self, hdir, gen=None):
        hfiles = self._find_harness_files()
        if hfiles:
            return hfiles
        zpath = self.harness_zip
        if not zpath:
            local_cand = os.path.join(self.home, HARNESS_ZIP)
            if os.path.isfile(local_cand):
                if HARNESS_SHA256:
                    got = sha256_of(local_cand)
                    if got.lower() != HARNESS_SHA256.lower():
                        raise RuntimeError("SHA-256 mismatch for %s (got %s)" % (HARNESS_ZIP, got[:16]))
                zpath = local_cand
            else:
                zpath = os.path.join(hdir, HARNESS_ZIP)
                self._set_state(gen=gen, status="installing", phase="harness_zip", message="Downloading %s..." % HARNESS_ZIP)
                self._fetch_verified(HARNESS_URL, zpath, HARNESS_SHA256, HARNESS_ZIP, gen=gen)
        elif not os.path.isfile(zpath):
            raise RuntimeError("Harness zip not found: %s" % zpath)
        self._check_cancel(gen)
        dst_root = os.path.join(hdir, "_harness_pkg")
        os.makedirs(dst_root, exist_ok=True)
        safe_extract(zpath, dst_root)
        out_hf = os.path.join(dst_root, "harness_files")
        if not os.path.isfile(os.path.join(out_hf, "dsh.package-lock.json")):
            raise RuntimeError("dsh.package-lock.json not found in %s" % zpath)
        return out_hf

    def _ensure_node(self, hdir, gen=None):
        node_bin, ver = self._find_node()
        if node_bin:
            return node_bin, ver
        if sys.platform != "win32":
            raise RuntimeError("Node.js %d+ is required on Linux. Please install Node.js %d+ first." % (DSH_NODE_MIN, DSH_NODE_MIN))
        zpath = os.path.join(hdir, DSH_NODE_ZIP)
        self._set_state(gen=gen, status="installing", phase="node", message="Downloading Node.js %s..." % DSH_NODE_VERSION)
        self._fetch_verified(DSH_NODE_URL, zpath, DSH_NODE_SHA256, "Node.js " + DSH_NODE_VERSION, gen=gen)
        self._check_cancel(gen)
        ndir = os.path.join(hdir, "node")
        os.makedirs(ndir, exist_ok=True)
        safe_extract(zpath, ndir)
        try:
            os.remove(zpath)
        except OSError:
            pass
        node_bin, ver = self._find_node()
        if not node_bin:
            raise RuntimeError("Node.js %s unpacked but node.exe not found" % DSH_NODE_VERSION)
        return node_bin, ver

    def _ensure_dsh(self, hdir, node_bin, gen=None):
        with self._install_lock:
            self._check_cancel(gen)
            dsh_dir, bin_js, ver = self._find_dsh()
            if dsh_dir and bin_js:
                return dsh_dir, bin_js, ver, self._find_harness_files()
            hfiles = self._ensure_harness_files(hdir, gen=gen)
            self._check_cancel(gen)
            dsh_dir = os.path.join(hdir, "dsh")
            os.makedirs(dsh_dir, exist_ok=True)
            shutil.copyfile(os.path.join(hfiles, "dsh.package.json"), os.path.join(dsh_dir, "package.json"))
            shutil.copyfile(os.path.join(hfiles, "dsh.package-lock.json"), os.path.join(dsh_dir, "package-lock.json"))
            npm_cmd = os.path.join(os.path.dirname(node_bin), "npm.cmd" if sys.platform == "win32" else "npm")
            if not os.path.isfile(npm_cmd):
                npm_cmd = shutil.which("npm.cmd" if sys.platform == "win32" else "npm") or npm_cmd
            self._set_state(gen=gen, status="installing", phase="npm",
                            message="Installing DeepSeek Harness %s (verified lockfile)..." % DSH_VERSION)
            env = dict(os.environ)
            env["PATH"] = os.path.dirname(node_bin) + os.pathsep + env.get("PATH", "")
            env["DSH_TELEMETRY_DISABLED"] = "1"
            npm_cache = os.path.join(hdir, "npm_cache")
            os.makedirs(npm_cache, exist_ok=True)
            log_path = os.path.join(hdir, "logs", "dsh_install.txt")
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            with open(log_path, "wb") as lf:
                p = subprocess.Popen(
                    [npm_cmd, "ci", "--omit=dev", "--no-audit", "--no-fund", "--cache", npm_cache],
                    cwd=dsh_dir, env=env, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                )
                with self._lock:
                    if self._cancel.is_set() or (gen is not None and self._gen != gen):
                        self._kill_proc(p)
                        raise SetupCancelled("stopped during npm ci")
                    self._proc = p
                try:
                    t0 = time.monotonic()
                    while p.poll() is None:
                        if self._cancel.is_set() or (gen is not None and self._gen != gen):
                            self._kill_proc(p)
                            raise SetupCancelled("stopped during npm ci")
                        self._set_state(gen=gen,
                                        message="Installing DeepSeek Harness %s... (%.0f s)" % (DSH_VERSION, time.monotonic() - t0))
                        time.sleep(0.5)
                    self._check_cancel(gen)
                    if p.returncode != 0:
                        raise RuntimeError("npm ci failed (rc=%d); see %s" % (p.returncode, log_path))
                finally:
                    with self._lock:
                        if self._proc is p:
                            self._proc = None
            bin_js = os.path.join(dsh_dir, "node_modules", "@deepseek-ai", "dsh", "lib", "bin.js")
            if not os.path.isfile(bin_js):
                raise RuntimeError("DeepSeek Harness installed but bin.js missing")
            return dsh_dir, bin_js, DSH_VERSION, hfiles

    def _run(self, thinking, workspace, gen=None):
        relay = None
        lf = None
        proc = None
        booted = False
        try:
            self._check_cancel(gen)
            hdir = os.path.join(self.home, "harness")
            for sub in ("home", "tmp", "workspace", "logs"):
                os.makedirs(os.path.join(hdir, sub), exist_ok=True)
            os.makedirs(workspace, exist_ok=True)
            dsh_home = os.path.join(hdir, "home")
            migrate_dsh_workspace_json(dsh_home, workspace, old_workspace=os.path.join(hdir, "workspace"))

            node_bin, _ = self._ensure_node(hdir, gen=gen)
            dsh_dir, bin_js, _, hfiles = self._ensure_dsh(hdir, node_bin, gen=gen)
            has_ja = self._sync_ja_plugin(hfiles, hdir)
            self._check_cancel(gen)

            self._set_state(gen=gen, status="starting", phase="boot",
                            message="Starting DeepSeek Harness (telemetry fully disabled)...")
            try:
                _, _h, _ = get_json(self.engine_port, "/health", timeout=5)
                health = _h if isinstance(_h, dict) else {}
            except (OSError, http.client.HTTPException):
                health = {}
            model_id = health.get("model") or (self.session.model_id if self.session is not None else DEFAULT_MODEL_ID)
            ctx = int(health.get("max_context_tokens") or (self.session.max_context if self.session is not None else 0) or 32768)
            has_vision = detect_dsh_vision(self.mdir, self.engine_port)
            loop_t = self.session.loop_passes if self.session is not None else 1
            m_label = "%s (YASAKANI%s)" % (model_id, ", Loop T=%d" % loop_t if loop_t > 1 else "")

            relay, relay_port = open_dsh_relay(self.engine_port, avoid=self.avoid_ports)
            with self._lock:
                if self._cancel.is_set() or (gen is not None and self._gen != gen):
                    raise SetupCancelled("stopped before boot")
                self._relay = relay

            patch_path = os.path.join(hdir, "yasakani.patch.yml")
            with open(patch_path, "w", encoding="utf-8", newline="\n") as f:
                f.write(build_dsh_patch(relay_port, model_id, m_label, ctx, workspace,
                                        thinking=thinking, has_vision=has_vision, has_ja=has_ja))

            dsh_port = pick_port(DSH_PORT, avoid=self.avoid_ports + (relay_port,))
            denv = dict(os.environ)
            denv["PATH"] = os.path.dirname(node_bin) + os.pathsep + denv.get("PATH", "")
            denv["DSH_HOME"] = dsh_home
            denv["DSH_TELEMETRY_DISABLED"] = "1"
            denv["YASAKANI_API_KEY"] = "local"
            denv["TEMP"] = denv["TMP"] = os.path.join(hdir, "tmp")
            for k in DSH_SCRUB_ENV:
                denv.pop(k, None)

            log_path = os.path.join(hdir, "logs", "dsh_screen.txt")
            lf = open(log_path, "ab")
            lf.write(("\n==== %s  port %d\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), dsh_port)).encode("utf-8"))
            lf.flush()
            cmd = [node_bin, bin_js, "--profile", "web", "--patch", patch_path, "--port", str(dsh_port), "--no-open"]
            proc = subprocess.Popen(cmd, cwd=workspace, env=denv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            with self._lock:
                if self._cancel.is_set() or (gen is not None and self._gen != gen):
                    raise SetupCancelled("stopped during boot")
                self._proc = proc
                self._log_file = lf
                self._port = dsh_port

            found = {}
            log_ref = lf
            proc_ref = proc

            def _pump():
                try:
                    for raw in iter(proc_ref.stdout.readline, b""):
                        with self._log_lock:
                            if not log_ref.closed:
                                log_ref.write(raw)
                                log_ref.flush()
                        m = re.search(rb"dsh web:\s*(http://\S+)", raw)
                        if m and "url" not in found:
                            found["url"] = m.group(1).decode("ascii", "replace")
                except Exception:  # noqa: BLE001
                    pass
                finally:
                    self._close_log(log_ref)

            threading.Thread(target=_pump, daemon=True).start()

            t0 = time.monotonic()
            while "url" not in found and time.monotonic() - t0 < 120:
                self._check_cancel(gen)
                if proc.poll() is not None:
                    raise RuntimeError("DeepSeek Harness exited (rc=%d); see %s" % (proc.returncode, log_path))
                time.sleep(0.2)
            if "url" not in found:
                raise RuntimeError("DeepSeek Harness did not print its URL within 120 s")
            self._check_cancel(gen)
            booted = self._set_state(gen=gen, status="running", phase="running", url=found["url"], port=dsh_port,
                                     message="Running on %s (telemetry & DeepSeek cloud disabled)" % found["url"])
        except SetupCancelled:
            pass
        except Exception as ex:  # noqa: BLE001
            self._set_state(gen=gen, status="error", phase="error", error=str(ex), message=str(ex))
        finally:
            if not booted:
                if proc is not None:
                    self._kill_proc(proc)
                    with self._lock:
                        if self._proc is proc:
                            self._proc = None
                self._close_log(lf)
                self._close_relay(relay)

    def stop(self):
        self._cancel.set()
        with self._lock:
            self._gen += 1
            proc, lf, relay = self._proc, self._log_file, self._relay
            self._proc, self._log_file, self._relay = None, None, None
            self._status = "idle"
            self._phase = "stopped"
            self._url = ""
            self._port = None
            self._message = ""
            self._error = ""
        self._kill_proc(proc)
        self._close_log(lf)
        self._close_relay(relay)
        return self.state()

