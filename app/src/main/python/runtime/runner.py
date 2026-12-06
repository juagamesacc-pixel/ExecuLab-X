import io
import json
import os
import platform
import sys
import threading
import time
import traceback
from pathlib import Path


def _android_safe_processor():
    try:
        return os.uname().machine
    except Exception:
        return ""


# Prevent CPython platform.platform()/processor()/architecture() from forking via
# _posixsubprocess inside the Android ART process (which triggers libsigchain SIGSEGV reset).
if hasattr(platform, "_Processor") and hasattr(platform._Processor, "from_subprocess"):
    platform._Processor.from_subprocess = staticmethod(_android_safe_processor)
if hasattr(platform, "_syscmd_file"):
    platform._syscmd_file = lambda target, default="": default

_SESSIONS = {}
_SESSION_LOCK = threading.Lock()
_CANCEL_FLAGS = {}


class _CancellationRequested(BaseException):
    pass


class _StreamBuffer(io.TextIOBase):
    def __init__(self, target_list, max_bytes=262144, callback=None, stream_name="stdout"):
        self._buf = target_list
        self._max_bytes = max_bytes
        self._total = 0
        self._callback = callback
        self._stream_name = stream_name

    def write(self, s):
        if not s:
            return 0
        if self._total < self._max_bytes:
            remaining = self._max_bytes - self._total
            chunk = s[:remaining]
            self._buf.append(chunk)
            self._total += len(chunk.encode("utf-8", errors="replace"))
            if self._callback is not None:
                try:
                    if hasattr(self._callback, "emit"):
                        self._callback.emit(self._stream_name, chunk)
                    else:
                        self._callback(self._stream_name, chunk)
                except Exception:
                    pass
        return len(s)

    def flush(self):
        pass


def request_cancel(execution_id):
    _CANCEL_FLAGS[execution_id] = True


def _get_session_env(project_id, session_id, bridge):
    key = f"{project_id}::{session_id}"
    with _SESSION_LOCK:
        if key not in _SESSIONS:
            _SESSIONS[key] = {
                "__name__": "__main__",
                "__execlab_project_id__": project_id,
                "__execlab_session_id__": session_id,
            }
        env = _SESSIONS[key]
    env["__execlab_bridge__"] = bridge
    return env


def reset_session(project_id, session_id):
    key = f"{project_id}::{session_id}"
    with _SESSION_LOCK:
        existed = key in _SESSIONS
        _SESSIONS.pop(key, None)
    return existed


def list_sessions():
    with _SESSION_LOCK:
        out = []
        for key, env in _SESSIONS.items():
            pid, sid = key.split("::", 1)
            user_vars = [k for k in env.keys() if not k.startswith("__")]
            out.append({
                "key": key,
                "project_id": pid,
                "session_id": sid,
                "variables_count": len(user_vars),
                "variables": user_vars[:40],
            })
        return json.dumps(out)


def execute_code(
    execution_id,
    project_id,
    project_root,
    working_dir,
    code,
    script_path,
    args_json,
    session_id,
    allow_network,
    max_output_bytes,
    bridge,
    on_output=None,
):
    _CANCEL_FLAGS[execution_id] = False
    stdout_chunks = []
    stderr_chunks = []
    t0 = time.perf_counter()

    # Bind active bridge context for execlab SDK
    try:
        import execlab._bridge_ctx as bctx
        bctx.set_context(bridge, project_id, project_root)
    except Exception:
        pass

    root_path = Path(project_root).resolve()
    work_path = Path(working_dir).resolve()
    if work_path != root_path and root_path not in work_path.parents:
        work_path = root_path
    work_path.mkdir(parents=True, exist_ok=True)

    args = json.loads(args_json) if args_json else []
    old_cwd = os.getcwd()
    old_argv = list(sys.argv)
    old_stdout = sys.stdout
    old_stderr = sys.stderr

    # Snapshot files before execution to detect changes
    before_files = _snapshot_tree(root_path)

    if session_id:
        env = _get_session_env(project_id, session_id, bridge)
    else:
        env = {
            "__name__": "__main__",
            "__execlab_project_id__": project_id,
        }

    if str(root_path) not in sys.path:
        sys.path.insert(0, str(root_path))

    exit_code = 0
    tb_text = ""
    return_value = None
    cancelled = False

    def _trace(frame, event, arg):
        if _CANCEL_FLAGS.get(execution_id, False):
            raise _CancellationRequested("Execution cancelled")
        return _trace

    # Network policy guard for socket module if allow_network is False
    orig_socket_connect = None
    if not allow_network:
        try:
            import socket
            orig_socket_connect = socket.socket.connect

            def _blocked_connect(self, address):
                host = address[0] if isinstance(address, tuple) and address else str(address)
                if host in ("127.0.0.1", "::1", "localhost"):
                    return orig_socket_connect(self, address)
                raise PermissionError(f"Network access disabled for Python execution (blocked: {host})")

            socket.socket.connect = _blocked_connect
        except Exception:
            orig_socket_connect = None

    try:
        os.chdir(str(work_path))
        sys.argv = [script_path or "<execlab>"] + [str(a) for a in args]
        sys.stdout = _StreamBuffer(stdout_chunks, max_output_bytes, on_output, "stdout")
        sys.stderr = _StreamBuffer(stderr_chunks, max_output_bytes, on_output, "stderr")

        source_code = code
        filename = "<string>"
        if script_path:
            target = (root_path / script_path).resolve()
            if target != root_path and root_path not in target.parents:
                raise PermissionError(f"Script path escapes project workspace: {script_path}")
            if not target.is_file():
                raise FileNotFoundError(f"Script not found: {script_path}")
            source_code = target.read_text(encoding="utf-8")
            filename = str(target)

        sys.settrace(_trace)
        compiled = compile(source_code, filename, "exec")
        exec(compiled, env, env)

        if "_result" in env:
            try:
                json.dumps(env["_result"])
                return_value = env["_result"]
            except TypeError:
                return_value = repr(env["_result"])

    except _CancellationRequested:
        cancelled = True
        exit_code = 130
        stderr_chunks.append("Execution cancelled by user/controller.\n")
    except SystemExit as se:
        exit_code = int(se.code) if isinstance(se.code, int) else 0
    except BaseException:
        exit_code = 1
        tb_text = traceback.format_exc()
        stderr_chunks.append(tb_text)
    finally:
        sys.settrace(None)
        if orig_socket_connect is not None:
            try:
                import socket
                socket.socket.connect = orig_socket_connect
            except Exception:
                pass
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        sys.argv = old_argv
        try:
            os.chdir(old_cwd)
        except Exception:
            pass
        _CANCEL_FLAGS.pop(execution_id, None)

    after_files = _snapshot_tree(root_path)
    changed_files = sorted(
        k for k in (set(before_files.keys()) | set(after_files.keys()))
        if before_files.get(k) != after_files.get(k)
    )

    charts = []
    try:
        import execlab.app as _ex_app
        charts = _ex_app.consume_charts()
    except Exception:
        charts = []

    duration_ms = (time.perf_counter() - t0) * 1000.0
    return json.dumps({
        "execution_id": execution_id,
        "exit_code": exit_code,
        "stdout": "".join(stdout_chunks),
        "stderr": "".join(stderr_chunks),
        "return_value": return_value,
        "duration_ms": duration_ms,
        "traceback": tb_text,
        "cancelled": cancelled,
        "changed_files": changed_files,
        "charts": charts,
        "session_vars_count": len([k for k in env.keys() if not k.startswith("__")]) if session_id else 0,
    })


def _snapshot_tree(root_path):
    snap = {}
    if not root_path.exists():
        return snap
    for p in root_path.rglob("*"):
        if "__pycache__" in p.parts:
            continue
        rel = str(p.relative_to(root_path)).replace("\\", "/")
        try:
            st = p.stat()
            snap[rel] = (p.is_dir(), st.st_size, st.st_mtime_ns)
        except OSError:
            pass
    return snap


def get_runtime_diagnostics():
    try:
        u = os.uname()
        platform_str = f"{u.sysname}-{u.release}-{u.machine}"
        machine_str = u.machine
    except Exception:
        platform_str = sys.platform
        machine_str = ""

    info = {
        "python_version": sys.version,
        "python_short": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "platform": platform_str,
        "machine": machine_str,
        "numpy_available": False,
        "numpy_version": "not installed",
        "numpy_matmul_ok": False,
        "packages": [],
    }
    try:
        import numpy as np
        info["numpy_available"] = True
        info["numpy_version"] = np.__version__
        x = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        mm = x @ x
        info["numpy_matmul_ok"] = (mm.tolist() == [[7.0, 10.0], [15.0, 22.0]])
    except Exception as e:
        info["numpy_error"] = str(e)

    try:
        import importlib.metadata as md
        pkgs = []
        for dist in md.distributions():
            pkgs.append({
                "name": dist.metadata.get("Name", "unknown"),
                "version": dist.version,
            })
        pkgs.sort(key=lambda d: d["name"].lower())
        info["packages"] = pkgs
    except Exception:
        pass

    return json.dumps(info)


def test_import(package_name):
    t0 = time.perf_counter()
    try:
        mod = __import__(package_name)
        ver = getattr(mod, "__version__", "unknown")
        return json.dumps({
            "package": package_name,
            "ok": True,
            "version": str(ver),
            "duration_ms": (time.perf_counter() - t0) * 1000.0,
        })
    except Exception as e:
        return json.dumps({
            "package": package_name,
            "ok": False,
            "error": str(e),
            "duration_ms": (time.perf_counter() - t0) * 1000.0,
        })
