"""Bootstrap run in the sandbox subprocess: `python -I sandbox_boot.py <code_file> <log_fd> <root>`.

It installs a PEP 578 audit hook that
  * logs every file the agent's code opens inside the sandbox root (to an inherited file descriptor),
  * refuses file access outside the root, except read access to the Python installation (imports),
  * refuses network, subprocess, fork/exec and signals.
An audit hook is a guard rail plus a logger, not a security boundary against a determined attacker;
for untrusted code at scale, run the subprocess in a container as well (see README).
"""

import os
import sys

_code_path, _fd, _root = sys.argv[1], int(sys.argv[2]), os.path.realpath(sys.argv[3])
if os.name == "nt":  # Windows passes an inherited handle, not a file descriptor
    import msvcrt

    _fd = msvcrt.open_osfhandle(_fd, os.O_APPEND)
with open(_code_path, encoding="utf-8") as _f:
    _code = _f.read()

_ro = tuple(
    sorted({os.path.realpath(p) for p in [sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix, *sys.path] if p})
)
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_BLOCK_PREFIXES = ("socket.", "subprocess.", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.fork",
                   "os.forkpty", "os.kill", "os.killpg", "pty.", "webbrowser.", "urllib.Request", "http.client.")


def _log(*parts):
    os.write(_fd, ("\t".join(str(p).replace("\n", " ").replace("\t", " ") for p in parts) + "\n").encode())


def _under(p, base):
    return p == base or p.startswith(base.rstrip(os.sep) + os.sep)


def _hook(event, args):
    if event == "open":
        path, mode, flags = args
        if path is None or isinstance(path, int):
            return
        p = os.path.realpath(os.fsdecode(path))
        writing = bool(flags & _WRITE_FLAGS) or (isinstance(mode, str) and any(c in mode for c in "wax+"))
        if _under(p, _root):
            _log("open", os.path.relpath(p, _root), "w" if writing else "r")
            return
        if not writing and (p.startswith("/dev/") or any(_under(p, r) for r in _ro)):
            return
        _log("denied", "open", p)
        raise PermissionError(f"sandbox: access to {p} is not allowed")
    if event.startswith(_BLOCK_PREFIXES):
        _log("denied", event)
        raise PermissionError(f"sandbox: {event} is not allowed")


sys.addaudithook(_hook)
os.chdir(_root)
del _f
exec(compile(_code, "<agent_code>", "exec"), {"__name__": "__main__"})
