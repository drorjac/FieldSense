"""Run agent-written Python in a subprocess with an audit-hook guard, a timeout and a stripped environment."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

BOOT = Path(__file__).with_name("sandbox_boot.py")
MAX_OUT = 2000


@dataclass
class ExecResult:
    code: str
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool
    opened: list[str] = field(default_factory=list)  # files opened inside the sandbox ("r:data.csv")
    denied: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    def observation(self) -> str:
        out = self.stdout
        if self.stderr:
            out += ("\n" if out else "") + self.stderr
        if len(out) > MAX_OUT:
            out = out[:MAX_OUT] + f"\n... [truncated {len(out) - MAX_OUT} chars]"
        status = "timed out" if self.timed_out else f"exit code {self.returncode}"
        return f"Tool output ({status}):\n{out if out.strip() else '(no output)'}"


def _limits(cpu_s: int) -> None:  # runs in the child before exec
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
    resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 2**20, 10 * 2**20))


def _platform_args(fd: int, cpu_s: int) -> tuple[int, dict[str, Any]]:
    """How the child inherits the audit log: (value passed on argv, extra subprocess arguments).

    Windows has no rlimits, so there only the wall-clock timeout bounds the child."""
    if sys.platform == "win32":
        import msvcrt

        handle = msvcrt.get_osfhandle(fd)
        os.set_handle_inheritable(handle, True)
        return handle, {"startupinfo": subprocess.STARTUPINFO(lpAttributeList={"handle_list": [handle]})}
    return fd, {"pass_fds": (fd,), "preexec_fn": lambda: _limits(cpu_s)}


class Sandbox:
    """A working directory with the task files. Each `run` executes one code block in a fresh process."""

    def __init__(self, files: dict[str, str], timeout_s: float = 10.0):
        self._tmp = tempfile.TemporaryDirectory(prefix="sensoreval_sbx_")
        self.root = Path(self._tmp.name) / "work"
        self.root.mkdir()
        self.aux = Path(self._tmp.name) / "runner"
        self.aux.mkdir()
        for name, content in files.items():
            (self.root / name).write_text(content, encoding="utf-8")
        self.timeout_s = timeout_s
        self._n = 0

    def run(self, code: str) -> ExecResult:
        self._n += 1
        code_file = self.aux / f"code_{self._n}.py"
        code_file.write_text(code, encoding="utf-8")
        log_file = self.aux / f"audit_{self._n}.log"
        fd = os.open(log_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        env = {"PATH": "/usr/bin:/bin", "HOME": str(self.root), "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1",
               "OPENBLAS_NUM_THREADS": "1", "MPLBACKEND": "Agg", "LANG": "C.UTF-8"}  # no API keys inherited
        if sys.platform == "win32":  # Python does not start on Windows without it
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
        log_ref, extra = _platform_args(fd, int(self.timeout_s) + 1)
        timed_out = False
        try:
            p = subprocess.run(
                [sys.executable, "-I", str(BOOT), str(code_file), str(log_ref), str(self.root)],
                cwd=self.root, env=env, capture_output=True, text=True, timeout=self.timeout_s, **extra,
            )
            stdout, stderr, rc = p.stdout, p.stderr, p.returncode
        except subprocess.TimeoutExpired as e:
            stdout = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
            stderr, rc, timed_out = "TimeoutError: execution exceeded the time limit", -9, True
        finally:
            os.close(fd)
        opened, denied = [], []
        for line in log_file.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if parts[0] == "open":
                opened.append(f"{parts[2]}:{parts[1]}")
            elif parts[0] == "denied":
                denied.append(" ".join(parts[1:]))
        # keep only the last traceback line block readable for the model
        stderr = _short_traceback(stderr)
        return ExecResult(code, stdout, stderr, rc, timed_out, opened, denied)

    def close(self) -> None:
        self._tmp.cleanup()


def _short_traceback(stderr: str, keep: int = 6) -> str:
    lines = [ln for ln in stderr.splitlines() if 'File "' not in ln or "<agent_code>" in ln]
    lines = [ln for ln in lines if "sandbox_boot.py" not in ln]
    return "\n".join(lines[-keep:])
