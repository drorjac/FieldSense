"""Where a network runs: one choice of CPU or GPU for the whole repository.

Every training function takes ``device="auto"``. The FIELDSENSE_DEVICE environment variable
overrides it without touching code:

    FIELDSENSE_DEVICE=cpu  python run.py       # reproduce CPU results on a machine with a GPU
    FIELDSENSE_DEVICE=gpu  python run.py       # NVIDIA, else Apple

==============  =====================================================================
``auto``        an NVIDIA GPU that passes a self-test, else the CPU
``gpu``         an NVIDIA GPU, else an Apple one (``mps``), else the CPU with a warning
``cuda[:N]``    that NVIDIA GPU, else the CPU with a warning
``mps``         the Apple GPU, else the CPU with a warning
``cpu``         the CPU
==============  =====================================================================

``auto`` leaves Apple GPUs out because most networks here are small, and starting work on the
GPU can cost more than it saves. CPU and GPU runs agree closely but not bit for bit.
"""

from __future__ import annotations

import os
import warnings

import torch

_GPU_OK: dict[str, bool] = {}


def gpu_ok(name: str) -> bool:
    """True if `name` (cuda / mps) is present AND passes a tiny forward/backward
    self-test that matches the CPU result. Cached per process. Catches the
    "is_built but broken" cases, e.g. torch >= 2.9 MPS on macOS 13."""
    if name not in _GPU_OK:
        ok = False
        try:
            present = (torch.cuda.is_available() if name.startswith("cuda")
                       else name == "mps" and getattr(torch.backends, "mps", None) is not None
                       and torch.backends.mps.is_available())
            if present:
                a = torch.randn(64, 64, generator=torch.Generator().manual_seed(0))
                x = a.to(name).requires_grad_(True)
                y = torch.tanh(x @ x).sum()
                y.backward()
                ref = torch.tanh(a @ a).sum().item()
                finite = x.grad is not None and bool(torch.isfinite(x.grad).all())
                ok = finite and abs(y.item() - ref) < 1e-3 * (1 + abs(ref))
        except Exception:
            ok = False
        _GPU_OK[name] = ok
    return _GPU_OK[name]


def pick_device(name: str | torch.device | None = "auto") -> torch.device:
    """The device for a request (see the table above); FIELDSENSE_DEVICE overrides ``name``."""
    name = (os.environ.get("FIELDSENSE_DEVICE") or str(name or "auto")).lower()
    if name.split(":")[0] not in ("auto", "gpu", "cuda", "mps", "cpu"):
        raise ValueError(f"unknown device {name!r}: use auto, gpu, cuda, cuda:N, mps or cpu")
    if name == "auto":
        return torch.device("cuda" if gpu_ok("cuda") else "cpu")
    if name == "gpu":
        name = "cuda" if gpu_ok("cuda") else "mps"
    if name != "cpu" and not gpu_ok(name):
        warnings.warn(f"{name} requested but not available/working; using the cpu", stacklevel=2)
        return torch.device("cpu")
    return torch.device(name)


def device_of(model: torch.nn.Module) -> torch.device:
    """Where ``model``'s weights are (the CPU for a model without weights)."""
    p = next(model.parameters(), None)
    return p.device if p is not None else torch.device("cpu")
