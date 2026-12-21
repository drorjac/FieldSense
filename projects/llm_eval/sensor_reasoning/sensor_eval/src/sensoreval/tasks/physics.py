"""Small physical models for microwave-link rain sensing.

Specific attenuation follows the ITU-R P.838 power law gamma = k * R**alpha (dB/km, R in mm/h).
The (k, alpha) pairs below are approximate horizontal-polarisation values from ITU-R P.838-3;
they are used to make realistic synthetic data, not as a reference.
"""

from __future__ import annotations

import numpy as np

ITU_K_ALPHA: dict[float, tuple[float, float]] = {
    15.0: (0.04481, 1.1233),
    23.0: (0.1286, 1.0214),
    38.0: (0.3884, 0.8816),
    60.0: (0.8606, 0.7656),
}


def rain_rate_profile(n: int, center: float, width: float, peak: float) -> np.ndarray:
    """Smooth single-cell rain-rate profile (mm/h): a raised-cosine bump."""
    t = np.arange(n, dtype=float)
    x = (t - center) / max(width, 1e-6)
    r = np.where(np.abs(x) < 1.0, 0.5 * (1 + np.cos(np.pi * x)), 0.0)
    return peak * r


def ar1_noise(rng: np.random.Generator, n: int, sigma: float, phi: float = 0.5) -> np.ndarray:
    e = rng.normal(0.0, sigma * np.sqrt(1 - phi**2), n)
    out = np.empty(n)
    out[0] = rng.normal(0.0, sigma)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + e[i]
    return out


def slow_drift(rng: np.random.Generator, n: int, amp: float) -> np.ndarray:
    """Slow baseline drift (temperature, humidity): a fraction of a sine period."""
    phase = rng.uniform(0, 2 * np.pi)
    period = rng.uniform(2.0, 4.0) * n
    return amp * np.sin(2 * np.pi * np.arange(n) / period + phase)


def robust_sigma(x: np.ndarray) -> float:
    """Noise std from first differences (robust to slow trends and isolated events)."""
    d = np.diff(x)
    mad = np.median(np.abs(d - np.median(d)))
    return float(1.4826 * mad / np.sqrt(2)) if mad > 0 else float(np.std(d) / np.sqrt(2) + 1e-9)


def robust_trend(x: np.ndarray, deg: int = 2, iters: int = 4) -> np.ndarray:
    """Low-order polynomial baseline fitted while ignoring positive outliers (events)."""
    t = np.linspace(-1, 1, x.size)
    keep = np.ones(x.size, dtype=bool)
    trend = np.full(x.size, np.median(x))
    for _ in range(iters):
        if keep.sum() < deg + 3:
            break
        coef = np.polyfit(t[keep], x[keep], deg)
        trend = np.polyval(coef, t)
        r = x - trend
        s = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-9
        keep = r < 2.0 * s
    return trend


def detect_event(att: np.ndarray, k_sigma: float = 3.0, min_run: int = 3) -> tuple[bool, float]:
    """Reference rain detector: smoothed excess over a robust drift baseline vs noise level.

    Returns (decision, score) where score = max smoothed excess / sigma. Requires the excess to
    persist for `min_run` consecutive smoothed samples (rain cells last tens of minutes).
    """
    a = np.asarray(att, dtype=float)
    a = a[np.isfinite(a)]
    if a.size < 8:
        return False, 0.0
    sig = max(robust_sigma(a), 1e-6)
    resid = a - robust_trend(a)
    sm = np.convolve(resid, np.ones(3) / 3, mode="valid")
    score = float(np.max(sm) / sig)
    above = sm > 2.5 * sig
    run = best = 0
    for v in above:
        run = run + 1 if v else 0
        best = max(best, run)
    return bool(score > k_sigma and best >= min_run), score
