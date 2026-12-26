"""How the hybrid rain retrieval behaves when its input is degraded, or attacked.

One simulated 38 GHz link, minute data with real temporal structure (rain that starts, stops and
varies), four retrievals, and two kinds of trouble:

corruptions   what the instrument does: noise of several shapes *at the same standard deviation*,
              quantization, baseline drift, wet antenna, spikes, missing samples
attacks       what somebody could do on purpose: the worst change of the reported signal with every sample
              moved by at most ``eps`` dB (PGD), next to random changes of the same size

    from robustness import Config, make_data, train_all, corruption_table, attack_table
    cfg = Config()
    models = train_all(cfg)
    corruption_table(models, cfg); attack_table(models, cfg)

Run ``python robustness.py`` for the full tables in ``results/robustness``.

``hybrid_training`` builds its sequences as noise around one value, so its GRU has nothing to learn
from time. The data here are windows of a simulated rain series, and the model classes are used
unchanged. The scores are therefore not comparable with that module's.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

try:
    import core  # noqa: F401
except ImportError:  # run from src/ without the package installed
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from core.device import device_of, pick_device
from core.itu_p838 import get_k_alpha
from hybrid_nn import NeuralBranch, create_hybrid_model

RESULTS = Path(__file__).resolve().parents[1] / "results" / "robustness"


@dataclass(frozen=True)
class Config:
    freq_ghz: float = 38.0
    length_km: float = 1.5
    seq_len: int = 48                 # minutes the model sees; it estimates the last one
    n_train: int = 6000
    n_test: int = 3000
    noise_db: float = 0.1             # noise present in the clean data
    hidden: int = 32
    epochs: int = 25
    batch: int = 128
    lr: float = 3e-3
    train_eps_db: float = 1.0         # budget of worst-case training
    seeds: tuple = (0, 1, 2)
    wet_mm_h: float = 2.0             # "rain" for the hide-rain metric

    @property
    def k_alpha(self):
        return get_k_alpha(self.freq_ghz, "vertical")


# ------------------------------------------------------------------ data
def rain_windows(n: int, cfg: Config, rng: np.random.Generator) -> np.ndarray:
    """(n, seq_len) rain rates in mm/h: a log-AR(1) intensity inside on/off spells.

    About half the windows end in rain, far more than nature, so that rain hours are well sampled."""
    m = cfg.seq_len
    burn = 60
    phi, sd = 0.95, 0.9
    z = np.empty((n, m + burn))
    z[:, 0] = rng.normal(0, sd, n)
    wet = np.empty((n, m + burn), bool)
    wet[:, 0] = rng.random(n) < 0.5
    e = rng.normal(0, sd * np.sqrt(1 - phi**2), z.shape)
    u = rng.random(z.shape)
    for t in range(1, m + burn):
        z[:, t] = phi * z[:, t - 1] + e[:, t]
        wet[:, t] = np.where(u[:, t] < 1 / 40, ~wet[:, t - 1], wet[:, t - 1])
    return (np.exp(1.5 + z) * wet)[:, burn:]


def attenuate(rain: np.ndarray, cfg: Config) -> np.ndarray:
    k, a = cfg.k_alpha
    return k * rain**a * cfg.length_km


def make_data(n: int, cfg: Config, seed: int) -> dict:
    """Windows of excess attenuation ``x`` (dB, baseline removed) and rain at the last minute ``y``."""
    rng = np.random.default_rng([seed, n])
    rain = rain_windows(n, cfg, rng)
    x = attenuate(rain, cfg) + rng.normal(0, cfg.noise_db, rain.shape)
    return {"rain": rain, "x": x.astype(np.float32), "y": rain[:, -1].astype(np.float32)}


# ------------------------------------------------------------------ corruptions
def _unit_noise(kind: str, shape, rng) -> np.ndarray:
    """Zero-mean, unit-variance noise, so that shapes are compared at equal power."""
    if kind == "gaussian":
        return rng.normal(size=shape)
    if kind == "uniform":
        return rng.uniform(-np.sqrt(3), np.sqrt(3), shape)
    if kind == "laplace":
        return rng.laplace(0, 1 / np.sqrt(2), shape)
    if kind == "lognormal":           # skewed: mostly slightly low, sometimes far too high
        s = 1.0
        v = rng.lognormal(0, s, shape)
        return (v - np.exp(s**2 / 2)) / np.sqrt((np.exp(s**2) - 1) * np.exp(s**2))
    if kind == "ar1":                 # slow noise: neighbouring minutes err together
        phi = 0.95
        e = rng.normal(size=shape) * np.sqrt(1 - phi**2)
        out = np.empty(shape)
        out[:, 0] = rng.normal(size=shape[0])
        for t in range(1, shape[1]):
            out[:, t] = phi * out[:, t - 1] + e[:, t]
        return out
    raise ValueError(kind)


NOISE_KINDS = ("gaussian", "uniform", "laplace", "lognormal", "ar1")


def corrupt(kind: str, level: float, data: dict, rng: np.random.Generator) -> np.ndarray:
    """Degraded copy of ``data["x"]``. ``level`` is in dB, except ``missing`` (a fraction)."""
    x = data["x"].astype(float).copy()
    if level == 0:
        return x.astype(np.float32)
    if kind in NOISE_KINDS:
        x += level * _unit_noise(kind, x.shape, rng)
    elif kind == "quantization":      # the level is the step; the phase of the grid is arbitrary
        phase = rng.uniform(0, level, (len(x), 1))
        x = np.round((x + phase) / level) * level - phase
    elif kind == "baseline_high":     # baseline set too low: dry loss is read as rain
        x += level
    elif kind == "baseline_low":
        x -= level
    elif kind == "wet_antenna":       # a film that saturates in rain and dries slowly after it
        film = np.zeros(len(x))
        for t in range(x.shape[1]):
            r = data["rain"][:, t]
            film = np.where(r > 0.1, np.maximum(film * 0.9, 1 - np.exp(-r / 2)), film * 0.9)
            x[:, t] += level * film
    elif kind == "spikes":            # 5 % of samples jump up or down by the level
        hit = rng.random(x.shape) < 0.05
        x += level * hit * rng.choice([-1.0, 1.0], x.shape)
    elif kind == "missing":           # lost samples repeat the last one received
        lost = rng.random(x.shape) < level
        lost[:, 0] = False
        for t in range(1, x.shape[1]):
            x[:, t] = np.where(lost[:, t], x[:, t - 1], x[:, t])
    else:
        raise ValueError(f"unknown corruption {kind!r}")
    return x.astype(np.float32)


LEVELS = {**{k: (0.25, 0.5, 1.0, 2.0) for k in NOISE_KINDS},
          "quantization": (0.3, 0.5, 1.0, 2.0),
          "baseline_high": (0.25, 0.5, 1.0, 2.0), "baseline_low": (0.25, 0.5, 1.0, 2.0),
          "wet_antenna": (0.5, 1.0, 2.0, 3.0), "spikes": (1.0, 2.0, 5.0, 10.0),
          "missing": (0.1, 0.3, 0.5, 0.8)}


# ------------------------------------------------------------------ models
class PowerLaw(torch.nn.Module):
    """The plain ITU-R inversion of the last minute; nothing is learned."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.k, self.a = cfg.k_alpha
        self.length = cfg.length_km

    def forward(self, x):
        # the floor keeps the gradient finite at zero attenuation (0.0002 mm/h here)
        return (x[:, -1].clamp_min(1e-4) / (self.k * self.length)) ** (1 / self.a)


class Gru(torch.nn.Module):
    """The hybrid's own neural branch, alone."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.net = NeuralBranch(hidden_size=cfg.hidden)

    def forward(self, x):
        return self.net(x.unsqueeze(-1))

    def attack_output(self, x):
        """The output before its ReLU. An estimate of exactly 0 has no gradient, which would make the
        network look robust on dry windows only because the attack cannot see a direction."""
        h, _ = self.net.gru(x.unsqueeze(-1))
        return self.net.output_layer(h[:, -1]).squeeze(-1)


class Hybrid(torch.nn.Module):
    """``HybridRainModel``: learnable power law + GRU + gate."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.net = create_hybrid_model(cfg.freq_ghz, "vertical", hidden_size=cfg.hidden)
        self.length = cfg.length_km

    def forward(self, x):
        return self.parts(x)["rain_rate"]

    def parts(self, x):
        return self.net(x.unsqueeze(-1), link_length=self.length, baseline=0.0)


def _augment(x: np.ndarray, rain: np.ndarray, rng) -> np.ndarray:
    """Random mild corruption, a different one for each quarter of the batch."""
    kinds = ("gaussian", "ar1", "quantization", "baseline_high", "baseline_low", "spikes")
    out = x.copy()
    for part in np.array_split(rng.permutation(len(x)), 4):
        kind = kinds[rng.integers(len(kinds))]
        level = rng.uniform(0.1, 5.0 if kind == "spikes" else 1.0)
        out[part] = corrupt(kind, level, {"x": x[part], "rain": rain[part]}, rng)
    return out


def train(model, cfg: Config, seed: int, defence: str = "none", device: str = "auto"):
    """Fit on simulated windows. ``defence``: none, augment (random corruption) or worst_case (PGD).
    ``device``: see ``core.device``; the model stays there."""
    dev = pick_device(device)
    model.to(dev)
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, 77])
    tr = make_data(cfg.n_train, cfg, 100 + seed)
    y = torch.from_numpy(tr["y"]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs)
    for _ in range(cfg.epochs):
        for idx in np.array_split(rng.permutation(cfg.n_train), cfg.n_train // cfg.batch):
            xb = tr["x"][idx]
            if defence == "augment":
                xb = _augment(xb, tr["rain"][idx], rng)
            xb, yb = torch.from_numpy(xb).to(dev), y[idx]
            if defence == "worst_case":
                eps = float(rng.uniform(0, cfg.train_eps_db))
                xb = pgd(model, xb, yb, eps, steps=3, goal="error")
            model.train()
            if isinstance(model, Hybrid):  # with the model's own auxiliary branch losses
                loss = model.net.compute_loss(model.parts(xb), yb)["total"]
            else:
                loss = F.huber_loss(model(xb), yb, delta=1.0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    return model.eval()


MODELS = {"power law": (PowerLaw, None), "GRU": (Gru, "none"), "hybrid": (Hybrid, "none"),
          "hybrid + augmentation": (Hybrid, "augment"),
          "hybrid + worst-case training": (Hybrid, "worst_case")}


def train_all(cfg: Config, names=tuple(MODELS), log=print, device: str = "auto") -> dict:
    """{(name, seed): model}. The power law has nothing to train and appears once per seed."""
    out = {}
    for name in names:
        cls, defence = MODELS[name]
        for seed in cfg.seeds:
            torch.manual_seed(seed)
            model = cls(cfg)
            out[name, seed] = model.eval() if defence is None else train(model, cfg, seed, defence, device)
            log(f"{name}, seed {seed}: trained")
    return out


# ------------------------------------------------------------------ attacks
def on_grid(z, x, eps: float, grid_db: float):
    """``z`` as the instrument would report it: within ``eps`` of ``x`` and on its resolution grid."""
    z = torch.minimum(torch.maximum(z, x - eps), x + eps)
    if grid_db:
        z = torch.round(z / grid_db) * grid_db
        z = torch.where(z > x + eps + 1e-6, z - grid_db, z)
        z = torch.where(z < x - eps - 1e-6, z + grid_db, z)
    return z


def pgd(model, x, y, eps: float, steps: int = 40, goal: str = "error", grid_db: float = 0.0,
        restarts: int = 1):
    """Worst change of the window with every sample moved by at most ``eps`` dB.

    ``goal``: "error" raises the absolute error, "hide" lowers the rain estimate. ``grid_db`` rounds the
    *reported* values to the instrument's resolution (never past ``eps``). The best of all iterates and
    restarts is kept for each window, starting from the unmodified one and from the whole window moved
    up or down by ``eps``, so the result is never weaker than those. The attack runs where the model is
    and the result comes back on ``x``'s device."""
    if eps == 0:
        return x.clone()
    home, dev = x.device, device_of(model)
    x, y = x.to(dev), y.to(dev)
    model.eval()
    differentiable = getattr(model, "attack_output", model)

    def score(z, f=model):
        p = f(z)
        return -p if goal == "hide" else (p - y).abs()

    def feasible(z):
        return on_grid(z, x, eps, grid_db)

    best = x.clone()
    with torch.no_grad():
        best_s = score(x)
        for z in (feasible(x - eps), feasible(x + eps)):
            s = score(z)
            better = s > best_s
            best[better], best_s[better] = z[better], s[better]
    for r in range(restarts):
        # the first start is the centre for a smooth ascent, later ones are random
        z = x + (torch.rand_like(x) * 2 - 1) * eps * (0.1 if r == 0 else 1.0)
        for i in range(steps):
            z = z.detach().requires_grad_(True)
            with torch.backends.cudnn.flags(enabled=False):   # its GRU has no gradient in eval mode
                g, = torch.autograd.grad(score(z, differentiable).sum(), z)
            step = 2.5 * eps / steps * (1.0 if steps < 10 else 1.5 * (1 - i / steps) + 0.25)
            z = torch.minimum(torch.maximum(z.detach() + step * g.sign(), x - eps), x + eps)
            with torch.no_grad():
                f = feasible(z)
                s = score(f)
                better = s > best_s
                best[better], best_s[better] = f[better], s[better]
    return best.detach().to(home)


def simple_attack(name: str, x, eps: float, seed: int = 0, grid_db: float = 0.0):
    """Attacks that need no model: ``random`` signs of size eps, or every sample ``lowered`` by eps."""
    if name == "random":
        g = torch.Generator().manual_seed(seed)
        return on_grid(x + eps * (torch.randint(0, 2, x.shape, generator=g) * 2 - 1), x, eps, grid_db)
    if name == "lowered":
        return on_grid(x - eps, x, eps, grid_db)
    raise ValueError(name)


# ------------------------------------------------------------------ scores
def rmse(p, y) -> float:
    return float(np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2)))


def predict(model, x) -> np.ndarray:
    """All windows in one batch: the hybrid's gate normalises by the batch, so the batch is part of it."""
    model.eval()
    with torch.no_grad():
        return model(torch.as_tensor(x, device=device_of(model))).cpu().numpy()


def score(p, y, cfg: Config, p_clean=None) -> dict:
    wet = y >= cfg.wet_mm_h
    out = {"rmse": rmse(p, y), "bias_pct": 100 * float(p.sum() / y.sum() - 1),
           "false_rain": float((p[y == 0] >= cfg.wet_mm_h).mean())}
    if p_clean is not None:           # of the rain the model saw, how much is gone
        seen = wet & (p_clean >= cfg.wet_mm_h)
        out["hidden"] = float((p[seen] < cfg.wet_mm_h).mean())
    return out


def corruption_table(models: dict, cfg: Config, levels: dict = LEVELS) -> pd.DataFrame:
    """One row per corruption x level x model x seed. Every model sees the same degraded data."""
    test = make_data(cfg.n_test, cfg, 999)
    rows = []
    for (name, seed), model in models.items():
        clean = predict(model, test["x"])
        rows.append({"model": name, "seed": seed, "corruption": "clean", "level": 0.0,
                     **score(clean, test["y"], cfg, clean)})
        for i, (kind, lv) in enumerate(levels.items()):
            for level in lv:
                x = corrupt(kind, level, test, np.random.default_rng([5, i, int(level * 100)]))
                rows.append({"model": name, "seed": seed, "corruption": kind, "level": level,
                             **score(predict(model, x), test["y"], cfg, clean)})
    return pd.DataFrame(rows)


def attack_table(models: dict, cfg: Config, eps=(0.25, 0.5, 1.0, 2.0), n: int = 1000,
                 steps: int = 40, grid_db: float = 0.1) -> pd.DataFrame:
    """PGD (white box), PGD made on another seed of the same model (transfer), and model-free attacks."""
    test = make_data(cfg.n_test, cfg, 999)
    x, y = torch.from_numpy(test["x"][:n]), torch.from_numpy(test["y"][:n])
    adv = {}
    for key, model in models.items():
        for e in eps:
            for goal in ("error", "hide"):
                adv[key, e, goal] = pgd(model, x, y, e, steps, goal, grid_db)
    rows = []
    for (name, seed), model in models.items():
        clean = predict(model, x)
        others = [s for (m, s) in models if m == name and s != seed]
        for e in eps:
            tries = {"random": simple_attack("random", x, e, seed, grid_db),
                     "lowered": simple_attack("lowered", x, e, 0, grid_db),
                     "PGD, error": adv[(name, seed), e, "error"], "PGD, hide rain": adv[(name, seed), e, "hide"]}
            if others:
                tries["transfer, hide rain"] = adv[(name, others[0]), e, "hide"]
            for attack, z in tries.items():
                rows.append({"model": name, "seed": seed, "attack": attack, "eps_db": e,
                             **score(predict(model, z), y.numpy(), cfg, clean)})
    return pd.DataFrame(rows)


def attack_checks(models: dict, cfg: Config, n: int = 500) -> pd.DataFrame:
    """Is PGD a fair worst case? More steps and restarts, a huge budget, and the exact optimum of the
    power law (whose worst case is simply its last sample moved by eps)."""
    test = make_data(cfg.n_test, cfg, 999)
    x, y = torch.from_numpy(test["x"][:n]), torch.from_numpy(test["y"][:n])
    rows = []
    for (name, seed), model in models.items():
        if seed != cfg.seeds[0]:
            continue
        clean = predict(model, x)

        def hid(z):
            return score(predict(model, z), y.numpy(), cfg, clean)["hidden"]
        row = {"model": name, "PGD-40": hid(pgd(model, x, y, 1.0, 40, "hide")),
               "PGD-200 x 3": hid(pgd(model, x, y, 1.0, 200, "hide", restarts=3)),
               "one step": hid(pgd(model, x, y, 1.0, 1, "hide")),
               "eps 30 dB": hid(pgd(model, x, y, 30.0, 40, "hide"))}
        if name == "power law":
            row["exact"] = hid(x - 1.0)
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def batch_dependence(models: dict, cfg: Config, n: int = 300) -> pd.DataFrame:
    """The hybrid's gate normalises its input by the batch, so an answer depends on the other windows in
    it. How far does the answer for one window move when it is asked alone instead of with the rest?"""
    x = torch.from_numpy(make_data(cfg.n_test, cfg, 999)["x"][:n])
    rows = []
    for (name, seed), model in models.items():
        together = predict(model, x)
        alone = np.concatenate([predict(model, w[None]) for w in x])
        d = np.abs(together - alone)
        rows.append({"model": name, "seed": seed, "mean_change": d.mean(), "max_change": d.max()})
    return pd.DataFrame(rows)


def invented_rain(models: dict, cfg: Config, eps: float = 1.0, n: int = 1000) -> pd.DataFrame:
    """Mean rain (mm/h) read in dry windows, before and after the largest-error attack.

    An amount, because a share above a threshold misleads here: raising a dry link by 1 dB gives the power
    law about 1.8 mm/h, just under the 2 mm/h limit, so small differences flip most windows."""
    test = make_data(cfg.n_test, cfg, 999)
    x, y = torch.from_numpy(test["x"][:n]), torch.from_numpy(test["y"][:n])
    dry = test["y"][:n] == 0
    rows = []
    for (name, seed), model in models.items():
        z = pgd(model, x, y, eps, 40, "error", 0.1)
        rows.append({"model": name, "seed": seed, "clean": predict(model, x)[dry].mean(),
                     "attacked": predict(model, z)[dry].mean()})
    return pd.DataFrame(rows)


def save_models(models: dict, path: Path) -> None:
    torch.save({f"{n}|{s}": m.state_dict() for (n, s), m in models.items()}, path)


def load_models(path: Path, cfg: Config) -> dict:
    out = {}
    for key, state in torch.load(path, map_location="cpu", weights_only=True).items():
        name, seed = key.split("|")
        model = MODELS[name][0](cfg)
        model.load_state_dict(state)
        out[name, int(seed)] = model.eval()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="one seed, small data (a few minutes)")
    ap.add_argument("--out", type=Path, default=RESULTS)
    ap.add_argument("--device", default="auto", help="auto, gpu, cuda, cuda:N, mps or cpu (see core.device)")
    args = ap.parse_args()
    torch.set_num_threads(4)          # small recurrent networks get slower with more
    cfg = Config(n_train=3000, n_test=600, epochs=15, seeds=(0, 1)) if args.quick else Config()
    args.out.mkdir(parents=True, exist_ok=True)
    models = train_all(cfg, device=args.device)
    save_models(models, args.out / "models.pt")
    batch_dependence(models, cfg).to_csv(args.out / "batch_dependence.csv", index=False, float_format="%.5g")
    corruption_table(models, cfg).to_csv(args.out / "corruptions.csv", index=False, float_format="%.5g")
    attack_table(models, cfg).to_csv(args.out / "attacks.csv", index=False, float_format="%.5g")
    checks = attack_checks(models, cfg)
    checks.to_csv(args.out / "attack_checks.csv", float_format="%.5g")
    (args.out / "settings.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    print(checks)


if __name__ == "__main__":
    main()
