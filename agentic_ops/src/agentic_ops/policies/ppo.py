"""PPO (clipped surrogate, GAE) in plain torch, about 150 lines, no RL library.

Trained only on the `base` condition with episode seeds from a namespace disjoint from the evaluation
seeds (checked). Evaluated greedily (argmax) on all four conditions, so misleading / shift results
measure out-of-distribution behaviour, which is the point.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from labcore.logs import get_logger
from labcore.seeding import seed_everything

from ..env import OBS_DIM, NetOpsEnv, decode_action, observe
from ..sim import NetworkSim
from .scripted import Policy

log = get_logger("agentic_ops.ppo")

TRAIN_SEED_OFFSET = 1_000_000  # training episodes use seeds >= this; evaluation seeds are < this


@dataclass
class PPOConfig:
    total_steps: int = 300_000
    n_envs: int = 8
    rollout: int = 96  # steps per env per update (4 episodes of 24)
    epochs: int = 4
    minibatch: int = 256
    lr: float = 3e-4
    gamma: float = 0.97
    lam: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    hidden: int = 128
    seed: int = 0
    n_train_seeds: int = 20_000
    threads: int = 2


class ActorCritic(nn.Module):
    """Shared per-node network (permutation-equivariant over nodes).

    Each node's 11 features, concatenated with the mean over nodes and the 2 global features, go
    through one MLP that outputs that node's 5 action logits. The `wait` logit and the value come
    from the pooled representation. The same weights serve every node, so a fix learnt on node 2
    transfers to node 5. A flat MLP over all 68 inputs learnt a degenerate policy in the same budget.
    """

    def __init__(self, hidden: int = 128):
        super().__init__()
        from ..env import N_FEAT
        from ..sim import N_NODES, NODE_ACTIONS

        self.n_nodes, self.n_feat = N_NODES, N_FEAT
        self.node = nn.Sequential(nn.Linear(2 * N_FEAT + 2, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.node_pi = nn.Linear(hidden, len(NODE_ACTIONS))
        self.glob = nn.Sequential(nn.Linear(hidden + 2, hidden), nn.Tanh())
        self.wait_pi = nn.Linear(hidden, 1)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = x.shape[0]
        nodes = x[:, : self.n_nodes * self.n_feat].reshape(b, self.n_nodes, self.n_feat)
        g = x[:, self.n_nodes * self.n_feat:]
        ctx = nodes.mean(1, keepdim=True).expand(-1, self.n_nodes, -1)
        h = self.node(torch.cat([nodes, ctx, g.unsqueeze(1).expand(-1, self.n_nodes, -1)], -1))
        node_logits = self.node_pi(h).reshape(b, -1)
        z = self.glob(torch.cat([h.max(1).values, g], -1))
        logits = torch.cat([self.wait_pi(z), node_logits], -1)
        return logits, self.v(z).squeeze(-1)


def train_ppo(cfg: PPOConfig, out_path: str | Path | None = None) -> tuple[ActorCritic, list[dict[str, float]]]:
    torch.set_num_threads(cfg.threads)
    seed_everything(cfg.seed)
    train_seeds = list(range(TRAIN_SEED_OFFSET, TRAIN_SEED_OFFSET + cfg.n_train_seeds))
    envs = [NetOpsEnv("base", seeds=train_seeds[i::cfg.n_envs]) for i in range(cfg.n_envs)]
    obs = np.stack([e.reset()[0] for e in envs])
    net = ActorCritic(cfg.hidden)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    n_updates = max(1, cfg.total_steps // (cfg.n_envs * cfg.rollout))
    history: list[dict[str, float]] = []
    ep_returns: list[float] = []
    ep_success: list[float] = []
    running = np.zeros(cfg.n_envs)
    viol = np.zeros(cfg.n_envs)
    t0 = time.time()
    for upd in range(n_updates):
        for g in opt.param_groups:  # linear LR decay
            g["lr"] = cfg.lr * (1 - upd / n_updates)
        b_obs = np.zeros((cfg.rollout, cfg.n_envs, OBS_DIM), dtype=np.float32)
        b_act = np.zeros((cfg.rollout, cfg.n_envs), dtype=np.int64)
        b_logp = np.zeros((cfg.rollout, cfg.n_envs), dtype=np.float32)
        b_rew = np.zeros((cfg.rollout, cfg.n_envs), dtype=np.float32)
        b_done = np.zeros((cfg.rollout, cfg.n_envs), dtype=np.float32)
        b_val = np.zeros((cfg.rollout + 1, cfg.n_envs), dtype=np.float32)
        for t in range(cfg.rollout):
            with torch.no_grad():
                logits, v = net(torch.from_numpy(obs))
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
            b_obs[t], b_act[t], b_logp[t], b_val[t] = obs, a.numpy(), dist.log_prob(a).numpy(), v.numpy()
            for i, e in enumerate(envs):
                o, r, done, _, info = e.step(int(a[i]))
                b_rew[t, i], b_done[t, i] = r, float(done)
                running[i] += r
                viol[i] += 0 if info["sla_ok"] else 1
                if done:
                    ep_returns.append(running[i])
                    ep_success.append(float(viol[i] <= 6))
                    running[i] = viol[i] = 0
                    o, _ = e.reset()
                obs[i] = o
        with torch.no_grad():
            b_val[-1] = net(torch.from_numpy(obs))[1].numpy()
        adv = np.zeros_like(b_rew)
        last = np.zeros(cfg.n_envs, dtype=np.float32)
        for t in reversed(range(cfg.rollout)):
            nonterm = 1.0 - b_done[t]
            delta = b_rew[t] + cfg.gamma * b_val[t + 1] * nonterm - b_val[t]
            last = delta + cfg.gamma * cfg.lam * nonterm * last
            adv[t] = last
        ret = adv + b_val[:-1]
        f_obs = torch.from_numpy(b_obs.reshape(-1, OBS_DIM))
        f_act = torch.from_numpy(b_act.reshape(-1))
        f_logp = torch.from_numpy(b_logp.reshape(-1))
        f_adv = torch.from_numpy(adv.reshape(-1))
        f_ret = torch.from_numpy(ret.reshape(-1))
        n = f_obs.shape[0]
        for _ in range(cfg.epochs):
            perm = torch.randperm(n)
            for s in range(0, n, cfg.minibatch):
                idx = perm[s:s + cfg.minibatch]
                logits, v = net(f_obs[idx])
                dist = torch.distributions.Categorical(logits=logits)
                ratio = torch.exp(dist.log_prob(f_act[idx]) - f_logp[idx])
                a_n = (f_adv[idx] - f_adv[idx].mean()) / (f_adv[idx].std() + 1e-8)
                pg = -torch.min(ratio * a_n, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * a_n).mean()
                vf = ((v - f_ret[idx]) ** 2).mean()
                loss = pg + cfg.vf_coef * vf - cfg.ent_coef * dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        if ep_returns and (upd % 20 == 0 or upd == n_updates - 1):
            rec = {"update": upd, "steps": (upd + 1) * cfg.n_envs * cfg.rollout,
                   "mean_return": float(np.mean(ep_returns[-200:])), "success": float(np.mean(ep_success[-200:])),
                   "seconds": round(time.time() - t0, 1)}
            history.append(rec)
            log.info("ppo %s", rec)
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": net.state_dict(), "hidden": cfg.hidden, "config": cfg.__dict__}, p)
    return net, history


class PPOPolicy(Policy):
    name = "rl_ppo"

    def __init__(self, net: ActorCritic):
        self.net = net.eval()

    @classmethod
    def load(cls, path: str | Path) -> PPOPolicy:
        ck: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
        net = ActorCritic(ck["hidden"])
        net.load_state_dict(ck["state_dict"])
        return cls(net)

    def act(self, sim: NetworkSim) -> tuple[str, int | None]:
        with torch.no_grad():
            logits, _ = self.net(torch.from_numpy(observe(sim)).unsqueeze(0))
        return decode_action(int(logits.argmax(-1)))
