"""Matrix factorisation with the BPR loss (Rendle et al. 2009), in torch.

Users seen in training use their learned vector. Users without training events get a fold-in vector:
the mean embedding of the items in their history (no gradient steps), and popularity if that is empty
too. Items without training interactions keep their random initial vector: this is the known
cold-item weakness of collaborative filtering, measured separately in the cold-start metrics.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch

from labcore.logs import get_logger
from labcore.seeding import seed_everything

from ..data import Dataset
from .base import Context, Recommender, popularity_scores

log = get_logger("noisy_profiles.bpr")


class BPRMF(Recommender):
    name = "bpr_mf"

    def __init__(self, dim: int = 64, epochs: int = 30, lr: float = 0.01, reg: float = 1e-5, batch: int = 4096,
                 patience: int = 3, seed: int = 0):
        self.dim, self.epochs, self.lr, self.reg = dim, epochs, lr, reg
        self.batch, self.patience, self.seed = batch, patience, seed

    def fit(self, ds: Dataset, train: pd.DataFrame, val: Any | None = None) -> None:
        seed_everything(self.seed)
        g = torch.Generator().manual_seed(self.seed)
        self.U = torch.nn.Embedding(ds.n_users, self.dim)
        self.V = torch.nn.Embedding(ds.n_items, self.dim)
        for e in (self.U, self.V):
            torch.nn.init.normal_(e.weight, std=0.1, generator=g)
        self.seen_users = set(train.user.unique().tolist())
        pairs = train[["user", "item"]].drop_duplicates().to_numpy().copy()
        users = torch.as_tensor(pairs[:, 0])
        pos = torch.as_tensor(pairs[:, 1])
        avail = torch.as_tensor(np.unique(train.item.to_numpy()))  # negatives from items present in training
        opt = torch.optim.Adam(list(self.U.parameters()) + list(self.V.parameters()), lr=self.lr)
        best, best_state, bad = -1.0, None, 0
        for ep in range(self.epochs):
            perm = torch.randperm(len(pairs), generator=g)
            for s in range(0, len(pairs), self.batch):
                idx = perm[s:s + self.batch]
                u, i = users[idx], pos[idx]
                j = avail[torch.randint(len(avail), (len(idx),), generator=g)]
                eu, ei, ej = self.U(u), self.V(i), self.V(j)
                x = (eu * (ei - ej)).sum(-1)
                l2 = (eu.pow(2).sum() + ei.pow(2).sum() + ej.pow(2).sum()) / len(idx)
                loss = -torch.nn.functional.logsigmoid(x).mean() + self.reg * l2
                opt.zero_grad()
                loss.backward()
                opt.step()
            if val is not None:
                m = float(val(self))
                log.info("bpr epoch %d val ndcg@10 %.4f", ep, m)
                if m > best:
                    best, best_state, bad = m, (self.U.weight.detach().clone(), self.V.weight.detach().clone()), 0
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
        if best_state is not None:
            self.U.weight.data, self.V.weight.data = best_state
        self.best_val = best

    def score(self, users: np.ndarray, ctx: Context) -> np.ndarray:
        V = self.V.weight.detach().numpy()
        U = self.U.weight.detach().numpy()
        pop = popularity_scores(ctx.events, ctx.ds.n_items, ctx.t_now)
        out = np.empty((len(users), ctx.ds.n_items))
        for r, u in enumerate(users):
            if int(u) in self.seen_users:
                out[r] = V @ U[u]
            else:
                h = ctx.history(int(u))
                out[r] = V @ V[h.item.to_numpy()].mean(0) if len(h) else pop / pop.max()
        return out
