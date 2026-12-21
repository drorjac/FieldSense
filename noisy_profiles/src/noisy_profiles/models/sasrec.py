"""SASRec-style sequential recommender (Kang & McAuley 2018), small, in torch.

Causal self-attention over the last `maxlen` items of a user's history; at each position the model
scores the next item with a dot product against item embeddings. Loss: binary cross-entropy with one
sampled negative per position, as in the paper. Training sequences are cropped at a random end point
each epoch so long histories contribute more than their last `maxlen` items. Early stopping on
validation NDCG@10.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from labcore.logs import get_logger
from labcore.seeding import seed_everything

from ..data import Dataset
from .base import Context, Recommender, popularity_scores

log = get_logger("noisy_profiles.sasrec")


class _Net(nn.Module):
    def __init__(self, n_items: int, maxlen: int, dim: int, heads: int, blocks: int, dropout: float):
        super().__init__()
        self.item = nn.Embedding(n_items + 1, dim, padding_idx=0)  # 0 = padding, item i -> i + 1
        self.pos = nn.Embedding(maxlen, dim)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, blocks, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        self.maxlen = maxlen
        nn.init.normal_(self.item.weight, std=dim ** -0.5)
        nn.init.normal_(self.pos.weight, std=dim ** -0.5)
        with torch.no_grad():
            self.item.weight[0].zero_()

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        L = seq.shape[1]
        x = self.item(seq) * (self.item.embedding_dim ** 0.5) + self.pos(torch.arange(L, device=seq.device))
        keep = (seq > 0).unsqueeze(-1).float()  # timeline mask, as in the original SASRec
        x = self.drop(x) * keep
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=seq.device), 1)
        # causal mask only: a key-padding mask as well leaves the padded rows with no visible key, and
        # torch's fused inference path then returns NaN for the whole row (seen under no_grad)
        h = self.enc(x, mask=causal)
        return self.norm(h) * keep


class SASRec(Recommender):
    name = "sasrec"

    def __init__(self, maxlen: int = 50, dim: int = 64, heads: int = 2, blocks: int = 2, dropout: float = 0.2,
                 epochs: int = 40, lr: float = 1e-3, batch: int = 128, patience: int = 4, seed: int = 0,
                 threads: int = 2, steps_per_epoch: int = 100):
        self.maxlen, self.dim, self.heads, self.blocks, self.dropout = maxlen, dim, heads, blocks, dropout
        self.epochs, self.lr, self.batch, self.patience, self.seed, self.threads = epochs, lr, batch, patience, seed, threads
        self.steps_per_epoch = steps_per_epoch

    def _pad(self, items: np.ndarray) -> np.ndarray:
        s = np.zeros(self.maxlen, dtype=np.int64)
        tail = items[-self.maxlen:] + 1
        if len(tail):
            s[-len(tail):] = tail
        return s

    def fit(self, ds: Dataset, train: pd.DataFrame, val: Any | None = None) -> None:
        torch.set_num_threads(self.threads)
        seed_everything(self.seed)
        rng = np.random.default_rng(self.seed)
        self.net = _Net(ds.n_items, self.maxlen, self.dim, self.heads, self.blocks, self.dropout)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, betas=(0.9, 0.98))
        seqs = [g.item.to_numpy() for _, g in train.sort_values("ts", kind="stable").groupby("user", sort=False)]
        seqs = [s for s in seqs if len(s) >= 2]
        avail = np.unique(train.item.to_numpy())
        best, best_state, bad = -1.0, None, 0
        for ep in range(self.epochs):
            self.net.train()
            # an "epoch" = steps_per_epoch batches of users sampled with replacement, each cropped at a random
            # end point, so short datasets still get enough updates and every prefix is a training example
            for _ in range(self.steps_per_epoch):
                rows_in, rows_pos = [], []
                for k in rng.integers(0, len(seqs), self.batch):
                    s = seqs[k]
                    s = s[: int(rng.integers(2, len(s) + 1))]
                    rows_in.append(self._pad(s[:-1]))
                    rows_pos.append(self._pad(s[1:]))
                inp = torch.as_tensor(np.stack(rows_in))
                pos = torch.as_tensor(np.stack(rows_pos))
                neg = torch.as_tensor(avail[rng.integers(0, len(avail), size=tuple(pos.shape))] + 1) * (pos > 0)
                h = self.net(inp)
                ps = (h * self.net.item(pos)).sum(-1)
                ns = (h * self.net.item(neg)).sum(-1)
                mask = (pos > 0).float()
                loss = (nn.functional.binary_cross_entropy_with_logits(ps, torch.ones_like(ps), reduction="none")
                        + nn.functional.binary_cross_entropy_with_logits(ns, torch.zeros_like(ns), reduction="none"))
                loss = (loss * mask).sum() / mask.sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
            if val is not None:
                m = float(val(self))
                log.info("sasrec epoch %d val ndcg@10 %.4f", ep, m)
                if m > best:
                    best, bad = m, 0
                    best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.best_val = best

    def score(self, users: np.ndarray, ctx: Context) -> np.ndarray:
        self.net.eval()
        pop = popularity_scores(ctx.events, ctx.ds.n_items, ctx.t_now)
        out = np.empty((len(users), ctx.ds.n_items))
        seqs, has = [], []
        for u in users:
            h = ctx.history(int(u)).item.to_numpy()
            seqs.append(self._pad(h))
            has.append(len(h) > 0)
        W = self.net.item.weight[1:].detach()
        with torch.no_grad():
            for b in range(0, len(users), 512):
                h = self.net(torch.as_tensor(np.stack(seqs[b:b + 512])))[:, -1]
                out[b:b + 512] = (h @ W.T).numpy()
        out[~np.asarray(has)] = pop / pop.max()  # no history at all: popularity
        return out
