"""FT-Transformer (Gorishniy et al., 2021, "Revisiting Deep Learning Models
for Tabular Data") implemented from scratch in PyTorch.

Every feature becomes a d-dim token (numeric: x*w_j + b_j; categorical:
embedding lookup), a [CLS] token is prepended, and a stack of pre-norm
Transformer blocks lets features attend to each other. The [CLS] output is
classified with a linear head.
"""
from __future__ import annotations

import copy, time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)


class FTTransformer(nn.Module):
    def __init__(self, n_num, cat_cards, d=64, n_layers=3, n_heads=8, d_ff=128,
                 attn_drop=0.2, ff_drop=0.1, n_classes=5):
        super().__init__()
        self.num_w = nn.Parameter(torch.randn(n_num, d) * d ** -0.5)
        self.num_b = nn.Parameter(torch.randn(n_num, d) * d ** -0.5)
        self.cat_emb = nn.ModuleList([nn.Embedding(c + 1, d) for c in cat_cards])
        self.cls = nn.Parameter(torch.randn(1, 1, d) * d ** -0.5)
        layer = nn.TransformerEncoderLayer(d, n_heads, d_ff, dropout=ff_drop, activation="gelu",
                                           batch_first=True, norm_first=True)
        for l in [layer]:
            l.self_attn.dropout = attn_drop
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, n_classes))

    def forward(self, x_num, x_cat):
        tok = x_num.unsqueeze(-1) * self.num_w + self.num_b            # (B, n_num, d)
        if len(self.cat_emb):
            cat = torch.stack([e(x_cat[:, i]) for i, e in enumerate(self.cat_emb)], 1)
            tok = torch.cat([tok, cat], 1)
        tok = torch.cat([self.cls.expand(len(tok), -1, -1), tok], 1)
        return self.head(self.encoder(tok)[:, 0])


class FTTClassifier:
    """sklearn-style wrapper. Takes the 'tree' Preprocessor output (NaNs + pandas categories)."""

    def __init__(self, epochs=30, patience=4, lr=3e-4, wd=1e-5, batch=512, seed=0, **arch):
        self.epochs, self.patience, self.lr, self.wd, self.batch, self.seed, self.arch = \
            epochs, patience, lr, wd, batch, seed, arch

    def _enc(self, X: pd.DataFrame, fit=False):
        num = X[self.num_cols].astype(float)
        if fit:
            self.med = num.median(); self.mu = num.fillna(self.med).mean(); self.sd = num.fillna(self.med).std().replace(0, 1)
        num = ((num.fillna(self.med) - self.mu) / self.sd).clip(-6, 6).values.astype(np.float32)
        cat = np.stack([X[c].cat.codes.values + 1 for c in self.cat_cols], 1) if self.cat_cols else np.zeros((len(X), 0))
        return torch.tensor(num), torch.tensor(cat, dtype=torch.long)

    def fit(self, X, y, X_val, y_val, log=print):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        self.cat_cols = [c for c in X.columns if str(X[c].dtype) == "category"]
        self.num_cols = [c for c in X.columns if c not in self.cat_cols]
        xn, xc = self._enc(X, fit=True); vn, vc = self._enc(X_val)
        yt, yv = torch.tensor(y), torch.tensor(y_val)
        cards = [len(X[c].cat.categories) for c in self.cat_cols]
        self.model = FTTransformer(len(self.num_cols), cards, **self.arch)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.wd)
        best, best_state, bad = np.inf, None, 0
        self.history = []
        for ep in range(self.epochs):
            t = time.time(); self.model.train()
            perm = torch.randperm(len(yt))
            for i in range(0, len(perm), self.batch):
                b = perm[i:i + self.batch]
                loss = F.cross_entropy(self.model(xn[b], xc[b]), yt[b])
                opt.zero_grad(); loss.backward(); opt.step()
            vl = F.cross_entropy(torch.log(torch.tensor(self._proba(vn, vc)).clamp_min(1e-7)), yv).item()
            self.history.append(vl)
            log(f"  FTT epoch {ep:2d} val_logloss={vl:.4f} ({time.time() - t:.0f}s)")
            if vl < best - 1e-4:
                best, best_state, bad = vl, copy.deepcopy(self.model.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience: break
        self.model.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def _proba(self, xn, xc):
        self.model.eval()
        out = [F.softmax(self.model(xn[i:i + 4096], xc[i:i + 4096]), -1) for i in range(0, len(xn), 4096)]
        return torch.cat(out).numpy()

    def predict_proba(self, X):
        return self._proba(*self._enc(X))
