"""Dixon-Coles (1997) model with exponential time decay.

log(lambda_home) = mu + home + att[h] - def[a]
log(lambda_away) = mu        + att[a] - def[h]
Goals are Poisson, with the Dixon-Coles correction tau(rho) on the scores 0-0, 1-0, 0-1, 1-1
(real football has more 0-0 and 1-1 than independent Poisson predicts).

Fitting is done in two steps for speed and stability:
1. weighted Poisson likelihood with analytic gradient (L-BFGS) for mu, home, att, def;
2. rho by 1-D bounded maximisation of the full Dixon-Coles likelihood, other parameters fixed.
A small L2 penalty shrinks team strengths toward 0 (helps promoted teams with few matches).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson


def tau(hg: np.ndarray, ag: np.ndarray, lh: np.ndarray, la: np.ndarray, rho: float) -> np.ndarray:
    """Dixon-Coles low-score correction factor."""
    t = np.ones_like(lh, dtype=float)
    t = np.where((hg == 0) & (ag == 0), 1 - lh * la * rho, t)
    t = np.where((hg == 0) & (ag == 1), 1 + lh * rho, t)
    t = np.where((hg == 1) & (ag == 0), 1 + la * rho, t)
    t = np.where((hg == 1) & (ag == 1), 1 - rho, t)
    return t


@dataclass
class DixonColes:
    half_life_days: float = 180.0
    max_goals: int = 10
    l2: float = 0.5

    def fit(self, matches: pd.DataFrame, ref_date: pd.Timestamp) -> "DixonColes":
        """Fit on played matches strictly before `ref_date` (the caller guarantees no future rows)."""
        df = matches.dropna(subset=["hg", "ag"])
        df = df[df["date"] < ref_date]
        if len(df) < 50:
            raise ValueError("Dixon-Coles needs at least 50 played matches")
        self.teams = sorted(set(df["home"]) | set(df["away"]))
        idx = {t: i for i, t in enumerate(self.teams)}
        h = df["home"].map(idx).to_numpy()
        a = df["away"].map(idx).to_numpy()
        hg, ag = df["hg"].to_numpy(float), df["ag"].to_numpy(float)
        age = (ref_date - df["date"]).dt.days.to_numpy(float)
        w = 0.5 ** (age / self.half_life_days)
        n = len(self.teams)

        def nll(x):
            mu, home, att, dfn = x[0], x[1], x[2:2 + n], x[2 + n:]
            llh = mu + home + att[h] - dfn[a]
            lla = mu + att[a] - dfn[h]
            lh, la = np.exp(llh), np.exp(lla)
            ll = w * (hg * llh - lh + ag * lla - la)
            f = -ll.sum() + self.l2 * (att @ att + dfn @ dfn)
            rh, ra = w * (hg - lh), w * (ag - la)          # d ll / d log-rate
            g = np.zeros_like(x)
            g[0] = -(rh.sum() + ra.sum())
            g[1] = -rh.sum()
            g[2:2 + n] = -(np.bincount(h, rh, n) + np.bincount(a, ra, n)) + 2 * self.l2 * att
            g[2 + n:] = (np.bincount(a, rh, n) + np.bincount(h, ra, n)) + 2 * self.l2 * dfn
            return f, g

        x0 = np.zeros(2 + 2 * n)
        x0[0] = np.log(max(hg.mean(), 0.1))
        res = minimize(nll, x0, jac=True, method="L-BFGS-B")
        x = res.x
        self.mu, self.home = x[0], x[1]
        self.att = dict(zip(self.teams, x[2:2 + n]))
        self.dfn = dict(zip(self.teams, x[2 + n:]))
        lh = np.exp(self.mu + self.home + x[2:2 + n][h] - x[2 + n:][a])
        la = np.exp(self.mu + x[2:2 + n][a] - x[2 + n:][h])

        def neg_rho(rho):
            t = tau(hg, ag, lh, la, rho)
            return -(w * np.log(np.clip(t, 1e-10, None))).sum()

        self.rho = float(minimize_scalar(neg_rho, bounds=(-0.2, 0.2), method="bounded").x)
        self.n_matches = {t: int(((df["home"] == t) | (df["away"] == t)).sum()) for t in self.teams}
        return self

    def rates(self, home: str, away: str) -> tuple[float, float]:
        """Expected goals (lambda_home, lambda_away). Unknown teams get average strength 0."""
        ah, dh = self.att.get(home, 0.0), self.dfn.get(home, 0.0)
        aa, da = self.att.get(away, 0.0), self.dfn.get(away, 0.0)
        return float(np.exp(self.mu + self.home + ah - da)), float(np.exp(self.mu + aa - dh))

    def score_matrix(self, home: str, away: str) -> np.ndarray:
        """P(home scores i, away scores j) for i, j in 0..max_goals, renormalised to sum to 1."""
        lh, la = self.rates(home, away)
        g = np.arange(self.max_goals + 1)
        m = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
        m[0, 0] *= 1 - lh * la * self.rho
        m[0, 1] *= 1 + lh * self.rho
        m[1, 0] *= 1 + la * self.rho
        m[1, 1] *= 1 - self.rho
        m = np.clip(m, 0, None)
        return m / m.sum()
