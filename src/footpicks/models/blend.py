"""Mélange (stacking) : régression logistique sur les logits des probas DC, GBM et Pinnacle ouverture.

1X2 : multinomiale sur [log(p_h/p_d), log(p_a/p_d)] de chaque source.
O/U 2,5 et BTTS : binaire sur logit(p) de chaque source (pas de cote BTTS : DC + GBM seulement).
Lignes sans cote Pinnacle : sous-modèle sans la source Pinnacle. Ajusté en walk-forward sur les
seules saisons antérieures à la saison prédite.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from footpicks.models.common import MARKETS, PROB_COLS, assert_known_before, outcome_targets, season_key, to_logit, to_logits_multi

log = logging.getLogger("footpicks.models.blend")

TARGET_OF = {"1x2": "y_1x2", "ou25": "y_o25", "btts": "y_btts"}


def _x(df: pd.DataFrame, sources: list[str], market: str) -> np.ndarray:
    cols = MARKETS[market]
    parts = []
    for s in sources:
        p = df[[s + c for c in cols]].to_numpy(dtype=float)
        parts.append(to_logits_multi(p) if market == "1x2" else to_logit(p[:, 0])[:, None])
    return np.hstack(parts)


class BlendModel:
    """Interface fit(train_df) / predict_proba(df) ; les colonnes d'entrée sont {source}p_h, etc."""

    def __init__(self, sources: tuple[str, ...] = ("dc_", "gbm_", "pin_"), C: float = 1.0, per_league: bool = False) -> None:
        self.sources = list(sources)
        self.C = C
        self.per_league = per_league
        self.models: dict[tuple[str, str, tuple[str, ...]], LogisticRegression] = {}

    def _avail(self, df: pd.DataFrame, market: str) -> list[str]:
        return [s for s in self.sources if all(s + c in df.columns for c in MARKETS[market]) and df[s + MARKETS[market][0]].notna().any()]

    def _groups(self, df: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
        return [(str(k), g) for k, g in df.groupby("league")] if self.per_league else [("ALL", df)]

    def fit(self, train_df: pd.DataFrame) -> "BlendModel":
        tr = train_df.join(outcome_targets(train_df))
        for gkey, g in self._groups(tr):
            for market in MARKETS:
                srcs = self._avail(g, market)
                # sous-modèles : toutes les sources, puis sans Pinnacle (secours)
                variants = [tuple(srcs)] + ([tuple(s for s in srcs if s != "pin_")] if "pin_" in srcs else [])
                for v in variants:
                    if not v:
                        continue
                    cols = [s + c for s in v for c in MARKETS[market]]
                    gg = g.dropna(subset=cols + [TARGET_OF[market]])
                    if len(gg) < 200:
                        continue
                    y = gg[TARGET_OF[market]].to_numpy().astype(int)
                    self.models[(gkey, market, v)] = LogisticRegression(C=self.C, max_iter=2000).fit(_x(gg, list(v), market), y)
        return self

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index, columns=PROB_COLS, dtype=float)
        for gkey, g in self._groups(df):
            for market in MARKETS:
                cols = MARKETS[market]
                variants = sorted([k[2] for k in self.models if k[0] == gkey and k[1] == market], key=len, reverse=True)
                remaining = g.index
                for v in variants:
                    need = [s + c for s in v for c in cols]
                    if not all(c in g.columns for c in need):
                        continue
                    sub = g.loc[remaining]
                    sub = sub[sub[need].notna().all(axis=1)]
                    if sub.empty:
                        continue
                    q = self.models[(gkey, market, v)].predict_proba(_x(sub, list(v), market))
                    if market == "1x2":
                        out.loc[sub.index, cols] = q
                    else:
                        out.loc[sub.index, cols[0]] = q[:, 1]
                        out.loc[sub.index, cols[1]] = q[:, 0]
                    remaining = remaining.difference(sub.index)
        return out

    def coefficients(self) -> dict[str, list[float]]:
        return {f"{k[0]}/{k[1]}/{'+'.join(k[2])}": np.round(m.coef_.ravel(), 3).tolist() for k, m in self.models.items()}


def walk_forward_blend(
    data: pd.DataFrame,
    seasons: list[str],
    sources: tuple[str, ...] = ("dc_", "gbm_", "pin_"),
    C: float = 1.0,
    per_league: bool = False,
    prefix: str = "blend_",
    min_train_seasons: int = 1,
) -> pd.DataFrame:
    """Mélange walk-forward : pour chaque saison S, ajusté sur toutes les saisons < S où les entrées existent."""
    outs = []
    d = data.copy()
    d["season"] = d["season"].astype(str)
    for s in sorted(seasons, key=season_key):
        prior = d[d["season"].map(season_key) < season_key(s)]
        prior = prior[prior[[src + "p_h" for src in sources if src != "pin_"]].notna().all(axis=1)]
        if prior["season"].nunique() < min_train_seasons:
            log.warning("Mélange : pas de saison antérieure exploitable pour %s", s)
            continue
        pred = d[d["season"] == s]
        assert pd.to_datetime(prior["date"]).max() < pd.to_datetime(pred["date"]).min()
        assert_known_before(prior, pred, f"mélange {s}")
        m = BlendModel(sources, C, per_league).fit(prior)
        p = m.predict_proba(pred)
        p.index = pred["match_id"].to_numpy()
        outs.append(p)
        log.info("Mélange %s : ajusté sur %s", s, sorted(prior["season"].unique(), key=season_key))
    out = pd.concat(outs) if outs else pd.DataFrame(columns=PROB_COLS)
    out.index.name = "match_id"
    return out.add_prefix(prefix)
