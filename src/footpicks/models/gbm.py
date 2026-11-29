"""LightGBM : multiclasse 1X2, binaire plus/moins 2,5 et BTTS, avec calibration temporelle.

Schéma walk-forward par saison (pour prédire la saison S, saisons disponibles triées) :
- entraînement : saisons <= S-2 ; arrêt précoce sur les derniers `valid_frac` (par date) de cette
  tranche, puis ré-entraînement sur toute la tranche avec le nombre d'itérations retenu ;
- calibration (Platt multinomiale / binaire, ou isotonique) : saison S-1, strictement postérieure à
  l'entraînement et antérieure à S ; jamais ajustée sur les données prédites ;
- prédiction : saison S.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from footpicks.models.common import PROB_COLS, assert_known_before, outcome_targets, season_key, to_logit, to_logits_multi

log = logging.getLogger("footpicks.models.gbm")

LEAGUE_CODES = {"EPL": 0, "L1": 1, "LIGA": 2, "BUN": 3, "SA": 4}


@dataclass
class GBMConfig:
    num_leaves: int = 15
    learning_rate: float = 0.03
    min_data_in_leaf: int = 100
    feature_fraction: float = 0.7
    bagging_fraction: float = 0.8
    bagging_freq: int = 1
    lambda_l2: float = 5.0
    max_rounds: int = 1500
    early_stopping: int = 100
    valid_frac: float = 0.15
    calibration: str = "platt"  # "platt", "isotonic" ou "none"
    seed: int = 0
    num_threads: int = 4  # fixé (params.yaml) : résultats reproductibles bit à bit

    def lgb_params(self, objective: str, num_class: int | None = None) -> dict:
        p = {
            "objective": objective,
            "num_leaves": self.num_leaves,
            "learning_rate": self.learning_rate,
            "min_data_in_leaf": self.min_data_in_leaf,
            "feature_fraction": self.feature_fraction,
            "bagging_fraction": self.bagging_fraction,
            "bagging_freq": self.bagging_freq,
            "lambda_l2": self.lambda_l2,
            "verbosity": -1,
            "seed": self.seed,
            "num_threads": self.num_threads,
            "deterministic": True,
            # sans ce réglage, LightGBM choisit col/row-wise selon une mesure de temps (non déterministe sous charge)
            "force_col_wise": True,
        }
        if num_class:
            p["num_class"] = num_class
        return p


class Calibrator:
    """Calibration Platt (régression logistique sur logits) ou isotonique (par classe + renormalisation)."""

    def __init__(self, method: str, multiclass: bool) -> None:
        self.method = method
        self.multiclass = multiclass
        self.models: list = []

    def fit(self, p: np.ndarray, y: np.ndarray) -> "Calibrator":
        if self.method == "none":
            return self
        if self.method == "platt":
            x = to_logits_multi(p) if self.multiclass else to_logit(p)[:, None]
            self.models = [LogisticRegression(C=10.0, max_iter=1000).fit(x, y.astype(int))]
        else:
            k = p.shape[1] if self.multiclass else 1
            cols = range(k)
            self.models = [
                IsotonicRegression(y_min=1e-4, y_max=1 - 1e-4, out_of_bounds="clip").fit(
                    p[:, c] if self.multiclass else p, (y == c).astype(float) if self.multiclass else y
                )
                for c in cols
            ]
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        if self.method == "none" or not self.models:
            return p
        if self.method == "platt":
            x = to_logits_multi(p) if self.multiclass else to_logit(p)[:, None]
            q = self.models[0].predict_proba(x)
            return q if self.multiclass else q[:, 1]
        if self.multiclass:
            q = np.column_stack([m.predict(p[:, c]) for c, m in enumerate(self.models)])
            return q / q.sum(axis=1, keepdims=True)
        return self.models[0].predict(p)


def _design(df: pd.DataFrame, feature_cols: list[str], with_league: bool) -> pd.DataFrame:
    x = df[feature_cols].astype(float).copy()
    if with_league:
        x["league_code"] = df["league"].map(LEAGUE_CODES).fillna(-1).astype(float)
    return x


@dataclass
class _Target:
    name: str
    objective: str
    num_class: int | None


TARGETS = [_Target("y_1x2", "multiclass", 3), _Target("y_o25", "binary", None), _Target("y_btts", "binary", None)]


class GBMModel:
    """GBM 1X2 + O/U 2,5 + BTTS. Interface fit(train_df, calib_df) / predict_proba(df).

    train_df / calib_df / df : colonnes de features + league, date, fthg, ftag (cibles).
    per_league=True : un modèle par championnat ; sinon modèle commun avec code championnat.
    """

    def __init__(self, feature_cols: list[str], cfg: GBMConfig | None = None, per_league: bool = False) -> None:
        self.feature_cols = list(feature_cols)
        self.cfg = cfg or GBMConfig()
        self.per_league = per_league
        self.boosters: dict[tuple[str, str], lgb.Booster] = {}
        self.calibrators: dict[tuple[str, str], Calibrator] = {}
        self.best_iter: dict[tuple[str, str], int] = {}
        self.calib_ids: set[str] = set()
        self.train_ids: set[str] = set()

    def _groups(self, df: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
        if self.per_league:
            return [(str(k), g) for k, g in df.groupby("league", sort=True)]
        return [("ALL", df)]

    def _raw(self, key: tuple[str, str], df: pd.DataFrame) -> np.ndarray:
        x = _design(df, self.feature_cols, not self.per_league)
        return self.boosters[key].predict(x, num_iteration=self.best_iter[key])

    def fit(self, train_df: pd.DataFrame, calib_df: pd.DataFrame | None = None) -> "GBMModel":
        tr = train_df.join(outcome_targets(train_df)).sort_values("date")
        self.train_ids = set(tr["match_id"]) if "match_id" in tr else set()
        for gkey, g in self._groups(tr):
            for t in TARGETS:
                gg = g.dropna(subset=[t.name])
                key = (gkey, t.name)
                x = _design(gg, self.feature_cols, not self.per_league)
                y = gg[t.name].to_numpy()
                n_val = max(int(len(gg) * self.cfg.valid_frac), 50)
                params = self.cfg.lgb_params(t.objective, t.num_class)
                dtr = lgb.Dataset(x.iloc[:-n_val], y[:-n_val])
                dva = lgb.Dataset(x.iloc[-n_val:], y[-n_val:], reference=dtr)
                b = lgb.train(
                    params,
                    dtr,
                    num_boost_round=self.cfg.max_rounds,
                    valid_sets=[dva],
                    callbacks=[lgb.early_stopping(self.cfg.early_stopping, verbose=False)],
                )
                n_iter = max(int(b.best_iteration or 1), 10)
                full = lgb.train(params, lgb.Dataset(x, y), num_boost_round=n_iter)
                self.boosters[key] = full
                self.best_iter[key] = n_iter
                log.debug("GBM %s/%s : %d itérations, %d matchs", gkey, t.name, n_iter, len(gg))
        if calib_df is not None and self.cfg.calibration != "none":
            self.fit_calibration(calib_df)
        return self

    def fit_calibration(self, calib_df: pd.DataFrame) -> None:
        cal = calib_df.join(outcome_targets(calib_df))
        if "match_id" in cal:
            self.calib_ids = set(cal["match_id"])
            assert not (self.calib_ids & self.train_ids), "calibration sur des matchs d'entraînement"
        for gkey, g in self._groups(cal):
            for t in TARGETS:
                gg = g.dropna(subset=[t.name])
                key = (gkey, t.name)
                if key not in self.boosters or len(gg) < 100:
                    continue
                p = self._raw(key, gg)
                if t.num_class is None:
                    p = np.asarray(p)
                self.calibrators[key] = Calibrator(self.cfg.calibration, t.num_class is not None).fit(p, gg[t.name].to_numpy())

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.calib_ids and "match_id" in df:
            assert not (self.calib_ids & set(df["match_id"])), "prédiction sur des matchs de calibration"
        out = pd.DataFrame(index=df.index, columns=PROB_COLS, dtype=float)
        for gkey, g in self._groups(df):
            for t in TARGETS:
                key = (gkey, t.name)
                if key not in self.boosters:
                    continue
                p = self._raw(key, g)
                if key in self.calibrators:
                    p = self.calibrators[key].transform(p)
                if t.name == "y_1x2":
                    out.loc[g.index, ["p_h", "p_d", "p_a"]] = p
                elif t.name == "y_o25":
                    out.loc[g.index, "p_o25"] = p
                    out.loc[g.index, "p_u25"] = 1 - p
                else:
                    out.loc[g.index, "p_btts_y"] = p
                    out.loc[g.index, "p_btts_n"] = 1 - p
        return out


@dataclass
class WalkForwardInfo:
    """Traçabilité des tranches temporelles utilisées pour chaque saison prédite."""

    season: str
    train_seasons: list[str]
    calib_season: str
    train_max_date: str
    calib_min_date: str
    calib_max_date: str
    pred_min_date: str
    iterations: dict[str, int] = field(default_factory=dict)


def walk_forward_gbm(
    data: pd.DataFrame,
    feature_cols: list[str],
    seasons: list[str],
    cfg: GBMConfig | None = None,
    per_league: bool = False,
    prefix: str = "gbm_",
) -> tuple[pd.DataFrame, list[WalkForwardInfo]]:
    """GBM walk-forward par saison. data : une ligne par match (match_id, league, season, date,
    fthg, ftag + feature_cols). Pour chaque saison S de `seasons` : entraînement <= S-2,
    calibration S-1, prédiction S. Renvoie (probas indexées par match_id, infos)."""
    cfg = cfg or GBMConfig()
    all_seasons = sorted(data["season"].astype(str).unique(), key=season_key)
    outs: list[pd.DataFrame] = []
    infos: list[WalkForwardInfo] = []
    d = data.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.reset_index(drop=True)
    for s in sorted(seasons, key=season_key):
        i = all_seasons.index(s)
        if i < 2:
            log.warning("GBM : pas assez de saisons antérieures pour %s", s)
            continue
        train_s, cal_s = all_seasons[: i - 1], all_seasons[i - 1]
        train = d[d["season"].astype(str).isin(train_s)]
        calib = d[d["season"].astype(str) == cal_s]
        pred = d[d["season"].astype(str) == s]
        assert train["date"].max() < calib["date"].min() and calib["date"].max() < pred["date"].min()
        assert_known_before(pd.concat([train, calib]), pred, f"GBM {s}")
        m = GBMModel(feature_cols, cfg, per_league).fit(train, calib)
        p = m.predict_proba(pred)
        p.index = pred["match_id"].to_numpy()
        outs.append(p)
        infos.append(
            WalkForwardInfo(
                season=s,
                train_seasons=train_s,
                calib_season=cal_s,
                train_max_date=str(train["date"].max().date()),
                calib_min_date=str(calib["date"].min().date()),
                calib_max_date=str(calib["date"].max().date()),
                pred_min_date=str(pred["date"].min().date()),
                iterations={f"{k[0]}/{k[1]}": v for k, v in m.best_iter.items()},
            )
        )
        log.info("GBM %s : entraîné sur %s, calibré sur %s, itérations %s", s, train_s, cal_s, infos[-1].iterations)
    out = pd.concat(outs) if outs else pd.DataFrame(columns=PROB_COLS)
    out.index.name = "match_id"
    return out.add_prefix(prefix), infos


def config_from_dict(d: dict | None) -> GBMConfig:
    base = asdict(GBMConfig())
    base.update(d or {})
    return GBMConfig(**base)
