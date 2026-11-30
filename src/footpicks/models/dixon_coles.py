"""Modèle de Dixon-Coles (1997) avec pondération temporelle, régularisation L2 et cible buts/xG.

log λ_dom = mu + home + att[dom] + def[ext]
log λ_ext = mu + att[ext] + def[dom]
P(x, y) = tau(x, y; λ, μ, rho) · Pois(x; λ) · Pois(y; μ)

Vraisemblance pondérée par exp(-xi · Δt) (Δt en jours avant la date de référence), pénalité
L2 `l2 · Σ (att_i - c_i)² + (def_i + c_i)²` (c_i = -new_team_offset pour les promus, 0 sinon) ;
la pénalité tire vers la moyenne les équipes à peu de matchs. La cible de la partie Poisson peut
être un mélange (1 - w_xg)·buts + w_xg·xG (quasi-vraisemblance) ; la correction tau utilise
toujours les buts réels. Un modèle par championnat (l'avantage domicile est donc propre au
championnat). Ajustement L-BFGS-B avec gradient analytique vectorisé.
"""
from __future__ import annotations

import logging
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson
from threadpoolctl import threadpool_limits

from footpicks.clock import info_cutoff, result_time
from footpicks.models.common import PROB_COLS, prev_season

log = logging.getLogger("footpicks.models.dixon_coles")

MAX_GOALS = 10
RHO_BOUNDS = (-0.25, 0.25)


@dataclass
class DCFit:
    """Paramètres ajustés d'un modèle Dixon-Coles (un championnat)."""

    teams: list[str]
    attack: np.ndarray
    defense: np.ndarray
    mu: float
    home: float
    rho: float
    new_teams: set[str] = field(default_factory=set)
    new_team_offset: float = 0.0
    success: bool = True

    def team_params(self, team: str) -> tuple[float, float]:
        idx = {t: i for i, t in enumerate(self.teams)}
        if team in idx:
            i = idx[team]
            return float(self.attack[i]), float(self.defense[i])
        # équipe jamais vue : on la traite comme un promu
        return -self.new_team_offset, self.new_team_offset

    def rates(self, home: list[str], away: list[str]) -> tuple[np.ndarray, np.ndarray]:
        idx = {t: i for i, t in enumerate(self.teams)}
        att = np.array([self.attack[idx[t]] if t in idx else -self.new_team_offset for t in home + away])
        de = np.array([self.defense[idx[t]] if t in idx else self.new_team_offset for t in home + away])
        n = len(home)
        lam = np.exp(self.mu + self.home + att[:n] + de[n:])
        mu = np.exp(self.mu + att[n:] + de[:n])
        return lam, mu


def _tau_terms(gh: np.ndarray, ga: np.ndarray, lam: np.ndarray, mu: np.ndarray, rho: float):
    """log tau et ses dérivées par rapport à log λ, log μ et rho (vectorisé)."""
    n = len(gh)
    logt = np.zeros(n)
    dl = np.zeros(n)
    dm = np.zeros(n)
    dr = np.zeros(n)
    m00 = (gh == 0) & (ga == 0)
    m01 = (gh == 0) & (ga == 1)
    m10 = (gh == 1) & (ga == 0)
    m11 = (gh == 1) & (ga == 1)
    if m00.any():
        lm = lam[m00] * mu[m00]
        t = np.maximum(1.0 - lm * rho, 1e-10)
        logt[m00] = np.log(t)
        dl[m00] = -lm * rho / t
        dm[m00] = -lm * rho / t
        dr[m00] = -lm / t
    if m01.any():
        t = np.maximum(1.0 + lam[m01] * rho, 1e-10)
        logt[m01] = np.log(t)
        dl[m01] = lam[m01] * rho / t
        dr[m01] = lam[m01] / t
    if m10.any():
        t = np.maximum(1.0 + mu[m10] * rho, 1e-10)
        logt[m10] = np.log(t)
        dm[m10] = mu[m10] * rho / t
        dr[m10] = mu[m10] / t
    if m11.any():
        t = max(1.0 - rho, 1e-10)
        logt[m11] = np.log(t)
        dr[m11] = -1.0 / t
    return logt, dl, dm, dr


def fit_dc_arrays(
    hi: np.ndarray,
    ai: np.ndarray,
    yh: np.ndarray,
    ya: np.ndarray,
    gh: np.ndarray,
    ga: np.ndarray,
    w: np.ndarray,
    n_teams: int,
    center: np.ndarray,
    l2: float,
    x0: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Ajuste les paramètres [att(n), def(n), mu, home, rho] ; renvoie (theta, succès)."""
    n = n_teams

    def fun(theta: np.ndarray) -> tuple[float, np.ndarray]:
        att, de = theta[:n], theta[n : 2 * n]
        m0, hm, rho = theta[2 * n], theta[2 * n + 1], theta[2 * n + 2]
        loglam = m0 + hm + att[hi] + de[ai]
        logmu = m0 + att[ai] + de[hi]
        lam, mu = np.exp(loglam), np.exp(logmu)
        logt, dl, dm, dr = _tau_terms(gh, ga, lam, mu, rho)
        ll = w * (yh * loglam - lam + ya * logmu - mu + logt)
        rh = w * (yh - lam + dl)  # d ll / d log λ
        ra = w * (ya - mu + dm)  # d ll / d log μ
        g = np.empty_like(theta)
        g[:n] = np.bincount(hi, rh, n) + np.bincount(ai, ra, n)
        g[n : 2 * n] = np.bincount(ai, rh, n) + np.bincount(hi, ra, n)
        g[2 * n] = rh.sum() + ra.sum()
        g[2 * n + 1] = rh.sum()
        g[2 * n + 2] = np.sum(w * dr)
        # pénalité : att vers center, def vers -center
        pa = att - center
        pd_ = de + center
        f = -ll.sum() + l2 * (pa @ pa + pd_ @ pd_)
        g = -g
        g[:n] += 2 * l2 * pa
        g[n : 2 * n] += 2 * l2 * pd_
        return float(f), g

    if x0 is None:
        mean_goals = max(float(np.average((yh + ya) / 2, weights=w)), 0.1)
        x0 = np.concatenate([center, -center, [np.log(mean_goals), 0.2, -0.05]])
    bounds = [(-3, 3)] * (2 * n) + [(-3, 3), (-1, 1), RHO_BOUNDS]
    scale = 1.0 / max(float(w.sum()), 1e-9)  # objectif normalisé : tolérances indépendantes de la taille

    def fun_scaled(theta: np.ndarray) -> tuple[float, np.ndarray]:
        f, g = fun(theta)
        return f * scale, g * scale

    # BLAS multi-thread : ~40x plus lent sur ce petit problème (L-BFGS-B), on force 1 thread
    with threadpool_limits(limits=1, user_api="blas"):
        res = minimize(fun_scaled, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 1000, "gtol": 1e-7, "ftol": 1e-12})
    log.debug("DC : %d itérations, %d évaluations", res.nit, res.nfev)
    return res.x, bool(res.success)


class DixonColes:
    """Dixon-Coles pour un championnat. Interface : fit(train_df) / predict_proba(df)."""

    def __init__(self, xi: float = 0.002, w_xg: float = 0.0, l2: float = 1.0, new_team_offset: float = 0.0) -> None:
        self.xi = xi
        self.w_xg = w_xg
        self.l2 = l2
        self.new_team_offset = new_team_offset
        self.fit_: DCFit | None = None

    def fit(
        self,
        train_df: pd.DataFrame,
        ref_date: pd.Timestamp | None = None,
        new_teams: set[str] | None = None,
        warm: DCFit | None = None,
    ) -> "DixonColes":
        """Ajuste sur train_df (colonnes home_team, away_team, fthg, ftag, date, [home_xg, away_xg]).

        ref_date : date de référence de la pondération (défaut : lendemain du dernier match).
        """
        df = train_df.dropna(subset=["fthg", "ftag"])
        dates = pd.to_datetime(df["date"])
        if ref_date is None:
            ref_date = dates.max() + pd.Timedelta(days=1)
        teams = sorted(set(df["home_team"]) | set(df["away_team"]))
        tidx = {t: i for i, t in enumerate(teams)}
        hi = df["home_team"].map(tidx).to_numpy()
        ai = df["away_team"].map(tidx).to_numpy()
        gh = df["fthg"].to_numpy(dtype=float)
        ga = df["ftag"].to_numpy(dtype=float)
        yh, ya = gh.copy(), ga.copy()
        if self.w_xg > 0 and "home_xg" in df.columns:
            xh = df["home_xg"].to_numpy(dtype=float)
            xa = df["away_xg"].to_numpy(dtype=float)
            ok = ~(np.isnan(xh) | np.isnan(xa))
            yh[ok] = (1 - self.w_xg) * gh[ok] + self.w_xg * xh[ok]
            ya[ok] = (1 - self.w_xg) * ga[ok] + self.w_xg * xa[ok]
        dt = (pd.Timestamp(ref_date) - dates).dt.days.to_numpy(dtype=float)
        w = np.exp(-self.xi * dt)
        new_teams = new_teams or set()
        center = np.array([-self.new_team_offset if t in new_teams else 0.0 for t in teams])
        x0 = None
        if warm is not None:
            x0 = np.concatenate(
                [
                    [warm.team_params(t)[0] if t in warm.teams else c for t, c in zip(teams, center)],
                    [warm.team_params(t)[1] if t in warm.teams else -c for t, c in zip(teams, center)],
                    [warm.mu, warm.home, warm.rho],
                ]
            )
        theta, ok = fit_dc_arrays(hi, ai, yh, ya, gh, ga, w, len(teams), center, self.l2, x0)
        n = len(teams)
        self.fit_ = DCFit(
            teams=teams,
            attack=theta[:n],
            defense=theta[n : 2 * n],
            mu=float(theta[2 * n]),
            home=float(theta[2 * n + 1]),
            rho=float(theta[2 * n + 2]),
            new_teams=set(new_teams),
            new_team_offset=self.new_team_offset,
            success=ok,
        )
        if not ok:
            log.warning("Ajustement DC non convergé (%d matchs)", len(df))
        return self

    def predict_rates(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        assert self.fit_ is not None, "modèle non ajusté"
        return self.fit_.rates(list(df["home_team"]), list(df["away_team"]))

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        assert self.fit_ is not None, "modèle non ajusté"
        lam, mu = self.predict_rates(df)
        out = probs_from_rates(lam, mu, self.fit_.rho)
        out.index = df.index
        return out


def score_matrices(lam: np.ndarray, mu: np.ndarray, rho: float, max_goals: int = MAX_GOALS) -> np.ndarray:
    """Matrices de scores (n, G+1, G+1) avec correction Dixon-Coles, renormalisées."""
    g = np.arange(max_goals + 1)
    ph = poisson.pmf(g[None, :], lam[:, None])
    pa = poisson.pmf(g[None, :], mu[:, None])
    m = ph[:, :, None] * pa[:, None, :]
    m[:, 0, 0] *= np.maximum(1 - lam * mu * rho, 0)
    m[:, 0, 1] *= np.maximum(1 + lam * rho, 0)
    m[:, 1, 0] *= np.maximum(1 + mu * rho, 0)
    m[:, 1, 1] *= max(1 - rho, 0)
    m /= m.sum(axis=(1, 2), keepdims=True)
    return m


def probs_from_rates(lam: np.ndarray, mu: np.ndarray, rho: float) -> pd.DataFrame:
    """Probabilités de marché (1X2, O/U 2,5, BTTS) depuis les intensités."""
    m = score_matrices(lam, mu, rho)
    g = np.arange(m.shape[1])
    diff = g[:, None] - g[None, :]
    tot = g[:, None] + g[None, :]
    p_h = (m * (diff > 0)).sum(axis=(1, 2))
    p_d = (m * (diff == 0)).sum(axis=(1, 2))
    p_a = (m * (diff < 0)).sum(axis=(1, 2))
    p_o = (m * (tot > 2.5)).sum(axis=(1, 2))
    p_btts = m[:, 1:, 1:].sum(axis=(1, 2))
    return pd.DataFrame(
        {
            "p_h": p_h,
            "p_d": p_d,
            "p_a": p_a,
            "p_o25": p_o,
            "p_u25": 1 - p_o,
            "p_btts_y": p_btts,
            "p_btts_n": 1 - p_btts,
            "lam_h": lam,
            "lam_a": mu,
        }
    )


def _walk_forward_league(
    league_df: pd.DataFrame,
    refit_every_days: int,
    xi: float,
    w_xg: float,
    l2: float,
    new_team_offset: float,
    max_history_days: int,
    min_train_matches: int,
    mode: str = "snapshot",
) -> pd.DataFrame:
    df = league_df.copy()
    df["_d"] = pd.to_datetime(df["date"]).dt.normalize()
    # Tri STABLE avec clé de départage (objection 22) : l'ordre des matchs d'une même date ne dépend
    # plus de la longueur du tableau, donc les probas d'une saison ne dépendent pas des saisons
    # futures chargées (sinon écarts ~1e-6 dus à l'ordre des sommes).
    df = df.sort_values(["_d", "match_id"], kind="mergesort") if "match_id" in df.columns else df.sort_values("_d", kind="mergesort")
    if mode == "snapshot":
        return _walk_forward_league_snapshot(df, xi, w_xg, l2, new_team_offset, max_history_days, min_train_matches)
    if mode != "date":
        raise ValueError(f"mode inconnu : {mode!r}")
    start = df["_d"].min()
    # début de bloc : start + k·refit_every_days (ne dépend que de la première date)
    block = ((df["_d"] - start).dt.days // refit_every_days).to_numpy()
    df["_block"] = block
    seasons_prev: dict[str, set[str]] = {}
    model = DixonColes(xi=xi, w_xg=w_xg, l2=l2, new_team_offset=new_team_offset)
    warm: DCFit | None = None
    outs: list[pd.DataFrame] = []
    played = df.dropna(subset=["fthg", "ftag"])
    for b, part in df.groupby("_block", sort=True):
        t0 = start + pd.Timedelta(days=int(b) * refit_every_days)
        train = played[(played["_d"] < t0) & (played["_d"] >= t0 - pd.Timedelta(days=max_history_days))]
        assert (train["_d"] < part["_d"].min()).all()
        if len(train) < min_train_matches:
            continue
        season = str(part["season"].iloc[0])
        if season not in seasons_prev:
            prev = df[df["season"].astype(str) == prev_season(season)]
            seasons_prev[season] = (set(prev["home_team"]) | set(prev["away_team"])) if not prev.empty else set()
        prev_teams = seasons_prev[season]
        teams_train = set(train["home_team"]) | set(train["away_team"])
        new = (teams_train - prev_teams) if prev_teams else set()
        model.fit(train, ref_date=t0, new_teams=new, warm=warm)
        warm = model.fit_
        assert model.fit_ is not None
        model.fit_.new_teams = new
        pr = model.predict_proba(part)
        pr.index = part["match_id"].to_numpy()
        outs.append(pr)
    if not outs:
        return pd.DataFrame(columns=PROB_COLS + ["lam_h", "lam_a"])
    return pd.concat(outs)


def _new_teams(df: pd.DataFrame, season: str, train: pd.DataFrame, cache: dict[str, set[str]]) -> set[str]:
    """Équipes de l'historique absentes de la saison précédente (promues) ; vide sans saison précédente."""
    if season not in cache:
        prev = df[df["season"].astype(str) == prev_season(season)]
        cache[season] = (set(prev["home_team"]) | set(prev["away_team"])) if not prev.empty else set()
    prev_teams = cache[season]
    teams_train = set(train["home_team"]) | set(train["away_team"])
    return (teams_train - prev_teams) if prev_teams else set()


def _walk_forward_league_snapshot(
    df: pd.DataFrame,
    xi: float,
    w_xg: float,
    l2: float,
    new_team_offset: float,
    max_history_days: int,
    min_train_matches: int,
) -> pd.DataFrame:
    """Horloge « relevé des cotes » : un ajustement par ``info_cutoff`` distinct (vendredi / mardi
    12:00), sur les seuls matchs TERMINÉS avant ce cutoff (``result_time`` < cutoff), pondération
    exp(-xi·Δt) à partir du cutoff. Les matchs du samedi ne servent donc pas au dimanche."""
    df = df.copy()
    df["_cut"] = info_cutoff(df).to_numpy()
    df["_avail"] = result_time(df).to_numpy()
    played = df.dropna(subset=["fthg", "ftag"])
    model = DixonColes(xi=xi, w_xg=w_xg, l2=l2, new_team_offset=new_team_offset)
    warm: DCFit | None = None
    cache: dict[str, set[str]] = {}
    outs: list[pd.DataFrame] = []
    for cut, part in df.groupby("_cut", sort=True):
        cut = pd.Timestamp(cut)
        lo = cut.normalize() - pd.Timedelta(days=max_history_days)
        train = played[(played["_avail"] < cut) & (played["_d"] >= lo)]
        assert (train["_avail"] < cut).all() and (train["_d"] < part["_d"].min()).all()
        if len(train) < min_train_matches:
            continue
        seasons = part["season"].astype(str).unique()
        assert len(seasons) == 1, f"cutoff {cut} à cheval sur deux saisons"
        new = _new_teams(df, str(seasons[0]), train, cache)
        model.fit(train, ref_date=cut.normalize(), new_teams=new, warm=warm)
        warm = model.fit_
        assert model.fit_ is not None
        pr = model.predict_proba(part)
        pr.index = part["match_id"].to_numpy()
        outs.append(pr)
    if not outs:
        return pd.DataFrame(columns=PROB_COLS + ["lam_h", "lam_a"])
    return pd.concat(outs)


def walk_forward_dc(
    matches: pd.DataFrame,
    refit_every_days: int = 7,
    xi: float = 0.002,
    w_xg: float = 0.0,
    l2: float = 1.0,
    new_team_offset: float = 0.0,
    max_history_days: int = 1100,
    min_train_matches: int = 150,
    n_jobs: int = 1,
    prefix: str = "dc_",
    mode: str = "snapshot",
) -> pd.DataFrame:
    """Prédictions Dixon-Coles walk-forward, un modèle par championnat.

    mode="snapshot" (défaut, v1.1) : ré-ajusté à chaque relevé des cotes d'ouverture (``info_cutoff``,
    vendredi / mardi 12:00) sur les seuls matchs terminés avant ce relevé (``refit_every_days``
    ignoré). mode="date" (v1) : les matchs de chaque championnat sont découpés en blocs de `refit_every_days` jours ; le modèle
    est ré-ajusté au début de chaque bloc avec les seuls matchs joués de date STRICTEMENT antérieure
    au début du bloc (donc à chaque match prédit). Les matchs sans assez d'historique
    (< min_train_matches) ne reçoivent pas de prédiction. Renvoie un DataFrame indexé par match_id :
    {prefix}p_h ... {prefix}p_btts_n, {prefix}lam_h, {prefix}lam_a.
    """
    args = (refit_every_days, xi, w_xg, l2, new_team_offset, max_history_days, min_train_matches, mode)
    groups = [g for _, g in matches.groupby("league", sort=True)]
    if n_jobs > 1 and len(groups) > 1:
        with ProcessPoolExecutor(max_workers=min(n_jobs, len(groups)), mp_context=mp.get_context("fork")) as ex:
            parts = list(ex.map(_walk_forward_league, groups, *[[a] * len(groups) for a in args]))
    else:
        parts = [_walk_forward_league(g, *args) for g in groups]
    out = pd.concat([p for p in parts if not p.empty]) if any(not p.empty for p in parts) else pd.DataFrame(columns=PROB_COLS + ["lam_h", "lam_a"])
    out.index.name = "match_id"
    log.info("DC walk-forward (%s) : %d prédictions (xi=%.4f, w_xg=%.2f, l2=%.2f)", mode, len(out), xi, w_xg, l2)
    return out.add_prefix(prefix)
