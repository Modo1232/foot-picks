"""Faux championnats au schéma ``matches`` du contrat (tests des features, sans base réelle).

- clubs réels (noms football-data, tirés de features/stadiums.csv), montées / descentes de 3 clubs ;
- calendrier aller-retour (méthode du cercle), journées étalées vendredi-lundi, quelques journées
  en milieu de semaine (-> cas « 3 matchs en 8 jours ») ;
- buts Poisson (forces attaque/défense persistantes + avantage domicile), xG bruités corrélés,
  tirs, cotes d'ouverture bruitées et de clôture plus précises, avec marges.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

STADIUMS = Path(__file__).resolve().parents[1] / "src" / "footpicks" / "features" / "stadiums.csv"


def _n_teams(league: str, season: str) -> int:
    if league == "BUN" or (league == "L1" and season >= "2324"):
        return 18
    return 20


def _round_robin(teams: list[str], rng: np.random.Generator) -> list[list[tuple[str, str]]]:
    t = list(teams)
    rng.shuffle(t)
    n = len(t)
    rounds = []
    for r in range(n - 1):
        pairs = []
        for i in range(n // 2):
            a, b = t[i], t[n - 1 - i]
            pairs.append((a, b) if (r + i) % 2 == 0 else (b, a))
        rounds.append(pairs)
        t = [t[0]] + [t[-1]] + t[1:-1]
    return rounds + [[(b, a) for a, b in p] for p in rounds]


def _probs(lh: float, la: float) -> tuple[float, float, float, float]:
    g = np.arange(11)
    ph, pa = poisson.pmf(g, lh), poisson.pmf(g, la)
    m = np.outer(ph, pa)
    m /= m.sum()
    tot = np.add.outer(g, g)
    return float(np.tril(m, -1).sum()), float(np.trace(m)), float(np.triu(m, 1).sum()), float(m[tot > 2.5].sum())


def _odds(p: np.ndarray, rng: np.random.Generator, noise: float, margin: float) -> np.ndarray:
    lp = np.log(p) + rng.normal(0, noise, size=len(p))
    q = np.exp(lp) / np.exp(lp).sum()
    return np.round(1.0 / (q * (1 + margin)), 2)


def make_matches(
    leagues: tuple[str, ...] = ("EPL", "L1"),
    seasons: tuple[str, ...] = ("1516", "1617", "1718", "1819"),
    seed: int = 0,
    unplayed_last_rounds: int = 0,
) -> pd.DataFrame:
    """Génère un DataFrame trié par kickoff. ``unplayed_last_rounds`` : dernières journées de la
    dernière saison sans résultat (simule les matchs à venir)."""
    rng = np.random.default_rng(seed)
    st = pd.read_csv(STADIUMS)
    rows = []
    for league in leagues:
        pool = st.loc[st["league"] == league, "team"].tolist()
        strength = {t: (rng.normal(0, 0.25), rng.normal(0, 0.2)) for t in pool}
        current = pool[: _n_teams(league, seasons[0])]
        for si, season in enumerate(seasons):
            n = _n_teams(league, season)
            if len(current) != n:
                current = current[:n] if len(current) > n else current + [t for t in pool if t not in current][: n - len(current)]
            year = 2000 + int(season[:2])
            start = pd.Timestamp(f"{year}-08-10")
            start += pd.Timedelta(days=(5 - start.dayofweek) % 7)  # samedi
            rounds = _round_robin(current, rng)
            weekend = start
            pts = {t: 0 for t in current}
            for r, pairs in enumerate(rounds):
                midweek = r % 7 == 3
                if midweek:
                    base = weekend + pd.Timedelta(days=3)  # mardi après la journée du week-end
                else:
                    weekend = weekend + pd.Timedelta(days=7) if r > 0 else start
                    base = weekend
                for h, a in pairs:
                    off = int(rng.integers(0, 2)) if midweek else int(rng.choice([-1, 0, 0, 1, 1, 2]))
                    d = base + pd.Timedelta(days=off)
                    ah, dh = strength[h]
                    aa, da = strength[a]
                    lh = float(np.exp(0.28 + ah - da + 0.12))
                    la = float(np.exp(0.18 + aa - dh - 0.08))
                    p_h, p_d, p_a, p_o = _probs(lh, la)
                    hg, ag = int(rng.poisson(lh)), int(rng.poisson(la))
                    hxg = max(0.05, 0.6 * lh + 0.4 * hg + rng.normal(0, 0.25))
                    axg = max(0.05, 0.6 * la + 0.4 * ag + rng.normal(0, 0.25))
                    o_open = _odds(np.array([p_h, p_d, p_a]), rng, 0.12, 0.025)
                    o_close = _odds(np.array([p_h, p_d, p_a]), rng, 0.04, 0.02)
                    ou_open = _odds(np.array([p_o, 1 - p_o]), rng, 0.10, 0.03)
                    ou_close = _odds(np.array([p_o, 1 - p_o]), rng, 0.04, 0.025)
                    hs, as_ = int(rng.poisson(hxg * 8 + 4)), int(rng.poisson(axg * 8 + 4))
                    row = {
                        "league": league, "season": season, "date": d.strftime("%Y-%m-%d"),
                        "kickoff": d + pd.Timedelta(hours=int(rng.choice([13, 15, 17, 20]))),
                        "home_team": h, "away_team": a, "fthg": hg, "ftag": ag,
                        "ftr": "H" if hg > ag else ("D" if hg == ag else "A"),
                        "hthg": int(rng.binomial(hg, 0.45)), "htag": int(rng.binomial(ag, 0.45)),
                        "hs": hs, "as_": as_, "hst": int(rng.binomial(hs, 0.35)), "ast": int(rng.binomial(as_, 0.35)),
                        "hc": int(rng.poisson(5)), "ac": int(rng.poisson(4)), "hy": int(rng.poisson(1.8)),
                        "ay": int(rng.poisson(2)), "hr": int(rng.random() < 0.05), "ar": int(rng.random() < 0.06),
                        "ps_h": o_open[0], "ps_d": o_open[1], "ps_a": o_open[2],
                        "psc_h": o_close[0], "psc_d": o_close[1], "psc_a": o_close[2],
                        "b365_h": o_open[0] * 0.97, "b365_d": o_open[1] * 0.97, "b365_a": o_open[2] * 0.97,
                        "b365c_h": o_close[0] * 0.97, "b365c_d": o_close[1] * 0.97, "b365c_a": o_close[2] * 0.97,
                        "avg_h": o_open[0] * 0.96, "avg_d": o_open[1] * 0.96, "avg_a": o_open[2] * 0.96,
                        "avgc_h": o_close[0] * 0.96, "avgc_d": o_close[1] * 0.96, "avgc_a": o_close[2] * 0.96,
                        "max_h": o_close[0] * 1.02, "max_d": o_close[1] * 1.02, "max_a": o_close[2] * 1.02,
                        "p_o25": ou_open[0], "p_u25": ou_open[1], "pc_o25": ou_close[0], "pc_u25": ou_close[1],
                        "b365_o25": ou_open[0] * 0.97, "b365_u25": ou_open[1] * 0.97,
                        "b365c_o25": ou_close[0] * 0.97, "b365c_u25": ou_close[1] * 0.97,
                        "avg_o25": ou_open[0] * 0.96, "avg_u25": ou_open[1] * 0.96,
                        "avgc_o25": ou_close[0] * 0.96, "avgc_u25": ou_close[1] * 0.96,
                        "home_xg": round(hxg, 3), "away_xg": round(axg, 3), "understat_id": None,
                        "_round": r, "_last_season": si == len(seasons) - 1, "_n_rounds": len(rounds),
                    }
                    if rng.random() < 0.02:
                        row["home_xg"] = row["away_xg"] = np.nan
                    if rng.random() < 0.01:
                        row["ps_h"] = row["ps_d"] = row["ps_a"] = np.nan
                    pts[h] += 3 if hg > ag else (1 if hg == ag else 0)
                    pts[a] += 3 if ag > hg else (1 if hg == ag else 0)
                    rows.append(row)
            # montées / descentes : 3 derniers remplacés par 3 clubs du réservoir (plus faibles)
            table = sorted(current, key=lambda t: -pts[t])
            down = table[-3:]
            reserve = [t for t in pool if t not in current]
            rng.shuffle(reserve)
            up = reserve[:3]
            for t in up:
                strength[t] = (strength[t][0] - 0.15, strength[t][1] - 0.1)
            current = [t for t in current if t not in down] + up
    df = pd.DataFrame(rows)
    if unplayed_last_rounds:
        fut = df["_last_season"] & (df["_round"] >= df["_n_rounds"] - unplayed_last_rounds)
        res_cols = ["fthg", "ftag", "hthg", "htag", "hs", "as_", "hst", "ast", "hc", "ac", "hy", "ay", "hr", "ar",
                    "home_xg", "away_xg", "psc_h", "psc_d", "psc_a", "pc_o25", "pc_u25"]
        df[res_cols] = df[res_cols].astype(float)
        df.loc[fut, res_cols] = np.nan
        df.loc[fut, "ftr"] = None
    df = df.drop(columns=["_round", "_last_season", "_n_rounds"])
    df["match_id"] = (df["league"] + "_" + df["date"] + "_" + df["home_team"] + "_" + df["away_team"]).str.replace(" ", "_")
    df["kickoff"] = pd.to_datetime(df["kickoff"])
    return df.sort_values(["kickoff", "match_id"]).reset_index(drop=True)
