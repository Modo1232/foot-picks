"""Générateur de matchs synthétiques (format de la table `matches`) pour tester les modèles."""
from __future__ import annotations

import numpy as np
import pandas as pd

from footpicks.models.dixon_coles import score_matrices


def make_matches(
    leagues: tuple[str, ...] = ("EPL", "L1"),
    seasons: tuple[str, ...] = ("1516", "1617", "1718"),
    n_teams: int = 12,
    seed: int = 0,
    home: float = 0.25,
    rho: float = -0.08,
    mu: float = 0.15,
    sd: float = 0.3,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Double round-robin par saison, scores tirés d'un Dixon-Coles aux paramètres connus.

    Renvoie (matches, vrais paramètres par championnat). Paramètres fixes au fil des saisons.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    truth: dict[str, dict] = {}
    for league in leagues:
        teams = [f"{league}_T{i:02d}" for i in range(n_teams)]
        att = rng.normal(0, sd, n_teams)
        att -= att.mean()
        de = rng.normal(0, sd, n_teams)
        de -= de.mean()
        truth[league] = {"teams": teams, "attack": att, "defense": de, "home": home, "rho": rho, "mu": mu}
        for s_i, season in enumerate(seasons):
            year = 2000 + int(season[:2])
            d0 = pd.Timestamp(f"{year}-08-10")
            pairs = [(h, a) for h in range(n_teams) for a in range(n_teams) if h != a]
            rng.shuffle(pairs)
            per_round = n_teams // 2
            for k, (h, a) in enumerate(pairs):
                date = d0 + pd.Timedelta(days=7 * (k // per_round) + int(k % 2))
                lam = np.exp(mu + home + att[h] + de[a])
                mu_a = np.exp(mu + att[a] + de[h])
                m = score_matrices(np.array([lam]), np.array([mu_a]), rho)[0]
                flat = rng.choice(m.size, p=m.ravel())
                gh, ga = divmod(int(flat), m.shape[1])
                ph = (np.tril(m, -1)).sum()
                pdraw = np.trace(m)
                pa = 1 - ph - pdraw
                marg = 1.04
                rows.append(
                    {
                        "league": league,
                        "season": season,
                        "date": date.strftime("%Y-%m-%d"),
                        "kickoff": date + pd.Timedelta(hours=15),
                        "home_team": teams[h],
                        "away_team": teams[a],
                        "fthg": gh,
                        "ftag": ga,
                        "ftr": "H" if gh > ga else ("D" if gh == ga else "A"),
                        "home_xg": max(0.05, lam + rng.normal(0, 0.3)),
                        "away_xg": max(0.05, mu_a + rng.normal(0, 0.3)),
                        "ps_h": 1 / (ph * marg),
                        "ps_d": 1 / (pdraw * marg),
                        "ps_a": 1 / (pa * marg),
                        "psc_h": 1 / (ph * marg),
                        "psc_d": 1 / (pdraw * marg),
                        "psc_a": 1 / (pa * marg),
                    }
                )
    df = pd.DataFrame(rows)
    df["match_id"] = df["league"] + "_" + df["date"] + "_" + df["home_team"] + "_" + df["away_team"]
    df = df.sort_values(["kickoff", "match_id"]).reset_index(drop=True)
    return df, truth


def make_features(matches: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Features factices (bruit + une feature informative de « forme » passée) indexées par match_id."""
    rng = np.random.default_rng(seed)
    f = pd.DataFrame(index=matches["match_id"].to_numpy())
    f.index.name = "match_id"
    f["noise_a"] = rng.normal(size=len(matches))
    f["noise_b"] = rng.normal(size=len(matches))
    f["mkt_logit"] = np.log(matches["ps_a"].to_numpy() / matches["ps_h"].to_numpy())
    return f


FEATURE_GROUPS_SYNTH: dict[str, list[str]] = {"bruit": ["noise_a", "noise_b"], "marche": ["mkt_logit"]}


def assert_frames_identical(a: pd.DataFrame, b: pd.DataFrame, label: str = "") -> None:
    """Égalité stricte (bit à bit, NaN == NaN) ; en cas d'échec, affiche l'écart max et les colonnes."""
    assert a.index.equals(b.index), f"{label} : index différents"
    assert list(a.columns) == list(b.columns), f"{label} : colonnes différentes"
    x, y = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
    same = (x == y) | (np.isnan(x) & np.isnan(y))
    if not same.all():
        with np.errstate(invalid="ignore"):
            diff = np.nanmax(np.where(same, 0.0, np.abs(x - y)))
        cols = [a.columns[j] for j in np.where(~same.all(axis=0))[0]]
        rows = [a.index[i] for i in np.where(~same.all(axis=1))[0]]
        raise AssertionError(
            f"{label} : {int((~same).sum())} valeurs différentes sur {same.size}, écart max = {diff:.3e} "
            f"(NaN d'un seul côté compté comme écart) ; colonnes {cols[:8]} ; lignes {rows[:5]}"
        )
