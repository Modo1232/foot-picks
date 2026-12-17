"""Data loading: football-data.co.uk CSVs (downloaded by YOU) and a synthetic demo league.

Canonical match table (one row per match), documented column by column:

| column      | type      | meaning                                                    | missing ->           |
|-------------|-----------|------------------------------------------------------------|----------------------|
| match_id    | str       | unique id: league_date_home_away                           | never missing        |
| date        | datetime  | kick-off date                                              | row dropped          |
| league      | str       | league code (E0 = Premier League, F1 = Ligue 1, ...)       | never missing        |
| season      | str       | e.g. "2425"                                                | inferred from date   |
| home, away  | str       | team names as written by the source                        | row dropped          |
| hg, ag      | float     | full-time goals; NaN for an upcoming match                 | upcoming match       |
| hs, as_     | float     | shots                                                      | NaN, features skip   |
| hst, ast    | float     | shots on target                                            | NaN, features skip   |

Odds table (long format, one row per priced selection):
match_id, market, selection, odds (decimal), bookmaker.

Data NOT available for free in this pipeline: xG, line-ups, injuries, weather. They are not
invented: the corresponding features simply do not exist (see README, "Improvements").
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .markets import probs_from_matrix

MATCH_COLS = ["match_id", "date", "league", "season", "home", "away",
              "hg", "ag", "hs", "as_", "hst", "ast"]

# football-data.co.uk column names -> (market, selection). Bookmakers tried in this order.
FD_BOOKMAKERS = ["B365", "PS", "Avg"]
FD_1X2 = {"H": "{b}H", "D": "{b}D", "A": "{b}A"}
FD_OU25 = {"O": "{b}>2.5", "U": "{b}<2.5"}
FD_OU25_ALT = {"PS": "P"}  # Pinnacle O/U columns are "P>2.5" / "P<2.5"


def _season_from_date(d: pd.Timestamp) -> str:
    start = d.year if d.month >= 7 else d.year - 1
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


def make_match_id(league: str, date: pd.Timestamp, home: str, away: str) -> str:
    return f"{league}_{date:%Y%m%d}_{home}_{away}".replace(" ", "")


def load_football_data_csv(path: str | Path, league: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse one football-data.co.uk season file into (matches, odds).

    Files come from https://www.football-data.co.uk, downloaded by you or by sources.py
    (a few files, at most once a day, no scraping of HTML pages).
    """
    raw = _read_fd(path)
    # One file can mix leagues (football-data fixtures.csv): the league is read per row.
    leagues = raw["Div"].astype(str).str.strip() if league is None and "Div" in raw else pd.Series(league or "UNK", index=raw.index)
    dates = pd.to_datetime(raw["Date"], dayfirst=True, errors="coerce")
    raw = raw.assign(_date=dates).dropna(subset=["_date"])

    def col(name: str) -> pd.Series:
        return pd.to_numeric(raw[name], errors="coerce") if name in raw else pd.Series(np.nan, index=raw.index)

    m = pd.DataFrame({
        "date": raw["_date"].dt.normalize(),
        "league": leagues,
        "home": raw["HomeTeam"].str.strip(),
        "away": raw["AwayTeam"].str.strip(),
        "hg": col("FTHG"), "ag": col("FTAG"),
        "hs": col("HS"), "as_": col("AS"), "hst": col("HST"), "ast": col("AST"),
    })
    m["season"] = m["date"].map(_season_from_date)
    m["match_id"] = [make_match_id(lg, d, h, a) for lg, d, h, a in zip(m["league"], m["date"], m["home"], m["away"])]

    rows = []
    for idx, mid in zip(raw.index, m["match_id"]):
        r = raw.loc[idx]
        for market, mapping in (("1X2", FD_1X2), ("OU2.5", FD_OU25)):
            for b in FD_BOOKMAKERS:
                prefix = FD_OU25_ALT.get(b, b) if market == "OU2.5" else b
                names = {s: tpl.format(b=prefix) for s, tpl in mapping.items()}
                vals = {s: pd.to_numeric(r.get(n), errors="coerce") for s, n in names.items()}
                if all(pd.notna(v) and v > 1 for v in vals.values()):
                    rows += [(mid, market, s, float(v), b) for s, v in vals.items()]
                    break
        # Asian handicap: only half lines (no push). AHh = home handicap.
        line = pd.to_numeric(r.get("AHh"), errors="coerce")
        if pd.notna(line) and abs(line * 2) % 2 == 1 and abs(line) <= 1.5:
            for b in ("B365", "PS", "Avg"):
                oh, oa = (pd.to_numeric(r.get(f"{b}AHH"), errors="coerce"),
                          pd.to_numeric(r.get(f"{b}AHA"), errors="coerce"))
                if pd.notna(oh) and pd.notna(oa):
                    mk = f"AH{line:+g}"
                    rows += [(mid, mk, "H", float(oh), b), (mid, mk, "A", float(oa), b)]
                    break
    odds = pd.DataFrame(rows, columns=["match_id", "market", "selection", "odds", "bookmaker"])
    return m[MATCH_COLS].reset_index(drop=True), odds


def _read_fd(path: str | Path) -> pd.DataFrame:
    """Read a football-data CSV; tolerant to a UTF-8 byte-order mark and stray spaces."""
    raw = pd.read_csv(path, encoding="latin-1")
    raw.columns = [str(c).replace("ï»¿", "").replace("\ufeff", "").strip() for c in raw.columns]
    return raw.dropna(subset=["Date", "HomeTeam", "AwayTeam"])


def load_closing_odds(path: str | Path) -> pd.DataFrame:
    """Closing odds (columns B365C*, PSC*, AvgC*) for 1X2 and over/under 2.5, long format.

    Used to measure closing line value (CLV): did we get better odds than the final price?
    """
    raw = _read_fd(path)
    dates = pd.to_datetime(raw["Date"], dayfirst=True, errors="coerce").dt.normalize()
    league = raw["Div"].astype(str).str.strip()
    rows = []
    for i in raw.index:
        if pd.isna(dates[i]):
            continue
        mid = make_match_id(league[i], dates[i], str(raw.at[i, "HomeTeam"]).strip(), str(raw.at[i, "AwayTeam"]).strip())
        for market, cols in (("1X2", {"H": "{b}CH", "D": "{b}CD", "A": "{b}CA"}),
                             ("OU2.5", {"O": "{b}C>2.5", "U": "{b}C<2.5"})):
            for b in ("B365", "PS", "Avg"):
                names = {s_: c.format(b="P" if (b == "PS" and market == "OU2.5") else b) for s_, c in cols.items()}
                vals = {s_: pd.to_numeric(raw.at[i, n], errors="coerce") if n in raw else np.nan for s_, n in names.items()}
                if all(pd.notna(v) and v > 1 for v in vals.values()):
                    rows += [(mid, market, s_, float(v)) for s_, v in vals.items()]
                    break
    return pd.DataFrame(rows, columns=["match_id", "market", "selection", "close_odds"])


def load_folder(folder: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load every football-data CSV in `folder`, sorted by date, duplicates removed."""
    files = sorted(Path(folder).glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV in {folder}. Download season files from football-data.co.uk yourself, "
            "or run the demo: python -m footpicks demo")
    parts = [load_football_data_csv(f) for f in files]
    matches = pd.concat([p[0] for p in parts]).drop_duplicates("match_id")
    odds = pd.concat([p[1] for p in parts]).drop_duplicates(["match_id", "market", "selection"])
    return matches.sort_values(["date", "match_id"]).reset_index(drop=True), odds.reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# Synthetic demo league
# ----------------------------------------------------------------------------------------------

def _round_robin(teams: list[str]) -> list[list[tuple[str, str]]]:
    """Double round robin (circle method): each team hosts every other team once."""
    t = list(teams)
    n = len(t)
    rounds = []
    for r in range(n - 1):
        pairs = [(t[i], t[n - 1 - i]) for i in range(n // 2)]
        pairs = [(a, b) if (r + i) % 2 == 0 else (b, a) for i, (a, b) in enumerate(pairs)]
        rounds.append(pairs)
        t = [t[0]] + [t[-1]] + t[1:-1]
    return rounds + [[(b, a) for a, b in rnd] for rnd in rounds]


def _poisson_matrix(lh: float, la: float, max_goals: int = 10) -> np.ndarray:
    from scipy.stats import poisson
    g = np.arange(max_goals + 1)
    return np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))


def _bookmaker_odds(p: list[float], margin: float, overlapping: bool) -> list[float]:
    """Fake bookmaker prices with a margin loaded on long shots (power method, k < 1)."""
    from scipy.optimize import brentq
    p = np.clip(np.asarray(p), 1e-4, 1)
    if overlapping:  # double chance: proportional margin
        q = p * (1 + margin)
    else:
        k = brentq(lambda k: (p ** k).sum() - (1 + margin), 0.3, 1.0)
        q = p ** k
    return [max(1.01, round(1 / x, 2)) for x in q]


def make_demo_data(seed: int = 42, n_teams: int = 20, seasons: int = 5,
                   bookmaker_noise: float = 0.06, margin: float = 0.06,
                   hide_last_round: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a SYNTHETIC league (fake teams, fake results, fake odds) for demos and tests.

    Ground truth: each team has attack/defence strengths drifting slowly over time; goals are
    Poisson. The fake bookmaker knows the TRUE strengths up to a small noise (`bookmaker_noise`
    on the log scoring rates) and adds a `margin` to every market. That is deliberately realistic:
    a real bookmaker is better informed than a model built from results only, so the demo
    backtest should NOT find a durable edge. Numbers from this demo prove nothing about reality.
    """
    rng = np.random.default_rng(seed)
    teams = [f"Team {chr(65 + i)}" for i in range(n_teams)]
    att = rng.normal(0, 0.25, n_teams)
    dfn = rng.normal(0, 0.20, n_teams)
    base, home_adv = np.log(1.35), 0.25
    rows, odds_rows = [], []
    date0 = pd.Timestamp("2023-08-12")
    week = 0
    for s in range(seasons):
        sched = _round_robin(teams)
        for r, rnd in enumerate(sched):
            date = date0 + pd.Timedelta(weeks=week)
            week += 1
            att += rng.normal(0, 0.015, n_teams)
            dfn += rng.normal(0, 0.015, n_teams)
            for home, away in rnd:
                i, j = teams.index(home), teams.index(away)
                lh = np.exp(base + home_adv + att[i] - dfn[j])
                la = np.exp(base + att[j] - dfn[i])
                hg, ag = rng.poisson(lh), rng.poisson(la)
                hs, as_ = rng.poisson(lh * 9), rng.poisson(la * 9)
                hst, ast = rng.binomial(hs, 0.35), rng.binomial(as_, 0.35)
                mid = make_match_id("DEMO", date, home, away)
                upcoming = hide_last_round and s == seasons - 1 and r == len(sched) - 1
                rows.append({
                    "match_id": mid, "date": date, "league": "DEMO",
                    "season": f"S{s + 1}", "home": home, "away": away,
                    "hg": np.nan if upcoming else hg, "ag": np.nan if upcoming else ag,
                    "hs": np.nan if upcoming else hs, "as_": np.nan if upcoming else as_,
                    "hst": np.nan if upcoming else hst, "ast": np.nan if upcoming else ast,
                })
                # Bookmaker: true rates + noise, then margin applied proportionally per market.
                bh = lh * np.exp(rng.normal(0, bookmaker_noise))
                ba = la * np.exp(rng.normal(0, bookmaker_noise))
                probs = probs_from_matrix(_poisson_matrix(bh, ba))
                for mk in {k[0] for k in probs}:
                    sels = [k for k in probs if k[0] == mk]
                    for key, o in zip(sels, _bookmaker_odds([probs[k] for k in sels], margin, mk == "DC")):
                        odds_rows.append((mid, mk, key[1], o, "DEMO-BOOK"))
        date0 += pd.Timedelta(weeks=6)  # summer break
    matches = pd.DataFrame(rows)[MATCH_COLS]
    odds = pd.DataFrame(odds_rows, columns=["match_id", "market", "selection", "odds", "bookmaker"])
    return matches, odds


def validate_matches(m: pd.DataFrame) -> list[str]:
    """Data-quality checks. Returns a list of human-readable problems (empty = fine)."""
    problems = []
    if m["match_id"].duplicated().any():
        problems.append(f"{m['match_id'].duplicated().sum()} duplicated match ids")
    played = m.dropna(subset=["hg", "ag"])
    if ((played["hg"] < 0) | (played["ag"] < 0)).any():
        problems.append("negative goals")
    if (m["home"] == m["away"]).any():
        problems.append("team playing itself")
    miss = m[["hs", "hst"]].isna().mean()
    for c, v in miss.items():
        if v > 0.05:
            problems.append(f"column {c}: {v:.0%} missing (features using it fall back to goals)")
    return problems
