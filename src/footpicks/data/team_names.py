"""Correspondance des noms d'équipes Understat -> football-data et appariement des xG.

Procédure :
1. `propose_aliases` construit automatiquement la correspondance, championnat/saison par
   championnat/saison : table figée d'abord, puis égalité après normalisation, puis
   correspondance floue (difflib) restreinte aux équipes football-data du même
   championnat/saison, puis vote sur les rencontres (même date ±1 j, même score).
2. Le résultat est figé dans `team_aliases.csv` (versionné) ; une ligne proposée
   automatiquement porte `verified=0` tant qu'elle n'a pas été relue à la main.
3. `attach_xg` apparie les matchs par (league, date ±1 jour, home, away).
"""
from __future__ import annotations

import csv
import difflib
import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

log = logging.getLogger("footpicks.data.team_names")

ALIASES_CSV = Path(__file__).with_name("team_aliases.csv")
ALIAS_FIELDS = ["source", "league", "source_name", "canonical", "method", "verified"]

_STOP = {"fc", "cf", "ac", "as", "ss", "sc", "us", "afc", "sd", "ud", "rc", "ca", "rcd", "cd",
         "vfb", "vfl", "tsg", "sv", "fsv", "bc", "1", "club", "calcio", "de", "la", "the"}
_REPL = [
    (r"\bmanchester\b", "man"), (r"\butd\b", "united"), (r"\bsaint\b", "st"), (r"\bst\.", "st"),
    (r"\bathletic\b", "ath"), (r"\batletico\b", "ath"), (r"\bwolverhampton wanderers\b", "wolves"),
    (r"\bnottingham\b", "nott m"), (r"\bborussia\b", ""), (r"\bmonchengladbach\b", "m gladbach"),
    (r"\bparis saint germain\b", "paris sg"), (r"\bue\b", "u"), (r"oe", "o"), (r"ue", "u"),
]


def normalize(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9. ]+", " ", s)
    for pat, rep in _REPL:
        s = re.sub(pat, rep, s)
    s = re.sub(r"[.]", " ", s)
    toks = [t for t in s.split() if t not in _STOP and not re.fullmatch(r"\d{2,4}", t)]
    return " ".join(toks)


def best_match(name: str, norm_candidates: dict[str, str], cutoff: float = 0.6) -> tuple[str | None, str]:
    """Nom source -> nom canonique parmi `norm_candidates` ({forme normalisée: nom canonique}).

    1. égalité après normalisation ; 2. inclusion de mots (« leeds » ⊂ « leeds united ») si un seul
    candidat convient ; 3. difflib, restreint aux candidats partageant au moins un mot (évite
    « leeds united » -> « man united » : « united » seul est écarté car trop commun)."""
    nn = normalize(name)
    if nn in norm_candidates:
        return norm_candidates[nn], "normalized"
    toks = set(nn.split())
    sub = [v for k, v in norm_candidates.items() if k and (set(k.split()) <= toks or toks <= set(k.split()))]
    if len(sub) == 1:
        return sub[0], "tokens"
    common = {"united", "city", "town", "real", "st", "ath", "inter", "sporting", "olympique", "stade"}
    pool = [k for k in norm_candidates if (set(k.split()) & toks) - common]
    m = difflib.get_close_matches(nn, pool, n=2, cutoff=cutoff)
    if len(m) == 1 or (len(m) == 2 and difflib.SequenceMatcher(None, nn, m[0]).ratio()
                       - difflib.SequenceMatcher(None, nn, m[1]).ratio() > 0.1):
        return norm_candidates[m[0]], "fuzzy"
    return None, ""


# --------------------------------------------------------------------------- appariement SÛR (objection 18)
# Toponymes partagés par plusieurs clubs (forme normalisée) : un tel mot ne suffit JAMAIS à apparier
# (« Paris Saint-Germain » -> Paris FC, « Inter Milan » -> Milan, « Sheffield Wednesday » -> Sheffield United).
SHARED_TOPONYMS = frozenset({
    "paris", "milan", "man", "manchester", "sheffield", "madrid", "london", "bristol", "birmingham", "nott",
    "nottingham", "glasgow", "lisbon", "lisboa", "rome", "roma", "turin", "torino", "genoa", "genova", "sevilla",
    "seville", "munich", "munchen", "berlin", "hamburg", "barcelona", "valencia", "liverpool", "verona",
})
# Mots « de remplissage » : ne portent pas l'identité d'un club (ils peuvent rester non appariés).
FILLER = frozenset({"united", "city", "town", "real", "st", "ath", "inter", "sporting", "olympique", "stade",
                    "club", "racing", "deportivo", "hotspur", "albion", "wanderers", "rovers", "county",
                    "and", "fc", "cf", "ac", "as", "sc", "afc"}) | frozenset(_STOP)


def _toks(norm: str) -> set[str]:
    return set(norm.split())


def _shared_toponyms(norm_candidates: dict[str, str]) -> set[str]:
    """Toponymes fixes + mots présents dans au moins deux candidats (ex. « paris » : Paris SG et Paris FC)."""
    seen: Counter = Counter()
    for k in norm_candidates:
        seen.update(_toks(k))
    return set(SHARED_TOPONYMS) | {t for t, n in seen.items() if n >= 2}


def is_bare_toponym(name: str, norm_candidates: dict[str, str] | None = None) -> bool:
    """Le nom ne contient que des toponymes partagés et des mots de remplissage (« Paris FC », « AC Milan »,
    « Real Madrid ») : jamais apparié par normalisation, inclusion de mots ou difflib."""
    topo = _shared_toponyms(norm_candidates or {})
    return not (_toks(normalize(name)) - topo - FILLER)


def best_match_safe(name: str, norm_candidates: dict[str, str], cutoff: float = 0.6) -> tuple[str | None, str]:
    """Comme ``best_match`` mais SÛR (objection 18) :

    * un nom réduit à un toponyme partagé (+ remplissage) n'est jamais apparié automatiquement ;
    * égalité après normalisation, inclusion de mots et difflib exigent un mot commun INFORMATIF
      (ni toponyme partagé, ni remplissage) ;
    * inclusion de mots : aucun mot restant ne doit appartenir à un AUTRE candidat (mot « non expliqué »).
    Le résultat reste un alias à vérifier (``verified=0``) : il ne sert jamais à une proposition."""
    nn = normalize(name)
    toks = _toks(nn)
    topo = _shared_toponyms(norm_candidates)
    informative = toks - topo - FILLER
    if not informative:
        return None, "toponyme"
    if nn in norm_candidates:
        return norm_candidates[nn], "normalized"
    others_tokens: dict[str, set[str]] = {k: set().union(*(_toks(o) for o in norm_candidates if o != k))
                                          for k in norm_candidates}
    sub = []
    for k, v in norm_candidates.items():
        kt = _toks(k)
        if not k or not (kt <= toks or toks <= kt):
            continue
        if not ((kt & toks) - topo - FILLER):
            continue
        rest = (toks ^ kt) - FILLER
        if rest & others_tokens[k]:
            continue
        sub.append(v)
    if len(sub) == 1:
        return sub[0], "tokens"
    if len(sub) > 1:
        return None, "ambigu"
    pool = [k for k in norm_candidates if (_toks(k) & toks) - topo - FILLER]
    m = difflib.get_close_matches(nn, pool, n=2, cutoff=cutoff)
    if len(m) == 1 or (len(m) == 2 and difflib.SequenceMatcher(None, nn, m[0]).ratio()
                       - difflib.SequenceMatcher(None, nn, m[1]).ratio() > 0.1):
        return norm_candidates[m[0]], "fuzzy"
    return None, ""


@dataclass(frozen=True)
class Alias:
    source: str
    league: str
    source_name: str
    canonical: str
    method: str
    verified: bool


def read_aliases(path: Path = ALIASES_CSV) -> list[Alias]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return [
            Alias(r["source"], r["league"], r["source_name"], r["canonical"], r["method"],
                  r["verified"].strip() in {"1", "true", "True"})
            for r in csv.DictReader(f)
        ]


def write_aliases(aliases: list[Alias], path: Path = ALIASES_CSV) -> None:
    rows = sorted(set(aliases), key=lambda a: (a.source, a.league, a.source_name))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(ALIAS_FIELDS)
        for a in rows:
            w.writerow([a.source, a.league, a.source_name, a.canonical, a.method, int(a.verified)])


def _fixture_votes(us: pd.DataFrame, fd: pd.DataFrame, known: dict[str, str]) -> dict[str, Counter]:
    """Pour chaque nom Understat non résolu, compte les noms football-data qui jouent le même
    match (même date ±1 j, même score, adversaire déjà résolu)."""
    votes: dict[str, Counter] = {}
    fd = fd.assign(_d=pd.to_datetime(fd["date"]))
    for r in us.itertuples(index=False):
        d = pd.Timestamp(r.us_date)
        near = fd[(fd["_d"] - d).abs() <= pd.Timedelta(days=1)]
        near = near[(near["fthg"] == r.us_hg) & (near["ftag"] == r.us_ag)]
        for side, other, fd_side, fd_other in (("us_home", "us_away", "home_team", "away_team"),
                                                ("us_away", "us_home", "away_team", "home_team")):
            name, opp = getattr(r, side), getattr(r, other)
            if name in known or opp not in known:
                continue
            hit = near[near[fd_other] == known[opp]]
            for cand in hit[fd_side]:
                votes.setdefault(name, Counter())[cand] += 1
    return votes


def propose_aliases(
    us: pd.DataFrame,
    fd: pd.DataFrame,
    frozen: list[Alias] | None = None,
    cutoff: float = 0.6,
    source: str = "understat",
) -> tuple[list[Alias], list[tuple[str, str, str]]]:
    """Construit la correspondance `source` -> football-data (défaut : Understat).

    `us` a les colonnes league, season, us_home, us_away, us_date, us_hg, us_ag (scores NaN
    acceptés pour les matchs à venir : ils ne votent pas).
    Retourne (alias, non_résolus) où non_résolus = [(league, season, nom source)].
    """
    frozen_map = {(a.league, a.source_name): a for a in (frozen or []) if a.source == source}
    out: dict[tuple[str, str], Alias] = {}
    unresolved: list[tuple[str, str, str]] = []
    for (league, season), g in us.groupby(["league", "season"], sort=True):
        f = fd[(fd["league"] == league) & (fd["season"] == season)]
        fd_names = sorted(set(f["home_team"]) | set(f["away_team"]))
        us_names = sorted(set(g["us_home"]) | set(g["us_away"]))
        known: dict[str, str] = {}
        for n in us_names:
            a = frozen_map.get((league, n)) or out.get((league, n))
            if a is not None and a.canonical in fd_names:
                known[n] = a.canonical
                out[(league, n)] = a
        free = [x for x in fd_names if x not in known.values()]
        norm_fd = {normalize(x): x for x in free}
        for n in us_names:
            if n in known:
                continue
            cand, method = best_match(n, norm_fd, cutoff)
            if cand is not None:
                known[n] = cand
                norm_fd = {k: v for k, v in norm_fd.items() if v != cand}
                out[(league, n)] = Alias(source, league, n, cand, method, cand == n)
        # Vote sur les rencontres pour le reste.
        rest = [n for n in us_names if n not in known]
        if rest:
            votes = _fixture_votes(g[g["us_home"].isin(rest) | g["us_away"].isin(rest)], f, known)
            for n in rest:
                c = votes.get(n)
                if c and c.most_common(1)[0][1] >= 3:
                    cand = c.most_common(1)[0][0]
                    known[n] = cand
                    out[(league, n)] = Alias(source, league, n, cand, "fixtures", False)
                else:
                    unresolved.append((league, season, n))
    return list(out.values()), unresolved


def verified_map(aliases: list[Alias], sources: tuple[str, ...] = ("odds_api", "api_football")
                 ) -> dict[tuple[str, str], str]:
    """{(championnat, nom source): canonique} des SEULS alias vérifiés à la main (``verified=1``)."""
    return {(a.league, a.source_name): a.canonical for a in aliases if a.source in sources and a.verified}


def mapping_is_safe(league: str, source_name: str, canonical: str, verified: dict[tuple[str, str], str]) -> bool:
    """Un appariement peut servir à une PROPOSITION ssi le nom est identique au nom canonique ou s'il
    existe un alias vérifié (``verified=1``) vers ce même nom canonique (objection 18, règle 1)."""
    if not source_name or not canonical:
        return False
    if source_name == canonical:
        return True
    return verified.get((league, source_name)) == canonical


def set_verified(path: Path, source: str, league: str, source_name: str, canonical: str | None = None,
                 verified: bool = True) -> bool:
    """Marque un alias vérifié (ou le corrige vers ``canonical``) après relecture humaine."""
    al = read_aliases(path)
    out, hit = [], False
    for a in al:
        if (a.source, a.league, a.source_name) == (source, league, source_name):
            hit = True
            a = Alias(a.source, a.league, a.source_name, canonical or a.canonical,
                      "manual" if canonical and canonical != a.canonical else a.method, verified)
        out.append(a)
    if not hit and canonical:
        out.append(Alias(source, league, source_name, canonical, "manual", verified))
        hit = True
    if hit:
        write_aliases(out, path)
    return hit


def remove_alias(path: Path, source: str, league: str, source_name: str) -> bool:
    al = read_aliases(path)
    keep = [a for a in al if (a.source, a.league, a.source_name) != (source, league, source_name)]
    if len(keep) != len(al):
        write_aliases(keep, path)
    return len(keep) != len(al)


def alias_map(aliases: list[Alias], source: str = "understat") -> dict[tuple[str, str], str]:
    return {(a.league, a.source_name): a.canonical for a in aliases if a.source == source}


def attach_xg(fd: pd.DataFrame, us: pd.DataFrame, aliases: list[Alias], tol_days: int = 1) -> pd.DataFrame:
    """Ajoute home_xg, away_xg, understat_id aux matchs football-data."""
    amap = alias_map(aliases)
    res = fd.copy()
    res["home_xg"] = float("nan")
    res["away_xg"] = float("nan")
    res["understat_id"] = pd.Series(pd.NA, index=res.index, dtype="string")
    if us.empty:
        return res
    u = us.copy()
    u["home_team"] = [amap.get((lg, n)) for lg, n in zip(u["league"], u["us_home"], strict=True)]
    u["away_team"] = [amap.get((lg, n)) for lg, n in zip(u["league"], u["us_away"], strict=True)]
    u = u.dropna(subset=["home_team", "away_team"])
    left = res[["league", "home_team", "away_team", "date"]].reset_index()
    m = left.merge(u[["league", "home_team", "away_team", "us_date", "home_xg", "away_xg", "understat_id"]],
                   on=["league", "home_team", "away_team"], how="inner")
    m["_dd"] = (pd.to_datetime(m["date"]) - pd.to_datetime(m["us_date"])).abs().dt.days
    m = m[m["_dd"] <= tol_days].sort_values(["index", "_dd"]).drop_duplicates("index")
    m = m.drop_duplicates("understat_id")  # un match Understat ne sert qu'une fois
    res.loc[m["index"], "home_xg"] = m["home_xg"].to_numpy()
    res.loc[m["index"], "away_xg"] = m["away_xg"].to_numpy()
    res.loc[m["index"], "understat_id"] = m["understat_id"].astype("string").to_numpy()
    return res
