"""Interface en ligne de commande du mode live : ``python -m footpicks <commande>``.

    today [--date AAAA-MM-JJ] [--prudent] [--model v1|v2] [--max-calls N] [--offline]
    lineups [--all] [--offline]
    confirm [--id N --odds 2.10 --bookmaker winamax|betclic --bet|--no-bet [--stake 1.50]]
    settle [--offline]
    report [--month AAAA-MM]
    budget [--check today|lineups|settle]
    train [--model v1|v2]

RÈGLE ABSOLUE : l'outil ne place JAMAIS de pari, ne se connecte à aucun compte de bookmaker et
n'automatise aucune mise. L'utilisateur mise lui-même sur Winamax ou Betclic.
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import UTC, datetime

from footpicks.config import load_config


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def cmd_today(a: argparse.Namespace) -> int:
    from footpicks.picks.today import today_cli

    version = a.model or (load_config()["picks"].get("live") or {}).get("model_version", "v2")
    return today_cli(a.date, a.prudent, version, offline=a.offline, max_calls=a.max_calls)


def cmd_lineups(a: argparse.Namespace) -> int:
    from footpicks.picks.lineups import lineups_cli

    return lineups_cli(all_today=a.all, offline=a.offline)


def cmd_confirm(a: argparse.Namespace) -> int:
    from footpicks.picks import confirm, state

    config = load_config()
    con = state.connect()
    if a.id is None:
        confirm.interactive(con, config)
        return 0
    if a.bet is None:
        print("Préciser --bet (pari placé) ou --no-bet (non placé).")
        return 2
    try:
        res = confirm.confirm_pick(con, config, a.id, a.odds, a.bookmaker, bet=a.bet, stake=a.stake)
    except state.DuplicateDecision as exc:
        print(f"REFUSÉ : {exc}")
        return 4
    except ValueError as exc:
        print(f"Erreur : {exc}")
        return 2
    print(res.message)
    return 0


def cmd_settle(a: argparse.Namespace) -> int:
    from footpicks.picks.settle import settle_cli

    return settle_cli(offline=a.offline)


def cmd_report(a: argparse.Namespace) -> int:
    from footpicks.picks import report, state

    month = a.month or datetime.now(UTC).strftime("%Y-%m")
    p = report.write_report(state.connect(), load_config(), month)
    print(f"Rapport écrit : {p}")
    return 0


def cmd_budget(a: argparse.Namespace) -> int:
    from footpicks.picks import budget, state

    config = load_config()
    con = state.connect()
    plan = budget.monthly_plan(config)
    for line in plan["lines"]:
        print(line)
    st = budget.odds_status(con, config)
    used, cap = budget.af_status(con, config)
    print(f"Ce mois : {st.used}/{st.budget} crédits The Odds API utilisés, {st.remaining} restants, "
          f"réserve lineups {st.reserve} ({st.days_left} jours restants) ; API-Football aujourd'hui : {used}/{cap}")
    if a.check:
        ok, msg = budget.check(a.check, con, config)
        print(msg)
        return 0 if ok else budget.EXIT_QUOTA
    return 0


def cmd_train(a: argparse.Namespace) -> int:
    from footpicks.picks import fixtures
    from footpicks.picks.model import build_live_model

    version = a.model or (load_config()["picks"].get("live") or {}).get("model_version", "v2")
    art = build_live_model(fixtures.load_history(offline=True), version, n_jobs=1, num_threads=a.threads)
    print(f"Modèle live {version} construit en {art['seconds']} s (cache data/models/live/).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m footpicks",
                                 description="foot-picks : aide à la décision (ne place jamais de pari)")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("today", help="propositions du jour (0 à 2)")
    t.add_argument("--date", help="AAAA-MM-JJ (défaut : aujourd'hui, heure de Paris)")
    t.add_argument("--prudent", action="store_true", help="section informative des sélections à forte proba")
    t.add_argument("--model", choices=["v1", "v2"], default=None)
    t.add_argument("--max-calls", type=int, default=None, help="plafond d'appels The Odds API pour cette exécution")
    t.add_argument("--offline", action="store_true", help="aucun appel réseau (cotes déjà relevées)")
    t.set_defaults(func=cmd_today)
    lu = sub.add_parser("lineups", help="relecture 60-75 min avant les coups d'envoi")
    lu.add_argument("--all", action="store_true", help="toutes les propositions à venir (pas seulement la fenêtre)")
    lu.add_argument("--offline", action="store_true")
    lu.set_defaults(func=cmd_lineups)
    c = sub.add_parser("confirm", help="enregistrer votre décision (cote réellement affichée)")
    c.add_argument("--id", type=int)
    c.add_argument("--odds", type=lambda s: float(s.replace(",", ".")))
    c.add_argument("--bookmaker")
    c.add_argument("--stake", type=lambda s: float(s.replace(",", ".")))
    g = c.add_mutually_exclusive_group()
    g.add_argument("--bet", dest="bet", action="store_true", default=None)
    g.add_argument("--no-bet", dest="bet", action="store_false")
    c.set_defaults(func=cmd_confirm)
    s = sub.add_parser("settle", help="régler les propositions terminées")
    s.add_argument("--offline", action="store_true")
    s.set_defaults(func=cmd_settle)
    r = sub.add_parser("report", help="rapport HTML mensuel")
    r.add_argument("--month", help="AAAA-MM (défaut : mois en cours)")
    r.set_defaults(func=cmd_report)
    b = sub.add_parser("budget", help="quotas d'API ; --check renvoie 3 en cas de dépassement")
    b.add_argument("--check", choices=["today", "lineups", "settle", "report", "confirm"])
    b.set_defaults(func=cmd_budget)
    tr = sub.add_parser("train", help="(re)construire le modèle live en cache")
    tr.add_argument("--model", choices=["v1", "v2"], default=None)
    tr.add_argument("--threads", type=int, default=1)
    tr.set_defaults(func=cmd_train)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    _setup_logging(a.verbose)
    return int(a.func(a) or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
