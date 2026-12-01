"""Interface en ligne de commande du mode live : ``python -m footpicks <commande>``.

    today [--date AAAA-MM-JJ] [--prudent] [--model v1|v2] [--max-calls N] [--offline]
    lineups [--all] [--offline]
    observe [--date AAAA-MM-JJ] [--model v1|v2] [--offline]   (mode Observation : ne pas miser)
    confirm [--id N --odds 2.10 --bookmaker winamax|betclic --bet|--no-bet [--stake 1.50]]
    settle [--offline]
    report [--month AAAA-MM]
    budget [--check today|lineups|settle|observe]
    aliases --review | --verify LIGUE "NOM" [--to CANONIQUE] | --reject LIGUE "NOM" | --clean-snapshots
    train [--model v1|v2]
    telegram poll | test | whoami
    sportmonks test [--telegram]   (1 à 2 appels : statut HTTP, ligues accessibles, matchs du jour, compos ; jamais le jeton)
  today, lineups, settle et report acceptent --telegram / --no-telegram (défaut : notify.telegram.enabled).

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
    from footpicks.secrets import install_log_redaction

    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    install_log_redaction()  # objection 20 : jamais de clé dans un journal, même en DEBUG


def _notifier(a: argparse.Namespace):
    """Fonction d'envoi Telegram si activé (``--telegram`` ou ``notify.telegram.enabled``), sinon None."""
    from footpicks.notify import telegram

    config = load_config()
    if not telegram.is_enabled(config, getattr(a, "telegram", None)):
        return None
    return lambda texts: telegram.notify(texts, config, True)


def cmd_today(a: argparse.Namespace) -> int:
    from footpicks.picks.today import today_cli

    version = a.model or (load_config()["picks"].get("live") or {}).get("model_version", "v2")
    return today_cli(a.date, a.prudent, version, offline=a.offline, max_calls=a.max_calls, notify_fn=_notifier(a))


def cmd_observe(a: argparse.Namespace) -> int:
    from footpicks.picks.observe import observe_cli

    version = a.model or (load_config()["picks"].get("live") or {}).get("model_version", "v2")
    return observe_cli(a.date, version, offline=a.offline, max_calls=a.max_calls, notify_fn=_notifier(a))


def cmd_lineups(a: argparse.Namespace) -> int:
    from footpicks.picks.lineups import lineups_cli

    return lineups_cli(all_today=a.all, offline=a.offline, notify_fn=_notifier(a))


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

    return settle_cli(offline=a.offline, notify_fn=_notifier(a))


def cmd_report(a: argparse.Namespace) -> int:
    from footpicks.picks import report, state

    month = a.month or datetime.now(UTC).strftime("%Y-%m")
    config = load_config()
    con = state.connect()
    p = report.write_report(con, config, month)
    print(f"Rapport écrit : {p}")
    send = _notifier(a)
    if send is not None:
        from footpicks.notify.messages import report_message
        from footpicks.picks.core import go_no_go

        picks = state.picks_df(con)
        if send([report_message(month, picks, state.bankrolls(con, config), go_no_go(picks, config))]) is False:
            return 5
    return 0


def cmd_telegram(a: argparse.Namespace) -> int:
    """poll : traite les réponses ; test : message de test ; whoami : affiche UNIQUEMENT les chat.id."""
    from footpicks.notify import replies, telegram
    from footpicks.notify.messages import hello_message
    from footpicks.picks import state
    from footpicks.picks.core import go_no_go

    config = load_config()
    try:
        client = telegram.from_env(need_chat=a.action != "whoami")
    except telegram.TelegramConfigError as exc:
        print(exc)
        return 2
    try:
        if a.action == "whoami":
            ids = replies.whoami(client)
            if not ids:
                print("Aucun message récent : envoie « bonjour » à ton bot dans Telegram, puis relance.")
                return 0
            for cid in ids:
                print(f"chat.id = {cid}")
            print("Copie ce nombre dans le secret TELEGRAM_CHAT_ID (avec le signe - s'il y en a un).")
            return 0
        con = state.connect()
        if a.action == "test":
            client.send_message(hello_message(go_no_go(state.picks_df(con), config, n_boot=200)))
            print("Message de test envoyé sur Telegram.")
            return 0
        res = replies.poll(con, config, client)
        print(res.message)
        if res.conflict:
            print(f"::warning::{res.message}")
            return replies.EXIT_WEBHOOK
        return 0
    except telegram.TelegramError as exc:
        print(f"Telegram : {telegram.redact_token(str(exc))}")
        return 5


def cmd_sportmonks(a: argparse.Namespace) -> int:
    """``sportmonks test`` : 1 à 2 appels ; n'affiche que statut HTTP, ligues, nombre de matchs, compos.
    Sans jeton : message clair, code 0 (mode dégradé, jamais bloquant)."""
    from footpicks.data import sportmonks as sm
    from footpicks.picks import state

    config = load_config()
    client = sm.SportmonksClient(db_path=state.state_path(config), config=config)
    lines = sm.smoke_test(client)
    print("\n".join(lines))
    send = _notifier(a)
    if send is not None:
        from footpicks.notify.telegram import esc

        body = "🔌 <b>Test Sportmonks</b>\n" + "\n".join(esc(x) for x in lines)
        try:
            send([body])
        except Exception as exc:  # noqa: BLE001 - Telegram non configuré : le résumé reste dans le journal
            print(f"Telegram : résumé non envoyé ({type(exc).__name__}).")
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
    from footpicks.data import usage

    smc = config.get("sportmonks") or {}
    print(f"Sportmonks : {usage.used_in_window(con, 'sportmonks', 3600)}/{smc.get('hourly_budget', 150)} appels sur "
          f"60 min, {usage.used_today(con, 'sportmonks')}/{smc.get('daily_budget', 1200)} aujourd'hui (UTC)")
    if a.check:
        ok, msg = budget.check(a.check, con, config)
        print(msg)
        return 0 if ok else budget.EXIT_QUOTA
    return 0


def review_lines(aliases_csv=None, sources: tuple[str, ...] = ("odds_api", "api_football", "sportmonks")) -> list[str]:
    """Alias NON vérifiés (jamais utilisés pour une proposition) + alias vérifiés qui ne reposent que sur
    un toponyme partagé (à relire en priorité)."""
    from footpicks.data.team_names import ALIASES_CSV, is_bare_toponym, read_aliases

    al = [a for a in read_aliases(aliases_csv or ALIASES_CSV) if a.source in sources]
    todo = [a for a in al if not a.verified]
    lines = [f"{len(todo)} alias à vérifier (NON utilisés pour une proposition tant qu'ils ne sont pas vérifiés) :"]
    for a in sorted(todo, key=lambda x: (x.league, x.source, x.source_name)):
        flag = "  [toponyme partagé seul : prudence]" if is_bare_toponym(a.source_name) else ""
        lines.append(f"  {a.source:<12} {a.league:<5} {a.source_name!r} -> {a.canonical!r} [{a.method}]{flag}")
    lines.append('Valider : python -m footpicks aliases --verify LIGUE "NOM" [--source odds_api] [--to CANONIQUE] ; '
                 'refuser : --reject LIGUE "NOM".')
    return lines


def cmd_aliases(a: argparse.Namespace) -> int:
    from footpicks.data.team_names import ALIASES_CSV, remove_alias, set_verified

    if a.verify:
        lg, name = a.verify
        ok = set_verified(ALIASES_CSV, a.source, lg, name, canonical=a.to, verified=True)
        print(("alias vérifié : " if ok else "alias introuvable (préciser --to CANONIQUE) : ") + f"{a.source} {lg} {name!r}")
        return 0 if ok else 2
    if a.reject:
        lg, name = a.reject
        ok = remove_alias(ALIASES_CSV, a.source, lg, name)
        print(("alias supprimé : " if ok else "alias introuvable : ") + f"{a.source} {lg} {name!r}")
        return 0 if ok else 2
    if a.clean_snapshots:
        from footpicks.data.odds_api import revalidate_snapshots
        from footpicks.picks import fixtures, state

        con = state.connect()
        fixed = revalidate_snapshots(con, calendar=fixtures.calendar(None, con))
        print(f"{len(fixed)} événement(s) de relevé désappariés (match_id remis à NULL).")
        for f in fixed[:50]:
            print(f"  {f['snapshot_utc']} {f['match_id']} : {f['raison']}")
        return 0
    print("\n".join(review_lines()))
    return 0


def cmd_train(a: argparse.Namespace) -> int:
    from footpicks.picks import fixtures
    from footpicks.picks.model import build_live_model

    version = a.model or (load_config()["picks"].get("live") or {}).get("model_version", "v2")
    art = build_live_model(fixtures.load_history(offline=True), version, n_jobs=1, num_threads=a.threads)
    print(f"Modèle live {version} construit en {art['seconds']} s (cache data/models/live/).")
    return 0


def _tg_option(p: argparse.ArgumentParser) -> None:
    g = p.add_mutually_exclusive_group()
    g.add_argument("--telegram", dest="telegram", action="store_true", default=None,
                   help="envoyer le résultat sur Telegram (TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID)")
    g.add_argument("--no-telegram", dest="telegram", action="store_false", help="ne rien envoyer sur Telegram")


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
    _tg_option(t)
    t.set_defaults(func=cmd_today)
    lu = sub.add_parser("lineups", help="relecture 60-75 min avant les coups d'envoi")
    lu.add_argument("--all", action="store_true", help="toutes les propositions à venir (pas seulement la fenêtre)")
    lu.add_argument("--offline", action="store_true")
    _tg_option(lu)
    lu.set_defaults(func=cmd_lineups)
    ob = sub.add_parser("observe", help="mode Observation : prédictions du jour, NE PAS MISER (bilan dans settle)")
    ob.add_argument("--date", help="AAAA-MM-JJ (défaut : aujourd'hui, heure de Paris)")
    ob.add_argument("--model", choices=["v1", "v2"], default=None)
    ob.add_argument("--max-calls", type=int, default=None, help="plafond d'appels The Odds API pour cette exécution")
    ob.add_argument("--offline", action="store_true", help="aucun appel réseau (relevés en base + fixtures.csv en cache)")
    _tg_option(ob)
    ob.set_defaults(func=cmd_observe)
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
    _tg_option(s)
    s.set_defaults(func=cmd_settle)
    r = sub.add_parser("report", help="rapport HTML mensuel")
    r.add_argument("--month", help="AAAA-MM (défaut : mois en cours)")
    _tg_option(r)
    r.set_defaults(func=cmd_report)
    b = sub.add_parser("budget", help="quotas d'API ; --check renvoie 3 en cas de dépassement")
    b.add_argument("--check", choices=["today", "lineups", "settle", "report", "confirm", "observe"])
    b.set_defaults(func=cmd_budget)
    al = sub.add_parser("aliases", help="appariement des noms : alias à vérifier à la main")
    al.add_argument("--review", action="store_true", help="lister les alias non vérifiés (défaut)")
    al.add_argument("--verify", nargs=2, metavar=("LIGUE", "NOM"))
    al.add_argument("--reject", nargs=2, metavar=("LIGUE", "NOM"))
    al.add_argument("--to", help="nom canonique (football-data) pour --verify")
    al.add_argument("--source", default="odds_api", choices=["odds_api", "api_football", "sportmonks"])
    al.add_argument("--clean-snapshots", action="store_true", help="désapparier les relevés mal appariés")
    al.set_defaults(func=cmd_aliases)
    tr = sub.add_parser("train", help="(re)construire le modèle live en cache")
    tr.add_argument("--model", choices=["v1", "v2"], default=None)
    tr.add_argument("--threads", type=int, default=1)
    tr.set_defaults(func=cmd_train)
    tg = sub.add_parser("telegram", help="Telegram : poll (réponses), test (message de test), whoami (chat.id)")
    tg.add_argument("action", choices=["poll", "test", "whoami"])
    tg.set_defaults(func=cmd_telegram)
    sp = sub.add_parser("sportmonks", help="Sportmonks : test (1 à 2 appels, jamais le jeton affiché)")
    sp.add_argument("action", choices=["test"])
    _tg_option(sp)
    sp.set_defaults(func=cmd_sportmonks)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    _setup_logging(a.verbose)
    return int(a.func(a) or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
