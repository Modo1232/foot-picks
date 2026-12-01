"""Notifications Telegram : client, découpage, échappement HTML, 429, jeton jamais divulgué, messages.

Aucun appel réseau : ``requests`` est remplacé par une fausse session. Le jeton utilisé est une valeur
FACTICE évidente, construite par concaténation (le fichier ne contient donc aucun motif de jeton).
"""
from __future__ import annotations

import copy
import logging
import traceback

import numpy as np
import pandas as pd
import pytest
import requests

from footpicks.config import load_config
from footpicks.notify import messages as M
from footpicks.notify import telegram as T
from footpicks.picks.today import TodayResult

FAUX = "FAKEfake" * 4 + "FAK"           # 35 caractères, valeur factice évidente
JETON = "123456789" + ":" + FAUX
GNG = {"n": 3, "need_n": 150, "clv": -0.021, "need_clv": 0.01, "go": False, "ci_lo": float("nan")}


class Resp:
    def __init__(self, status: int, data: dict) -> None:
        self.status_code, self._data = status, data

    def json(self) -> dict:
        return self._data


class FakeSession:
    """Réponses programmées ; enregistre (méthode Telegram, paramètres)."""

    def __init__(self, responses: list) -> None:
        self.responses, self.calls = list(responses), []

    def post(self, url: str, json: dict | None = None, timeout: float | None = None):
        self.calls.append((url.rsplit("/", 1)[-1], json))
        r = self.responses.pop(0) if self.responses else Resp(200, {"ok": True, "result": True})
        if isinstance(r, Exception):
            raise r
        return r


def client(responses=(), sleeps=None) -> T.TelegramClient:
    sess = FakeSession(list(responses))
    c = T.TelegramClient(JETON, "4242", session=sess, sleep=(sleeps.append if sleeps is not None else lambda s: None))
    return c


@pytest.fixture()
def cfg():
    return copy.deepcopy(load_config())


# --------------------------------------------------------------------------- envoi
def test_send_message_html_params():
    c = client()
    assert c.send_message("<b>ok</b>") == 1
    method, params = c.session.calls[0]
    assert method == "sendMessage"
    assert params["parse_mode"] == "HTML" and params["chat_id"] == "4242" and params["text"] == "<b>ok</b>"


def test_escape_html():
    assert T.esc("Brighton & Hove <Albion> \"x\"") == "Brighton &amp; Hove &lt;Albion&gt; \"x\""
    block = M.pick_block(pick_row(home="A&B <FC>"))
    assert "A&amp;B &lt;FC&gt;" in block and "<FC>" not in block
    assert "/pris &lt;cote&gt; 12" in block  # la consigne elle-même est échappée


def test_split_long_message():
    lines = [f"ligne {i} " + "x" * 90 for i in range(200)]   # ~ 20 000 caractères
    text = "\n".join(lines)
    parts = T.split_message(text)
    assert len(parts) >= 5 and all(len(p) <= T.MAX_LEN for p in parts)
    assert "\n".join(parts).replace("\n", "") == text.replace("\n", "")  # rien de perdu
    c = client()
    assert c.send_message(text) == len(parts) == len(c.session.calls)


def test_split_never_cuts_tag_or_entity():
    text = ("a" * 4090) + "<b>&amp;bold</b>" + "z" * 50
    parts = T.split_message(text)
    assert all(len(p) <= T.MAX_LEN for p in parts)
    assert parts[0] == "a" * 4090 and parts[1].startswith("<b>&amp;")


def test_retry_after_on_429():
    sleeps: list[float] = []
    c = client([Resp(429, {"ok": False, "error_code": 429, "parameters": {"retry_after": 7}}),
                Resp(200, {"ok": True, "result": True})], sleeps)
    c.send_message("salut")
    assert sleeps == [7.0] and len(c.session.calls) == 2


def test_retries_with_backoff_on_network_error_then_success():
    sleeps: list[float] = []
    c = client([requests.ConnectionError("boom"), Resp(502, {"ok": False}), Resp(200, {"ok": True, "result": 1})],
               sleeps)
    c.send_message("salut")
    assert sleeps == [2.0, 4.0]


def test_html_refused_falls_back_to_plain_text():
    c = client([Resp(400, {"ok": False, "description": "Bad Request: can't parse entities"}),
                Resp(200, {"ok": True, "result": 1})])
    c.send_message("<b>Lens &amp; co</b>")
    assert "parse_mode" not in c.session.calls[1][1] and c.session.calls[1][1]["text"] == "Lens & co"


def test_missing_config_clear_message(monkeypatch, cfg):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    monkeypatch.setattr(T, "get_key", lambda name, required=False: None)
    with pytest.raises(T.TelegramConfigError, match="TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID.*docs/TELEGRAM.md"):
        T.from_env()
    out: list[str] = []
    assert T.notify(["x"], cfg, True, say=out.append) is False
    assert "Secrets and variables" in out[0]


def test_enabled_flag_and_config(cfg):
    cfg.setdefault("notify", {}).setdefault("telegram", {})["enabled"] = False
    assert T.is_enabled(cfg, None) is False and T.is_enabled(cfg, True) is True
    cfg["notify"]["telegram"]["enabled"] = True
    assert T.is_enabled(cfg, None) is True and T.is_enabled(cfg, False) is False
    assert T.notify(["x"], cfg, False) is None  # --no-telegram : rien n'est envoyé


# --------------------------------------------------------------------------- jeton jamais divulgué
def _all_text(exc: BaseException) -> str:
    return "".join(traceback.format_exception(exc)) + str(exc) + repr(exc)


def test_token_never_in_exception():
    leak = f"HTTPSConnectionPool(host='api.telegram.org', port=443): Max retries exceeded with url: /bot{JETON}/sendMessage"
    c = client([requests.ConnectionError(leak)] * 10)
    with pytest.raises(T.TelegramError) as ei:
        c.send_message("x")
    exc = ei.value
    assert exc.__cause__ is None and exc.__context__ is None  # l'exception requests n'est pas chaînée
    text = _all_text(exc)
    assert JETON not in text and FAUX not in text and "123456789:" not in text
    assert "ConnectionError" in text
    assert JETON not in repr(c) and FAUX not in repr(c)


def test_token_never_in_error_description():
    c = client([Resp(401, {"ok": False, "description": f"Unauthorized bot{JETON}"})])
    with pytest.raises(T.TelegramError) as ei:
        c.send_message("x")
    assert FAUX not in _all_text(ei.value) and "bot***" in str(ei.value)


def test_token_never_in_logs(caplog):
    T.install_token_filter()
    caplog.set_level(logging.DEBUG)
    logging.getLogger("urllib3.connectionpool").warning("Retrying after connection broken: %s",
                                                        f"/bot{JETON}/getUpdates")
    logging.getLogger("footpicks.notify.telegram").info("url https://api.telegram.org/bot%s/sendMessage", JETON)
    try:
        raise requests.ConnectionError(f"url: /bot{JETON}/sendMessage")
    except requests.ConnectionError:
        logging.getLogger("footpicks.notify.telegram").exception("échec")
    logging.getLogger("requests").warning("jeton seul %s", JETON)
    text = caplog.text + "".join(r.getMessage() for r in caplog.records)
    assert FAUX not in text and JETON not in text
    assert "bot***" in text


def test_retry_logs_do_not_contain_token(caplog):
    caplog.set_level(logging.DEBUG)
    c = client([requests.ConnectionError(f"/bot{JETON}/x"), Resp(200, {"ok": True, "result": 1})])
    c.send_message("x")
    assert FAUX not in caplog.text


def test_secrets_redact_covers_telegram():
    from footpicks.secrets import redact

    assert redact(f"https://api.telegram.org/bot{JETON}/getUpdates") == "https://api.telegram.org/bot***/getUpdates"
    assert FAUX not in redact(f"jeton={JETON}") and FAUX not in redact(f"le jeton {JETON} fuit")


# --------------------------------------------------------------------------- messages
def pick_row(home: str = "Lens", away: str = "Lyon", sel: str = "H", **kw) -> dict:
    r = {"id": 12, "league": "L1", "home_team": home, "away_team": away, "kickoff_utc": "2026-12-05T16:00:00Z",
         "selection": sel, "bookmaker": "winamax_fr", "odds_current": 2.40, "odds_proposed": 2.40, "min_odds": 2.27,
         "stake": 2.0, "p_model": 0.50, "edge": 0.20, "lineup": "inconnue (API-Football indisponible)",
         "stage": "avant compo", "status": "proposée", "match_id": f"L1_2026-12-05_{home}_{away}", "market": "1X2"}
    r.update(kw)
    return r


def test_bet_labels():
    assert M.bet_label("H", "Lens", "Lyon") == "Victoire Lens"
    assert M.bet_label("D", "Lens", "Lyon") == "Nul"
    assert M.bet_label("X2", "Lens", "Lyon") == "Lyon ou nul"
    assert M.bet_label("A", "Lens", "Lyon") == "Victoire Lyon"


def test_today_message_fields(cfg):
    res = TodayResult(day="2026-12-04", proposals=pd.DataFrame([pick_row()]), earlier=pd.DataFrame(), gng=GNG)
    msgs = M.today_messages(res, cfg)
    assert len(msgs) == 1
    m = msgs[0]
    for s in ("#12", "Lens – Lyon", "Ligue 1", "sam. 05/12 à 17:00", "heure de Paris", "Victoire Lens", "Winamax",
              "cote relevée 2,40", "cote mini 2,27", "MISE : <b>2,00 €</b>", "Proba 50,0 %", "edge +20,0 %",
              "Compo : pas encore connue", "Vérifie la cote dans l'app. Si elle est ≥ <b>2,27</b>, mise <b>2,00 €</b>",
              "<code>/pris &lt;cote&gt; 12</code> ou <code>/passe 12</code>",
              "ARGENT RÉEL : NON</b> (3/150 suivies, CLV moyenne -2,1 %)", "ANJ", "09 74 75 13 13"):
        assert s in m, s
    assert len(m) < 1500  # court, lisible sur un téléphone


def test_today_no_bet_and_stop(cfg):
    res = TodayResult(day="2026-12-04", proposals=pd.DataFrame(), earlier=pd.DataFrame(), gng=GNG)
    m = M.today_messages(res, cfg)
    assert len(m) == 1 and "Aucun pari aujourd'hui, mieux vaut ne pas miser" in m[0] and "ARGENT RÉEL : NON" in m[0]
    res.stopped, res.bankrolls = True, {"real": 49.5, "fictive": 60.0, "group": 60.0}
    stop = M.today_messages(res, cfg)
    assert len(stop) == 1 and "STOP" in stop[0] and "49,50 €" in stop[0] and "Arrête de miser" in stop[0]


def test_prudent_is_informative_only(cfg):
    res = TodayResult(day="2026-12-04", proposals=pd.DataFrame(), earlier=pd.DataFrame(), gng=GNG,
                      prudent=[{"home_team": "PSG", "away_team": "Metz", "selection": "H", "p_model": 0.82,
                                "odds": 1.22, "ev": 0.0004, "proposed": False}])
    m = M.today_messages(res, cfg, prudent=True)
    assert len(m) == 2
    info = m[1]
    assert "Pour information seulement" in info and "PAS des paris à faire" in info and "ne pas miser" in info
    assert "MISE" not in info and "/pris" not in info


def test_lineups_message():
    df = pd.DataFrame([pick_row(status="mise à jour", odds_current=2.35, stage="après compo", lineup="connue (22 joueurs)"),
                       pick_row(id=13, home="Nice", away="Brest", status="annulée",
                                cancel_reason="edge -3,0 % ≤ 0 à la cote 1,90")])
    m = M.lineups_message(df, GNG)
    assert "✅ #12 Lens – Lyon" in m and "toujours valable (cote 2,35" in m
    assert "❌ #13 Nice – Brest" in m and "ANNULÉ, ne mise pas</b> (edge -3,0 % ≤ 0 à la cote 1,90)" in m
    assert M.lineups_message(pd.DataFrame(), GNG) is None


def test_lineups_message_source_and_key_absent():
    absent = "connue (Sportmonks) · titulaires habituels absents : Lens : Openda ; Lyon : Lacazette (remplaçant)"
    df = pd.DataFrame([pick_row(status="mise à jour", odds_current=2.35, stage="après compo", lineup=absent),
                       pick_row(id=13, home="Nice", away="Brest", status="mise à jour", odds_current=2.10,
                                stage="après compo", lineup="connue (Sportmonks) · compo officielle publiée"),
                       pick_row(id=14, home="Lille", away="Metz", stage="avant compo",
                                lineup="inconnue (Sportmonks : ligue hors offre ou jeton absent ; API-Football indisponible)")])
    m = M.lineups_message(df, GNG)
    assert "compo connue (Sportmonks) · titulaires habituels absents : Lens : Openda ; Lyon : Lacazette (remplaçant)" in m
    assert m.count(M.KEY_ABSENT_WARNING) == 1  # seulement pour #12
    assert "⚠️ titulaire(s) clé(s) absent(s) : vérifie avant de miser" in m
    assert "compo connue (Sportmonks) · compo officielle publiée" in m and "compo inconnue" in m
    blk = M.pick_block(pick_row(stage="après compo", lineup=absent))
    assert "👥 Compo : connue (Sportmonks)" in blk and M.KEY_ABSENT_WARNING in blk
    assert M.KEY_ABSENT_WARNING not in M.pick_block(pick_row())
    assert "Compo : pas encore publiée (Sportmonks)" in M.pick_block(pick_row(lineup="pas encore publiée (Sportmonks)"))


def test_settle_message():
    df = pd.DataFrame([pick_row(result="gagné", profit_fictive=2.8, clv=0.031),
                       pick_row(id=13, home="Nice", away="Brest", result="perdu", profit_fictive=-2.0, clv=np.nan)])
    dec = {12: {"placed": 1, "profit_real": 2.7}, 13: {"placed": 0, "profit_real": None}}
    m = M.settle_message(df, dec, {"real": 102.7, "fictive": 100.8, "initial": 100.0}, GNG,
                         {"L1_2026-12-05_Lens_Lyon": "2-1"})
    for s in ("✅ #12 Lens 2-1 Lyon", "ton pari : gagné +2,70 €", "CLV +3,1 %", "❌ #13", "non misé, fictif -2,00 €",
              "CLV n/d", "Bankroll suivie (paris réels) : <b>102,70 €</b>", "fictive (toutes les propositions) : 100,80 €"):
        assert s in m, s


def test_report_message():
    picks = pd.DataFrame([pick_row(result="gagné", profit_fictive=2.8, clv=0.03, decision_date="2026-11-20",
                                   odds_current=2.4)])
    m = M.report_message("2026-11", picks, {"real": 100.0, "fictive": 102.8}, GNG)
    assert "Bilan du mois 2026-11" in m and "NO-GO" in m and "artefact" in m and "3/150 propositions suivies" in m
