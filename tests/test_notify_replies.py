"""Réponses Telegram (/pris, /passe, /statut, /aide), filtrage du chat, offset persistant, 409, garde
horaire du workflow (sortie immédiate sans appel d'API). Aucun appel réseau."""
from __future__ import annotations

import copy
import importlib.util
import logging
from datetime import datetime
from pathlib import Path

import pytest

from footpicks.config import ROOT, load_config
from footpicks.notify import replies as R
from footpicks.notify import telegram as T
from footpicks.picks import state

from .test_notify_telegram import JETON, FakeSession, Resp

CHAT = "4242"


@pytest.fixture()
def cfg():
    return copy.deepcopy(load_config())


@pytest.fixture()
def db(tmp_path: Path) -> Path:
    return tmp_path / "state.sqlite"


@pytest.fixture()
def con(db: Path):
    c = state.connect(db, main_db=db.parent / "absent.sqlite")
    yield c
    c.close()


def add_pick(con, home="Lens", away="Lyon", p_model=0.50, p_market=0.45, kickoff="2026-12-05T16:00:00Z") -> int:
    return state.insert_pick(con, {
        "decision_date": kickoff[:10], "league": "L1", "match_id": f"L1_{kickoff[:10]}_{home}_{away}",
        "home_team": home, "away_team": away, "kickoff_utc": kickoff, "market": "1X2", "selection": "H",
        "bookmaker": "winamax_fr", "odds_proposed": 2.40, "odds_current": 2.40, "min_odds": 2.27, "p_model": p_model,
        "p_market": p_market, "edge": p_model * 2.4 - 1, "stake": 2.0, "status": "proposée", "stage": "avant compo",
        "lineup": "inconnue"})


def upd(uid: int, text: str, chat: str = CHAT) -> dict:
    return {"update_id": uid, "message": {"message_id": uid, "chat": {"id": int(chat), "type": "private"}, "text": text}}


def tg(updates: list[dict] | None = None, extra: list | None = None) -> T.TelegramClient:
    responses = [Resp(200, {"ok": True, "result": updates or []})] + list(extra or [])
    return T.TelegramClient(JETON, CHAT, session=FakeSession(responses), sleep=lambda s: None)


def sent(c: T.TelegramClient) -> list[str]:
    return [p["text"] for m, p in c.session.calls if m == "sendMessage"]


def decision(con, pid: int):
    return con.execute("SELECT placed, real_odds, real_stake, status FROM decisions WHERE pick_id = ?", (pid,)).fetchone()


# --------------------------------------------------------------------------- /pris
def test_pris_low_odds_cancels(con, cfg):
    pid = add_pick(con)
    c = tg([upd(1, f"/pris 1,45 {pid}")])
    R.poll(con, cfg, c)
    assert "ANNULÉ, ne mise pas" in sent(c)[0] and "cote 1,45 &lt; 1,50" in sent(c)[0]
    assert decision(con, pid)[0] == 0 and decision(con, pid)[3] == "annulé"


def test_pris_edge_negative_or_clv_ko_cancels(con, cfg):
    p1, p2 = add_pick(con), add_pick(con, home="Nice", away="Brest")
    c = tg([upd(1, f"/pris 1,90 {p1}"),   # edge 0,5 × 1,90 − 1 < 0
            upd(2, f"/pris 2,20 {p2}")])  # edge > 0 mais 2,20 < 1,02 / 0,45 : filtre CLV KO
    R.poll(con, cfg, c)
    a, b = sent(c)
    assert "ANNULÉ, ne mise pas" in a and "edge" in a
    assert "ANNULÉ, ne mise pas" in b and "filtre CLV KO" in b
    assert decision(con, p1)[0] == 0 and decision(con, p2)[0] == 0


def test_pris_valid_records_decision(con, cfg):
    pid = add_pick(con)
    c = tg([upd(1, f"/pris@MonBot 2,35 #{pid} 1,5")])
    R.poll(con, cfg, c)
    msg = sent(c)[0]
    assert msg.startswith(f"✅ #{pid} enregistré") and "Victoire Lens" in msg and "2,35" in msg and "1,50 €" in msg
    assert decision(con, pid) == (1, 2.35, 1.5, "placé")


def test_pris_without_id_uses_single_open_pick(con, cfg):
    pid = add_pick(con)
    c = tg([upd(1, "/pris 2.35")])
    R.poll(con, cfg, c)
    assert decision(con, pid)[0] == 1
    add_pick(con, home="Nice", away="Brest")
    add_pick(con, home="Lille", away="Metz")
    c2 = tg([upd(2, "/passe")])
    R.poll(con, cfg, c2)
    assert "Plusieurs propositions en attente" in sent(c2)[0]


def test_passe_and_no_duplicate(con, cfg):
    pid = add_pick(con)
    c = tg([upd(1, f"/passe {pid}"), upd(2, f"/pris 2,35 {pid}")])
    R.poll(con, cfg, c)
    first, second = sent(c)
    assert "tu ne mises pas" in first
    assert "déjà enregistrée" in second and "pas de doublon" in second
    assert con.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 1
    assert decision(con, pid)[3] == "non placé"


def test_same_update_twice_is_processed_once(con, cfg):
    pid = add_pick(con)
    R.poll(con, cfg, tg([upd(7, f"/pris 2,35 {pid}")]))
    con.execute("DELETE FROM telegram_state")  # offset perdu : Telegram renvoie le même message
    con.commit()
    c = tg([upd(7, f"/pris 2,35 {pid}")])
    res = R.poll(con, cfg, c)
    assert res.processed == 0 and sent(c) == []
    assert con.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 1


# --------------------------------------------------------------------------- sécurité : chat filtré
def test_other_chat_ignored_and_logged_without_content(con, cfg, caplog):
    pid = add_pick(con)
    caplog.set_level(logging.INFO)
    c = tg([upd(1, f"/pris 2,35 {pid} secret-du-voisin", chat="999")])
    res = R.poll(con, cfg, c)
    assert res.ignored == 1 and res.processed == 0
    assert sent(c) == []                                       # aucune réponse à un inconnu
    assert decision(con, pid) is None                          # aucune décision enregistrée
    assert "chat non autorisé" in caplog.text and "secret-du-voisin" not in caplog.text and "999" not in caplog.text
    assert R.get_offset(con) == 2                              # le message est quand même acquitté


# --------------------------------------------------------------------------- offset persistant
def test_offset_persists_across_runs(db, cfg):
    con = state.connect(db, main_db=db.parent / "absent.sqlite")
    R.poll(con, cfg, tg([upd(100, "/aide"), upd(101, "/statut")]))
    con.close()
    con2 = state.connect(db, main_db=db.parent / "absent.sqlite")
    assert R.get_offset(con2) == 102
    c = tg([])
    R.poll(con2, cfg, c)
    assert c.session.calls[0] == ("getUpdates", {"timeout": 0, "limit": 100, "allowed_updates": ["message"],
                                                 "offset": 102})
    con2.close()


def test_statut_and_aide(con, cfg):
    add_pick(con)
    c = tg([upd(1, "/statut"), upd(2, "/aide"), upd(3, "bonjour")])
    R.poll(con, cfg, c)
    statut, aide, other = sent(c)
    assert "Statut" in statut and "en attente de ta réponse" in statut and "Bankroll suivie : 100,00 €" in statut
    assert "The Odds API 0/450" in statut and "API-Football 0/90" in statut and "ARGENT RÉEL : NON" in statut
    assert "/pris &lt;cote&gt;" in aide and "/passe" in aide and "/statut" in aide
    assert "Je ne comprends que les commandes" in other


# --------------------------------------------------------------------------- webhook (409)
def test_webhook_conflict_clear_message_never_deleted(con, cfg):
    c = T.TelegramClient(JETON, CHAT, session=FakeSession([Resp(409, {
        "ok": False, "error_code": 409, "description": "Conflict: can't use getUpdates method while webhook is active"})]),
        sleep=lambda s: None)
    res = R.poll(con, cfg, c)
    assert res.conflict
    assert ("ce bot est déjà utilisé par un autre service (webhook) : crée un bot dédié avec @BotFather ou désactive "
            "les réponses (notify.telegram.read_replies: false)") in res.message
    assert [m for m, _ in c.session.calls] == ["getUpdates"]  # jamais deleteWebhook / setWebhook


def test_read_replies_disabled_makes_no_call(con, cfg):
    cfg.setdefault("notify", {}).setdefault("telegram", {})["read_replies"] = False
    c = tg([upd(1, "/aide")])
    res = R.poll(con, cfg, c)
    assert res.disabled and c.session.calls == []


def test_whoami_does_not_consume(cfg):
    c = tg([upd(5, "bonjour"), upd(6, "re")])
    assert R.whoami(c) == [CHAT]
    assert "offset" not in c.session.calls[0][1]


# --------------------------------------------------------------------------- garde du workflow
spec = importlib.util.spec_from_file_location("schedule_guard", ROOT / "scripts" / "schedule_guard.py")
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def no_network(*a, **k):
    raise AssertionError("appel réseau interdit")


def test_guard_poll_lineups_exits_immediately_without_pending(db):
    now = datetime.fromisoformat("2026-12-05T14:17:00+00:00")  # 15:17 à Paris
    ok, why = guard.decide("poll-lineups", str(db), now, token=None, opener=no_network)
    assert not ok and "sortie immédiate" in why
    # avec un jeton : un seul appel getUpdates (Telegram), AUCUN appel aux API de cotes
    seen = []

    class R0:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"ok": true, "result": []}'

    def opener(req, timeout=None):
        seen.append(req.full_url)
        return R0()
    ok, why = guard.decide("poll-lineups", str(db), now, token=JETON, opener=opener)
    assert not ok and len(seen) == 1 and seen[0].startswith("https://api.telegram.org/") and seen[0].endswith("/getUpdates")


def test_guard_poll_lineups_runs_with_pending_pick(con, db):
    add_pick(con, kickoff="2026-12-05T15:30:00Z")
    now = datetime.fromisoformat("2026-12-05T14:17:00+00:00")
    ok, why = guard.decide("poll-lineups", str(db), now, token=None, opener=no_network)
    assert ok and "1 proposition" in why


def test_guard_poll_lineups_runs_when_message_waiting(db):
    class R1:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"ok": true, "result": [{"update_id": 1}]}'
    now = datetime.fromisoformat("2026-12-05T14:17:00+00:00")
    ok, _ = guard.decide("poll-lineups", str(db), now, token=JETON, opener=lambda req, timeout=None: R1())
    assert ok


def test_guard_webhook_409_warns_without_token(db, capsys):
    import urllib.error

    def opener(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 409, "Conflict", {}, None)
    now = datetime.fromisoformat("2026-12-05T14:17:00+00:00")
    ok, _ = guard.decide("poll-lineups", str(db), now, token=JETON, opener=opener)
    out = capsys.readouterr().out
    assert not ok and "webhook" in out and "@BotFather" in out and JETON not in out and "FAKE" not in out


def test_guard_hours_paris_winter_and_summer(db):
    # mardi 01/12/2026 (hiver, UTC+1) : 11:05 UTC = 12:05 Paris (avant le relevé) ; 12:05 UTC = 13:05 Paris
    assert not guard.decide("today", str(db), datetime.fromisoformat("2026-12-01T11:05:00+00:00"))[0]
    assert guard.decide("today", str(db), datetime.fromisoformat("2026-12-01T12:05:00+00:00"))[0]
    assert not guard.decide("today", str(db), datetime.fromisoformat("2026-12-01T13:05:00+00:00"))[0]  # une fois
    # vendredi 04/06/2027 (été, UTC+2) : 11:05 UTC = 13:05 Paris
    assert guard.decide("today", str(db), datetime.fromisoformat("2027-06-04T11:05:00+00:00"))[0]
    assert not guard.decide("today", str(db), datetime.fromisoformat("2027-06-04T12:05:00+00:00"))[0]
    assert not guard.decide("today", str(db), datetime.fromisoformat("2027-06-03T11:05:00+00:00"))[0]  # jeudi
    # poll-lineups : 09:17 UTC l'hiver = 10:17 Paris (hors plage) ; 22:17 UTC l'été = 00:17 Paris (hors plage)
    assert "hors de la plage" in guard.decide("poll-lineups", str(db), datetime.fromisoformat("2026-12-05T09:17:00+00:00"))[1]
    assert "hors de la plage" in guard.decide("poll-lineups", str(db), datetime.fromisoformat("2027-06-05T22:17:00+00:00"))[1]


def test_guard_settle_once_and_only_if_needed(con, db):
    winter_early = datetime.fromisoformat("2026-12-05T21:35:00+00:00")   # 22:35 à Paris
    winter = datetime.fromisoformat("2026-12-05T22:35:00+00:00")         # 23:35 à Paris
    assert "avant 23:25" in guard.decide("settle", str(db), winter_early)[1]
    assert "rien à régler" in guard.decide("settle", str(db), winter)[1]
    add_pick(con, kickoff="2026-12-05T16:00:00Z")
    assert guard.decide("settle", str(db), winter)[0]
    assert "déjà lancé" in guard.decide("settle", str(db), datetime.fromisoformat("2026-12-05T23:35:00+00:00"))[1]
