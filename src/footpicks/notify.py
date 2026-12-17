"""Optional Telegram notification. Needs two environment variables (never in a file of the repo):
TELEGRAM_BOT_TOKEN (from @BotFather) and TELEGRAM_CHAT_ID (your chat id).
The bot only SENDS the analysis; it never bets and reads nothing.
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request


def telegram_configured() -> bool:
    return bool(os.environ.get("TELEGRAM_BOT_TOKEN") and os.environ.get("TELEGRAM_CHAT_ID"))


def split_message(text: str, limit: int = 3900) -> list[str]:
    """Split on blank lines so that no chunk exceeds Telegram's 4096-character limit."""
    chunks, cur = [], ""
    for block in text.split("\n\n"):
        while len(block) > limit:  # a single huge block: hard cut
            chunks.append(block[:limit])
            block = block[limit:]
        if len(cur) + len(block) + 2 > limit:
            chunks.append(cur)
            cur = block
        else:
            cur = f"{cur}\n\n{block}" if cur else block
    if cur:
        chunks.append(cur)
    return chunks


def send_telegram(text: str) -> bool:
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not (token and chat):
        return False
    ok = True
    for chunk in split_message(text):
        data = urllib.parse.urlencode({"chat_id": chat, "text": chunk, "disable_web_page_preview": "true"}).encode()
        try:
            with urllib.request.urlopen(f"https://api.telegram.org/bot{token}/sendMessage", data, timeout=20) as r:
                ok &= json.loads(r.read()).get("ok", False)
        except Exception as e:  # do not leak the token in logs: print the error type only
            print(f"  ! Telegram: {type(e).__name__}")
            ok = False
    return ok
