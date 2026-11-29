"""Client HTTP poli : User-Agent de la config, débit limité, respect de robots.txt."""
from __future__ import annotations

import logging
import time
import urllib.robotparser
from urllib.parse import urlsplit

import requests

from footpicks.config import load_config

log = logging.getLogger("footpicks.data.http")


class RobotsDisallowed(RuntimeError):
    """L'URL demandée est interdite par robots.txt pour notre User-Agent."""


class PoliteClient:
    """Session `requests` avec un délai minimal entre deux requêtes et un contrôle robots.txt.

    Le délai est global au client (toutes hôtes confondus), ce qui est plus strict que nécessaire.
    """

    def __init__(
        self,
        user_agent: str | None = None,
        min_interval: float | None = None,
        timeout: float = 60.0,
        max_requests: int | None = None,
    ) -> None:
        cfg = load_config().get("http", {})
        self.user_agent = user_agent or cfg.get("user_agent", "foot-picks/0.1")
        self.min_interval = float(
            min_interval if min_interval is not None else cfg.get("min_seconds_between_requests", 3.0)
        )
        self.timeout = timeout
        self.max_requests = max_requests
        self.n_requests = 0
        self._last = 0.0
        self._robots: dict[str, urllib.robotparser.RobotFileParser] = {}
        self.session = requests.Session()
        self.session.headers["User-Agent"] = self.user_agent

    # ------------------------------------------------------------------ robots
    def _robots_for(self, url: str) -> urllib.robotparser.RobotFileParser:
        parts = urlsplit(url)
        base = f"{parts.scheme}://{parts.netloc}"
        if base not in self._robots:
            rp = urllib.robotparser.RobotFileParser()
            robots_url = base + "/robots.txt"
            try:
                self._wait()
                resp = self.session.get(robots_url, timeout=self.timeout)
                self.n_requests += 1
                ctype = resp.headers.get("Content-Type", "")
                if resp.status_code == 200 and "html" not in ctype.lower():
                    rp.parse(resp.text.splitlines())
                    log.info("robots.txt lu pour %s", base)
                else:
                    # Pas de robots.txt exploitable (404 ou page HTML) : aucune règle → tout autorisé.
                    rp.parse([])
                    log.info("pas de robots.txt exploitable pour %s (HTTP %s, %s)", base, resp.status_code, ctype)
            except requests.RequestException as exc:  # pragma: no cover - réseau
                log.warning("robots.txt illisible pour %s : %s ; on considère tout autorisé", base, exc)
                rp.parse([])
            self._robots[base] = rp
        return self._robots[base]

    def allowed(self, url: str) -> bool:
        return self._robots_for(url).can_fetch(self.user_agent, url)

    # ------------------------------------------------------------------ fetch
    def _wait(self) -> None:
        dt = time.monotonic() - self._last
        if dt < self.min_interval:
            time.sleep(self.min_interval - dt)
        self._last = time.monotonic()

    def get(self, url: str, headers: dict[str, str] | None = None) -> requests.Response:
        if not self.allowed(url):
            raise RobotsDisallowed(url)
        if self.max_requests is not None and self.n_requests >= self.max_requests:
            raise RuntimeError(f"quota de requêtes atteint ({self.max_requests})")
        self._wait()
        log.debug("GET %s", url)
        resp = self.session.get(url, headers=headers, timeout=self.timeout)
        self.n_requests += 1
        return resp
