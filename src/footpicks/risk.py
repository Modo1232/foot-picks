"""Risk management. These rules are applied BEFORE any ticket is shown, and cannot be bypassed.

- Fractional Kelly (1/4 by default): stake proportional to the edge, on the CURRENT bankroll.
  After a loss the bankroll is smaller, so stakes shrink automatically: no martingale, no chasing.
- Hard caps: 2 % of bankroll per single; per combo min(10 EUR, 10 % of bankroll) (user setting).
- Daily stake limit, weekly loss limit (pause), stop-loss on the bankroll (tool stops).
- A stake can never exceed what is left of the weekly loss allowance (a stake can be lost entirely).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .value import kelly_fraction


@dataclass
class RiskManager:
    cfg: dict
    bankroll: float
    staked_today: float = 0.0
    weekly_pnl: float = 0.0          # net profit since the start of the week
    log: list = field(default_factory=list)

    def blocked(self) -> str | None:
        """Reason why nothing may be proposed, or None."""
        if self.bankroll <= self.cfg["stop_loss_bankroll"]:
            return (f"STOP: bankroll {self.bankroll:.2f} EUR <= stop-loss "
                    f"{self.cfg['stop_loss_bankroll']:.2f} EUR. No more tickets. Take a break.")
        if self.weekly_loss >= self.cfg["max_weekly_loss_eur"]:
            return (f"PAUSE: weekly loss {self.weekly_loss:.2f} EUR reached the limit "
                    f"{self.cfg['max_weekly_loss_eur']:.2f} EUR. Wait for next week. Do not chase losses.")
        if self.staked_today >= self.cfg["max_daily_stake_eur"]:
            return "Daily stake limit reached."
        return None

    def _room(self) -> float:
        """Maximum additional stake allowed right now by the daily and weekly limits."""
        return max(0.0, min(self.cfg["max_daily_stake_eur"] - self.staked_today,
                            self.cfg["max_weekly_loss_eur"] - self.weekly_loss - self.staked_today,
                            # unsettled stakes of the day can all be lost: never below stop-loss
                            self.bankroll - self.staked_today - self.cfg["stop_loss_bankroll"]))

    def _finalise(self, stake: float) -> float:
        stake = min(stake, self._room())
        stake = float(np.floor(stake * 100) / 100)  # round DOWN to the cent
        return stake if stake >= self.cfg["min_stake_eur"] else 0.0

    def stake_single(self, p: float, o: float) -> float:
        kelly = self.cfg["kelly_fraction"] * kelly_fraction(p, o) * self.bankroll
        return self._finalise(min(kelly, self.cfg["max_stake_single_pct"] * self.bankroll))

    def stake_combo(self, p: float, o: float) -> float:
        kelly = self.cfg["kelly_fraction"] * kelly_fraction(p, o) * self.bankroll
        cap = min(self.cfg["max_stake_combo_eur"], self.cfg["max_stake_combo_pct"] * self.bankroll)
        return self._finalise(min(kelly, cap))

    def commit(self, stake: float) -> None:
        self.staked_today += stake

    def settle(self, stake: float, odds: float, won: bool) -> float:
        """Update bankroll after a result; returns profit (negative if lost)."""
        profit = stake * (odds - 1) if won else -stake
        self.bankroll += profit
        self.weekly_pnl += profit
        return profit

    @property
    def weekly_loss(self) -> float:
        """Net loss of the current week (0 if the week is in profit)."""
        return max(0.0, -self.weekly_pnl)

    def new_day(self) -> None:
        self.staked_today = 0.0

    def new_week(self) -> None:
        self.weekly_pnl = 0.0
        self.staked_today = 0.0
