"""Mises : Kelly fractionnaire, plafonds, arrondi à 0,10 €.

Tous les paramètres viennent de ``config.yaml`` (section ``bankroll``) ; rien n'est réglé ici.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

log = logging.getLogger("footpicks.backtest.staking")

STAKE_STEP = 0.10  # € : arrondi et mise minimale


@dataclass(frozen=True)
class StakeRules:
    initial: float
    kelly_fraction: float
    max_stake_pct: float
    max_daily_stake: float
    combo_stake_factor: float
    stop_loss_level: float

    @property
    def max_stake(self) -> float:
        """Plafond par proposition, en € (pourcentage de la bankroll INITIALE)."""
        return self.max_stake_pct * self.initial

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "StakeRules":
        b = config["bankroll"]
        return cls(
            initial=float(b["initial"]),
            kelly_fraction=float(b["kelly_fraction"]),
            max_stake_pct=float(b["max_stake_pct"]),
            max_daily_stake=float(b["max_daily_stake"]),
            combo_stake_factor=float(b["combo_stake_factor"]),
            stop_loss_level=float(b["stop_loss_level"]),
        )


def kelly_fraction(edge: float, odds: float, fraction: float = 1.0) -> float:
    """f* = edge / (cote − 1) × fraction ; 0 si edge ≤ 0 ou cote ≤ 1."""
    if not (math.isfinite(edge) and math.isfinite(odds)) or edge <= 0 or odds <= 1.0:
        return 0.0
    return edge / (odds - 1.0) * fraction


def round_stake(x: float) -> float:
    """Arrondi au 0,10 € le plus proche (demi vers le haut) ; < 0,10 € -> 0."""
    if not math.isfinite(x) or x <= 0:
        return 0.0
    s = math.floor(x / STAKE_STEP + 0.5 + 1e-9) * STAKE_STEP
    s = round(s, 2)
    return s if s >= STAKE_STEP - 1e-9 else 0.0


def floor_stake(x: float) -> float:
    """Arrondi au 0,10 € inférieur (pour ne jamais dépasser un budget)."""
    if not math.isfinite(x) or x <= 0:
        return 0.0
    s = round(math.floor(x / STAKE_STEP + 1e-9) * STAKE_STEP, 2)
    return s if s >= STAKE_STEP - 1e-9 else 0.0


def stake_for(edge: float, odds: float, bankroll: float, rules: StakeRules, combo: bool = False) -> float:
    """Mise d'une proposition : Kelly fractionnaire × bankroll courante, plafond par proposition,
    puis × facteur combiné (le plafond s'applique avant la réduction de moitié : combiné ≤ 1 €),
    arrondi à 0,10 €. Renvoie 0 si la mise arrondie est < 0,10 €."""
    f = kelly_fraction(edge, odds, rules.kelly_fraction)
    if f <= 0 or bankroll <= 0:
        return 0.0
    s = min(f * bankroll, rules.max_stake)
    if combo:
        s *= rules.combo_stake_factor
    s = round_stake(s)
    cap = rules.max_stake * (rules.combo_stake_factor if combo else 1.0)
    return min(s, floor_stake(cap) if cap >= STAKE_STEP else 0.0)
