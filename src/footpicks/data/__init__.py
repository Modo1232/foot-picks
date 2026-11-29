"""Données : football-data.co.uk (résultats, cotes) + Understat (xG) → data/footpicks.sqlite."""
from footpicks.data.db import load_matches

__all__ = ["load_matches"]
