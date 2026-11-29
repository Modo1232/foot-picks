"""Modèles de probabilité : Dixon-Coles, LightGBM, mélange logistique.

Point d'entrée BACKTEST : ``predict_walk_forward(matches, seasons, config)`` (paramètres figés
dans ``params.yaml``).
"""
from footpicks.models.blend import BlendModel, walk_forward_blend
from footpicks.models.common import PROB_COLS, market_probs
from footpicks.models.dixon_coles import DixonColes, walk_forward_dc
from footpicks.models.gbm import GBMConfig, GBMModel, walk_forward_gbm
from footpicks.models.pipeline import load_params, predict_walk_forward

__all__ = [
    "PROB_COLS",
    "BlendModel",
    "DixonColes",
    "GBMConfig",
    "GBMModel",
    "load_params",
    "market_probs",
    "predict_walk_forward",
    "walk_forward_blend",
    "walk_forward_dc",
    "walk_forward_gbm",
]
