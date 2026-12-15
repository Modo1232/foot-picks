"""Machine-learning layer for 1X2: multinomial logistic regression + probability calibration.

Inputs: the features of features.py + Dixon-Coles 1X2 probabilities (as log-ratios). The
Dixon-Coles probabilities fed to training MUST be out-of-sample (predicted before each match),
otherwise the model learns from leaked information; backtest.py guarantees this.

Why logistic regression and not XGBoost/LightGBM? With a few thousand matches and ~14 noisy
features, a linear model is as good and far more interpretable. Gradient boosting is listed as an
improvement for when xG and line-up data are added.

Calibration (fit on the most recent 25 % of the training rows, never on test rows):
- isotonic: one-vs-rest isotonic regression per outcome, then renormalised to sum to 1;
- platt   : one-vs-rest logistic (sigmoid) on the logit of each probability.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES

CLASSES = ["H", "D", "A"]


def stack_inputs(feats: pd.DataFrame, dc: pd.DataFrame) -> pd.DataFrame:
    """Feature matrix: hand-made features + Dixon-Coles log(pH/pD), log(pA/pD)."""
    x = feats[FEATURES].copy()
    x["dc_lhd"] = np.log(dc["pH"] / dc["pD"])
    x["dc_lad"] = np.log(dc["pA"] / dc["pD"])
    return x


def outcome(hg: pd.Series, ag: pd.Series) -> np.ndarray:
    return np.where(hg > ag, 0, np.where(hg == ag, 1, 2))


class Calibrated1X2:
    def __init__(self, method: str = "isotonic", C: float = 0.5):
        self.method, self.C = method, C

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "Calibrated1X2":
        n_cal = int(len(X) * 0.25) if self.method != "none" else 0
        Xf, yf = X.iloc[: len(X) - n_cal], y[: len(y) - n_cal]
        self.base = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(),
                                  _logreg(self.C))
        self.base.fit(Xf, yf)
        self.cal = []
        if n_cal:
            pc = self.base.predict_proba(X.iloc[-n_cal:])
            yc = y[-n_cal:]
            for k in range(3):
                if self.method == "isotonic":
                    m = IsotonicRegression(out_of_bounds="clip", y_min=1e-3, y_max=1 - 1e-3)
                    m.fit(pc[:, k], (yc == k).astype(float))
                else:
                    m = LogisticRegression()
                    m.fit(_logit(pc[:, k]).reshape(-1, 1), (yc == k).astype(int))
                self.cal.append(m)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = self.base.predict_proba(X)
        if self.cal:
            if self.method == "isotonic":
                p = np.column_stack([self.cal[k].predict(p[:, k]) for k in range(3)])
            else:
                p = np.column_stack([self.cal[k].predict_proba(_logit(p[:, k]).reshape(-1, 1))[:, 1]
                                     for k in range(3)])
            p = np.clip(p, 1e-3, None)
            p = p / p.sum(axis=1, keepdims=True)
        return p


def _logreg(C: float) -> LogisticRegression:
    """L2-regularised logistic regression; handles the C -> alpha rename of scikit-learn 1.10."""
    if "alpha" in LogisticRegression().get_params():
        return LogisticRegression(alpha=1.0 / C, max_iter=2000)
    return LogisticRegression(C=C, max_iter=2000)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def elo_baseline(train_elo_diff: np.ndarray, y: np.ndarray) -> LogisticRegression:
    """Elo-only 1X2 model: multinomial logistic regression on the Elo difference."""
    return LogisticRegression(max_iter=1000).fit(train_elo_diff.reshape(-1, 1), y)
