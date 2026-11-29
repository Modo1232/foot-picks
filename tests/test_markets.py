"""Tests de footpicks.markets."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from footpicks.markets import devig, double_chance_odds, double_chance_probs, fair_odds, implied_margin

ODDS = [2.10, 3.40, 3.60]


@pytest.mark.parametrize("method", ["proportional", "power", "shin"])
def test_devig_sums_to_one(method: str) -> None:
    p = devig(ODDS, method=method)
    assert p.shape == (3,)
    assert p.sum() == pytest.approx(1.0, abs=1e-12)
    assert (np.diff(p) <= 0).all()  # ordre conservé


def test_proportional_by_hand() -> None:
    q = 1 / np.array(ODDS)
    np.testing.assert_allclose(devig(ODDS), q / q.sum())
    assert implied_margin(ODDS) == pytest.approx(q.sum() - 1)


def test_power_and_shin_shift_margin_to_longshot() -> None:
    odds = [1.30, 5.50, 11.0]
    prop, pw, sh = (devig(odds, m) for m in ("proportional", "power", "shin"))
    assert pw[0] > prop[0] and pw[2] < prop[2]
    assert sh[0] > prop[0] and sh[2] < prop[2]
    c = np.log(pw[0]) / np.log(1 / odds[0])  # même exposant pour toutes les issues
    np.testing.assert_allclose(pw, (1 / np.array(odds)) ** c)


def test_vectorized_inputs_and_invalid_rows() -> None:
    arr = np.array([ODDS, [np.nan, 3.0, 3.0], [1.0, 3.0, 3.0], [1.9, 1.9, np.inf]])
    for method in ("proportional", "power", "shin"):
        p = devig(arr, method)
        assert p.shape == (4, 3)
        np.testing.assert_allclose(p[0], devig(ODDS, method))
        assert np.isnan(p[1:]).all()
    df = pd.DataFrame(arr[:1], columns=["h", "d", "a"])
    np.testing.assert_allclose(devig(df)[0], devig(ODDS))
    cols = (np.array([2.1, 1.5]), np.array([3.4, 4.0]), np.array([3.6, 6.0]))
    assert devig(cols).shape == (2, 3)


def test_no_margin_is_identity() -> None:
    odds = [2.0, 4.0, 4.0]
    for m in ("proportional", "power", "shin"):
        np.testing.assert_allclose(devig(odds, m), [0.5, 0.25, 0.25], atol=1e-9)


def test_double_chance() -> None:
    p = np.array([0.5, 0.3, 0.2])
    np.testing.assert_allclose(double_chance_probs(p), [0.8, 0.5, 0.7])
    np.testing.assert_allclose(double_chance_odds([2.0, 4.0, 4.0]), [1 / 0.75, 2.0, 1 / 0.75])
    assert fair_odds(0.5, margin=0.065) == pytest.approx(1 / (0.5 * 1.065))
    with pytest.raises(ValueError):
        devig(ODDS, method="nope")
