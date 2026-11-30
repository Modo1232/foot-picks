"""Marqueur ``slow`` des tests d'audit (expériences lourdes, lancées avec FOOTPICKS_SLOW=1)."""


def pytest_configure(config):  # noqa: ANN001, ANN201
    config.addinivalue_line("markers", "slow: expérience lourde (LightGBM, chaîne complète) ; FOOTPICKS_SLOW=1")
