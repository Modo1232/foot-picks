import pytest

from footpicks import secrets


def test_mask():
    assert secrets.mask("abcdef123") == "*** (9 car.)"  # objection 20 : aucun préfixe
    assert "abcd" not in secrets.mask("abcdef123")
    assert secrets.mask("") == "(vide)"


def test_missing_key_message(monkeypatch):
    monkeypatch.delenv("FOOTPICKS_TEST_KEY", raising=False)
    with pytest.raises(secrets.MissingKeyError, match="FOOTPICKS_TEST_KEY"):
        secrets.get_key("FOOTPICKS_TEST_KEY")
    assert secrets.get_key("FOOTPICKS_TEST_KEY", required=False) is None


def test_reads_env(monkeypatch):
    monkeypatch.setenv("FOOTPICKS_TEST_KEY", "xyz123")
    assert secrets.get_key("FOOTPICKS_TEST_KEY") == "xyz123"
