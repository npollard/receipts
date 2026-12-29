"""Default database location when DATABASE_URL is not set."""

from pathlib import Path

import config.settings as settings

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_base_dir_is_repo_root():
    assert settings.BASE_DIR == REPO_ROOT


def test_default_database_url_is_repo_root(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(settings, "IS_TEST", False)
    config = settings.DatabaseConfig()
    assert config.database_url == f"sqlite:///{REPO_ROOT / 'receipts.db'}"
    assert config.database_path == REPO_ROOT / "receipts.db"


def test_default_test_database_url_is_repo_root(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(settings, "IS_TEST", True)
    assert settings.DatabaseConfig().database_url == f"sqlite:///{REPO_ROOT / 'test_receipts.db'}"


def test_explicit_database_url_wins(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "sqlite:////tmp/elsewhere.db")
    assert settings.DatabaseConfig().database_url == "sqlite:////tmp/elsewhere.db"
