from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

# Make the project root importable
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _set_test_env(monkeypatch: pytest.MonkeyPatch, db_path: str) -> None:
    monkeypatch.setenv("DB_PATH", db_path)
    monkeypatch.setenv("LLM_PROVIDER", "rule_based")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hash")
    monkeypatch.setenv("EMBEDDING_DIM", "256")
    monkeypatch.delenv("MEMORY_AUTH_TOKEN", raising=False)


def _fresh_app():
    """Reload the app module so the lifespan picks up the patched env vars
    even if a previous test in the same process imported it already."""
    if "src.main" in sys.modules:
        del sys.modules["src.main"]
    return importlib.import_module("src.main").app


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[TestClient]:
    db_path = str(tmp_path / "memory.db")
    _set_test_env(monkeypatch, db_path)
    app = _fresh_app()
    with TestClient(app) as c:
        yield c


@pytest.fixture
def db_path(tmp_path: Path) -> str:
    return str(tmp_path / "memory.db")


@pytest.fixture
def make_client(monkeypatch: pytest.MonkeyPatch):
    """Factory that gives a TestClient bound to a specific db_path. Useful for
    persistence tests that want to start, stop, then restart against the same
    on-disk file."""

    def _make(db_path: str) -> TestClient:
        _set_test_env(monkeypatch, db_path)
        app = _fresh_app()
        return TestClient(app)

    return _make
