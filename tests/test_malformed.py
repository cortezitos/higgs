from __future__ import annotations

import importlib
import sys


def test_post_turns_bad_json_returns_4xx(client):
    r = client.post(
        "/turns",
        content=b"{not even valid json",
        headers={"Content-Type": "application/json"},
    )
    assert 400 <= r.status_code < 500


def test_post_turns_missing_required_fields_returns_4xx(client):
    r = client.post("/turns", json={"session_id": "s1"})
    assert r.status_code == 400


def test_post_turns_empty_messages_returns_4xx(client):
    r = client.post(
        "/turns",
        json={
            "session_id": "s1",
            "user_id": "u1",
            "messages": [],
            "timestamp": "2025-03-15T10:30:00Z",
            "metadata": {},
        },
    )
    assert r.status_code == 400


def test_post_recall_unknown_user_returns_empty_not_error(client):
    r = client.post(
        "/recall",
        json={
            "query": "anything",
            "session_id": "x",
            "user_id": "ghost",
            "max_tokens": 256,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["context"] == ""
    assert body["citations"] == []


def test_unicode_payload_does_not_crash(client):
    r = client.post(
        "/turns",
        json={
            "session_id": "s1",
            "user_id": "u1",
            "messages": [
                {"role": "user", "content": "I just moved to Berlin from NYC."},
                {"role": "assistant", "content": "Cool"},
                {"role": "user", "content": "I also speak many languages."},
            ],
            "timestamp": "2025-03-15T10:30:00Z",
            "metadata": {},
        },
    )
    assert r.status_code == 201

    r2 = client.post(
        "/recall",
        json={
            "query": "Where does this user live?",
            "session_id": "s1",
            "user_id": "u1",
            "max_tokens": 256,
        },
    )
    assert r2.status_code == 200


def test_oversized_message_is_handled(client):
    huge = "long story... " * 70_000  # ~1MB
    r = client.post(
        "/turns",
        json={
            "session_id": "s1",
            "user_id": "u1",
            "messages": [{"role": "user", "content": huge}],
            "timestamp": "2025-03-15T10:30:00Z",
            "metadata": {},
        },
    )
    assert r.status_code in (201, 400, 413, 422)


def test_negative_max_tokens_returns_4xx(client):
    r = client.post(
        "/recall",
        json={"query": "x", "session_id": "s", "user_id": "u", "max_tokens": -10},
    )
    assert r.status_code == 400


def test_auth_required_when_token_set(monkeypatch, tmp_path):
    """When MEMORY_AUTH_TOKEN is set, requests without a matching bearer
    token must be rejected with 401."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.setenv("LLM_PROVIDER", "rule_based")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hash")
    monkeypatch.setenv("EMBEDDING_DIM", "256")
    monkeypatch.setenv("MEMORY_AUTH_TOKEN", "secret-xyz")

    if "src.main" in sys.modules:
        del sys.modules["src.main"]
    app = importlib.import_module("src.main").app

    from fastapi.testclient import TestClient

    payload = {
        "session_id": "s",
        "user_id": "u",
        "messages": [{"role": "user", "content": "hi"}],
        "timestamp": "2025-03-15T10:30:00Z",
        "metadata": {},
    }
    with TestClient(app) as cc:
        r = cc.post("/turns", json=payload)
        assert r.status_code == 401

        r2 = cc.post(
            "/turns",
            json=payload,
            headers={"Authorization": "Bearer secret-xyz"},
        )
        assert r2.status_code == 201

        r3 = cc.post(
            "/turns",
            json=payload,
            headers={"Authorization": "Bearer wrong"},
        )
        assert r3.status_code == 401
