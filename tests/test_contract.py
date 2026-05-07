from __future__ import annotations


def _turn_payload(session_id: str, user_id: str, content_user: str, content_asst: str = "Got it."):
    return {
        "session_id": session_id,
        "user_id": user_id,
        "messages": [
            {"role": "user", "content": content_user},
            {"role": "assistant", "content": content_asst},
        ],
        "timestamp": "2025-03-15T10:30:00Z",
        "metadata": {"client": "tests"},
    }


def test_health_returns_200(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"


def test_post_turn_returns_201_with_id(client):
    r = client.post(
        "/turns", json=_turn_payload("s1", "u1", "I just moved to Berlin from NYC.")
    )
    assert r.status_code == 201
    body = r.json()
    assert isinstance(body["id"], str) and len(body["id"]) > 0


def test_recall_after_turn_surfaces_memory(client):
    client.post(
        "/turns", json=_turn_payload("s1", "u1", "I just moved to Berlin from NYC.")
    )
    r = client.post(
        "/recall",
        json={
            "query": "Where does this user live?",
            "session_id": "s2",
            "user_id": "u1",
            "max_tokens": 512,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert "context" in body and "citations" in body
    assert "Berlin" in body["context"]
    if body["citations"]:
        c = body["citations"][0]
        assert {"turn_id", "score", "snippet"} <= set(c.keys())


def test_recall_on_cold_session_returns_empty_not_error(client):
    r = client.post(
        "/recall",
        json={
            "query": "What do you know?",
            "session_id": "never-seen",
            "user_id": "never-seen",
            "max_tokens": 256,
        },
    )
    assert r.status_code == 200
    assert r.json() == {"context": "", "citations": []}


def test_get_user_memories_returns_structured_records(client):
    client.post("/turns", json=_turn_payload("s1", "u1", "I just moved to Berlin from NYC."))
    r = client.get("/users/u1/memories")
    assert r.status_code == 200
    body = r.json()
    assert "memories" in body
    assert len(body["memories"]) >= 1
    m = body["memories"][0]
    required = {
        "id", "type", "key", "value", "confidence",
        "source_session", "source_turn", "created_at", "updated_at",
        "supersedes", "active",
    }
    assert required <= set(m.keys())
    assert m["type"] in {"fact", "preference", "opinion", "event"}
    assert "Berlin" in m["value"] or "NYC" in m["value"]


def test_search_returns_structured_results(client):
    client.post("/turns", json=_turn_payload("s1", "u1", "My dog Biscuit just turned 4."))
    r = client.post(
        "/search",
        json={"query": "Biscuit", "user_id": "u1", "limit": 5},
    )
    assert r.status_code == 200
    body = r.json()
    assert "results" in body
    if body["results"]:
        r0 = body["results"][0]
        assert {"content", "score", "session_id", "timestamp", "metadata"} <= set(r0.keys())


def test_delete_session_returns_204_and_clears(client):
    client.post("/turns", json=_turn_payload("s1", "u1", "I work at Stripe."))
    r = client.delete("/sessions/s1")
    assert r.status_code == 204
    r2 = client.get("/users/u1/memories")
    assert r2.status_code == 200
    assert r2.json()["memories"] == []


def test_delete_user_returns_204_and_clears(client):
    client.post("/turns", json=_turn_payload("s1", "u1", "I work at Stripe."))
    client.post("/turns", json=_turn_payload("s2", "u1", "I love Python."))
    r = client.delete("/users/u1")
    assert r.status_code == 204
    r2 = client.get("/users/u1/memories")
    assert r2.status_code == 200
    assert r2.json()["memories"] == []


def test_correctness_after_post_turn_is_synchronous(client):
    """Brief: no eventual consistency. After /turns returns, /recall and
    /memories must reflect new memories."""
    r = client.post(
        "/turns", json=_turn_payload("s1", "u1", "I just moved to Berlin from NYC.")
    )
    assert r.status_code == 201
    mems = client.get("/users/u1/memories").json()["memories"]
    assert any("Berlin" in m["value"] for m in mems)
    rec = client.post(
        "/recall",
        json={"query": "city", "session_id": "any", "user_id": "u1", "max_tokens": 256},
    ).json()
    assert "Berlin" in rec["context"]
