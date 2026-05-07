from __future__ import annotations


def _payload(session, user, content):
    return {
        "session_id": session,
        "user_id": user,
        "messages": [{"role": "user", "content": content}],
        "timestamp": "2025-03-15T10:00:00Z",
        "metadata": {},
    }


def test_users_dont_bleed_across_sessions(client):
    client.post("/turns", json=_payload("s-alice", "alice", "I work at Stripe."))
    client.post("/turns", json=_payload("s-bob", "bob", "I work at Notion."))

    alice = client.get("/users/alice/memories").json()["memories"]
    bob = client.get("/users/bob/memories").json()["memories"]

    assert any("Stripe" in m["value"] for m in alice)
    assert all("Notion" not in m["value"] for m in alice)
    assert any("Notion" in m["value"] for m in bob)
    assert all("Stripe" not in m["value"] for m in bob)


def test_same_user_shares_across_sessions(client):
    """Within a single user_id, knowledge accumulates across sessions —
    documented intentional behavior. Different sessions for the SAME user
    DO share memories; different users do NOT."""
    client.post("/turns", json=_payload("s1", "u1", "I just moved to Berlin."))
    client.post("/turns", json=_payload("s2", "u1", "My dog Biscuit is 4 years old."))

    rec = client.post(
        "/recall",
        json={
            "query": "where does this user with the dog live?",
            "session_id": "s3",
            "user_id": "u1",
            "max_tokens": 512,
        },
    ).json()
    assert "Berlin" in rec["context"]
    assert "Biscuit" in rec["context"]


def test_recall_excludes_other_users_facts(client):
    client.post("/turns", json=_payload("s-x", "alice", "I just moved to Berlin."))
    client.post("/turns", json=_payload("s-y", "bob", "I just moved to Tokyo."))

    rec_alice = client.post(
        "/recall",
        json={"query": "where does this user live?", "session_id": "any", "user_id": "alice", "max_tokens": 512},
    ).json()
    assert "Berlin" in rec_alice["context"]
    assert "Tokyo" not in rec_alice["context"]

    rec_bob = client.post(
        "/recall",
        json={"query": "where does this user live?", "session_id": "any", "user_id": "bob", "max_tokens": 512},
    ).json()
    assert "Tokyo" in rec_bob["context"]
    assert "Berlin" not in rec_bob["context"]
