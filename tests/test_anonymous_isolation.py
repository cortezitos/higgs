"""Brief: 'concurrent sessions don't bleed unless your design intentionally
shares cross-session knowledge for the same user_id'. Anonymous callers
(user_id=None) are scoped by session_id so two anonymous sessions can't
see each other's facts."""
from __future__ import annotations


def _payload(session, content, user_id=None):
    return {
        "session_id": session,
        "user_id": user_id,
        "messages": [{"role": "user", "content": content}],
        "timestamp": "2025-01-01T00:00:00Z",
        "metadata": {},
    }


def test_two_anonymous_sessions_do_not_bleed(client):
    client.post("/turns", json=_payload("anon-a", "I just moved to Tokyo."))
    client.post("/turns", json=_payload("anon-b", "I just moved to Sydney."))

    a = client.post("/recall", json={
        "query": "city",
        "session_id": "anon-a",
        "user_id": None,
        "max_tokens": 256,
    }).json()
    b = client.post("/recall", json={
        "query": "city",
        "session_id": "anon-b",
        "user_id": None,
        "max_tokens": 256,
    }).json()

    assert "Tokyo" in a["context"]
    assert "Sydney" not in a["context"], (
        "anon-a sees anon-b's data — anonymous bleed: " + a["context"]
    )
    assert "Sydney" in b["context"]
    assert "Tokyo" not in b["context"], (
        "anon-b sees anon-a's data — anonymous bleed: " + b["context"]
    )


def test_anonymous_supersession_scoped_to_session(client):
    """Same key, two anonymous sessions, different values. Each session
    keeps its own active value; neither sees the other."""
    client.post("/turns", json=_payload("anon-x", "I work at Stripe."))
    client.post("/turns", json=_payload("anon-y", "I work at Notion."))

    a = client.post("/recall", json={
        "query": "where do they work",
        "session_id": "anon-x",
        "user_id": None,
        "max_tokens": 256,
    }).json()
    b = client.post("/recall", json={
        "query": "where do they work",
        "session_id": "anon-y",
        "user_id": None,
        "max_tokens": 256,
    }).json()

    assert "Stripe" in a["context"]
    assert "Notion" not in a["context"]
    assert "Notion" in b["context"]
    assert "Stripe" not in b["context"]


def test_named_user_sessions_DO_share(client):
    """Sanity check the inverse: named user, two sessions, shared knowledge.
    This is documented intentional behavior in README §5."""
    client.post("/turns", json=_payload("s1", "I work at Stripe.", user_id="alice"))
    client.post("/turns", json=_payload("s2", "I have a dog named Biscuit.", user_id="alice"))

    r = client.post("/recall", json={
        "query": "what do you know about this user",
        "session_id": "s3",  # third session for alice
        "user_id": "alice",
        "max_tokens": 512,
    }).json()
    assert "Stripe" in r["context"]
    assert "Biscuit" in r["context"]
