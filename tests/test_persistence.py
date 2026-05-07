from __future__ import annotations


def test_data_survives_app_restart(make_client, db_path):
    payload = {
        "session_id": "s1",
        "user_id": "u1",
        "messages": [
            {"role": "user", "content": "I just moved to Berlin from NYC."},
            {"role": "assistant", "content": "Cool!"},
        ],
        "timestamp": "2025-03-15T10:30:00Z",
        "metadata": {},
    }

    client_a = make_client(db_path)
    with client_a:
        r = client_a.post("/turns", json=payload)
        assert r.status_code == 201
        assert client_a.get("/users/u1/memories").json()["memories"]

    client_b = make_client(db_path)
    with client_b:
        mems = client_b.get("/users/u1/memories").json()["memories"]
        assert mems, "memories vanished after restart"
        assert any("Berlin" in m["value"] for m in mems)

        rec = client_b.post(
            "/recall",
            json={
                "query": "where do they live",
                "session_id": "fresh",
                "user_id": "u1",
                "max_tokens": 256,
            },
        ).json()
        assert "Berlin" in rec["context"]


def test_supersession_persists_through_restart(make_client, db_path):
    p1 = {
        "session_id": "s1",
        "user_id": "u1",
        "messages": [{"role": "user", "content": "I work at Stripe."}],
        "timestamp": "2025-03-01T10:00:00Z",
        "metadata": {},
    }
    p2 = {
        "session_id": "s2",
        "user_id": "u1",
        "messages": [{"role": "user", "content": "I just joined Notion."}],
        "timestamp": "2025-03-15T10:00:00Z",
        "metadata": {},
    }

    client_a = make_client(db_path)
    with client_a:
        client_a.post("/turns", json=p1)
        client_a.post("/turns", json=p2)

    client_b = make_client(db_path)
    with client_b:
        mems = client_b.get("/users/u1/memories").json()["memories"]
        active = [m for m in mems if m["active"]]
        inactive = [m for m in mems if not m["active"]]
        assert any("Notion" in m["value"] for m in active)
        assert any("Stripe" in m["value"] for m in inactive)
        assert any(m.get("supersedes") for m in active)
