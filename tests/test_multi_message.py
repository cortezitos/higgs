"""Brief: 'Multi-message turns (including tool calls) are valid. Your service
must handle both gracefully.' Previously every test sent [user, assistant];
this file exercises the wider shape."""
from __future__ import annotations

import time


def _payload(messages):
    return {
        "session_id": "multi",
        "user_id": "multi-u",
        "messages": messages,
        "timestamp": "2025-01-01T00:00:00Z",
        "metadata": {},
    }


def test_tool_message_turn_is_accepted(client):
    r = client.post("/turns", json=_payload([
        {"role": "user", "content": "What's the weather in Tokyo?"},
        {
            "role": "tool",
            "name": "weather",
            "content": "{\"city\": \"Tokyo\", \"temp_c\": 12, \"condition\": \"sunny\"}",
        },
        {"role": "assistant", "content": "It's 12 C and sunny in Tokyo."},
    ]))
    assert r.status_code == 201, r.text


def test_tool_message_without_name_is_accepted(client):
    r = client.post("/turns", json=_payload([
        {"role": "user", "content": "ping"},
        {"role": "tool", "content": "pong"},
        {"role": "assistant", "content": "ok"},
    ]))
    assert r.status_code == 201


def test_long_multi_turn_with_mixed_roles(client):
    r = client.post("/turns", json=_payload([
        {"role": "user", "content": "I just moved to Berlin."},
        {"role": "user", "content": "I love the public transit here."},
        {"role": "assistant", "content": "Berlin's transit is famously good."},
        {"role": "tool", "name": "transit_lookup", "content": "{\"city\": \"Berlin\", \"score\": 95}"},
        {"role": "assistant", "content": "Score: 95/100."},
        # "I'm working at Stripe" matches the `i'?m\s+working\s+(?:at|for)`
        # branch in RuleBasedLLM.extract_sync's employment regex (added in
        # v8 to handle the contraction form). "I just moved to Berlin"
        # matches the location-current branch.
        {"role": "user", "content": "I'm working at Stripe now too."},
    ]))
    assert r.status_code == 201

    mems = client.get("/users/multi-u/memories").json()["memories"]
    # Both Berlin and Stripe must be extracted from the multi-message turn.
    values = " ".join(m["value"] for m in mems if m["active"])
    assert "Berlin" in values, f"Berlin missing: {values}"
    assert "Stripe" in values, f"Stripe missing: {values}"


def test_assistant_only_turn_is_accepted(client):
    # Edge case: turn that's only an assistant utterance (no user).
    # Not typical, but contract says messages can be any combination.
    r = client.post("/turns", json=_payload([
        {"role": "assistant", "content": "Welcome back."},
    ]))
    assert r.status_code == 201


def test_recall_max_tokens_one_returns_empty_or_short(client):
    """max_tokens=1 is the smallest legal value. Service should not crash;
    either empty context or a tiny context (<=2 tokens slack) is acceptable."""
    client.post("/turns", json=_payload([
        {"role": "user", "content": "I work at Stripe and live in Berlin."},
    ]))
    r = client.post("/recall", json={
        "query": "city",
        "session_id": "multi",
        "user_id": "multi-u",
        "max_tokens": 1,
    })
    assert r.status_code == 200
    body = r.json()
    # Hard-truncate at 2x budget = 8 chars. Brief tolerates approx; we test
    # that the response respects the budget without crashing.
    assert len(body["context"]) <= 8


def test_oversized_message_returns_201_or_413(client):
    """Sharper than the previous 'in (201, 400, 413, 422)'. We accept the
    payload (201) up to FastAPI's default body limit; if the runtime
    rejects the payload it must do so cleanly with 413, not crash."""
    huge = "alpha " * 200_000  # ~1.2 MB
    r = client.post(
        "/turns",
        json={
            "session_id": "huge",
            "user_id": "huge-u",
            "messages": [{"role": "user", "content": huge}],
            "timestamp": "2025-01-01T00:00:00Z",
            "metadata": {},
        },
    )
    assert r.status_code in (201, 413), f"unexpected: {r.status_code}"


def test_post_turn_synchronous_under_60s(client):
    """Brief: 60s timeout on /turns. We don't need a stress harness — just
    confirm the typical-case latency is well within budget so a regression
    that introduces a per-turn LLM blocking call is caught."""
    t0 = time.perf_counter()
    r = client.post("/turns", json=_payload([
        {"role": "user", "content": "I just moved to Tokyo from Osaka."},
    ]))
    elapsed = time.perf_counter() - t0
    assert r.status_code == 201
    assert elapsed < 5.0, f"/turns took {elapsed:.2f}s — extraction may be blocking"
