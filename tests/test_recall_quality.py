"""Recall quality fixture eval.

Loads scripted conversations from `fixtures/conversations.json`, ingests them,
runs each probe against /recall, and reports a hit rate.
"""
from __future__ import annotations

import json
from pathlib import Path

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "conversations.json"


def _ingest_scenario(client, scenario):
    user_id = scenario["user_id"]
    for turn in scenario["turns"]:
        r = client.post(
            "/turns",
            json={
                "session_id": turn["session_id"],
                "user_id": user_id,
                "messages": turn["messages"],
                "timestamp": turn["timestamp"],
                "metadata": {"scenario": scenario["name"]},
            },
        )
        assert r.status_code == 201, f"ingest failed: {r.text}"


def _run_probe(client, user_id, probe):
    r = client.post(
        "/recall",
        json={
            "query": probe["query"],
            "session_id": "probe-" + user_id,
            "user_id": user_id,
            "max_tokens": probe.get("max_tokens", 768),
        },
    )
    assert r.status_code == 200, f"recall failed: {r.text}"
    return r.json()


def test_recall_quality_fixture(client):
    fixture = json.loads(FIXTURES.read_text(encoding="utf-8"))
    scenarios = fixture["scenarios"]

    total_probes = 0
    hits = 0
    misses: list[str] = []
    failures: list[str] = []

    for scenario in scenarios:
        _ingest_scenario(client, scenario)
        user_id = scenario["user_id"]

        for probe in scenario["probes"]:
            total_probes += 1
            result = _run_probe(client, user_id, probe)
            ctx = result["context"]

            forbidden = probe.get("forbidden_substrings", [])
            for f in forbidden:
                if f.lower() in ctx.lower():
                    failures.append(
                        f"{scenario['name']}::{probe['query']!r} hallucinated {f!r}"
                    )

            for forbidden_active in probe.get("must_not_contain_in_active", []):
                if forbidden_active.lower() in ctx.lower():
                    failures.append(
                        f"{scenario['name']}::{probe['query']!r} leaked superseded "
                        f"'{forbidden_active}' into active context"
                    )

            expected = probe.get("expect_substrings", [])
            if not expected and probe.get("expect_no_hallucination"):
                if not any(f.lower() in ctx.lower() for f in forbidden):
                    hits += 1
                continue

            substrings_match = all(e.lower() in ctx.lower() for e in expected)
            arc_match = (
                "(opinion arc)" in ctx if probe.get("expect_arc") else True
            )
            if substrings_match and arc_match:
                hits += 1
            else:
                reasons = []
                if not substrings_match:
                    missing = [e for e in expected if e.lower() not in ctx.lower()]
                    reasons.append(f"missing {missing}")
                if not arc_match:
                    reasons.append("opinion arc not rendered")
                misses.append(
                    f"{scenario['name']}::{probe['query']!r} {', '.join(reasons)} "
                    f"(got context excerpt: {ctx[:160]!r})"
                )

    assert not failures, "\n".join(failures)

    hit_rate = hits / max(total_probes, 1)
    print(f"\nRecall quality: {hits}/{total_probes} probes hit ({hit_rate:.0%})")
    for m in misses:
        print(f"  MISS: {m}")

    # Floor raised from 0.6 -> 0.9. The fixture has 11 probes; 0.9 means
    # at most 1 miss. Anything lower means a real regression in either
    # extraction or recall — the failure message above lists the exact
    # probe so the cause is visible without a debugger.
    assert hit_rate >= 0.9, (
        f"recall quality below 0.9 floor: {hit_rate:.0%} ({hits}/{total_probes})\n"
        + "\n".join(f"  - {m}" for m in misses)
    )


def test_supersession_chain_visible_in_memories(client):
    """Brief: 'Preserve the history (inspectable via /users/{user_id}/memories)'."""
    fixture = json.loads(FIXTURES.read_text(encoding="utf-8"))
    employment = next(s for s in fixture["scenarios"] if s["name"] == "employment_evolution")
    _ingest_scenario(client, employment)

    mems = client.get(f"/users/{employment['user_id']}/memories").json()["memories"]
    active = [m for m in mems if m["active"]]
    inactive = [m for m in mems if not m["active"]]

    assert any("Notion" in m["value"] for m in active), "expected Notion in active memories"
    assert any("Stripe" in m["value"] for m in inactive), (
        "expected Stripe to be preserved (inactive), not deleted"
    )
    employed_active = [
        m for m in active if "employment" in m["key"] and "Notion" in m["value"]
    ]
    assert employed_active and employed_active[0]["supersedes"], (
        "expected supersedes pointer on active employment memory"
    )


def test_correction_pattern_supersedes_immediately(client):
    fixture = json.loads(FIXTURES.read_text(encoding="utf-8"))
    correction = next(s for s in fixture["scenarios"] if s["name"] == "explicit_correction")
    _ingest_scenario(client, correction)

    mems = client.get(f"/users/{correction['user_id']}/memories").json()["memories"]
    active = [m for m in mems if m["active"]]
    assert any("Beta" in m["value"] for m in active)
    assert any("Acme" in m["value"] and not m["active"] for m in mems)


def test_recall_quality_with_llm_rerank(monkeypatch, tmp_path):
    """Recall fixture with `RERANKER=llm` and a mocked-OpenAI transport.

    Most of the suite runs with reranker=none; this ensures the rerank-on
    code path also passes pytest, not just the bench script. If the
    reranker were to silently break (parse error, missing index, etc.) we
    catch it here in green CI rather than in a private eval.
    """
    import importlib
    import json as _json
    import sys
    import httpx

    monkeypatch.setenv("DB_PATH", str(tmp_path / "rerank.db"))
    monkeypatch.setenv("LLM_PROVIDER", "rule_based")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hash")
    monkeypatch.setenv("EMBEDDING_DIM", "256")
    monkeypatch.setenv("RERANKER", "llm")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-mock")

    if "src.main" in sys.modules:
        del sys.modules["src.main"]
    app = importlib.import_module("src.main").app

    from fastapi.testclient import TestClient

    def mock_handler(request: httpx.Request) -> httpx.Response:
        body = _json.loads(request.content)
        # The reranker prompt asks for 0..1 scores. Return a uniform mid
        # score so order is preserved; we're testing the path, not ranking
        # quality.
        user_msg = next(
            (m["content"] for m in body.get("messages", []) if m["role"] == "user"),
            "",
        )
        n = sum(
            1 for line in user_msg.splitlines()
            if line.strip() and line.strip()[0].isdigit()
        )
        return httpx.Response(200, json={
            "choices": [{
                "message": {
                    "content": _json.dumps({
                        "scores": [{"index": i, "score": 0.5} for i in range(n)]
                    })
                }
            }]
        })

    fixture_path = FIXTURES
    fixture_data = _json.loads(fixture_path.read_text(encoding="utf-8"))

    with TestClient(app) as client:
        # Patch the reranker's HTTP client AFTER the app boots.
        rr = app.state.reranker
        # If the factory returned NoOpReranker (no key), skip.
        if not hasattr(rr, "_client"):
            pytest.skip("reranker is NoOp; mock-key wiring failed")
        rr._client = httpx.AsyncClient(transport=httpx.MockTransport(mock_handler))

        for scenario in fixture_data["scenarios"]:
            _ingest_scenario(client, scenario)

        hits = total = 0
        for scenario in fixture_data["scenarios"]:
            for probe in scenario["probes"]:
                total += 1
                r = _run_probe(client, scenario["user_id"], probe)
                ctx = r["context"]
                expected = probe.get("expect_substrings", [])
                if not expected and probe.get("expect_no_hallucination"):
                    forbidden = probe.get("forbidden_substrings", [])
                    if not any(f.lower() in ctx.lower() for f in forbidden):
                        hits += 1
                    continue
                if all(e.lower() in ctx.lower() for e in expected):
                    hits += 1

    rate = hits / max(total, 1)
    print(f"\nRerank-on recall quality: {hits}/{total} ({rate:.0%})")
    # Same 0.9 floor with rerank on. If rerank degrades recall on the
    # saturated fixture below 0.9 something is wrong.
    assert rate >= 0.9, f"rerank-on recall {rate:.0%} below 0.9 floor"
