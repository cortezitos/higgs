"""A/B compare extraction paths on fixtures/conversations.json.

Runs the recall-quality fixture twice — once with rule-based, once with the
LLM extractor — and reports hit-rate side-by-side.

Usage:

    # Rule-based only (works without keys)
    python scripts/compare_extractors.py --rule-only

    # Both (requires OPENAI_API_KEY or ANTHROPIC_API_KEY)
    OPENAI_API_KEY=sk-... python scripts/compare_extractors.py

The output of this script is what feeds CHANGELOG v7.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

FIXTURE = ROOT / "fixtures" / "conversations.json"


def _set_env(provider: str) -> None:
    if provider == "rule_based":
        os.environ["LLM_PROVIDER"] = "rule_based"
        os.environ["EMBEDDING_PROVIDER"] = "hash"
        os.environ["EMBEDDING_DIM"] = "256"
        os.environ["RERANKER"] = "none"
    elif provider == "openai":
        os.environ["LLM_PROVIDER"] = "openai"
        os.environ["EMBEDDING_PROVIDER"] = "openai"
        if "EMBEDDING_DIM" in os.environ:
            del os.environ["EMBEDDING_DIM"]
        os.environ.setdefault("RERANKER", "llm")
    elif provider == "anthropic":
        os.environ["LLM_PROVIDER"] = "anthropic"
        os.environ["EMBEDDING_PROVIDER"] = "hash"
        os.environ["EMBEDDING_DIM"] = "256"
        os.environ.setdefault("RERANKER", "llm")
    else:
        raise ValueError(provider)


def _fresh_app():
    if "src.main" in sys.modules:
        del sys.modules["src.main"]
    import importlib
    return importlib.import_module("src.main").app


def _run_fixture(provider: str) -> dict:
    """Boot a fresh app with `provider`, ingest the fixture, run probes,
    return per-probe pass/fail and aggregate metrics."""
    db_file = tempfile.NamedTemporaryFile(delete=False, suffix=".db")
    db_file.close()
    os.environ["DB_PATH"] = db_file.name

    _set_env(provider)
    app = _fresh_app()

    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    rows = []
    started = time.time()

    with TestClient(app) as client:
        for scenario in fixture["scenarios"]:
            for turn in scenario["turns"]:
                client.post("/turns", json={
                    "session_id": turn["session_id"],
                    "user_id": scenario["user_id"],
                    "messages": turn["messages"],
                    "timestamp": turn["timestamp"],
                    "metadata": {"scenario": scenario["name"]},
                })

            for probe in scenario["probes"]:
                r = client.post("/recall", json={
                    "query": probe["query"],
                    "session_id": "probe-" + scenario["user_id"],
                    "user_id": scenario["user_id"],
                    "max_tokens": 768,
                })
                ctx = r.json().get("context", "") if r.status_code == 200 else ""
                expected = probe.get("expect_substrings", [])
                forbidden = probe.get("forbidden_substrings", [])
                hallucinated = any(f.lower() in ctx.lower() for f in forbidden)
                if probe.get("expect_no_hallucination"):
                    passed = not hallucinated
                else:
                    passed = (
                        all(e.lower() in ctx.lower() for e in expected)
                        and not hallucinated
                    )
                rows.append({
                    "scenario": scenario["name"],
                    "query": probe["query"],
                    "passed": passed,
                    "ctx_excerpt": ctx[:140].replace("\n", " "),
                })

    elapsed = time.time() - started
    try:
        os.unlink(db_file.name)
    except OSError:
        pass
    hits = sum(1 for r in rows if r["passed"])
    return {
        "provider": provider,
        "rows": rows,
        "hits": hits,
        "total": len(rows),
        "elapsed_s": round(elapsed, 2),
    }


def _print_report(results: list[dict]) -> None:
    print()
    print("=" * 78)
    print(f"{'Probe':<60} | " + " | ".join(f"{r['provider']:<10}" for r in results))
    print("-" * 78)
    if not results:
        return
    rows = list(zip(*[r["rows"] for r in results]))
    for probe_rows in rows:
        scenario = probe_rows[0]["scenario"]
        query = probe_rows[0]["query"]
        label = f"{scenario}: {query[:50]}"
        marks = " | ".join(f"{'PASS' if pr['passed'] else 'FAIL':<10}" for pr in probe_rows)
        print(f"{label:<60} | {marks}")
    print("-" * 78)
    summary = " | ".join(
        f"{r['hits']}/{r['total']} ({r['hits']/max(r['total'],1):.0%}, {r['elapsed_s']}s)"
        for r in results
    )
    print(f"{'TOTAL':<60} | {summary}")
    print("=" * 78)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rule-only", action="store_true", help="Skip LLM run")
    args = parser.parse_args()

    results = [_run_fixture("rule_based")]

    if not args.rule_only:
        if os.environ.get("OPENAI_API_KEY"):
            results.append(_run_fixture("openai"))
        elif os.environ.get("ANTHROPIC_API_KEY"):
            results.append(_run_fixture("anthropic"))
        else:
            print(
                "[skip] No OPENAI_API_KEY or ANTHROPIC_API_KEY set; "
                "rule-based only. Re-run with --rule-only to silence this."
            )

    _print_report(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
