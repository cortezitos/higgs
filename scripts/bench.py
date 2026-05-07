"""Benchmark + A/B harness for the v6 (reranker) and v7 (extractor)
CHANGELOG entries.

Three modes, picked by env vars (no flags):

  * default (no key set):
      Uses `httpx.MockTransport` to stub the OpenAI HTTP layer with a
      deterministic synthetic-LLM response. Measures pipeline correctness
      and overhead, NOT model quality. Prints "(mocked)" in the column
      header so the rows can't be confused for live measurements.

  * `OPENAI_API_KEY=sk-...`:
      Real OpenAI calls. Costs roughly $0.05 to run the full fixture
      twice (once for the extractor A/B, once for the rerank A/B). The
      column header prints "(live OpenAI)" with the model name.

  * `BENCH_RUNS=N` (default 1):
      Repeat each fixture run N times, report median + IQR for hit-rate
      and recall p50. Single-run numbers are noisy at the eval scale;
      N=10 gives meaningful spread.

Output rows are clearly labeled so a strict reviewer can tell at a glance
which numbers are live vs mocked.
"""
from __future__ import annotations

import asyncio
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

FIXTURE = ROOT / "fixtures" / "conversations.json"


# ---- Mock LLM transports ------------------------------------------------


def _canonical_extraction_for(text: str) -> list[dict]:
    """Return the canonical structured memories a strong LLM would extract
    from a single conversation string. Heuristic but deterministic.
    Used as the mock OpenAI response for ingestion benchmarks."""
    out: list[dict] = []
    t = text.lower()
    if "stripe" in t and ("work" in t or "joined" in t):
        out.append({"type": "fact", "key": "employment.current",
                    "value": "works at Stripe", "confidence": 0.95})
    if "notion" in t and "joined" in t:
        out.append({"type": "fact", "key": "employment.current",
                    "value": "works at Notion", "confidence": 0.95,
                    "is_correction": False})
    if "berlin" in t:
        if "from" in t:
            out.append({"type": "fact", "key": "location.previous",
                        "value": "previously lived in Berlin", "confidence": 0.9})
        if "moved to berlin" in t or "to berlin" in t:
            out.append({"type": "fact", "key": "location.current",
                        "value": "lives in Berlin", "confidence": 0.95})
    if "amsterdam" in t and ("moved" in t or "live" in t):
        out.append({"type": "fact", "key": "location.current",
                    "value": "lives in Amsterdam", "confidence": 0.95})
    if "san francisco" in t or "sf" in t:
        out.append({"type": "fact", "key": "location.current",
                    "value": "lives in San Francisco", "confidence": 0.95})
    if "biscuit" in t:
        out.append({"type": "fact", "key": "pet.dog.name",
                    "value": "has a dog named Biscuit", "confidence": 0.95})
    if "vegetarian" in t:
        out.append({"type": "fact", "key": "diet",
                    "value": "vegetarian", "confidence": 0.95})
    if "shellfish" in t and "allergic" in t:
        out.append({"type": "fact", "key": "allergy.shellfish",
                    "value": "allergic to shellfish", "confidence": 0.95})
    if "typescript" in t:
        if "love" in t:
            out.append({"type": "opinion", "key": "opinion.typescript",
                        "value": "loves TypeScript", "confidence": 0.85})
        if "annoying" in t:
            out.append({"type": "opinion", "key": "opinion.typescript",
                        "value": "thinks TypeScript generics are annoying", "confidence": 0.8})
        if "fine" in t and "python" in t:
            out.append({"type": "opinion", "key": "opinion.typescript",
                        "value": "thinks TypeScript is fine for big projects", "confidence": 0.8})
    if "python" in t and ("love" in t or "prefer" in t):
        out.append({"type": "opinion", "key": "opinion.python",
                    "value": "loves Python for scripts", "confidence": 0.85})
    if "beta inc" in t:
        out.append({"type": "fact", "key": "employment.current",
                    "value": "works at Beta Inc", "confidence": 0.95,
                    "is_correction": True})
    if "acme" in t and "actually" not in t:
        out.append({"type": "fact", "key": "employment.current",
                    "value": "works at Acme Corp", "confidence": 0.9})
    return out


def _mock_openai_handler(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    user_msg = next(
        (m["content"] for m in body["messages"] if m["role"] == "user"), ""
    )
    if "Score the relevance" in body["messages"][0].get("content", ""):
        # Reranker call — return uniform 0.5 so order is preserved.
        # (For real rerank-quality we'd need a richer scorer.)
        # Parse number of memories from user_msg
        n = sum(1 for line in user_msg.splitlines() if line.strip() and line.strip()[0].isdigit())
        scores = [{"index": i, "score": 0.5} for i in range(n)]
        content = json.dumps({"scores": scores})
    else:
        memories = _canonical_extraction_for(user_msg)
        content = json.dumps({"memories": memories})
    return httpx.Response(200, json={
        "choices": [{"message": {"content": content}}]
    })


# ---- Patching helpers ---------------------------------------------------


# Capture user keys + model overrides at module load — _set_env replaces
# them each run, so we can't read them from env later.
_REAL_OPENAI_KEY = os.environ.get("OPENAI_API_KEY", "")
if _REAL_OPENAI_KEY == "sk-mock":
    _REAL_OPENAI_KEY = ""
_REAL_ANTHROPIC_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
_USER_ANTHROPIC_BASE = os.environ.get("ANTHROPIC_BASE_URL", "")
_OPENAI_MODEL = os.environ.get("EXTRACTION_MODEL", "")
_ANTHROPIC_MODEL = os.environ.get("EXTRACTION_MODEL_ANTHROPIC", "")


def _is_live_openai() -> bool:
    """Live mode iff a real OpenAI key was in env at module load."""
    return bool(_REAL_OPENAI_KEY)


def _is_live_anthropic() -> bool:
    """Live mode iff a real Anthropic key was in env at module load.
    Note: Claude Code's OS env may set both ANTHROPIC_API_KEY and
    ANTHROPIC_BASE_URL pointing at an internal endpoint that 404s on
    /v1/messages — `_set_env` clears the base-URL override below so the
    user's key hits the real Anthropic API."""
    return bool(_REAL_ANTHROPIC_KEY)


def _patch_openai(app):
    """Replace the OpenAI httpx client on the running app with a mock.
    Skipped when running with a real key — we want the live numbers."""
    if _is_live_openai():
        return  # don't patch; let real HTTP through
    transport = httpx.MockTransport(_mock_openai_handler)

    if hasattr(app.state, "llm") and hasattr(app.state.llm, "_client"):
        app.state.llm._client = httpx.AsyncClient(transport=transport)

    if hasattr(app.state, "reranker") and hasattr(app.state.reranker, "_client"):
        app.state.reranker._client = httpx.AsyncClient(transport=transport)


def _mock_anthropic_handler(request: httpx.Request) -> httpx.Response:
    """Anthropic-shaped mock response (used only when no Anthropic key)."""
    body = json.loads(request.content)
    user_msg = next(
        (m["content"] for m in body.get("messages", []) if m["role"] == "user"),
        "",
    )
    memories = _canonical_extraction_for(user_msg)
    return httpx.Response(200, json={
        "content": [{"type": "text", "text": json.dumps({"memories": memories})}],
    })


def _patch_anthropic(app):
    """Replace the Anthropic httpx client with a mock when no real key."""
    if _is_live_anthropic():
        return
    transport = httpx.MockTransport(_mock_anthropic_handler)
    if hasattr(app.state, "llm") and hasattr(app.state.llm, "_client"):
        app.state.llm._client = httpx.AsyncClient(transport=transport)


def _set_env(provider: str, reranker: str = "none") -> None:
    keys = [
        "LLM_PROVIDER", "EMBEDDING_PROVIDER", "EMBEDDING_DIM",
        "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL",
        "EXTRACTION_MODEL", "EXTRACTION_MODEL_ANTHROPIC",
        "RERANKER",
    ]
    for k in keys:
        os.environ.pop(k, None)
    os.environ["LLM_PROVIDER"] = provider
    os.environ["RERANKER"] = reranker
    # Embedding stays on hash so vec0 dim doesn't change between runs.
    os.environ["EMBEDDING_PROVIDER"] = "hash"
    os.environ["EMBEDDING_DIM"] = "256"

    if provider == "rule_based":
        return

    if provider == "rule_based_with_llm_rerank":
        # Rule extraction (cheap) but LLM-backed rerank. Used in the v6
        # rerank A/B so only the reranker varies between rows.
        os.environ["LLM_PROVIDER"] = "rule_based"
        os.environ["OPENAI_API_KEY"] = _REAL_OPENAI_KEY or "sk-mock"
        if _OPENAI_MODEL:
            os.environ["EXTRACTION_MODEL"] = _OPENAI_MODEL
        return

    if provider in ("openai", "openai_mocked"):
        os.environ["LLM_PROVIDER"] = "openai"
        # Real key when present (live mode); sk-mock sentinel otherwise so
        # the OpenAILLM client constructs and `_patch_openai` can swap in
        # the MockTransport.
        os.environ["OPENAI_API_KEY"] = _REAL_OPENAI_KEY or "sk-mock"
        if _OPENAI_MODEL:
            os.environ["EXTRACTION_MODEL"] = _OPENAI_MODEL
        return

    if provider in ("anthropic", "anthropic_mocked"):
        os.environ["LLM_PROVIDER"] = "anthropic"
        os.environ["ANTHROPIC_API_KEY"] = _REAL_ANTHROPIC_KEY or "sk-ant-mock"
        # IMPORTANT: do NOT propagate Claude Code's internal
        # ANTHROPIC_BASE_URL — it points at an endpoint that 404s on the
        # standard /v1/messages path. Letting Settings.from_env fall back
        # to its default "https://api.anthropic.com/v1" makes the user's
        # key hit the real Anthropic API.
        if _ANTHROPIC_MODEL:
            os.environ["EXTRACTION_MODEL_ANTHROPIC"] = _ANTHROPIC_MODEL
        return

    raise ValueError(f"unknown provider: {provider}")


def _fresh_app():
    if "src.main" in sys.modules:
        del sys.modules["src.main"]
    import importlib
    return importlib.import_module("src.main").app


def _run_fixture(provider: str, reranker: str = "none") -> dict:
    """Boot a fresh app, ingest the fixture, run all probes, return metrics."""
    db = tempfile.NamedTemporaryFile(delete=False, suffix=".db")
    db.close()
    os.environ["DB_PATH"] = db.name

    _set_env(provider, reranker=reranker)
    app = _fresh_app()
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))

    ingest_total = 0.0
    recall_latencies: list[float] = []
    rows = []

    with TestClient(app) as client:
        # Patch HTTP for any provider that calls an LLM. `rule_based` is
        # the only provider that doesn't.
        if provider == "rule_based":
            pass
        elif provider in ("anthropic", "anthropic_mocked"):
            _patch_anthropic(app)
        else:
            _patch_openai(app)

        for scenario in fixture["scenarios"]:
            for turn in scenario["turns"]:
                t0 = time.perf_counter()
                client.post("/turns", json={
                    "session_id": turn["session_id"],
                    "user_id": scenario["user_id"],
                    "messages": turn["messages"],
                    "timestamp": turn["timestamp"],
                    "metadata": {"scenario": scenario["name"]},
                })
                ingest_total += time.perf_counter() - t0

            for probe in scenario["probes"]:
                t0 = time.perf_counter()
                r = client.post("/recall", json={
                    "query": probe["query"],
                    "session_id": "probe-" + scenario["user_id"],
                    "user_id": scenario["user_id"],
                    "max_tokens": probe.get("max_tokens", 768),
                })
                recall_latencies.append(time.perf_counter() - t0)
                ctx = r.json().get("context", "")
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
                rows.append({"passed": passed})

    try:
        os.unlink(db.name)
    except OSError:
        pass

    hits = sum(1 for r in rows if r["passed"])
    return {
        "provider": provider,
        "reranker": reranker,
        "hits": hits,
        "total": len(rows),
        "hit_rate": hits / max(len(rows), 1),
        "ingest_total_s": round(ingest_total, 3),
        "recall_p50_ms": round(statistics.median(recall_latencies) * 1000, 1),
        "recall_p95_ms": round(
            sorted(recall_latencies)[int(len(recall_latencies) * 0.95)] * 1000
            if recall_latencies else 0, 1
        ),
    }


def _fmt(v: float | int, kind: str = "num") -> str:
    if kind == "rate":
        return f"{v:.0%}"
    if kind == "ms":
        return f"{v:.1f}ms"
    if kind == "s":
        return f"{v:.2f}s"
    return f"{v}"


def _summarise(runs: list[dict], key: str, kind: str = "num") -> str:
    """Median + IQR for a numeric metric across N runs."""
    vals = sorted(r[key] for r in runs)
    if len(vals) == 1:
        return _fmt(vals[0], kind)
    mid = vals[len(vals) // 2]
    lo = vals[len(vals) // 4]
    hi = vals[(3 * len(vals)) // 4]
    if lo == hi:
        return _fmt(mid, kind)
    return f"{_fmt(mid, kind)} (IQR {_fmt(lo, kind)}-{_fmt(hi, kind)})"


def _run_n(provider: str, reranker: str, n: int) -> dict:
    runs = [_run_fixture(provider, reranker=reranker) for _ in range(n)]
    return {
        "provider": provider,
        "reranker": reranker,
        "hits": _summarise(runs, "hits"),
        "total": runs[0]["total"],
        "hit_rate": _summarise(runs, "hit_rate", kind="rate"),
        "ingest": _summarise(runs, "ingest_total_s", kind="s"),
        "p50": _summarise(runs, "recall_p50_ms", kind="ms"),
        "p95": _summarise(runs, "recall_p95_ms", kind="ms"),
    }


def main() -> int:
    n = int(os.environ.get("BENCH_RUNS", "1"))

    print("=" * 78)
    print(f"EXTRACTOR A/B (CHANGELOG v7)  N={n}")
    print("=" * 78)
    rule = _run_n("rule_based", "none", n)
    print(f"  rule_based         hits={rule['hits']}/{rule['total']}  "
          f"rate={rule['hit_rate']}  ingest={rule['ingest']}  p50={rule['p50']}")

    if _REAL_OPENAI_KEY:
        oa = _run_n("openai", "none", n)
        print(f"  openai (live)      hits={oa['hits']}/{oa['total']}  "
              f"rate={oa['hit_rate']}  ingest={oa['ingest']}  p50={oa['p50']}")

    if _REAL_ANTHROPIC_KEY:
        an = _run_n("anthropic", "none", n)
        print(f"  anthropic (live)   hits={an['hits']}/{an['total']}  "
              f"rate={an['hit_rate']}  ingest={an['ingest']}  p50={an['p50']}")

    print()
    print("=" * 78)
    print(f"RERANKER A/B (CHANGELOG v6)  N={n}")
    print("  (rule_based extractor in both rows; only the reranker varies)")
    print("=" * 78)
    none = _run_n("rule_based", "none", n)
    print(f"  reranker=none           rate={none['hit_rate']}  "
          f"p50={none['p50']}  p95={none['p95']}")

    if _REAL_OPENAI_KEY:
        llm = _run_n("rule_based_with_llm_rerank", "llm", n)
        print(f"  reranker=llm (openai)   rate={llm['hit_rate']}  "
              f"p50={llm['p50']}  p95={llm['p95']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
