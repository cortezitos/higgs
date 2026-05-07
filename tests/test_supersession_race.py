"""Concurrent-write race tests for the extraction path.

Two distinct race windows existed in earlier revisions:

  * **Inner race** (find -> deactivate -> insert in three transactions):
    /recall could observe a window with neither old nor new fact.
  * **Outer race** (decide outside the txn, act inside):
    Two threads could both decide "insert" off stale reads, leaving two
    active rows for the same (user_id, key) with no supersedes pointer.

Both are now closed via `Store.upsert_memory_atomic` (see CHANGELOG v8).
This file enforces the closure with a single-shot test, a multi-iteration
loop variant (so a single lucky run can't mask a regression), and a
direct hammer on `Store.upsert_memory_atomic` from many threads.
"""
from __future__ import annotations

import asyncio
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.memory.embedder import HashingEmbedder
from src.memory.extractor import Extractor
from src.memory.llm import RuleBasedLLM
from src.memory.store import Store


# ---- helpers -----------------------------------------------------------


def _bootstrap(tmp_path: Path) -> tuple[Store, Extractor]:
    store = Store(str(tmp_path / "race.db"), embedding_dim=256)
    llm = RuleBasedLLM()
    embedder = HashingEmbedder(dim=256)
    return store, Extractor(store, llm, embedder)


def _race_supersession_round(extractor: Extractor, store: Store, user_id: str) -> tuple[int, int]:
    """One round: N threads each claim a different employer for `user_id`.
    Returns (active_count, inactive_count) for `employment.current`."""
    employers = ["Stripe", "Notion", "Anthropic", "OpenAI", "Higgsfield"]

    async def claim(employer: str) -> None:
        await extractor.extract_and_store(
            turn_id=f"t-{employer}",
            session_id=f"s-{employer}",
            user_id=user_id,
            messages=[{"role": "user", "content": f"I work at {employer}."}],
        )

    def worker(employer: str) -> None:
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(claim(employer))
        finally:
            loop.close()

    threads = [threading.Thread(target=worker, args=(e,)) for e in employers]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    rows = store.get_memories_for_user(user_id)
    employment = [r for r in rows if r.key == "employment.current"]
    active = [r for r in employment if r.active]
    inactive = [r for r in employment if not r.active]
    return len(active), len(inactive)


# ---- tests -------------------------------------------------------------


def test_concurrent_supersession_leaves_exactly_one_active(tmp_path):
    store, extractor = _bootstrap(tmp_path)
    active, inactive = _race_supersession_round(extractor, store, "raceuser")
    assert active == 1, (
        f"expected exactly one active employment, got active={active}, "
        f"inactive={inactive}"
    )
    store.close()


def test_concurrent_supersession_50_iterations_no_flakes(tmp_path):
    """The earlier review surfaced flakiness: 3 of 5 runs failed.
    Loop the race 50 times — every iteration must end with exactly one
    active row. If even one fails, the suite is red. This is the canary
    that proves the outer race is closed, not just the inner one."""
    store, extractor = _bootstrap(tmp_path)
    failures: list[tuple[int, int, int]] = []
    for i in range(50):
        user_id = f"loopuser-{i}"
        active, inactive = _race_supersession_round(extractor, store, user_id)
        if active != 1:
            failures.append((i, active, inactive))
    store.close()
    assert not failures, (
        f"race regression: {len(failures)}/50 iterations had != 1 active row. "
        f"first 5 failures (iter, active, inactive): {failures[:5]}"
    )


def test_supersession_atomicity_no_phantom_window(tmp_path):
    """Direct hammer on Store.upsert_memory_atomic. A reader thread polls
    for the active fact while a writer churns through replacements. The
    reader MUST always see a non-empty result after the seed insert."""
    store = Store(str(tmp_path / "atom.db"), embedding_dim=256)

    store.insert_memory(
        user_id="atomuser",
        session_id="s",
        type_="fact",
        key="employment.current",
        value="works at Stripe",
        confidence=0.9,
        source_session="s",
        source_turn="t0",
        supersedes=None,
        embedding=None,
    )

    stop_flag = threading.Event()
    misses: list[str] = []

    def reader() -> None:
        end = time.time() + 0.5
        while not stop_flag.is_set() and time.time() < end:
            found = store.find_active_memories_for_key("atomuser", "employment.current")
            if not found:
                misses.append("phantom-empty window observed")
                break

    def writer() -> None:
        try:
            for i, employer in enumerate(["Notion", "Linear", "Vercel", "Cloudflare"]):
                # `upsert_memory_atomic` does find→decide→act in one txn;
                # this writer goes through the supersede branch every iter
                # (different value, supersedable type).
                store.upsert_memory_atomic(
                    user_id="atomuser",
                    session_id="s",
                    type_="fact",
                    key="employment.current",
                    value=f"works at {employer}",
                    confidence=0.9,
                    source_session="s",
                    source_turn=f"t{i+1}",
                    embedding=None,
                    is_superseding_type=True,
                    is_correction_hint=False,
                )
        finally:
            stop_flag.set()

    rt = threading.Thread(target=reader)
    wt = threading.Thread(target=writer)
    rt.start()
    wt.start()
    wt.join()
    rt.join()

    assert not misses, f"supersession window observed: {misses}"
    found = store.find_active_memories_for_key("atomuser", "employment.current")
    assert len(found) == 1
    store.close()


def test_delete_while_ingesting_does_not_orphan_indices(tmp_path):
    """`DELETE /sessions/{id}` racing with `POST /turns` for the same
    session must end clean — no orphan FTS / vec rows pointing at memories
    that no longer exist in the main `memories` table.

    This is the eval's between-scenarios cleanup pattern: ingest, query,
    delete, repeat. If the delete races with a still-extracting turn we
    don't want a half-deleted state."""
    store, extractor = _bootstrap(tmp_path)
    user_id = "del-race-user"

    # Pre-seed a few turns the deleter will sweep.
    async def ingest_one(session_id: str, content: str) -> None:
        await extractor.extract_and_store(
            turn_id=f"t-{session_id}",
            session_id=session_id,
            user_id=user_id,
            messages=[{"role": "user", "content": content}],
        )

    def ingester(sessions: list[str]) -> None:
        loop = asyncio.new_event_loop()
        try:
            for s in sessions:
                loop.run_until_complete(
                    ingest_one(s, f"I work at Acme in session {s}.")
                )
        finally:
            loop.close()

    def deleter(sessions: list[str]) -> None:
        # Brief jitter so ingest is well underway when delete starts.
        time.sleep(0.02)
        for s in sessions:
            store.delete_session(s)

    sessions_a = [f"sa-{i}" for i in range(8)]
    sessions_b = [f"sb-{i}" for i in range(8)]

    threads = [
        threading.Thread(target=ingester, args=(sessions_a,)),
        threading.Thread(target=ingester, args=(sessions_b,)),
        threading.Thread(target=deleter, args=(sessions_a,)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Invariant: every memory_id in memories_fts must exist in memories.
    # Same for memories_vec. If the delete left orphans, this catches it.
    with store._lock:
        fts_ids = {
            r["memory_id"]
            for r in store._conn.execute(
                "SELECT memory_id FROM memories_fts"
            ).fetchall()
        }
        vec_ids = {
            r["id"]
            for r in store._conn.execute("SELECT id FROM memories_vec").fetchall()
        }
        live_ids = {
            r["id"] for r in store._conn.execute("SELECT id FROM memories").fetchall()
        }

    fts_orphans = fts_ids - live_ids
    vec_orphans = vec_ids - live_ids
    assert not fts_orphans, f"orphan rows in memories_fts: {fts_orphans}"
    assert not vec_orphans, f"orphan rows in memories_vec: {vec_orphans}"

    # Same check for messages tables.
    with store._lock:
        msg_fts_ids = {
            r["message_id"]
            for r in store._conn.execute(
                "SELECT message_id FROM messages_fts"
            ).fetchall()
        }
        msg_vec_ids = {
            r["id"]
            for r in store._conn.execute("SELECT id FROM messages_vec").fetchall()
        }
        msg_ids = {
            r["id"] for r in store._conn.execute("SELECT id FROM messages").fetchall()
        }
    assert not (msg_fts_ids - msg_ids), "orphan rows in messages_fts"
    assert not (msg_vec_ids - msg_ids), "orphan rows in messages_vec"

    store.close()


def test_concurrent_anonymous_sessions_dont_collide(tmp_path):
    """Anonymous (user_id=None) callers from different sessions race on
    the same key. They must NOT collide on the bucket (they're isolated
    by session_id) and each session must have its own active row."""
    store, extractor = _bootstrap(tmp_path)

    async def claim(session_id: str, employer: str) -> None:
        await extractor.extract_and_store(
            turn_id=f"t-{session_id}",
            session_id=session_id,
            user_id=None,
            messages=[{"role": "user", "content": f"I work at {employer}."}],
        )

    pairs = [
        ("anon-a", "Stripe"),
        ("anon-b", "Notion"),
        ("anon-c", "Anthropic"),
    ]

    def worker(s: str, e: str) -> None:
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(claim(s, e))
        finally:
            loop.close()

    threads = [threading.Thread(target=worker, args=p) for p in pairs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    for session, expected in pairs:
        rows = store.get_memories_for_user(None, session_id=session)
        active_employment = [r for r in rows if r.active and r.key == "employment.current"]
        assert len(active_employment) == 1, (
            f"session {session} expected one active row; got {len(active_employment)}"
        )
        assert expected in active_employment[0].value, (
            f"session {session} expected '{expected}' in value; got "
            f"'{active_employment[0].value}'"
        )

    store.close()
