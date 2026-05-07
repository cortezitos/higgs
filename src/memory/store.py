from __future__ import annotations

import json
import sqlite3
import struct
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import sqlite_vec


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _new_id() -> str:
    return uuid.uuid4().hex


def _serialize_vec(vec: list[float]) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec)


@dataclass
class Memory:
    id: str
    user_id: str | None
    session_id: str
    type: str
    key: str
    value: str
    confidence: float
    source_session: str
    source_turn: str
    created_at: str
    updated_at: str
    supersedes: str | None = None
    active: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TurnRecord:
    id: str
    session_id: str
    user_id: str | None
    timestamp: str
    metadata: dict[str, Any]
    raw: dict[str, Any]


# Schema split into discrete CREATE statements so we can run them one at a time
# (sqlite_vec virtual tables fail when batched with executescript on some builds).
SCHEMA_STATEMENTS: list[str] = [
    """
    CREATE TABLE IF NOT EXISTS turns (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        user_id TEXT,
        timestamp TEXT NOT NULL,
        metadata TEXT NOT NULL DEFAULT '{}',
        raw TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id)",
    "CREATE INDEX IF NOT EXISTS idx_turns_user ON turns(user_id)",
    """
    CREATE TABLE IF NOT EXISTS messages (
        id TEXT PRIMARY KEY,
        turn_id TEXT NOT NULL,
        session_id TEXT NOT NULL,
        user_id TEXT,
        role TEXT NOT NULL,
        name TEXT,
        content TEXT NOT NULL,
        position INTEGER NOT NULL,
        timestamp TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_messages_turn ON messages(turn_id)",
    "CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id)",
    "CREATE INDEX IF NOT EXISTS idx_messages_user ON messages(user_id)",
    """
    CREATE TABLE IF NOT EXISTS memories (
        id TEXT PRIMARY KEY,
        user_id TEXT,
        session_id TEXT NOT NULL,
        type TEXT NOT NULL,
        key TEXT NOT NULL,
        value TEXT NOT NULL,
        confidence REAL NOT NULL,
        source_session TEXT NOT NULL,
        source_turn TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        supersedes TEXT,
        active INTEGER NOT NULL DEFAULT 1,
        metadata TEXT NOT NULL DEFAULT '{}'
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_memories_user_active ON memories(user_id, active)",
    "CREATE INDEX IF NOT EXISTS idx_memories_user_key_active ON memories(user_id, key, active)",
    "CREATE INDEX IF NOT EXISTS idx_memories_session ON memories(session_id)",
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
        memory_id UNINDEXED,
        user_id UNINDEXED,
        content
    )
    """,
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
        message_id UNINDEXED,
        turn_id UNINDEXED,
        user_id UNINDEXED,
        session_id UNINDEXED,
        content
    )
    """,
]


def _vec_schema(dim: int) -> list[str]:
    return [
        f"""
        CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec USING vec0(
            id TEXT PRIMARY KEY,
            embedding FLOAT[{dim}]
        )
        """,
        f"""
        CREATE VIRTUAL TABLE IF NOT EXISTS messages_vec USING vec0(
            id TEXT PRIMARY KEY,
            embedding FLOAT[{dim}]
        )
        """,
    ]


class VecDimMismatchError(RuntimeError):
    """Raised when the persisted vec0 schema's dim differs from the requested
    embedding dim. The brief calls out persistence as a hard requirement;
    silently corrupting writes (the alternative) would be worse than refusing
    to boot."""


class Store:
    """SQLite-backed store with FTS5 (BM25) and sqlite-vec (vector) virtual tables.

    Single connection serialised by a re-entrant lock. SQLite is fast enough
    for the eval scale (a few sessions, single user). For higher concurrency
    we would shard or move to a server DB; the contract docs call that out.
    """

    def __init__(self, db_path: str, embedding_dim: int):
        self.db_path = db_path
        self.embedding_dim = embedding_dim
        self._lock = threading.RLock()

        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")

        # Load sqlite-vec extension
        self._conn.enable_load_extension(True)
        sqlite_vec.load(self._conn)
        self._conn.enable_load_extension(False)

        for stmt in SCHEMA_STATEMENTS:
            self._conn.execute(stmt)
        for stmt in _vec_schema(embedding_dim):
            self._conn.execute(stmt)

        self._verify_vec_dim(embedding_dim)

    def _verify_vec_dim(self, expected_dim: int) -> None:
        """Persistence foot-gun guard: vec0's `FLOAT[N]` is baked into the
        virtual-table schema at first creation. If a previous boot used a
        different dim, subsequent INSERTs into memories_vec/messages_vec
        will fail at runtime with cryptic errors. Fail fast here with a
        clear message so the operator can either change the env back or
        wipe the volume."""
        for tbl in ("memories_vec", "messages_vec"):
            row = self._conn.execute(
                "SELECT sql FROM sqlite_master WHERE name=?", (tbl,)
            ).fetchone()
            if row is None or row["sql"] is None:
                continue
            sql = row["sql"]
            import re as _re

            m = _re.search(r"FLOAT\s*\[\s*(\d+)\s*\]", sql, _re.I)
            if not m:
                continue
            persisted_dim = int(m.group(1))
            if persisted_dim != expected_dim:
                raise VecDimMismatchError(
                    f"{tbl}: persisted dim {persisted_dim} != requested dim "
                    f"{expected_dim}. The DB at {self.db_path} was created "
                    f"with a different EMBEDDING_PROVIDER/EMBEDDING_DIM. "
                    f"Either restore the original env or wipe the volume."
                )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                yield self._conn
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------------ turns

    def insert_turn(
        self,
        session_id: str,
        user_id: str | None,
        timestamp: str,
        metadata: dict[str, Any],
        raw: dict[str, Any],
        messages: list[dict[str, Any]],
        message_embeddings: list[list[float]] | None = None,
    ) -> str:
        turn_id = _new_id()
        now = _now_iso()
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO turns(id, session_id, user_id, timestamp, metadata, raw, created_at)"
                " VALUES(?, ?, ?, ?, ?, ?, ?)",
                (
                    turn_id,
                    session_id,
                    user_id,
                    timestamp,
                    json.dumps(metadata or {}),
                    json.dumps(raw),
                    now,
                ),
            )
            for idx, msg in enumerate(messages):
                msg_id = _new_id()
                conn.execute(
                    "INSERT INTO messages(id, turn_id, session_id, user_id, role, name, content,"
                    " position, timestamp) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        msg_id,
                        turn_id,
                        session_id,
                        user_id,
                        msg["role"],
                        msg.get("name"),
                        msg["content"],
                        idx,
                        timestamp,
                    ),
                )
                conn.execute(
                    "INSERT INTO messages_fts(message_id, turn_id, user_id, session_id, content)"
                    " VALUES(?, ?, ?, ?, ?)",
                    (msg_id, turn_id, user_id or "", session_id, msg["content"]),
                )
                if message_embeddings is not None:
                    emb = message_embeddings[idx]
                    conn.execute(
                        "INSERT INTO messages_vec(id, embedding) VALUES(?, ?)",
                        (msg_id, _serialize_vec(emb)),
                    )
        return turn_id

    def get_turn(self, turn_id: str) -> TurnRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, session_id, user_id, timestamp, metadata, raw FROM turns WHERE id=?",
                (turn_id,),
            ).fetchone()
        if row is None:
            return None
        return TurnRecord(
            id=row["id"],
            session_id=row["session_id"],
            user_id=row["user_id"],
            timestamp=row["timestamp"],
            metadata=json.loads(row["metadata"]),
            raw=json.loads(row["raw"]),
        )

    # --------------------------------------------------------------- memories

    def find_active_memories_for_key(
        self,
        user_id: str | None,
        key: str,
        session_id: str | None = None,
    ) -> list[Memory]:
        """Find active memories for (user_id, key).

        When user_id is None we additionally filter by session_id (when
        provided) so anonymous callers don't share a global "no-user" bucket.
        See README §5.
        """
        with self._lock:
            if user_id is not None:
                rows = self._conn.execute(
                    "SELECT * FROM memories WHERE active=1 AND key=? AND user_id=?"
                    " ORDER BY updated_at DESC",
                    (key, user_id),
                ).fetchall()
            elif session_id is not None:
                rows = self._conn.execute(
                    "SELECT * FROM memories WHERE active=1 AND key=? AND user_id IS NULL"
                    " AND session_id=? ORDER BY updated_at DESC",
                    (key, session_id),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM memories WHERE active=1 AND key=? AND user_id IS NULL"
                    " ORDER BY updated_at DESC",
                    (key,),
                ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def _insert_memory_in_conn(
        self,
        conn: sqlite3.Connection,
        *,
        user_id: str | None,
        session_id: str,
        type_: str,
        key: str,
        value: str,
        confidence: float,
        source_session: str,
        source_turn: str,
        supersedes: str | None,
        embedding: list[float] | None,
        metadata: dict[str, Any] | None,
    ) -> Memory:
        """Internal: insert a memory using the *given* connection so callers
        can group it inside a larger atomic block. The public `insert_memory`
        wraps this in its own transaction; `upsert_memory_atomic` wraps the
        full find/decide/act sequence."""
        memory_id = _new_id()
        now = _now_iso()
        meta_json = json.dumps(metadata or {})
        conn.execute(
            "INSERT INTO memories(id, user_id, session_id, type, key, value, confidence,"
            " source_session, source_turn, created_at, updated_at, supersedes, active, metadata)"
            " VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)",
            (
                memory_id,
                user_id,
                session_id,
                type_,
                key,
                value,
                confidence,
                source_session,
                source_turn,
                now,
                now,
                supersedes,
                meta_json,
            ),
        )
        conn.execute(
            "INSERT INTO memories_fts(memory_id, user_id, content) VALUES(?, ?, ?)",
            (memory_id, user_id or "", f"{key}: {value}"),
        )
        if embedding is not None:
            conn.execute(
                "INSERT INTO memories_vec(id, embedding) VALUES(?, ?)",
                (memory_id, _serialize_vec(embedding)),
            )
        return Memory(
            id=memory_id,
            user_id=user_id,
            session_id=session_id,
            type=type_,
            key=key,
            value=value,
            confidence=confidence,
            source_session=source_session,
            source_turn=source_turn,
            created_at=now,
            updated_at=now,
            supersedes=supersedes,
            active=True,
            metadata=metadata or {},
        )

    def insert_memory(
        self,
        *,
        user_id: str | None,
        session_id: str,
        type_: str,
        key: str,
        value: str,
        confidence: float,
        source_session: str,
        source_turn: str,
        supersedes: str | None,
        embedding: list[float] | None,
        metadata: dict[str, Any] | None = None,
    ) -> Memory:
        with self.transaction() as conn:
            return self._insert_memory_in_conn(
                conn,
                user_id=user_id,
                session_id=session_id,
                type_=type_,
                key=key,
                value=value,
                confidence=confidence,
                source_session=source_session,
                source_turn=source_turn,
                supersedes=supersedes,
                embedding=embedding,
                metadata=metadata,
            )

    def _deactivate_memory_in_conn(
        self, conn: sqlite3.Connection, memory_id: str
    ) -> None:
        now = _now_iso()
        conn.execute(
            "UPDATE memories SET active=0, updated_at=? WHERE id=?",
            (now, memory_id),
        )
        conn.execute("DELETE FROM memories_fts WHERE memory_id=?", (memory_id,))
        conn.execute("DELETE FROM memories_vec WHERE id=?", (memory_id,))

    def deactivate_memory(self, memory_id: str) -> None:
        with self.transaction() as conn:
            self._deactivate_memory_in_conn(conn, memory_id)

    def upsert_memory_atomic(
        self,
        *,
        user_id: str | None,
        session_id: str,
        type_: str,
        key: str,
        value: str,
        confidence: float,
        source_session: str,
        source_turn: str,
        embedding: list[float] | None,
        is_superseding_type: bool,
        is_correction_hint: bool,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[Memory | None, str | None, str]:
        """Atomic find -> decide -> act for one candidate memory.

        Closes BOTH the inner (find/deactivate/insert) and outer
        (decide/act) race windows: every step runs inside a single SQLite
        transaction guarded by the connection lock, so two concurrent
        callers writing the same (user_id, key) pair always serialise into
        a deterministic outcome (one inserts, the other reinforces or
        supersedes the row the first wrote).

        Returns ``(new_memory_or_None, superseded_id_or_None, decision)``
        where ``decision`` is one of:

          * ``"insert"``     — no existing active row; new row created
          * ``"reinforce"``  — existing row had the same value; confidence
                               bumped, no new row written
          * ``"supersede"``  — different value, supersedable type or
                               correction signal; old row deactivated and
                               new row inserted with `supersedes` pointer
          * ``"insert_arc"`` — different value, non-supersedable type
                               (opinion / event); both rows now active so
                               the recall layer can render an arc
        """
        with self.transaction() as conn:
            if user_id is not None:
                row = conn.execute(
                    "SELECT id, value, confidence FROM memories WHERE active=1 AND key=? "
                    "AND user_id=? ORDER BY updated_at DESC LIMIT 1",
                    (key, user_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT id, value, confidence FROM memories WHERE active=1 AND key=? "
                    "AND user_id IS NULL AND session_id=? "
                    "ORDER BY updated_at DESC LIMIT 1",
                    (key, session_id),
                ).fetchone()

            if row is None:
                mem = self._insert_memory_in_conn(
                    conn,
                    user_id=user_id,
                    session_id=session_id,
                    type_=type_,
                    key=key,
                    value=value,
                    confidence=confidence,
                    source_session=source_session,
                    source_turn=source_turn,
                    supersedes=None,
                    embedding=embedding,
                    metadata=metadata,
                )
                return (mem, None, "insert")

            existing_id = row["id"]
            existing_value = row["value"]
            existing_confidence = row["confidence"]

            if existing_value.strip().lower() == value.strip().lower():
                new_conf = min(1.0, max(existing_confidence, confidence) + 0.02)
                now = _now_iso()
                conn.execute(
                    "UPDATE memories SET confidence=?, updated_at=? WHERE id=?",
                    (new_conf, now, existing_id),
                )
                return (None, None, "reinforce")

            if is_superseding_type or is_correction_hint:
                self._deactivate_memory_in_conn(conn, existing_id)
                mem = self._insert_memory_in_conn(
                    conn,
                    user_id=user_id,
                    session_id=session_id,
                    type_=type_,
                    key=key,
                    value=value,
                    confidence=confidence,
                    source_session=source_session,
                    source_turn=source_turn,
                    supersedes=existing_id,
                    embedding=embedding,
                    metadata=metadata,
                )
                return (mem, existing_id, "supersede")

            # Different value, non-supersedable type — opinions and events
            # accumulate so the recall layer can show the arc.
            mem = self._insert_memory_in_conn(
                conn,
                user_id=user_id,
                session_id=session_id,
                type_=type_,
                key=key,
                value=value,
                confidence=confidence,
                source_session=source_session,
                source_turn=source_turn,
                supersedes=None,
                embedding=embedding,
                metadata=metadata,
            )
            return (mem, None, "insert_arc")

    # `supersede_atomic` was removed in v8 — it only closed the inner race
    # (find/deactivate/insert in one txn) but left the *outer* race open
    # (decide-vs-act split in the Extractor). `upsert_memory_atomic` above
    # subsumes both. Callers should use it.

    def touch_memory(self, memory_id: str, new_confidence: float) -> None:
        now = _now_iso()
        with self.transaction() as conn:
            conn.execute(
                "UPDATE memories SET confidence=?, updated_at=? WHERE id=?",
                (new_confidence, now, memory_id),
            )

    def get_memories_for_user(
        self, user_id: str | None, session_id: str | None = None
    ) -> list[Memory]:
        """List all memories for (user_id [, session_id when anonymous])."""
        with self._lock:
            if user_id is not None:
                rows = self._conn.execute(
                    "SELECT * FROM memories WHERE user_id=? ORDER BY created_at",
                    (user_id,),
                ).fetchall()
            elif session_id is not None:
                rows = self._conn.execute(
                    "SELECT * FROM memories WHERE user_id IS NULL AND session_id=? "
                    "ORDER BY created_at",
                    (session_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM memories WHERE user_id IS NULL ORDER BY created_at",
                ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def get_memory(self, memory_id: str) -> Memory | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memories WHERE id=?", (memory_id,)
            ).fetchone()
        return self._row_to_memory(row) if row else None

    # ----------------------------------------------------------------- search

    def fts_search_memories(
        self,
        query: str,
        user_id: str | None,
        limit: int = 30,
        session_id: str | None = None,
    ) -> list[tuple[str, float]]:
        """Return [(memory_id, bm25_score)] for (user_id, key) bucket.

        When user_id is None we additionally scope by session_id to isolate
        anonymous callers — see README §5. We then post-join with `memories`
        to filter active and match the requested bucket precisely (FTS5
        UNINDEXED columns can't reliably express IS NULL).
        """
        if not query.strip():
            return []
        match_expr = self._fts_query(query)
        if not match_expr:
            return []
        with self._lock:
            try:
                rows = self._conn.execute(
                    "SELECT memory_id, bm25(memories_fts) AS score FROM memories_fts"
                    " WHERE memories_fts MATCH ?"
                    " ORDER BY score LIMIT ?",
                    (match_expr, max(limit * 4, limit)),
                ).fetchall()
            except sqlite3.OperationalError:
                return []
        if not rows:
            return []
        ids = [r["memory_id"] for r in rows]
        placeholders = ",".join(["?"] * len(ids))
        with self._lock:
            owners = self._conn.execute(
                f"SELECT id, user_id, session_id, active FROM memories WHERE id IN ({placeholders})",
                ids,
            ).fetchall()
        info = {r["id"]: (r["user_id"], r["session_id"], r["active"]) for r in owners}
        out: list[tuple[str, float]] = []
        for r in rows:
            mid = r["memory_id"]
            o = info.get(mid)
            if o is None:
                continue
            row_user, row_session, active = o
            if active != 1:
                continue
            if user_id is not None:
                if row_user != user_id:
                    continue
            else:  # anonymous bucket
                if row_user is not None:
                    continue
                if session_id is not None and row_session != session_id:
                    continue
            out.append((mid, -r["score"]))
            if len(out) >= limit:
                break
        return out

    def fts_search_messages(
        self,
        query: str,
        user_id: str | None,
        session_id: str | None,
        limit: int = 10,
    ) -> list[tuple[str, str, float, str, str]]:
        """Return [(message_id, turn_id, score, content, session_id)]."""
        match_expr = self._fts_query(query)
        if not match_expr:
            return []
        sql = (
            "SELECT mfts.message_id, mfts.turn_id, mfts.session_id,"
            " bm25(messages_fts) AS score, m.content, m.timestamp"
            " FROM messages_fts mfts"
            " JOIN messages m ON m.id = mfts.message_id"
            " WHERE messages_fts MATCH ?"
        )
        params: list[Any] = [match_expr]
        if user_id is not None:
            sql += " AND mfts.user_id=?"
            params.append(user_id)
        if session_id is not None:
            sql += " AND mfts.session_id=?"
            params.append(session_id)
        sql += " ORDER BY score LIMIT ?"
        params.append(limit)
        with self._lock:
            try:
                rows = self._conn.execute(sql, params).fetchall()
            except sqlite3.OperationalError:
                return []
        return [
            (r["message_id"], r["turn_id"], -r["score"], r["content"], r["session_id"])
            for r in rows
        ]

    def vec_search_memories(
        self,
        embedding: list[float],
        user_id: str | None,
        limit: int = 30,
        session_id: str | None = None,
    ) -> list[tuple[str, float]]:
        """Vector KNN over memories_vec, returning [(memory_id, similarity)].

        sqlite-vec returns L2 distance for FLOAT vectors; we treat smaller
        distance as higher rank, then filter by (user_id, session_id) bucket
        post-knn because vec0 doesn't expose secondary filters cleanly.
        """
        with self._lock:
            try:
                rows = self._conn.execute(
                    "SELECT id, distance FROM memories_vec WHERE embedding MATCH ? "
                    "AND k = ? ORDER BY distance",
                    (_serialize_vec(embedding), max(limit * 4, limit)),
                ).fetchall()
            except sqlite3.OperationalError:
                return []
        if not rows:
            return []
        ids = [r["id"] for r in rows]
        placeholders = ",".join(["?"] * len(ids))
        with self._lock:
            user_rows = self._conn.execute(
                f"SELECT id, user_id, session_id, active FROM memories WHERE id IN ({placeholders})",
                ids,
            ).fetchall()
        info = {
            r["id"]: (r["user_id"], r["session_id"], r["active"]) for r in user_rows
        }
        results: list[tuple[str, float]] = []
        for r in rows:
            mid = r["id"]
            o = info.get(mid)
            if o is None:
                continue
            row_user, row_session, active = o
            if active != 1:
                continue
            if user_id is not None:
                if row_user != user_id:
                    continue
            else:
                if row_user is not None:
                    continue
                if session_id is not None and row_session != session_id:
                    continue
            distance = float(r["distance"])
            similarity = 1.0 / (1.0 + distance)
            results.append((mid, similarity))
            if len(results) >= limit:
                break
        return results

    def vec_search_messages(
        self,
        embedding: list[float],
        user_id: str | None,
        session_id: str | None,
        limit: int = 10,
    ) -> list[tuple[str, str, float, str, str]]:
        """Returns [(message_id, turn_id, sim, content, session_id)]."""
        with self._lock:
            try:
                rows = self._conn.execute(
                    "SELECT id, distance FROM messages_vec WHERE embedding MATCH ? "
                    "AND k = ? ORDER BY distance",
                    (_serialize_vec(embedding), max(limit * 4, limit)),
                ).fetchall()
            except sqlite3.OperationalError:
                return []
        if not rows:
            return []
        ids = [r["id"] for r in rows]
        placeholders = ",".join(["?"] * len(ids))
        with self._lock:
            mrows = self._conn.execute(
                f"SELECT id, turn_id, session_id, user_id, content, timestamp FROM messages"
                f" WHERE id IN ({placeholders})",
                ids,
            ).fetchall()
        info: dict[str, sqlite3.Row] = {r["id"]: r for r in mrows}
        out: list[tuple[str, str, float, str, str]] = []
        for r in rows:
            mid = r["id"]
            m = info.get(mid)
            if m is None:
                continue
            if user_id is not None and m["user_id"] != user_id:
                continue
            if session_id is not None and m["session_id"] != session_id:
                continue
            sim = 1.0 / (1.0 + float(r["distance"]))
            out.append((mid, m["turn_id"], sim, m["content"], m["session_id"]))
            if len(out) >= limit:
                break
        return out

    def get_recent_messages(
        self,
        session_id: str,
        limit: int = 6,
    ) -> list[tuple[str, str, str, str]]:
        """Return the last `limit` messages of a session in chronological order.

        Sort by timestamp DESC (turn ordering) then position DESC (within-turn
        ordering), then reverse to get oldest-first within the limit window.
        Session-scoped so this is safe to call without `user_id` — the session
        already implies one user.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, turn_id, role, content FROM messages"
                " WHERE session_id=?"
                " ORDER BY timestamp DESC, position DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        return [(r["id"], r["turn_id"], r["role"], r["content"]) for r in reversed(rows)]

    def get_memories_by_ids(self, ids: list[str]) -> dict[str, Memory]:
        """Batch fetch memories by id. Replaces N individual `get_memory`
        calls in the recall hot path (was ~60 round-trips per /recall)."""
        if not ids:
            return {}
        placeholders = ",".join(["?"] * len(ids))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM memories WHERE id IN ({placeholders})", ids
            ).fetchall()
        return {r["id"]: self._row_to_memory(r) for r in rows}

    # ----------------------------------------------------------- diagnostics

    def healthcheck(self) -> None:
        """Liveness probe: pings the DB and the loaded vec extension.
        Raises on failure; routes.py turns the exception into a 503.
        Encapsulates lock + connection so /health doesn't need to reach
        into private state."""
        with self._lock:
            self._conn.execute("SELECT 1").fetchone()
            self._conn.execute("SELECT vec_version()").fetchone()

    def counts(self) -> dict[str, int]:
        """Lightweight admin-stats: turn / memory / active-memory counts."""
        with self._lock:
            turns = self._conn.execute(
                "SELECT COUNT(*) AS c FROM turns"
            ).fetchone()["c"]
            memories = self._conn.execute(
                "SELECT COUNT(*) AS c FROM memories"
            ).fetchone()["c"]
            active = self._conn.execute(
                "SELECT COUNT(*) AS c FROM memories WHERE active=1"
            ).fetchone()["c"]
        return {"turns": turns, "memories": memories, "active_memories": active}

    # --------------------------------------------------------------- deletes

    def delete_session(self, session_id: str) -> None:
        with self.transaction() as conn:
            mem_ids = [
                r["id"]
                for r in conn.execute(
                    "SELECT id FROM memories WHERE session_id=?", (session_id,)
                ).fetchall()
            ]
            msg_ids = [
                r["id"]
                for r in conn.execute(
                    "SELECT id FROM messages WHERE session_id=?", (session_id,)
                ).fetchall()
            ]
            conn.execute("DELETE FROM memories WHERE session_id=?", (session_id,))
            conn.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
            conn.execute("DELETE FROM turns WHERE session_id=?", (session_id,))
            for mid in mem_ids:
                conn.execute("DELETE FROM memories_fts WHERE memory_id=?", (mid,))
                conn.execute("DELETE FROM memories_vec WHERE id=?", (mid,))
            for mid in msg_ids:
                conn.execute("DELETE FROM messages_fts WHERE message_id=?", (mid,))
                conn.execute("DELETE FROM messages_vec WHERE id=?", (mid,))

    def delete_user(self, user_id: str) -> None:
        with self.transaction() as conn:
            mem_ids = [
                r["id"]
                for r in conn.execute(
                    "SELECT id FROM memories WHERE user_id=?", (user_id,)
                ).fetchall()
            ]
            msg_ids = [
                r["id"]
                for r in conn.execute(
                    "SELECT id FROM messages WHERE user_id=?", (user_id,)
                ).fetchall()
            ]
            conn.execute("DELETE FROM memories WHERE user_id=?", (user_id,))
            conn.execute("DELETE FROM messages WHERE user_id=?", (user_id,))
            conn.execute("DELETE FROM turns WHERE user_id=?", (user_id,))
            for mid in mem_ids:
                conn.execute("DELETE FROM memories_fts WHERE memory_id=?", (mid,))
                conn.execute("DELETE FROM memories_vec WHERE id=?", (mid,))
            for mid in msg_ids:
                conn.execute("DELETE FROM messages_fts WHERE message_id=?", (mid,))
                conn.execute("DELETE FROM messages_vec WHERE id=?", (mid,))

    # --------------------------------------------------------------- helpers

    @staticmethod
    def _fts_query(query: str) -> str:
        """Sanitize a free-text query into an FTS5 MATCH expression.

        Strategy: split on word chars, dedupe, cap to avoid pathological queries,
        and OR them together with `*` prefix-matching. Quoting each token defends
        against FTS5 syntax injection.
        """
        import re

        tokens = re.findall(r"[\w']+", query.lower())
        if not tokens:
            return ""
        seen: set[str] = set()
        clean: list[str] = []
        for t in tokens:
            if len(t) < 2:
                continue
            if t in seen:
                continue
            seen.add(t)
            clean.append(t)
            if len(clean) >= 16:
                break
        if not clean:
            return ""
        return " OR ".join(f"\"{t}\"*" for t in clean)

    @staticmethod
    def _row_to_memory(row: sqlite3.Row) -> Memory:
        return Memory(
            id=row["id"],
            user_id=row["user_id"],
            session_id=row["session_id"],
            type=row["type"],
            key=row["key"],
            value=row["value"],
            confidence=row["confidence"],
            source_session=row["source_session"],
            source_turn=row["source_turn"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            supersedes=row["supersedes"],
            active=bool(row["active"]),
            metadata=json.loads(row["metadata"]) if row["metadata"] else {},
        )
