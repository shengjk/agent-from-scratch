# -*- coding: utf-8 -*-
"""状态快照与执行轨迹持久化层（SQLite / Redis 可插拔）"""
import json
import sqlite3
import uuid
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from .config import DEFAULT_DB_PATH
from .models import AgentState, TraceRecord


class BaseCheckpointStore(ABC):
    @abstractmethod
    def save(self, state: AgentState) -> str: ...

    @abstractmethod
    def load_latest(self, thread_id: str) -> Optional[AgentState]: ...

    @abstractmethod
    def list_threads(self) -> List[dict]: ...

    @abstractmethod
    def delete_thread(self, thread_id: str): ...

    @abstractmethod
    def save_trace(self, trace: TraceRecord): ...

    @abstractmethod
    def list_traces(self, limit: int = 10) -> List[dict]: ...


class SQLiteCheckpointStore(BaseCheckpointStore):
    """基于标准库 SQLite 的状态快照 + Trace 审计日志持久化存储"""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS checkpoints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    checkpoint_id TEXT NOT NULL,
                    thread_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ckpt11_thread ON checkpoints(thread_id, id DESC)")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS execution_traces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trace_id TEXT NOT NULL,
                    thread_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    duration_ms INTEGER NOT NULL,
                    steps INTEGER NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    tool_calls_count INTEGER NOT NULL,
                    critic_rejections INTEGER NOT NULL,
                    guardrail_triggered TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )

    def save(self, state: AgentState) -> str:
        ckpt_id = f"ckpt_{uuid.uuid4().hex[:10]}"
        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO checkpoints (checkpoint_id, thread_id, user_id, status, state_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (ckpt_id, state.thread_id, state.user_id, state.status, state.to_json(), now),
            )
        return ckpt_id

    def load_latest(self, thread_id: str) -> Optional[AgentState]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT state_json FROM checkpoints WHERE thread_id = ? ORDER BY id DESC LIMIT 1",
                (thread_id,),
            ).fetchone()
        return AgentState.from_json(row[0]) if row else None

    def list_threads(self) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.thread_id, c.user_id, c.status, c.checkpoint_id, c.created_at
                FROM checkpoints c
                INNER JOIN (
                    SELECT thread_id, MAX(id) AS max_id FROM checkpoints GROUP BY thread_id
                ) latest ON c.id = latest.max_id
                ORDER BY c.id DESC
                """
            ).fetchall()
        return [
            {"thread_id": r[0], "user_id": r[1], "status": r[2], "checkpoint_id": r[3], "updated_at": r[4]}
            for r in rows
        ]

    def delete_thread(self, thread_id: str):
        with self._connect() as conn:
            conn.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))

    def save_trace(self, trace: TraceRecord):
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO execution_traces (
                    trace_id, thread_id, user_id, status, duration_ms, steps,
                    prompt_tokens, completion_tokens, total_tokens,
                    tool_calls_count, critic_rejections, guardrail_triggered, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace.trace_id,
                    trace.thread_id,
                    trace.user_id,
                    trace.status,
                    trace.duration_ms,
                    trace.steps,
                    trace.prompt_tokens,
                    trace.completion_tokens,
                    trace.total_tokens,
                    trace.tool_calls_count,
                    trace.critic_rejections,
                    trace.guardrail_triggered,
                    trace.created_at,
                ),
            )

    def list_traces(self, limit: int = 10) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT trace_id, thread_id, status, duration_ms, steps, total_tokens,
                       tool_calls_count, critic_rejections, guardrail_triggered, created_at
                FROM execution_traces
                ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "trace_id": r[0],
                "thread_id": r[1],
                "status": r[2],
                "duration_ms": r[3],
                "steps": r[4],
                "total_tokens": r[5],
                "tool_calls_count": r[6],
                "critic_rejections": r[7],
                "guardrail_triggered": r[8],
                "created_at": r[9],
            }
            for r in rows
        ]


class RedisCheckpointStore(BaseCheckpointStore):
    """可选的 Redis 持久化适配器（需安装 redis 包）"""

    def __init__(self, redis_url: str = "redis://localhost:6379/0", prefix: str = "agent11:ckpt:"):
        try:
            import redis  # type: ignore
        except ImportError as e:
            raise ImportError("使用 RedisCheckpointStore 需要先安装 redis 包: pip install redis") from e
        self.client = redis.from_url(redis_url, decode_responses=True)
        self.prefix = prefix
        self.trace_key = f"{prefix}traces"

    def save(self, state: AgentState) -> str:
        ckpt_id = f"ckpt_{uuid.uuid4().hex[:10]}"
        payload = {
            "checkpoint_id": ckpt_id,
            "thread_id": state.thread_id,
            "user_id": state.user_id,
            "status": state.status,
            "state_json": state.to_json(),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        self.client.set(f"{self.prefix}{state.thread_id}", json.dumps(payload, ensure_ascii=False))
        return ckpt_id

    def load_latest(self, thread_id: str) -> Optional[AgentState]:
        raw = self.client.get(f"{self.prefix}{thread_id}")
        if not raw:
            return None
        return AgentState.from_json(json.loads(raw)["state_json"])

    def list_threads(self) -> List[dict]:
        keys = [k for k in self.client.keys(f"{self.prefix}*") if k != self.trace_key]
        results = []
        for k in keys:
            raw = self.client.get(k)
            if raw:
                p = json.loads(raw)
                results.append(
                    {
                        "thread_id": p["thread_id"],
                        "user_id": p["user_id"],
                        "status": p["status"],
                        "checkpoint_id": p["checkpoint_id"],
                        "updated_at": p["updated_at"],
                    }
                )
        return results

    def delete_thread(self, thread_id: str):
        self.client.delete(f"{self.prefix}{thread_id}")

    def save_trace(self, trace: TraceRecord):
        record = {
            "trace_id": trace.trace_id,
            "thread_id": trace.thread_id,
            "status": trace.status,
            "duration_ms": trace.duration_ms,
            "steps": trace.steps,
            "total_tokens": trace.total_tokens,
            "tool_calls_count": trace.tool_calls_count,
            "critic_rejections": trace.critic_rejections,
            "guardrail_triggered": trace.guardrail_triggered,
            "created_at": trace.created_at,
        }
        self.client.lpush(self.trace_key, json.dumps(record, ensure_ascii=False))
        self.client.ltrim(self.trace_key, 0, 199)

    def list_traces(self, limit: int = 10) -> List[dict]:
        items = self.client.lrange(self.trace_key, 0, limit - 1)
        return [json.loads(x) for x in items]
