# -*- coding: utf-8 -*-
"""跨会话向量长期记忆（RAG）与自动记忆提炼"""
import json
import math
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional, Tuple

from .config import DEFAULT_DB_PATH, EMBEDDING_MODEL, MODEL, client
from .utils import extract_json_from_text, safe_extract_message, tokenize_text


class VectorMemoryStore:
    """跨会话向量长期记忆存储（双模 Embedding：稠密向量优先，离线自动降级稀疏向量）"""

    def __init__(self, db_path: Optional[Path] = None, model: str = MODEL):
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.model = model
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vector_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    vec_type TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_mem11_user ON vector_memories(user_id)")

    async def _embed(self, text: str) -> Tuple[str, Any]:
        if EMBEDDING_MODEL:
            try:
                res = await client.embeddings.create(model=EMBEDDING_MODEL, input=text)
                if hasattr(res, "data") and res.data:
                    return "dense", res.data[0].embedding
            except Exception:
                pass
        return "sparse", dict(Counter(tokenize_text(text)))

    @staticmethod
    def _cosine_similarity(vec_type_a: str, vec_a: Any, vec_type_b: str, vec_b: Any) -> float:
        if vec_type_a != vec_type_b:
            return 0.0
        if vec_type_a == "dense":
            dot = sum(a * b for a, b in zip(vec_a, vec_b))
            norm_a = math.sqrt(sum(a * a for a in vec_a))
            norm_b = math.sqrt(sum(b * b for b in vec_b))
            return dot / (norm_a * norm_b + 1e-9)

        common = set(vec_a.keys()) & set(vec_b.keys())
        dot = sum(vec_a[k] * vec_b[k] for k in common)
        norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
        norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
        return dot / (norm_a * norm_b + 1e-9)

    async def add_memory(self, user_id: str, content: str, category: str = "fact") -> bool:
        content_clean = content.strip()
        if not content_clean:
            return False

        vec_type, vec = await self._embed(content_clean)
        existing = self.list_memories(user_id)
        for item in existing:
            sim = self._cosine_similarity(vec_type, vec, item["vec_type"], item["vector"])
            if sim >= 0.92 or item["content"] == content_clean:
                return False

        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO vector_memories (user_id, category, content, vec_type, vector_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (user_id, category, content_clean, vec_type, json.dumps(vec), now),
            )
        return True

    async def search(self, user_id: str, query: str, top_k: int = 3, min_score: float = 0.08) -> List[dict]:
        items = self.list_memories(user_id)
        if not items:
            return []

        q_type, q_vec = await self._embed(query)
        scored = []
        for item in items:
            if q_type != item["vec_type"]:
                s_q = dict(Counter(tokenize_text(query)))
                s_d = dict(Counter(tokenize_text(item["content"])))
                score = self._cosine_similarity("sparse", s_q, "sparse", s_d)
            else:
                score = self._cosine_similarity(q_type, q_vec, item["vec_type"], item["vector"])
            if score >= min_score:
                scored.append({**item, "score": score})

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def list_memories(self, user_id: str) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, category, content, vec_type, vector_json, created_at
                FROM vector_memories WHERE user_id = ? ORDER BY id DESC
                """,
                (user_id,),
            ).fetchall()
        return [
            {
                "id": r[0],
                "category": r[1],
                "content": r[2],
                "vec_type": r[3],
                "vector": json.loads(r[4]),
                "created_at": r[5],
            }
            for r in rows
        ]


class MemoryExtractor:
    """对话结束后的长期记忆自动提炼器"""

    EXTRACT_PROMPT = """你是一个长期记忆提炼专家。请从【用户输入】和【助手回复】中，判断是否有值得跨会话长期保存的“用户个人特征、长期偏好或重要事实”。
不要保存一次性闲聊。严格返回纯 JSON：
{
  "should_save": true 或 false,
  "memories": [{"category": "preference 或 profile 或 fact", "content": "精炼的一句话事实描述"}]
}"""

    def __init__(self, model: str = MODEL):
        self.model = model

    async def extract(self, user_query: str, assistant_reply: str) -> List[dict]:
        if len(user_query.strip()) < 4:
            return []
        prompt = f"【用户输入】：{user_query}\n【助手回复】：{assistant_reply[:400]}"
        try:
            res = await client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.EXTRACT_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            msg, err = safe_extract_message(res)
            if not err and msg and msg.content:
                parsed = extract_json_from_text(msg.content)
                if parsed and parsed.get("should_save") and isinstance(parsed.get("memories"), list):
                    return parsed["memories"]
        except Exception:
            pass
        return []
