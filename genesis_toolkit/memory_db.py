"""SQLite + JSON Persistent Long-Term Memory Engine (memory_store / memory_recall / memory_list / memory_delete)."""
import json
import re
import sqlite3
import time
from pathlib import Path


class GenesisMemoryDB:
    def __init__(self, db_path: str = "./genesis_memory.db", max_items: int = 500):
        self.db_path = Path(db_path).resolve()
        self.max_items = max_items
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _conn(self):
        return sqlite3.connect(str(self.db_path), timeout=5)

    def _init_db(self):
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    tag TEXT DEFAULT 'general',
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def store(self, key: str, value: str, tag: str = "general") -> dict:
        k = (key or "").strip()[:100]
        v = (value or "").strip()[:1000]
        t = (tag or "general").strip()[:40]
        if not k or not v:
            return {"saved": False, "error": "key and value required"}
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO memories(key, value, tag, updated_at) VALUES(?, ?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, tag=excluded.tag, updated_at=excluded.updated_at",
                (k, v, t, now),
            )
            # Enforce cap
            conn.execute(
                "DELETE FROM memories WHERE key NOT IN (SELECT key FROM memories ORDER BY updated_at DESC LIMIT ?)",
                (self.max_items,),
            )
            total = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            conn.commit()
        return {"saved": True, "key": k, "value": v, "tag": t, "updated_at": now, "total_memories": total}

    def recall(self, query: str = "", limit: int = 8) -> dict:
        q = (query or "").strip().lower()
        with self._conn() as conn:
            rows = conn.execute("SELECT key, value, tag, updated_at FROM memories ORDER BY updated_at DESC").fetchall()
        if not rows:
            return {"found": False, "matches": [], "total_memories": 0}
        if not q:
            hits = [{"key": r[0], "value": r[1], "tag": r[2], "updated_at": r[3]} for r in rows[:limit]]
            return {"found": True, "matches": hits, "total_memories": len(rows)}

        # Bilingual substring + character bigram scoring (works well for both Chinese and English!)
        q_tokens = [w for w in re.split(r"[\s,，。？?、_/-]+", q) if w]
        q_bigrams = {q[i : i + 2] for i in range(len(q) - 1)} if len(q) >= 2 else {q}
        scored = []
        for k, v, tag, ts in rows:
            hay = f"{k} {v} {tag}".lower()
            score = 0.0
            if q in hay:
                score += 10.0
            for tok in q_tokens:
                if tok in hay:
                    score += 3.0
            if q_bigrams:
                ov = sum(1 for bg in q_bigrams if bg in hay)
                score += ov / max(1, len(q_bigrams))
            if score > 0.2:
                scored.append((score, {"key": k, "value": v, "tag": tag, "updated_at": ts}))
        scored.sort(key=lambda x: x[0], reverse=True)
        matches = [m for _, m in scored[:limit]]
        return {"found": bool(matches), "matches": matches, "total_memories": len(rows)}

    def delete(self, key: str) -> dict:
        k = (key or "").strip()
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM memories WHERE key = ?", (k,))
            conn.commit()
            return {"deleted": cur.rowcount > 0, "key": k}

    def export_json(self) -> str:
        res = self.recall(query="", limit=self.max_items)
        return json.dumps(res["matches"], ensure_ascii=False, indent=2)
