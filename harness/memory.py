"""Layered memory: (1) short-term context compaction, (2) long-term JSONL store with BM25 retrieval."""
from __future__ import annotations

import json
import math
import re
import threading
import time
from collections import Counter
from pathlib import Path

_WORD = re.compile(r"[a-z0-9_]+")
_CJK = re.compile(r"[一-鿿]+")


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 3))


def tokenize(text: str) -> list[str]:
    low = text.lower()
    toks = _WORD.findall(low)
    for run in _CJK.findall(low):
        toks.extend(run[i:i + 2] for i in range(max(1, len(run) - 1)))
        if len(run) == 1:
            toks.append(run)
    return toks


class MemoryStore:
    """Append-only JSONL memory with BM25 ranking. Pure stdlib, deterministic."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else None
        self.items: list[dict] = []
        self._lock = threading.Lock()
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.items.append(json.loads(line))

    def add(self, text: str, tags: list[str] | None = None, session: str = "") -> int:
        with self._lock:
            item = {"id": len(self.items), "text": text.strip(), "tags": tags or [], "session": session, "ts": time.time()}
            self.items.append(item)
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
            return item["id"]

    def search(self, query: str, k: int = 3, tag: str | None = None) -> list[tuple[float, dict]]:
        with self._lock:
            docs = [it for it in self.items if tag is None or tag in it["tags"]]
        if not docs:
            return []
        toks = [tokenize(d["text"]) for d in docs]
        n = len(docs)
        avg = sum(len(t) for t in toks) / n or 1.0
        df: Counter = Counter()
        for t in toks:
            df.update(set(t))
        q = tokenize(query)
        scored = []
        for d, t in zip(docs, toks):
            tf = Counter(t)
            s = 0.0
            for w in q:
                if w not in tf:
                    continue
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[w] * 2.5 / (tf[w] + 1.5 * (0.25 + 0.75 * len(t) / avg))
            if s > 0:
                scored.append((s, d))
        scored.sort(key=lambda x: -x[0])
        return scored[:k]


class ContextManager:
    """Keep system + task + recent turns verbatim; shrink older tool outputs to short digests."""

    def __init__(self, budget_tokens: int = 6000, keep_last: int = 6, digest_chars: int = 160):
        self.budget = budget_tokens
        self.keep_last = keep_last
        self.digest_chars = digest_chars

    @staticmethod
    def size(messages: list[dict]) -> int:
        return sum(estimate_tokens(str(m.get("content") or "") + json.dumps(m.get("tool_calls") or "")) for m in messages)

    def compact(self, messages: list[dict]) -> tuple[list[dict], dict]:
        before = self.size(messages)
        if before <= self.budget or len(messages) <= self.keep_last + 2:
            return messages, {"compacted": False, "before": before, "after": before}
        head, mid, tail = messages[:2], messages[2:-self.keep_last], messages[-self.keep_last:]
        new_mid = []
        for m in mid:
            if m.get("role") == "tool" and len(str(m.get("content") or "")) > self.digest_chars:
                c = str(m["content"])
                new_mid.append({**m, "content": c[:self.digest_chars] + f" …[compacted {len(c)} chars]"})
            else:
                new_mid.append(m)
        out = head + new_mid + tail
        return out, {"compacted": True, "before": before, "after": self.size(out)}
