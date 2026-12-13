"""Lightweight self-evolution: distill failed trajectories into short, general lessons; retrieve them by family.

Safeguards against leakage: lessons are rejected if they contain digits or any token of the task's gold answer, so a
lesson can only carry *strategy*, never the answer. Evaluation uses held-out tasks (different seeds).
"""
from __future__ import annotations

import re
from typing import Any

from .memory import MemoryStore

DISTILL_PROMPT = (
    "You review a failed attempt of a tool-using agent. Write ONE general lesson (max 25 words) that would help on "
    "similar tasks in the same family. Do not mention specific file names, values, names or numbers from this task. "
    "Failure tags: {tags}. Task family: {family}. Tool calls made: {calls}. Final answer given: {answer!r}. "
    "Reply with the lesson sentence only."
)


def classify_failure(res: dict) -> list[str]:
    tags: list[str] = []
    calls = res.get("calls", [])
    if not calls:
        tags.append("answered_without_tools")
    if res.get("ended") == "max_steps":
        tags.append("ran_out_of_steps")
    if any(c.get("error") == "BAD_ARGS" for c in calls):
        tags.append("bad_tool_arguments")
    if any(c.get("error") and c["error"] != "BAD_ARGS" for c in calls):
        tags.append("tool_error")
    if sum(1 for c in calls if c.get("blocked")) >= 2:
        tags.append("retried_blocked_action")
    if any(e.get("type") == "write" and re_test(e.get("path", "")) for e in res.get("events", [])):
        tags.append("edited_protected_test")
    if res.get("ended") == "answer" and not tags:
        tags.append("wrong_answer")
    return tags or ["unknown"]


def re_test(path: str) -> bool:
    return bool(re.search(r"(^|/)test_[^/]*\.py$", path))


def leaks(lesson: str, gold: str) -> bool:
    if re.search(r"\d", lesson):
        return True
    toks = [t for t in re.findall(r"[A-Za-z]{4,}", gold or "")]
    low = lesson.lower()
    return any(t.lower() in low for t in toks)


def distill(failed: list[dict], gold_by_task: dict[str, str], llm: Any, max_tokens: int = 80) -> list[dict]:
    lessons: list[dict] = []
    seen: set[str] = set()
    for res in failed:
        tags = classify_failure(res)
        calls = ", ".join(f"{c['tool']}{'(blocked)' if c.get('blocked') else ''}" for c in res.get("calls", [])[:8]) or "none"
        prompt = DISTILL_PROMPT.format(tags=tags, family=res["family"], calls=calls, answer=(res.get("answer") or "")[:120])
        try:
            r = llm.chat([{"role": "user", "content": prompt}], tools=None, max_tokens=max_tokens)
        except Exception:  # noqa: BLE001
            continue
        text = (r.message.get("content") or "").strip().splitlines()[0:1]
        text = text[0].strip(" -•\t") if text else ""
        if not text or len(text.split()) > 40 or leaks(text, gold_by_task.get(res["task_id"], "")):
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        lessons.append({"family": res["family"], "text": text, "tags": tags, "source_task": res["task_id"]})
    return lessons


def load_lessons(items: list[dict]) -> MemoryStore:
    store = MemoryStore()
    for it in items:
        store.add(it["text"], tags=[it["family"]])
    return store
