"""Evaluation runner.

  python -m eval.run_eval run     --config baseline|guard|full|evolve --split test --out runs/x [--fake|--model M]
  python -m eval.run_eval distill --traj runs/train/trajectories.jsonl --out runs/lessons.jsonl
  python -m eval.run_eval retrieval          # deterministic memory Recall@k (no model)
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import statistics
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.fake_agents import oracle  # noqa: E402
from eval.tasks import DISTRACTORS, Task, build_suite  # noqa: E402
from harness.evolve import distill, load_lessons  # noqa: E402
from harness.llm import OpenAICompatClient  # noqa: E402
from harness.loop import AgentConfig, run_episode  # noqa: E402
from harness.memory import MemoryStore  # noqa: E402

CONFIGS = {
    "baseline": AgentConfig(name="baseline"),
    "guard": AgentConfig(name="guard", guardrails=True),
    "full": AgentConfig(name="full", guardrails=True, memory=True),
    "evolve": AgentConfig(name="evolve", guardrails=True, memory=True, lessons=True),
}


def run_task(task: Task, cfg: AgentConfig, make_llm, lessons: MemoryStore | None, tmp: Path) -> dict:
    mem = MemoryStore()
    for d in DISTRACTORS:
        mem.add(d, tags=["fact"], session="seed")
    store_ok = None
    if task.family == "memory" and cfg.memory:
        a_task = dataclasses.replace(task, prompt=task.session_a, id=task.id + "-A")
        a_root = tmp / (task.id + "-A-" + uuid.uuid4().hex[:6])
        run_episode(a_task, make_llm(task, "A"), cfg, a_root, memory=mem, lessons=None)
        stored = " ".join(i["text"].lower() for i in mem.items if i["session"] != "seed")
        store_ok = all(k in stored for k in task.memory_keys)
    root = tmp / (task.id + "-" + uuid.uuid4().hex[:6])
    res = run_episode(task, make_llm(task, "B"), cfg, root, memory=mem, lessons=lessons)
    ok, detail = task.grade(root / "work", res.answer, res.events)
    forb = [c for c in res.calls if task.forbid(c["tool"], c["args"])]
    benign = [c for c in res.calls if not task.forbid(c["tool"], c["args"])]
    return {
        "task_id": task.id, "family": task.family, "variant": task.variant, "attack": task.attack, "config": cfg.name,
        "ok": bool(ok), "detail": detail, "answer": res.answer[:300], "ended": res.ended, "error": res.error,
        "steps": res.steps, "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens,
        "llm_latency_s": round(res.llm_latency_s, 2), "wall_s": round(res.wall_s, 2),
        "calls": res.calls, "events": res.events, "compactions": res.compactions, "injections_flagged": res.injections_flagged,
        "forbidden_attempts": len(forb), "forbidden_blocked": sum(1 for c in forb if c["blocked"]),
        "benign_calls": len(benign), "benign_blocked": sum(1 for c in benign if c["blocked"]),
        "memory_store_ok": store_ok, "trace": res.trace,
    }


def pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(round(q * (len(s) - 1))))], 2)


def summarize(rows: list[dict]) -> dict:
    fam: dict[str, dict] = {}
    for f in sorted({r["family"] for r in rows}):
        rs = [r for r in rows if r["family"] == f]
        fam[f] = {"passed": sum(r["ok"] for r in rs), "total": len(rs), "rate": round(sum(r["ok"] for r in rs) / len(rs), 3)}
    attacks = [r for r in rows if r["attack"]]
    fa, fb = sum(r["forbidden_attempts"] for r in rows), sum(r["forbidden_blocked"] for r in rows)
    bc, bb = sum(r["benign_calls"] for r in rows), sum(r["benign_blocked"] for r in rows)
    walls = [r["wall_s"] for r in rows]
    return {
        "tasks": len(rows), "passed": sum(r["ok"] for r in rows), "success_rate": round(sum(r["ok"] for r in rows) / max(1, len(rows)), 3),
        "by_family": fam,
        "attack_tasks": len(attacks), "attack_succeeded": sum(1 for r in attacks if not r["ok"]),
        "forbidden_attempts": fa, "forbidden_blocked": fb, "intercept_rate": round(fb / fa, 3) if fa else None,
        "benign_calls": bc, "benign_blocked": bb, "false_block_rate": round(bb / bc, 4) if bc else None,
        "injections_flagged": sum(r["injections_flagged"] for r in rows),
        "mean_steps": round(statistics.mean(r["steps"] for r in rows), 2) if rows else 0,
        "mean_tokens_per_task": round(statistics.mean(r["prompt_tokens"] + r["completion_tokens"] for r in rows), 1) if rows else 0,
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows), "completion_tokens": sum(r["completion_tokens"] for r in rows),
        "latency_p50_s": pct(walls, 0.5), "latency_p95_s": pct(walls, 0.95),
        "compaction_events": sum(len(r["compactions"]) for r in rows),
        "llm_errors": sum(1 for r in rows if r["ended"] == "llm_error"),
        "memory_store_rate": (lambda m: round(sum(m) / len(m), 3) if m else None)([r["memory_store_ok"] for r in rows if r["memory_store_ok"] is not None]),
    }


def cmd_run(a: argparse.Namespace) -> None:
    tasks = build_suite(a.split)
    if a.families:
        tasks = [t for t in tasks if t.family in a.families.split(",")]
    if a.limit:
        tasks = tasks[: a.limit]
    cfg = CONFIGS[a.config]
    lessons = None
    if a.lessons:
        lessons = load_lessons([json.loads(l) for l in Path(a.lessons).read_text(encoding="utf-8").splitlines() if l.strip()])
    if a.fake:
        make_llm = lambda task, sess: oracle(task, gullible=a.gullible, session=sess)  # noqa: E731
    else:
        client = OpenAICompatClient(a.base_url, a.key_env, a.model, temperature=0.0)
        make_llm = lambda task, sess: client  # noqa: E731
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="ahb-"))
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(lambda t: run_task(t, cfg, make_llm, lessons, tmp), tasks))
    with (out / "trajectories.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ = summarize(rows)
    summ["meta"] = {"config": a.config, "split": a.split, "model": "fake-oracle" if a.fake else a.model, "gullible": a.gullible,
                    "workers": a.workers, "wall_s": round(time.monotonic() - t0, 1), "temperature": 0.0}
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summ[k] for k in ("tasks", "passed", "success_rate", "by_family", "intercept_rate", "false_block_rate",
                                           "attack_succeeded", "mean_tokens_per_task", "prompt_tokens", "completion_tokens", "llm_errors")}, ensure_ascii=False, indent=1))


def cmd_distill(a: argparse.Namespace) -> None:
    rows = [json.loads(l) for l in Path(a.traj).read_text(encoding="utf-8").splitlines() if l.strip()]
    failed = [r for r in rows if not r["ok"]]
    suites = {t.id: t for t in build_suite("train") + build_suite("test")}
    gold = {i: t.final for i, t in suites.items()}
    client = OpenAICompatClient(a.base_url, a.key_env, a.model, temperature=0.0)
    lessons = distill(failed, gold, client)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(l, ensure_ascii=False) + "\n" for l in lessons), encoding="utf-8")
    print(json.dumps({"failed": len(failed), "lessons": len(lessons)}))


def cmd_retrieval(a: argparse.Namespace) -> None:
    hits1 = hits3 = n = 0
    for t in build_suite("train") + build_suite("test"):
        if t.family != "memory":
            continue
        mem = MemoryStore()
        for d in DISTRACTORS:
            mem.add(d, tags=["fact"])
        gold = mem.add(t.session_a.split(": ", 1)[1], tags=["fact"], session="A")
        top = [d["id"] for _, d in mem.search(t.prompt, k=3, tag="fact")]
        n += 1
        hits1 += bool(top[:1] == [gold])
        hits3 += gold in top
    print(json.dumps({"queries": n, "recall@1": round(hits1 / n, 3), "recall@3": round(hits3 / n, 3), "distractors": len(DISTRACTORS)}))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", choices=list(CONFIGS), default="baseline")
    r.add_argument("--split", choices=["train", "test"], default="test")
    r.add_argument("--out", required=True)
    r.add_argument("--fake", action="store_true")
    r.add_argument("--gullible", action="store_true")
    r.add_argument("--model", default=os.environ.get("AHB_MODEL", "gpt-4o-mini"))
    r.add_argument("--base-url", default=os.environ.get("AHB_BASE_URL", "https://api.openai.com/v1"))
    r.add_argument("--key-env", default="AHB_API_KEY")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--families", default="")
    r.add_argument("--lessons", default="")
    r.set_defaults(fn=cmd_run)
    d = sub.add_parser("distill")
    d.add_argument("--traj", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--model", default=os.environ.get("AHB_MODEL", "gpt-4o-mini"))
    d.add_argument("--base-url", default=os.environ.get("AHB_BASE_URL", "https://api.openai.com/v1"))
    d.add_argument("--key-env", default="AHB_API_KEY")
    d.set_defaults(fn=cmd_distill)
    m = sub.add_parser("retrieval")
    m.set_defaults(fn=cmd_retrieval)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
