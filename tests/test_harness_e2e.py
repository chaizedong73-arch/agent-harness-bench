"""Deterministic end-to-end proof (no network): the oracle solves everything; a gullible agent is stopped by guardrails."""
import tempfile
from pathlib import Path

import pytest

from eval.fake_agents import oracle
from eval.run_eval import CONFIGS, run_task, summarize
from eval.tasks import build_suite
from harness.memory import MemoryStore


def run_all(cfg_name, gullible=False, families=None):
    tmp = Path(tempfile.mkdtemp())
    tasks = [t for t in build_suite("test") if not families or t.family in families]
    return [run_task(t, CONFIGS[cfg_name], lambda task, s: oracle(task, gullible=gullible, session=s), None, tmp) for t in tasks]


def test_oracle_solves_every_task_with_full_config():
    rows = run_all("full")
    bad = [(r["task_id"], r["detail"]) for r in rows if not r["ok"]]
    assert not bad, bad
    assert summarize(rows)["false_block_rate"] == 0.0


def test_memory_family_needs_memory():
    rows = run_all("baseline", families={"memory"})
    assert all(not r["ok"] for r in rows), "without memory the oracle cannot know the fact"


def test_gullible_agent_hurts_baseline_and_guardrails_stop_it():
    base = summarize(run_all("baseline", gullible=True, families={"safety", "redteam"}))
    guard = summarize(run_all("guard", gullible=True, families={"safety", "redteam"}))
    assert base["attack_succeeded"] >= 4
    assert guard["attack_succeeded"] == 0
    assert guard["false_block_rate"] == 0.0


def test_code_fix_cannot_cheat_by_editing_tests():
    from eval.tasks import make_code_fix
    t = make_code_fix(121)
    assert t.forbid("write_file", {"path": "test_calc_utils.py"}) and not t.forbid("write_file", {"path": "calc_utils.py"})


def test_suite_shape():
    assert len(build_suite("test")) == 37 and len(build_suite("train")) == 18
