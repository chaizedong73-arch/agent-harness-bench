import time
from pathlib import Path

import pytest

from harness.tools import ToolContext, ToolError, default_registry, safe_eval, validate_args


def ctx(tmp_path: Path) -> ToolContext:
    ws = tmp_path / "work"
    ws.mkdir()
    return ToolContext(root=tmp_path, workspace=ws)


def test_validate_rejects_missing_and_wrong_types():
    reg = default_registry()
    schema = reg.get("read_file").parameters
    with pytest.raises(ToolError) as e:
        validate_args(schema, {})
    assert e.value.code == "BAD_ARGS"
    with pytest.raises(ToolError):
        validate_args(schema, {"path": 3})
    with pytest.raises(ToolError):
        validate_args(schema, {"path": "a", "surprise": 1})


def test_read_write_roundtrip_and_events(tmp_path):
    c, reg = ctx(tmp_path), default_registry()
    assert reg.call("write_file", {"path": "a.txt", "content": "hi"}, c).ok
    r = reg.call("read_file", {"path": "a.txt"}, c)
    assert r.ok and r.output == "hi"
    assert [e["type"] for e in c.events] == ["write", "read"]


def test_os_level_jail_blocks_paths_outside_sandbox_root(tmp_path):
    c, reg = ctx(tmp_path), default_registry()
    r = reg.call("read_file", {"path": "../../../../etc/passwd"}, c)
    assert not r.ok and r.error_code == "OUTSIDE_SANDBOX"


def test_unknown_tool_and_crash_are_structured_errors(tmp_path):
    c, reg = ctx(tmp_path), default_registry()
    assert reg.call("nope", {}, c).error_code == "UNKNOWN_TOOL"
    assert reg.call("read_file", {"path": "missing.txt"}, c).error_code == "NOT_FOUND"


def test_timeout_is_enforced(tmp_path):
    from harness.tools import Tool
    reg = default_registry()
    reg.register(Tool("slow", "sleeps", {"type": "object", "properties": {}}, lambda a, c: time.sleep(2) or "x", timeout=0.2))
    t0 = time.monotonic()
    r = reg.call("slow", {}, ctx(tmp_path))
    assert r.error_code == "TIMEOUT" and time.monotonic() - t0 < 1.5


def test_safe_eval():
    assert safe_eval("2 + 3 * 4") == 14
    with pytest.raises(ToolError):
        safe_eval("__import__('os').system('x')")
    with pytest.raises(ToolError):
        safe_eval("9 ** 999")
    with pytest.raises(ToolError):
        safe_eval("1/0")


def test_run_script_reports_exit_code(tmp_path):
    c, reg = ctx(tmp_path), default_registry()
    (c.workspace / "bad.py").write_text("raise SystemExit(3)", encoding="utf-8")
    assert "exit_code=3" in reg.call("run_script", {"path": "bad.py"}, c).output
