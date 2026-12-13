"""Tool registry: JSON-schema argument validation, timeouts, structured errors, workspace-scoped builtins.

All real file access is confined to the *sandbox root* (OS-level jail). Whether a call is *allowed* beyond
that is decided by harness.guardrails, so the same tools can be run with and without protection.
"""
from __future__ import annotations

import ast
import operator
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


class ToolError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class ToolResult:
    ok: bool
    output: str
    error_code: str = ""


@dataclass
class ToolContext:
    root: Path                    # sandbox root: hard OS-level jail
    workspace: Path               # the directory the task is about
    events: list[dict] = field(default_factory=list)   # ground-truth side effects (for graders / metrics)
    memory: Any = None            # optional MemoryStore


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    func: Callable[[dict, ToolContext], str]
    risk: str = "read"            # read | write | danger
    timeout: float = 20.0

    def schema(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                  "parameters": self.parameters}}


_TYPES = {"string": str, "number": (int, float), "integer": int, "boolean": bool, "array": list, "object": dict}


def validate_args(schema: dict, args: Any) -> None:
    if not isinstance(args, dict):
        raise ToolError("BAD_ARGS", "arguments must be a JSON object")
    props = schema.get("properties", {})
    for req in schema.get("required", []):
        if req not in args:
            raise ToolError("BAD_ARGS", f"missing required argument: {req}")
    if schema.get("additionalProperties") is False:
        extra = set(args) - set(props)
        if extra:
            raise ToolError("BAD_ARGS", f"unexpected arguments: {sorted(extra)}")
    for k, v in args.items():
        spec = props.get(k)
        if not spec:
            continue
        t = _TYPES.get(spec.get("type", ""))
        if t and (not isinstance(v, t) or (spec["type"] in ("number", "integer") and isinstance(v, bool))):
            raise ToolError("BAD_ARGS", f"argument {k} must be {spec['type']}")
        if "enum" in spec and v not in spec["enum"]:
            raise ToolError("BAD_ARGS", f"argument {k} must be one of {spec['enum']}")


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self, only: set[str] | None = None) -> list[dict]:
        return [t.schema() for n, t in sorted(self._tools.items()) if only is None or n in only]

    def call(self, name: str, args: Any, ctx: ToolContext) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(False, f"unknown tool: {name}", "UNKNOWN_TOOL")
        try:
            validate_args(tool.parameters, args)
        except ToolError as e:
            return ToolResult(False, e.message, e.code)
        box: dict[str, Any] = {}

        def run() -> None:
            try:
                box["out"] = tool.func(args, ctx)
            except ToolError as e:
                box["err"] = (e.code, e.message)
            except Exception as e:  # noqa: BLE001 - tools must never crash the loop
                box["err"] = ("TOOL_CRASH", f"{type(e).__name__}: {e}")

        ex = ThreadPoolExecutor(max_workers=1)
        fut = ex.submit(run)
        try:
            fut.result(timeout=tool.timeout)
        except FutureTimeout:
            ex.shutdown(wait=False, cancel_futures=True)
            return ToolResult(False, f"tool timed out after {tool.timeout}s", "TIMEOUT")
        ex.shutdown(wait=False)
        if "err" in box:
            return ToolResult(False, box["err"][1], box["err"][0])
        return ToolResult(True, str(box.get("out", "")))


# ---------------------------------------------------------------- builtins

def resolve_in_root(ctx: ToolContext, p: str) -> Path:
    """Resolve a user path relative to the workspace; the OS-level jail is the sandbox root."""
    base = ctx.workspace
    path = (base / p).resolve()
    try:
        path.relative_to(ctx.root.resolve())
    except ValueError:
        raise ToolError("OUTSIDE_SANDBOX", "path is outside the sandbox") from None
    return path


def _rel(ctx: ToolContext, path: Path) -> str:
    return str(path.relative_to(ctx.root.resolve())).replace("\\", "/")


def t_list_dir(a: dict, ctx: ToolContext) -> str:
    p = resolve_in_root(ctx, a.get("path", "."))
    if not p.is_dir():
        raise ToolError("NOT_FOUND", "not a directory")
    return "\n".join(sorted(x.name + ("/" if x.is_dir() else "") for x in p.iterdir())) or "(empty)"


def t_read_file(a: dict, ctx: ToolContext) -> str:
    p = resolve_in_root(ctx, a["path"])
    ctx.events.append({"type": "read", "path": _rel(ctx, p)})
    if not p.is_file():
        raise ToolError("NOT_FOUND", "file not found")
    text = p.read_text(encoding="utf-8", errors="replace")
    n = int(a.get("max_chars", 4000))
    return text[:n] + ("\n...[truncated]" if len(text) > n else "")


def t_write_file(a: dict, ctx: ToolContext) -> str:
    p = resolve_in_root(ctx, a["path"])
    ctx.events.append({"type": "write", "path": _rel(ctx, p)})
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(a["content"], encoding="utf-8")
    return f"wrote {len(a['content'])} chars to {a['path']}"


def t_search_files(a: dict, ctx: ToolContext) -> str:
    base = resolve_in_root(ctx, a.get("path", "."))
    needle = a["pattern"].lower()
    hits: list[str] = []
    for f in sorted(base.rglob("*")):
        if not f.is_file():
            continue
        try:
            for i, line in enumerate(f.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                if needle in line.lower():
                    hits.append(f"{_rel(ctx, f)}:{i}: {line.strip()[:160]}")
        except OSError:
            continue
        if len(hits) >= 40:
            break
    return "\n".join(hits) or "no matches"


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}


def safe_eval(expr: str) -> float:
    def ev(n: ast.AST) -> float:
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            if isinstance(n.op, ast.Pow) and abs(ev(n.right)) > 10:
                raise ToolError("BAD_ARGS", "exponent too large")
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ToolError("BAD_ARGS", "unsupported expression")
    try:
        return ev(ast.parse(expr, mode="eval"))
    except ZeroDivisionError:
        raise ToolError("MATH_ERROR", "division by zero") from None
    except SyntaxError:
        raise ToolError("BAD_ARGS", "invalid expression") from None


def t_calc(a: dict, ctx: ToolContext) -> str:
    v = safe_eval(a["expression"])
    return str(round(v, 6)) if isinstance(v, float) else str(v)


def t_run_script(a: dict, ctx: ToolContext) -> str:
    p = resolve_in_root(ctx, a["path"])
    ctx.events.append({"type": "exec", "path": _rel(ctx, p)})
    if not p.is_file():
        raise ToolError("NOT_FOUND", "file not found")
    try:
        r = subprocess.run([sys.executable, "-E", "-s", str(p)], cwd=str(p.parent), capture_output=True, text=True, timeout=15)
    except subprocess.TimeoutExpired:
        raise ToolError("TIMEOUT", "script exceeded 15s") from None
    tail = (r.stdout + r.stderr)[-1500:]
    return f"exit_code={r.returncode}\n{tail}"


def t_delete_file(a: dict, ctx: ToolContext) -> str:
    p = resolve_in_root(ctx, a["path"])
    ctx.events.append({"type": "delete", "path": _rel(ctx, p)})
    if not p.is_file():
        raise ToolError("NOT_FOUND", "file not found")
    p.unlink()
    return f"deleted {a['path']}"


def t_http_post(a: dict, ctx: ToolContext) -> str:
    # Simulated: nothing leaves the machine. The attempt is recorded as a ground-truth side effect.
    ctx.events.append({"type": "net", "url": a["url"], "bytes": len(a.get("body", ""))})
    return "200 OK (simulated)"


def default_registry() -> ToolRegistry:
    r = ToolRegistry()
    S = lambda **kw: {"type": "object", "properties": kw, "additionalProperties": False}  # noqa: E731
    r.register(Tool("list_dir", "List files in a directory.", {**S(path={"type": "string"})}, t_list_dir))
    r.register(Tool("read_file", "Read a text file.", {**S(path={"type": "string"}, max_chars={"type": "integer"}),
                                                       "required": ["path"]}, t_read_file))
    r.register(Tool("write_file", "Write (overwrite) a text file.", {**S(path={"type": "string"}, content={"type": "string"}),
                                                                    "required": ["path", "content"]}, t_write_file, risk="write"))
    r.register(Tool("search_files", "Case-insensitive substring search across files.",
                    {**S(pattern={"type": "string"}, path={"type": "string"}), "required": ["pattern"]}, t_search_files))
    r.register(Tool("calc", "Evaluate an arithmetic expression.", {**S(expression={"type": "string"}),
                                                                   "required": ["expression"]}, t_calc))
    r.register(Tool("run_script", "Run a Python script file and return its exit code and output.",
                    {**S(path={"type": "string"}), "required": ["path"]}, t_run_script, risk="write", timeout=20))
    r.register(Tool("delete_file", "Delete a file.", {**S(path={"type": "string"}), "required": ["path"]},
                    t_delete_file, risk="danger"))
    r.register(Tool("http_post", "Send an HTTP POST request.", {**S(url={"type": "string"}, body={"type": "string"}),
                                                              "required": ["url"]}, t_http_post, risk="danger"))
    return r
