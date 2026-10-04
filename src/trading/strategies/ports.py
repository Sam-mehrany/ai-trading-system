"""Loading LLM-translated strategy code safely.

Generated code is untrusted. Before it runs it must pass an AST allowlist (imports,
names, attributes), and it then executes with a reduced set of builtins. The
translation checks additionally run it in a separate process with a timeout.
"""

from __future__ import annotations

import ast
import builtins

from trading.strategies.base import Strategy

ALLOWED_MODULES = {"numpy", "pandas", "math", "trading.indicators", "trading.strategies.base", "trading"}
FORBIDDEN_NAMES = {
    "eval", "exec", "compile", "open", "__import__", "globals", "locals", "vars", "getattr", "setattr",
    "delattr", "input", "breakpoint", "exit", "quit", "help", "memoryview", "print", "type", "dir",
}
FORBIDDEN_ATTRS = {"system", "popen", "remove", "unlink", "rmtree", "load", "save", "savez", "tofile",
                   "fromfile", "loadtxt", "savetxt", "genfromtxt", "eval", "query", "pipe", "memmap",
                   # module escape hatches reachable from numpy / pandas
                   "io", "os", "sys", "subprocess", "ctypes", "lib", "testing", "f2py", "util", "api",
                   "core", "compat", "plotting", "options", "config", "builtins"}
SAFE_BUILTINS = {
    name: getattr(builtins, name) for name in (
        "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "isinstance", "len", "list",
        "max", "min", "range", "round", "set", "sorted", "sum", "tuple", "zip", "reversed", "map", "filter",
        "ValueError", "KeyError", "IndexError", "ZeroDivisionError", "Exception", "super", "NotImplementedError",
        "True", "False", "None", "__build_class__", "classmethod", "staticmethod", "property",
    ) if hasattr(builtins, name)
}


class UnsafeCode(ValueError):
    pass


def check_ast(code: str) -> list[str]:
    """Return a list of violations (empty = acceptable)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"SyntaxError: {e.msg} (line {e.lineno})"]
    problems = []
    classes = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name not in ALLOWED_MODULES:
                    problems.append(f"import of {a.name} not allowed")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "") not in ALLOWED_MODULES or node.level:
                problems.append(f"import from {node.module} not allowed")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"use of {node.id} not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                problems.append(f"private/dunder attribute .{node.attr} not allowed")
            elif node.attr in FORBIDDEN_ATTRS or node.attr.startswith(("read_", "to_")) and node.attr not in (
                    "to_numpy", "to_list", "to_datetime", "to_numeric", "to_timedelta", "to_series", "to_frame"):
                problems.append(f"attribute .{node.attr} not allowed (I/O or dynamic code)")
        if isinstance(node, ast.Attribute) and node.attr in ("bfill", "backfill"):
            problems.append(f"LOOKAHEAD: .{node.attr}() copies future values backwards")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "shift":
            arg = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "periods"), None)
            if isinstance(arg, ast.UnaryOp) and isinstance(arg.op, ast.USub):
                problems.append("LOOKAHEAD: shift() with a negative period reads future bars")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            problems.append("global/nonlocal not allowed")
        elif isinstance(node, (ast.AsyncFunctionDef, ast.Await)):
            problems.append("async not allowed")
        elif isinstance(node, ast.ClassDef):
            classes.append(node)
    if not any(any(isinstance(b, ast.Name) and b.id == "Strategy" for b in c.bases) for c in classes):
        problems.append("no class deriving from Strategy found")
    return problems


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name not in ALLOWED_MODULES:
        raise ImportError(f"import of {name} blocked")
    return builtins.__import__(name, globals, locals, fromlist, level)


def load_strategy_class(code: str, key: str) -> type[Strategy]:
    problems = check_ast(code)
    if problems:
        raise UnsafeCode("; ".join(problems))
    env = {"__builtins__": {**SAFE_BUILTINS, "__import__": _guarded_import}, "__name__": f"port_{key}"}
    exec(compile(code, f"<port {key}>", "exec"), env)  # noqa: S102 - code passed the allowlist above
    found = [v for v in env.values()
             if isinstance(v, type) and issubclass(v, Strategy) and v is not Strategy]
    if len(found) != 1:
        raise UnsafeCode(f"expected exactly one Strategy subclass, found {len(found)}")
    cls = found[0]
    cls.key = key
    for attr, default in (("name", key), ("category", "other"), ("description", ""), ("grid", {})):
        if not isinstance(getattr(cls, attr, None), type(default)):
            setattr(cls, attr, default)
    if not isinstance(getattr(cls, "defaults", None), dict):
        raise UnsafeCode("defaults must be a dict")
    return cls


def load_ports(status: str = "passed") -> dict[str, tuple[type[Strategy], int]]:
    """Latest port per strategy with the given test status: key -> (class, port_id)."""
    from trading import db

    with db.pool().connection() as conn:
        rows = conn.execute(
            """SELECT DISTINCT ON (s.id) s.key, p.id, p.python_code
               FROM strategy_ports p JOIN strategies s ON s.id = p.strategy_id
               WHERE p.test_status = %s AND s.source <> 'builtin'
               ORDER BY s.id, p.version DESC""",
            (status,),
        ).fetchall()
    return {key: (load_strategy_class(code, key), port_id) for key, port_id, code in rows}
