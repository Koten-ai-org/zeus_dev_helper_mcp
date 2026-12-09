"""Register the ZCP-142 read-only L0 observer on one Zeus app.

The call site is the runtime object ``rt.agent.run_turn`` already reuses.
Beer keeps that object in ``_runtime()`` after ``_build_runtime()``. Travel
keeps it in ``async_runner`` after ``build_runtime()``. A new runtime per
request is registered inside that function. Direct find, get, and search
are not registration sites. ``config.json`` is not written.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from zeus_dev_helper_mcp.business_rules import _py_files, _resolve
from zeus_dev_helper_mcp.config import HelperConfig

ALLOWED_EVENTS: tuple[str, ...] = (
    "run_start",
    "contract_status",
    "round_start",
    "ai_response",
    "tool_call_planned",
    "zeus_result",
    "round_end",
    "final_answer",
    "policy_decision",
)
_ON_ANY = "on_any"
# Hop and round fields only. Not args, answer, prompts, rows, passwords, or session ids.
_TELEMETRY_FIELDS: tuple[str, ...] = (
    "name",
    "status",
    "req_id",
    "duration_ms",
    "bytes.in",
    "bytes.out",
    "memory.heap_bytes",
    "round",
    "tokens.input",
    "tokens.output",
    "contract_id",
    "has_prior_turns",
    "policy",
    "flags",
)
_PORT_ATTRS = frozenset({"zeus", "llm", "catalog", "catalog_remote"})
_RESTART_NEXT = (
    "Restart the app so the new runtime registers the observer. The tool does not start it."
)
_ALREADY_NEXT = (
    "The observer is already registered. Restart the app if it is still running without that call."
)
_UNAVAILABLE_NEXT = (
    "This process cannot import zeus_client.api.observer.Observer or ZeusRuntime.observer. "
    "The app was not edited."
)
_EVENT_NEXT = (
    "events must be a subset of the nine observer names, or on_any. The app was not edited."
)
_WIRE_NEXT = (
    "This app has no rt.agent.run_turn. The observer was not attached to Direct find, get, "
    "or search. Add the snippet after the Zeus, LLM, and catalog ports are assigned and "
    "before run_turn. Restart the app after that edit. The tool wrote nothing."
)
_PLACE_NEXT = (
    "The runtime object used by run_turn was not found. Add the snippet after the Zeus, "
    "LLM, and catalog ports are assigned and before rt.agent.run_turn. Restart the app "
    "after that edit. The tool wrote nothing."
)


@dataclass
class _Fn:
    path: Path
    node: ast.FunctionDef | ast.AsyncFunctionDef


@dataclass
class _Mod:
    path: Path
    text: str
    tree: ast.AST
    functions: list[_Fn]


@dataclass
class _Anchor:
    path: Path
    fn: _Fn
    stmt: ast.stmt
    variable: str


def inject_observer(
    cfg: HelperConfig,
    *,
    app_dir: str = "",
    sample: str = "",
    events: list[str] | str | None = None,
    cwd: Path | None = None,
) -> dict[str, Any]:
    """Register ``rt.observer`` on the resolved app. Does not call Zeus."""
    work = cwd.expanduser().resolve() if cwd is not None else Path.cwd().resolve()
    chosen = _resolve(cfg, app_dir=app_dir, sample=sample, cwd=work)
    if isinstance(chosen, dict):
        return _retarget(chosen)
    root = chosen.root
    kind = chosen.sample
    if not _client_has_observer():
        return _flags(
            ok=False,
            failure_class="observer_unavailable",
            app_dir=str(root),
            sample=kind,
            next_action=_UNAVAILABLE_NEXT,
        )
    parsed = _parse_events(events)
    if parsed is None:
        return _flags(
            ok=False,
            failure_class="observer_event_invalid",
            app_dir=str(root),
            sample=kind,
            next_action=_EVENT_NEXT,
        )
    modules = _modules(root)
    if _already_registered(modules):
        return _flags(
            ok=True,
            app_dir=str(root),
            sample=kind,
            injected=True,
            next_action=_ALREADY_NEXT,
        )
    if not any(_has_run_turn(mod.tree) for mod in modules):
        return _wire(root, kind, parsed, _WIRE_NEXT)
    anchor = _choose_anchor(modules)
    if anchor is None:
        return _wire(root, kind, parsed, _PLACE_NEXT)
    updated = _edit(anchor, parsed)
    if updated is None:
        return _wire(root, kind, parsed, _PLACE_NEXT)
    anchor.path.write_text(updated, encoding="utf-8")
    return _flags(
        ok=True,
        app_dir=str(root),
        sample=kind,
        written=True,
        injected=True,
        next_action=_RESTART_NEXT,
    )


def _client_has_observer() -> bool:
    """True when this process can register on ``rt.observer``."""
    try:
        from zeus_client.api.observer import Observer as _Observer
    except ImportError:
        _Observer = None  # type: ignore[assignment]
    else:
        if _Observer is not None:
            return True
    try:
        from zeus_client import ZeusRuntime
    except ImportError:
        return False
    return hasattr(ZeusRuntime, "observer")


def _parse_events(events: list[str] | str | None) -> tuple[str, ...] | None:
    if events is None:
        return ALLOWED_EVENTS
    if isinstance(events, str):
        parts = [part.strip() for part in events.split(",") if part.strip()]
    elif isinstance(events, (list, tuple)):
        parts = [str(part).strip() for part in events if str(part).strip()]
    else:
        return None
    if not parts:
        return ALLOWED_EVENTS
    if parts in ([_ON_ANY], ["*"]):
        return (_ON_ANY,)
    allowed = set(ALLOWED_EVENTS)
    if any(part not in allowed for part in parts):
        return None
    chosen: list[str] = []
    for part in parts:
        if part not in chosen:
            chosen.append(part)
    return tuple(chosen)


def _modules(root: Path) -> list[_Mod]:
    found: list[_Mod] = []
    base = root.resolve()
    for path in _py_files(root):
        try:
            resolved = path.resolve()
            resolved.relative_to(base)
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text)
        except (OSError, UnicodeError, ValueError, SyntaxError):
            continue
        functions = [_Fn(path, node) for node in _collect_functions(tree)]
        found.append(_Mod(path, text, tree, functions))
    return found


def _already_registered(modules: list[_Mod]) -> bool:
    for mod in modules:
        for node in ast.walk(mod.tree):
            if isinstance(node, ast.Call) and _simple_call_name(node) == "register_observer":
                return True
    return False


def _choose_anchor(modules: list[_Mod]) -> _Anchor | None:
    fn_index: dict[str, list[_Fn]] = {}
    for mod in modules:
        for fn in mod.functions:
            fn_index.setdefault(fn.node.name, []).append(fn)
    ctor_names = {
        fn.node.name
        for mod in modules
        for fn in mod.functions
        if _is_constructor_fn(fn.node)
    }
    found: list[_Anchor] = []
    for mod in modules:
        for fn in mod.functions:
            for stmt in _iter_stmts(fn.node.body):
                for call in _iter_calls(stmt):
                    if not _is_run_turn(call):
                        continue
                    root = _run_turn_root(call)
                    if not root:
                        continue
                    anchor = _trace_name(
                        fn_index, ctor_names, fn, root, call.lineno, seen=set()
                    )
                    if anchor is not None:
                        found.append(anchor)
    if not found:
        return None
    return min(found, key=_rank)


def _trace_name(
    fn_index: dict[str, list[_Fn]],
    ctor_names: set[str],
    fn: _Fn,
    name: str,
    before: int,
    seen: set[str],
) -> _Anchor | None:
    assign = _latest_assign(fn, name, before)
    if assign is not None:
        return _trace_value(fn_index, ctor_names, fn, assign[0], assign[1], seen)
    return _trace_global(fn_index, ctor_names, name, seen)


def _trace_value(
    fn_index: dict[str, list[_Fn]],
    ctor_names: set[str],
    fn: _Fn,
    stmt: ast.stmt,
    value: ast.AST,
    seen: set[str],
) -> _Anchor | None:
    if isinstance(value, ast.Name):
        return _trace_name(fn_index, ctor_names, fn, value.id, stmt.lineno, seen)
    if not isinstance(value, ast.Call):
        return None
    var = _assigned_name(stmt)
    callee = _simple_call_name(value)
    direct = _is_direct_runtime_call(value) or (callee is not None and callee in ctor_names)
    if direct and var:
        return _Anchor(fn.path, fn, stmt, var)
    if not callee:
        return None
    entered = _enter(fn_index, ctor_names, callee, seen)
    if isinstance(entered, _Anchor):
        return entered
    if entered == "fresh" and var:
        return _Anchor(fn.path, fn, stmt, var)
    return None


def _enter(
    fn_index: dict[str, list[_Fn]],
    ctor_names: set[str],
    callee: str,
    seen: set[str],
) -> _Anchor | str | None:
    """Keeper assignment, or ``fresh`` when the callee returns a new runtime."""
    if callee in seen:
        return None
    seen = set(seen)
    seen.add(callee)
    keepers: list[_Anchor] = []
    fresh = False
    for fn in fn_index.get(callee, ()):
        local = _ctor_anchors(fn, ctor_names)
        if local:
            keepers.extend(local)
            continue
        returned = _returned_keepers(fn_index, ctor_names, fn, seen)
        if returned:
            keepers.extend(returned)
            continue
        if _returns_fresh(fn, ctor_names):
            fresh = True
    if keepers:
        return min(keepers, key=_rank)
    if fresh:
        return "fresh"
    return None


def _returned_keepers(
    fn_index: dict[str, list[_Fn]],
    ctor_names: set[str],
    fn: _Fn,
    seen: set[str],
) -> list[_Anchor]:
    found: list[_Anchor] = []
    for ret in _returns(fn):
        value = ret.value
        if not isinstance(value, ast.Name):
            continue
        assign = _latest_assign(fn, value.id, ret.lineno)
        if assign is not None:
            traced = _trace_value(fn_index, ctor_names, fn, assign[0], assign[1], seen)
            if traced is not None:
                found.append(traced)
            continue
        traced = _trace_global(fn_index, ctor_names, value.id, seen)
        if traced is not None:
            found.append(traced)
    return found


def _trace_global(
    fn_index: dict[str, list[_Fn]],
    ctor_names: set[str],
    name: str,
    seen: set[str],
) -> _Anchor | None:
    if name in seen:
        return None
    seen = set(seen)
    seen.add(name)
    found: list[_Anchor] = []
    for fns in fn_index.values():
        for fn in fns:
            for stmt, value in _assignments(fn):
                if _assigned_name(stmt) != name:
                    continue
                if isinstance(value, ast.Call) and (
                    _is_direct_runtime_call(value) or _simple_call_name(value) in ctor_names
                ):
                    found.append(_Anchor(fn.path, fn, stmt, name))
                    continue
                if isinstance(value, ast.Name):
                    traced = _trace_name(
                        fn_index, ctor_names, fn, value.id, stmt.lineno, seen
                    )
                    if traced is not None:
                        found.append(traced)
    if not found:
        return None
    return min(found, key=_rank)


def _ctor_anchors(fn: _Fn, ctor_names: set[str]) -> list[_Anchor]:
    found: list[_Anchor] = []
    for stmt, value in _assignments(fn):
        if not isinstance(value, ast.Call):
            continue
        if not (
            _is_direct_runtime_call(value) or _simple_call_name(value) in ctor_names
        ):
            continue
        var = _assigned_name(stmt)
        if var:
            found.append(_Anchor(fn.path, fn, stmt, var))
    return found


def _returns_fresh(fn: _Fn, ctor_names: set[str]) -> bool:
    for ret in _returns(fn):
        value = ret.value
        if not isinstance(value, ast.Call):
            continue
        if _is_direct_runtime_call(value):
            return True
        if _simple_call_name(value) in ctor_names:
            return True
    return False


def _rank(anchor: _Anchor) -> tuple[int, str, int]:
    if anchor.fn.node.name == "_runtime":
        score = 0
    elif anchor.path.name == "async_runner.py":
        score = 1
    elif not _fn_has_run_turn(anchor.fn):
        score = 2
    else:
        score = 3
    return (score, str(anchor.path), anchor.stmt.lineno)


def _edit(anchor: _Anchor, events: tuple[str, ...]) -> str | None:
    text = anchor.path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    place, line, indent = _insert_point(anchor, tree)
    if place is None or line < 1:
        return None
    lines = text.splitlines(keepends=True)
    if not lines:
        return None
    call = f"{indent}register_observer({anchor.variable})\n"
    func_at = _top_start(tree, anchor.fn.node.lineno)
    pieces: list[tuple[int, int, str]] = [
        (line if place == "after" else line - 1, 3, call),
        (func_at - 1, 2, _function_source(events)),
    ]
    if not _module_imports_logging(tree):
        pieces.append((_logging_index(tree), 1, "import logging\n"))
    # Higher index first. Equal index: higher priority ends up later in the file.
    for index, _priority, chunk in sorted(pieces, key=lambda item: (item[0], item[1]), reverse=True):
        lines.insert(max(0, min(index, len(lines))), chunk)
    updated = "".join(lines)
    if not updated.endswith("\n"):
        updated += "\n"
    try:
        ast.parse(updated)
    except SyntaxError:
        return None
    return updated


def _insert_point(
    anchor: _Anchor, tree: ast.AST
) -> tuple[str | None, int, str]:
    fn = _find_fn(tree, anchor.fn.node)
    if fn is None:
        return None, 0, ""
    lines = anchor.path.read_text(encoding="utf-8").splitlines()
    run_stmt = _first_run_turn_stmt(fn, anchor.stmt.lineno)
    if run_stmt is not None:
        return "before", run_stmt.lineno, _indent(lines, run_stmt.lineno)
    target = _port_statement(fn, anchor, _wiring_names(tree))
    if target is None:
        return None, 0, ""
    return "after", target.end_lineno or target.lineno, _indent(lines, target.lineno)


def _first_run_turn_stmt(fn: ast.AST, after: int) -> ast.stmt | None:
    best: ast.stmt | None = None
    best_span: int | None = None
    for stmt in _iter_stmts(fn.body):
        if stmt.lineno <= after:
            continue
        if not any(_is_run_turn(call) for call in _iter_calls(stmt)):
            continue
        end = stmt.end_lineno or stmt.lineno
        span = end - stmt.lineno
        if best_span is None or span < best_span:
            best = stmt
            best_span = span
    return best


def _port_statement(
    fn: ast.AST, anchor: _Anchor, wiring: set[str]
) -> ast.stmt | None:
    """Last port setup on this runtime that still runs on the create path."""
    assign = _stmt_at(fn, anchor.stmt.lineno)
    if assign is None:
        return None
    parent, block_of = _blocks(fn)
    best = assign
    best_end = best.end_lineno or best.lineno
    for stmt in _iter_stmts(fn.body):
        end = stmt.end_lineno or stmt.lineno
        if stmt.lineno < assign.lineno:
            continue
        if not _touches_ports(stmt, anchor.variable, wiring):
            continue
        if end >= best_end:
            best = stmt
            best_end = end
    assign_block = block_of.get(id(assign))
    current = best
    while current is not assign and assign_block is not None and current not in assign_block:
        parent_stmt = parent.get(id(current))
        if parent_stmt is None:
            break
        current = parent_stmt
    return current


def _wiring_names(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for fn in _collect_functions(tree):
        for stmt in _iter_stmts(fn.body):
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and _port_var(stmt):
                names.add(fn.name)
                break
    return names


def _touches_ports(stmt: ast.stmt, var: str, wiring: set[str]) -> bool:
    for node in _walk_no_nested(stmt):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and _port_var(node) == var:
            return True
        if (
            isinstance(node, ast.Call)
            and _simple_call_name(node) in wiring
            and _passes_var(node, var)
        ):
            return True
    return False


def _passes_var(call: ast.Call, var: str) -> bool:
    if any(_expr_name(arg) == var for arg in call.args):
        return True
    return any(_expr_name(kw.value) == var for kw in call.keywords)


def _stmt_at(fn: ast.AST, lineno: int) -> ast.stmt | None:
    for stmt in _iter_stmts(fn.body):
        if stmt.lineno == lineno:
            return stmt
    return None


def _port_var(stmt: ast.Assign | ast.AnnAssign) -> str | None:
    target = stmt.targets[0] if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 else None
    if isinstance(stmt, ast.AnnAssign):
        target = stmt.target
    if not isinstance(target, ast.Attribute) or target.attr not in _PORT_ATTRS:
        return None
    services = target.value
    if not isinstance(services, ast.Attribute) or services.attr != "services":
        return None
    return _expr_name(services.value)


def _function_source(events: tuple[str, ...]) -> str:
    fields = "\n".join(f"        {name!r}," for name in _TELEMETRY_FIELDS)
    if events == (_ON_ANY,):
        bind = "    rt.observer.on_any(_on_observer_event)\n"
    else:
        bind = "".join(
            f"    rt.observer.on({name!r}, _on_observer_event)\n" for name in events
        )
    return (
        "\n"
        "def register_observer(rt):\n"
        '    """Register the read-only L0 observer on this runtime."""\n'
        "    _fields = (\n"
        f"{fields}\n"
        "    )\n"
        "\n"
        "    def _on_observer_event(event, data):\n"
        "        fields = {}\n"
        "        if isinstance(data, dict):\n"
        "            for key in _fields:\n"
        "                if key not in data:\n"
        "                    continue\n"
        "                value = data[key]\n"
        "                if isinstance(value, dict):\n"
        "                    value = dict(value)\n"
        "                elif isinstance(value, (list, tuple)):\n"
        "                    value = list(value)\n"
        "                fields[key] = value\n"
        '        logging.getLogger("zeus.observer").info("%s %s", event, fields)\n'
        "\n"
        f"{bind}\n"
    )


def _wire(root: Path, sample: str, events: tuple[str, ...], next_action: str) -> dict[str, Any]:
    out = _flags(
        ok=False,
        failure_class="wire_required",
        app_dir=str(root),
        sample=sample,
        wire_required=True,
        next_action=next_action,
    )
    out["snippet"] = _function_source(events).lstrip("\n") + "register_observer(rt)\n"
    return out


def _flags(
    *,
    ok: bool,
    app_dir: str,
    sample: str,
    next_action: str,
    failure_class: str | None = None,
    written: bool = False,
    injected: bool = False,
    wire_required: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": ok,
        "app_dir": app_dir,
        "sample": sample,
        "written": written,
        "injected": injected,
        "wire_required": wire_required,
        "next_action": next_action,
    }
    if failure_class:
        out["failure_class"] = failure_class
    return out


def _retarget(result: dict[str, Any]) -> dict[str, Any]:
    out = dict(result)
    if out.get("failure_class") == "app_required":
        asks = []
        for row in out.get("ask_user") or []:
            if not isinstance(row, dict):
                asks.append(row)
                continue
            copied = dict(row)
            question = copied.get("question")
            if isinstance(question, str):
                copied["question"] = question.replace("business rule", "observer")
            asks.append(copied)
        out["ask_user"] = asks
        action = str(out.get("next_action") or "")
        out["next_action"] = action.replace("business rule", "observer").replace(
            "inject_business_rules", "inject_observer"
        )
    out["written"] = False
    out["injected"] = False
    out["wire_required"] = False
    out.setdefault("app_dir", "")
    out.setdefault("sample", "")
    return out


def _collect_functions(tree: ast.AST) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    found: list[ast.FunctionDef | ast.AsyncFunctionDef] = []

    def walk(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                found.append(child)
            walk(child)

    walk(tree)
    return found


def _find_fn(tree: ast.AST, original: ast.AST) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    for node in _collect_functions(tree):
        if node.name == getattr(original, "name", None) and node.lineno == getattr(
            original, "lineno", None
        ):
            return node
    return None


def _is_constructor_fn(fn: ast.AST) -> bool:
    for stmt in _iter_stmts(fn.body):
        for call in _iter_calls(stmt):
            if _is_direct_runtime_call(call):
                return True
    return False


def _is_direct_runtime_call(call: ast.Call) -> bool:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id == "ZeusRuntime" or func.id.endswith("Runtime")
    if isinstance(func, ast.Attribute) and func.attr == "from_config":
        base = func.value
        if isinstance(base, ast.Name):
            return base.id == "ZeusRuntime" or base.id.endswith("Runtime")
    return False


def _fn_has_run_turn(fn: _Fn) -> bool:
    return any(_is_run_turn(node) for node in ast.walk(fn.node) if isinstance(node, ast.Call))


def _has_run_turn(tree: ast.AST) -> bool:
    return any(_is_run_turn(node) for node in ast.walk(tree) if isinstance(node, ast.Call))


def _is_run_turn(node: ast.Call) -> bool:
    return isinstance(node.func, ast.Attribute) and node.func.attr == "run_turn"


def _run_turn_root(call: ast.Call) -> str | None:
    func = call.func
    if not isinstance(func, ast.Attribute):
        return None
    agent = func.value
    if isinstance(agent, ast.Attribute) and agent.attr == "agent":
        return _expr_name(agent.value)
    return _expr_name(agent)


def _simple_call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    return None


def _expr_name(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _expr_name(node.value)
        if base:
            return f"{base}.{node.attr}"
    return None


def _assignments(fn: _Fn) -> list[tuple[ast.stmt, ast.AST]]:
    found: list[tuple[ast.stmt, ast.AST]] = []
    for stmt in _iter_stmts(fn.node.body):
        pair = _assigned(stmt)
        if pair is not None:
            found.append((stmt, pair[1]))
    return found


def _latest_assign(fn: _Fn, name: str, before: int) -> tuple[ast.stmt, ast.AST] | None:
    found: tuple[ast.stmt, ast.AST] | None = None
    for stmt, value in _assignments(fn):
        if stmt.lineno >= before:
            continue
        if _assigned_name(stmt) == name:
            found = (stmt, value)
    return found


def _assigned(stmt: ast.stmt) -> tuple[ast.AST, ast.AST] | None:
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
        return stmt.targets[0], stmt.value
    if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
        return stmt.target, stmt.value
    return None


def _assigned_name(stmt: ast.stmt) -> str | None:
    pair = _assigned(stmt)
    if pair is None:
        return None
    return _expr_name(pair[0])


def _returns(fn: _Fn) -> list[ast.Return]:
    return [stmt for stmt in _iter_stmts(fn.node.body) if isinstance(stmt, ast.Return)]


def _iter_stmts(body: list[ast.stmt]):
    for stmt in body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield stmt
        for nested in _child_bodies(stmt):
            yield from _iter_stmts(nested)


def _child_bodies(stmt: ast.stmt) -> list[list[ast.stmt]]:
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return []
    bodies: list[list[ast.stmt]] = []
    for key in ("body", "orelse", "finalbody"):
        value = getattr(stmt, key, None)
        if isinstance(value, list) and value and isinstance(value[0], ast.stmt):
            bodies.append(value)
    if isinstance(stmt, ast.Try):
        for handler in stmt.handlers:
            if handler.body:
                bodies.append(handler.body)
    return bodies


def _iter_calls(node: ast.AST):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
        return
    if isinstance(node, ast.Call):
        yield node
    for child in ast.iter_child_nodes(node):
        yield from _iter_calls(child)


def _walk_no_nested(node: ast.AST):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
        return
    yield node
    for child in ast.iter_child_nodes(node):
        yield from _walk_no_nested(child)


def _blocks(
    fn: ast.AST,
) -> tuple[dict[int, ast.stmt], dict[int, list[ast.stmt]]]:
    parent: dict[int, ast.stmt] = {}
    block_of: dict[int, list[ast.stmt]] = {}

    def walk(body: list[ast.stmt], owner: ast.stmt | None) -> None:
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if owner is not None:
                parent[id(stmt)] = owner
            block_of[id(stmt)] = body
            for nested in _child_bodies(stmt):
                walk(nested, stmt)

    walk(fn.body, None)
    return parent, block_of


def _top_start(tree: ast.AST, lineno: int) -> int:
    for node in tree.body:
        end = getattr(node, "end_lineno", None) or node.lineno
        if node.lineno <= lineno <= end:
            return _stmt_start(node)
    return lineno


def _stmt_start(node: ast.AST) -> int:
    start = node.lineno
    for dec in getattr(node, "decorator_list", ()) or ():
        start = min(start, dec.lineno)
    return start


def _indent(lines: list[str], lineno: int) -> str:
    if lineno < 1 or lineno > len(lines):
        return ""
    line = lines[lineno - 1]
    return line[: len(line) - len(line.lstrip())]


def _module_imports_logging(tree: ast.AST) -> bool:
    for node in tree.body:
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] == "logging" for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "logging":
            return True
    return False


def _logging_index(tree: ast.AST) -> int:
    """0-based index of the line before which ``import logging`` is inserted."""
    insert_after = 0
    seen_code = False
    for node in tree.body:
        if seen_code:
            break
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
            and insert_after == 0
        ):
            insert_after = node.end_lineno or node.lineno
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            insert_after = node.end_lineno or node.lineno
            continue
        seen_code = True
    return insert_after
