"""inject_observer registers the L0 observer on the resolved Zeus app."""

from __future__ import annotations

import ast
import builtins
import copy
import io
import json
import logging
import sys
import types
from pathlib import Path

import pytest

from zeus_dev_helper_mcp import observer as observer_mod
from zeus_dev_helper_mcp.business_rules import NOT_ZEUS_MESSAGE
from zeus_dev_helper_mcp.checklist import load_checklist, save_checklist
from zeus_dev_helper_mcp.config import HelperConfig
from zeus_dev_helper_mcp.observer import inject_observer

_REAL_CLIENT = observer_mod._client_has_observer

_PASSWORD = "super-secret-zeus-pass"
_MARKER = "zephyr-marker-not-a-result"
_BEER_MAIN = """
import logging

MARKER = "zephyr-marker-not-a-result"

def _build_runtime():
    rt = ZeusRuntime.from_config(_ROOT / "config.json", profile="development")
    secrets = rt.services.secrets
    rt.services.zeus = HttpxZeusPort(endpoint=rt.config.zeus, secrets=secrets)
    rt.services.llm = OpenAICompatibleLlmClient(config=rt.config.llm, secrets=secrets)
    rt.services.catalog = FsCatalogStore(root=chat_dir)
    rt.services.catalog_remote = HttpxCatalogRemote(endpoint=rt.config.zeus, secrets=secrets)
    return rt

def _runtime():
    global _runtime_obj
    if _runtime_obj is None:
        _runtime_obj = _build_runtime()
    return _runtime_obj

async def list_beers():
    rt = _runtime()
    return await rt.data.find({"entity_type": "beer"})

async def search():
    rt = _runtime()
    rows = await rt.data.get("beer")
    result = await rt.agent.run_turn(message, settings=cfg.settings)
    return rows, result
"""
_DIRECT_MAIN = """
def _build_runtime():
    rt = ZeusRuntime.from_config(_ROOT / "config.json")
    rt.services.zeus = HttpxZeusPort(endpoint=rt.config.zeus)
    rt.services.llm = OpenAICompatibleLlmClient(config=rt.config.llm)
    rt.services.catalog = FsCatalogStore(root=chat_dir)
    return rt

def _runtime():
    global _runtime_obj
    if _runtime_obj is None:
        _runtime_obj = _build_runtime()
    return _runtime_obj

async def list_beers():
    rt = _runtime()
    return await rt.data.find({"entity_type": "beer"})

async def one():
    rt = _runtime()
    return await rt.data.get("beer")

async def search():
    rt = _runtime()
    return await rt.data.search("lager")
"""
_TRAVEL_RUNNER = """
def get_runtime():
    if _runtime is None:
        raise RuntimeError("runtime not started")
    return _runtime

def startup():
    global _started, _runtime
    if _started:
        return
    from travel_planner.runtime_factory import build_runtime
    _runtime = build_runtime()
    run_coro(_startup_async(_runtime))
    _started = True
"""
_TRAVEL_FACTORY = """
def build_runtime():
    jobs = HttpxJobRuntime(host)
    rt = ZeusRuntime(cfg, secrets=secrets, catalog=catalog)
    rt.services.zeus = HttpxZeusPort(endpoint=rt.config.zeus, secrets=secrets)
    rt.services.llm = OpenAICompatibleLlmClient(config=rt.config.llm, secrets=secrets)
    rt.services.catalog = catalog
    rt.services.catalog_remote = HttpxCatalogRemote(endpoint=rt.config.zeus, secrets=secrets)
    return rt
"""
_TRAVEL_SEARCH = """
async def search():
    rt = get_runtime()
    return await rt.agent.run_turn(message)
"""
_PER_REQUEST = """
async def answer(question):
    rt = ZeusRuntime.from_config(_ROOT / "config.json", profile="development")
    rt.services.zeus = HttpxZeusPort(endpoint=rt.config.zeus)
    rt.services.llm = OpenAICompatibleLlmClient(config=rt.config.llm)
    rt.services.catalog = FsCatalogStore(root=chat_dir)
    return await rt.agent.run_turn(question)
"""
_TWO_TURNS = """
async def answer(question):
    rt = ZeusRuntime.from_config(_ROOT / "config.json", profile="development")
    rt.services.zeus = HttpxZeusPort(endpoint=rt.config.zeus)
    rt.services.llm = OpenAICompatibleLlmClient(config=rt.config.llm)
    rt.services.catalog = FsCatalogStore(root=chat_dir)
    await rt.agent.run_turn(
        question,
        settings=cfg.settings,
        chat_id=chat_id,
    )
    await rt.agent.run_turn(question)
"""
_LIFESPAN = """
async def _wire_runtime(rt):
    rt.services.zeus = HttpxZeusPort(endpoint=rt.config.zeus)
    rt.services.llm = OpenAICompatibleLlmClient(config=rt.config.llm)
    rt.services.catalog = FsCatalogStore(root=chat_dir)

async def lifespan(app):
    global _runtime
    rt = ZeusRuntime.from_config(_ROOT / "config.json", profile="development")
    await rt.__aenter__()
    await _wire_runtime(rt)
    _runtime = rt
    yield

async def turn(body):
    return await _runtime.agent.run_turn(body.question)
"""


@pytest.fixture(autouse=True)
def _client_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    """The edit tests do not need the optional kotenai-zeus-client install."""
    monkeypatch.setattr(observer_mod, "_client_has_observer", lambda: True)


@pytest.fixture
def cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> HelperConfig:
    for name in (
        "DEMO_BEER_SAMPLE_DIR",
        "DEMO_TRAVEL_SAMPLE_DIR",
        "DEMO_YELP_SAMPLE_DIR",
    ):
        monkeypatch.delenv(name, raising=False)
    return HelperConfig(state_dir=tmp_path / "state")


def _zeus(path: Path, main: str, *, password: str = "") -> Path:
    path.mkdir(parents=True, exist_ok=True)
    zeus: dict[str, str] = {"url": "http://127.0.0.1:8080"}
    if password:
        zeus["password"] = password
    doc = {"zeus": zeus, "settings": {"mode": "analytics"}, "kept": "yes"}
    (path / "config.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    if main:
        (path / "main.py").write_text(main, encoding="utf-8")
    return path


def _bind(cfg: HelperConfig, kind: str, path: Path) -> None:
    names = {
        "beer": ("beer_sample.json", "beer_sample_dir"),
        "travel": ("travel_sample.json", "travel_sample_dir"),
    }
    filename, field = names[kind]
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    (cfg.state_dir / filename).write_text(
        json.dumps({field: str(path)}) + "\n",
        encoding="utf-8",
    )


def _sample(cfg: HelperConfig, sample: str) -> None:
    data = load_checklist(cfg)
    data["meta"] = {"goal": "single-agent", "sample": sample}
    save_checklist(cfg, data)


def _inject(cfg: HelperConfig, tmp_path: Path, **kwargs: object) -> dict:
    kwargs.setdefault("cwd", tmp_path)
    return inject_observer(cfg, **kwargs)  # type: ignore[arg-type]


def _calls(text: str, name: str) -> int:
    tree = ast.parse(text)
    return sum(
        1
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == name
    )


def _fn_source(text: str, name: str) -> str:
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return ast.get_source_segment(text, node) or ""
    return ""


class _Obs:
    def __init__(self) -> None:
        self.handlers: list[tuple[str, object]] = []

    def on(self, event: str, handler: object) -> None:
        self.handlers.append((event, handler))

    def on_any(self, handler: object) -> None:
        self.handlers.append(("*", handler))


class _Rt:
    def __init__(self) -> None:
        self.observer = _Obs()


def test_run_turn_app_is_registered_once(cfg: HelperConfig, tmp_path: Path) -> None:
    app = _zeus(tmp_path / "beer", _BEER_MAIN, password=_PASSWORD)
    decoy = app / ".venv" / "lib" / "bad.py"
    decoy.parent.mkdir(parents=True)
    decoy.write_text("async def turn():\n    await rt.agent.run_turn(q)\n", encoding="utf-8")
    modules = app / "node_modules" / "pkg" / "skip.py"
    modules.parent.mkdir(parents=True)
    modules.write_text("await rt.agent.run_turn(q)\n", encoding="utf-8")
    config_before = (app / "config.json").read_bytes()
    out = _inject(cfg, tmp_path, app_dir=str(app))
    text = (app / "main.py").read_text(encoding="utf-8")
    assert out["ok"] is True
    assert out["app_dir"] == str(app.resolve())
    assert out["written"] is True
    assert out["injected"] is True
    assert out["wire_required"] is False
    assert "Restart" in out["next_action"]
    assert _MARKER not in json.dumps(out)
    assert _PASSWORD not in json.dumps(out)
    assert "def register_observer" not in json.dumps(out)
    assert (app / "config.json").read_bytes() == config_before
    assert decoy.read_text(encoding="utf-8").count("register_observer") == 0
    assert _calls(text, "register_observer") == 1
    assert "Observer(" not in text
    runtime = _fn_source(text, "_runtime")
    assert "_runtime_obj = _build_runtime()" in runtime
    assert runtime.index("_build_runtime()") < runtime.index("register_observer(_runtime_obj)")
    assert "register_observer" not in _fn_source(text, "_build_runtime")
    assert "register_observer" not in _fn_source(text, "search")
    assert "register_observer" not in _fn_source(text, "list_beers")
    assert "rt.observer.on('run_start'" in _fn_source(text, "register_observer")
    assert "rt.observer.on_any" not in text
    snapshot = (app / "main.py").read_bytes()
    again = _inject(cfg, tmp_path, app_dir=str(app), events=["on_any"])
    assert again["written"] is False
    assert again["injected"] is True
    assert again["wire_required"] is False
    assert "Restart" in again["next_action"]
    assert (app / "main.py").read_bytes() == snapshot
    assert (app / "config.json").read_bytes() == config_before


def test_handler_logs_telemetry_and_does_not_touch_arguments(
    cfg: HelperConfig, tmp_path: Path
) -> None:
    app = _zeus(tmp_path / "beer", _BEER_MAIN)
    _inject(cfg, tmp_path, app_dir=str(app), events=["tool_call_planned", "zeus_result"])
    text = (app / "main.py").read_text(encoding="utf-8")
    handler_src = _fn_source(text, "register_observer")
    for banned in ("print", "Observer(", '["args"]', '["answer"]', '["password"]', "session_id"):
        assert banned not in handler_src
    setup_line = 'log = logging.getLogger("zeus.observer")'
    info_line = 'log.info("%s %s", event, fields)'
    assert setup_line in handler_src
    assert info_line in handler_src
    event_fn = handler_src.index("def _on_observer_event")
    bound = handler_src.index("rt.observer.on(")
    assert handler_src.index(setup_line) < bound
    assert info_line in handler_src[event_fn:bound]
    ns: dict[str, object] = {}
    exec(compile(text, str(app / "main.py"), "exec"), ns)  # noqa: S102
    rt = _Rt()
    ns["register_observer"](rt)  # type: ignore[operator]
    payload = {
        "args": {"q": "password=hunter2"},
        "answer": "the final answer",
        "prompt": "system prompt",
        "rows": [{"name": "doc-row"}],
        "password": "hunter2",
        "session_id": "sess-1",
        "name": "find",
        "status": 200,
        "req_id": "req-9",
        "duration_ms": 4,
        "round": 1,
    }
    snapshot = copy.deepcopy(payload)
    log = logging.getLogger("zeus.observer")
    assert log.level == logging.INFO
    assert len(log.handlers) == 1
    assert isinstance(log.handlers[0], logging.StreamHandler)
    assert log.propagate is False
    buffer = io.StringIO()
    log.handlers[0].setStream(buffer)
    assert [event for event, _handler in rt.observer.handlers] == [
        "tool_call_planned",
        "zeus_result",
    ]
    for _event, handler in rt.observer.handlers:
        handler("tool_call_planned", payload)  # type: ignore[operator]
    assert payload == snapshot
    logged = buffer.getvalue()
    assert "tool_call_planned" in logged
    assert "req-9" in logged
    assert "find" in logged
    for secret in ("hunter2", "sess-1", "the final answer", "system prompt", "doc-row"):
        assert secret not in logged


def test_on_any_uses_one_registration(cfg: HelperConfig, tmp_path: Path) -> None:
    app = _zeus(tmp_path / "beer", _BEER_MAIN)
    out = _inject(cfg, tmp_path, app_dir=str(app), events=["on_any"])
    text = (app / "main.py").read_text(encoding="utf-8")
    assert out["written"] is True
    assert "rt.observer.on_any(_on_observer_event)" in text
    assert "rt.observer.on('" not in text


def test_travel_registers_in_async_runner(cfg: HelperConfig, tmp_path: Path) -> None:
    app = _zeus(tmp_path / "travel", "")
    runner = app / "src" / "travel_planner" / "async_runner.py"
    factory = app / "src" / "travel_planner" / "runtime_factory.py"
    search = app / "src" / "travel_planner" / "search.py"
    runner.parent.mkdir(parents=True)
    runner.write_text(_TRAVEL_RUNNER, encoding="utf-8")
    factory.write_text(_TRAVEL_FACTORY, encoding="utf-8")
    search.write_text(_TRAVEL_SEARCH, encoding="utf-8")
    config_before = (app / "config.json").read_bytes()
    out = _inject(cfg, tmp_path, app_dir=str(app), events=["zeus_result"])
    assert out["written"] is True
    assert out["injected"] is True
    runner_text = runner.read_text(encoding="utf-8")
    startup = _fn_source(runner_text, "startup")
    assert startup.index("build_runtime()") < startup.index("register_observer(_runtime)")
    factory_text = factory.read_text(encoding="utf-8")
    assert "HttpxJobRuntime" in factory_text
    assert "register_observer" not in factory_text
    assert "register_observer(jobs)" not in runner_text
    assert "register_observer" not in search.read_text(encoding="utf-8")
    assert "register_observer" not in _fn_source(runner_text, "get_runtime")
    assert (app / "config.json").read_bytes() == config_before
    assert _calls(runner_text, "register_observer") == 1


def test_per_request_registers_inside_the_builder(
    cfg: HelperConfig, tmp_path: Path
) -> None:
    app = _zeus(tmp_path / "api", _PER_REQUEST)
    out = _inject(cfg, tmp_path, app_dir=str(app))
    text = (app / "main.py").read_text(encoding="utf-8")
    body = _fn_source(text, "answer")
    assert out["written"] is True
    assert body.index("rt.services.catalog =") < body.index("register_observer(rt)")
    assert body.index("register_observer(rt)") < body.index("run_turn")
    assert _calls(text, "register_observer") == 1
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "run_turn"
        ):
            assert "register_observer" not in ast.dump(node)


def test_lifespan_registers_after_ports(cfg: HelperConfig, tmp_path: Path) -> None:
    app = _zeus(tmp_path / "api", _LIFESPAN)
    out = _inject(cfg, tmp_path, app_dir=str(app), events=["round_end"])
    text = (app / "main.py").read_text(encoding="utf-8")
    lifespan = _fn_source(text, "lifespan")
    assert out["written"] is True
    assert lifespan.index("_wire_runtime(rt)") < lifespan.index("register_observer(rt)")
    assert "register_observer" not in _fn_source(text, "turn")
    assert "register_observer" not in _fn_source(text, "_wire_runtime")


def test_earliest_run_turn_is_the_insert_point(cfg: HelperConfig, tmp_path: Path) -> None:
    app = _zeus(tmp_path / "api", _TWO_TURNS)
    out = _inject(cfg, tmp_path, app_dir=str(app))
    text = (app / "main.py").read_text(encoding="utf-8")
    body = _fn_source(text, "answer")
    assert out["written"] is True
    assert body.count("run_turn") == 2
    assert body.index("rt.services.catalog =") < body.index("register_observer(rt)")
    assert body.index("register_observer(rt)") < body.index("run_turn")
    assert body.index("settings=cfg.settings") < body.index("await rt.agent.run_turn(question)")


def test_direct_only_app_is_wire_required(cfg: HelperConfig, tmp_path: Path) -> None:
    app = _zeus(tmp_path / "direct", _DIRECT_MAIN, password=_PASSWORD)
    before = (app / "main.py").read_bytes()
    config_before = (app / "config.json").read_bytes()
    out = _inject(cfg, tmp_path, app_dir=str(app))
    assert out["ok"] is False
    assert out["failure_class"] == "wire_required"
    assert out["written"] is False
    assert out["injected"] is False
    assert out["wire_required"] is True
    assert "Restart" in out["next_action"]
    assert "register_observer" in out["snippet"]
    assert "rt.observer.on" in out["snippet"]
    assert _DIRECT_MAIN not in out["snippet"]
    assert _PASSWORD not in json.dumps(out)
    assert (app / "main.py").read_bytes() == before
    assert (app / "config.json").read_bytes() == config_before


def test_non_zeus_path_writes_nothing(cfg: HelperConfig, tmp_path: Path) -> None:
    beer = _zeus(tmp_path / "beer", _BEER_MAIN)
    _bind(cfg, "beer", beer)
    _sample(cfg, "beer")
    notes = tmp_path / "notes"
    notes.mkdir()
    before = (beer / "main.py").read_bytes()
    out = _inject(cfg, tmp_path, app_dir=str(notes), cwd=beer)
    assert out["ok"] is False
    assert out["failure_class"] == "not_a_zeus_app"
    assert out["message"] == NOT_ZEUS_MESSAGE
    assert out["written"] is False
    assert out["injected"] is False
    assert out["wire_required"] is False
    assert (beer / "main.py").read_bytes() == before
    assert not (notes / "main.py").exists()


def _hide_zeus_client(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(sys.modules):
        if key == "zeus_client" or key.startswith("zeus_client."):
            monkeypatch.delitem(sys.modules, key, raising=False)
    real_import = builtins.__import__

    def blocked(
        name: str,
        globals: dict | None = None,
        locals: dict | None = None,
        fromlist: tuple = (),
        level: int = 0,
    ):
        if name == "zeus_client" or name.startswith("zeus_client."):
            existing = sys.modules.get(name)
            if existing is not None:
                return existing
            raise ImportError(name)
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", blocked)


def test_client_gate_follows_the_import(monkeypatch: pytest.MonkeyPatch) -> None:
    _hide_zeus_client(monkeypatch)
    assert _REAL_CLIENT() is False
    package = types.ModuleType("zeus_client")
    api = types.ModuleType("zeus_client.api")
    obs = types.ModuleType("zeus_client.api.observer")

    class _Observer:
        pass

    obs.Observer = _Observer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "zeus_client", package)
    monkeypatch.setitem(sys.modules, "zeus_client.api", api)
    monkeypatch.setitem(sys.modules, "zeus_client.api.observer", obs)
    assert _REAL_CLIENT() is True


def test_client_without_observer_writes_nothing(
    cfg: HelperConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _zeus(tmp_path / "beer", _BEER_MAIN, password=_PASSWORD)
    before = (app / "main.py").read_bytes()
    config_before = (app / "config.json").read_bytes()
    monkeypatch.setattr(observer_mod, "_client_has_observer", lambda: False)
    out = _inject(cfg, tmp_path, app_dir=str(app))
    assert out["ok"] is False
    assert out["failure_class"] == "observer_unavailable"
    assert "not_a_zeus_app" not in json.dumps(out)
    assert out["written"] is False
    assert out["injected"] is False
    assert out["wire_required"] is False
    assert "not edited" in out["next_action"]
    assert _PASSWORD not in json.dumps(out)
    assert "snippet" not in out
    assert (app / "main.py").read_bytes() == before
    assert (app / "config.json").read_bytes() == config_before


def test_checklist_sample_when_cwd_is_not_an_app(
    cfg: HelperConfig, tmp_path: Path
) -> None:
    beer = _zeus(tmp_path / "beer", _BEER_MAIN, password=_PASSWORD)
    _bind(cfg, "beer", beer)
    _sample(cfg, "beer")
    out = _inject(cfg, tmp_path, events=["final_answer"])
    assert out["ok"] is True
    assert out["sample"] == "beer"
    assert out["app_dir"] == str(beer.resolve())
    assert "register_observer(_runtime_obj)" in (beer / "main.py").read_text(encoding="utf-8")
    assert _PASSWORD not in json.dumps(out)


def test_missing_app_asks_and_writes_nothing(cfg: HelperConfig, tmp_path: Path) -> None:
    out = _inject(cfg, tmp_path, events=["run_start"])
    assert out["ok"] is False
    assert out["failure_class"] == "app_required"
    assert out["ask_user"]
    assert out["ask_user"][0]["question"] == "Which directory should receive the observer?"
    assert "inject_observer" in out["next_action"]
    assert "business rule" not in out["next_action"]
    assert "inject_business_rules" not in out["next_action"]
    assert out["written"] is False
    assert not (tmp_path / "config.json").exists()


def test_invalid_event_writes_nothing(cfg: HelperConfig, tmp_path: Path) -> None:
    app = _zeus(tmp_path / "beer", _BEER_MAIN)
    before = (app / "main.py").read_bytes()
    out = _inject(cfg, tmp_path, app_dir=str(app), events=["prompt_dump"])
    assert out["ok"] is False
    assert out["failure_class"] == "observer_event_invalid"
    assert out["written"] is False
    assert (app / "main.py").read_bytes() == before
