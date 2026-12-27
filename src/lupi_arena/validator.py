from __future__ import annotations

import ast
import copy
import inspect
import sys
from dataclasses import dataclass
from pathlib import Path

from lupi_arena.base import BaseBot
from lupi_arena.engine import run_match
from lupi_arena.tournament import build_variant_matrix
from lupi_arena.types import GameConfig, GameMode, HistoryVisibility

FORBIDDEN_MODULES: frozenset[str] = frozenset(
    {
        "anthropic",
        "ctypes",
        "gc",
        "google",
        "http",
        "httpx",
        "importlib",
        "inspect",
        "jax",
        "multiprocessing",
        "numpy",
        "openai",
        "os",
        "pathlib",
        "pickle",
        "requests",
        "scipy",
        "shutil",
        "signal",
        "sklearn",
        "socket",
        "subprocess",
        "sys",
        "tensorflow",
        "threading",
        "time",
        "torch",
        "urllib",
    }
)

FORBIDDEN_BUILTINS: frozenset[str] = frozenset(
    {
        "__import__",
        "compile",
        "eval",
        "exec",
        "globals",
        "locals",
        "open",
        "vars",
    }
)


@dataclass(frozen=True)
class ValidationReport:
    bot_name: str
    passed: bool
    failures: tuple[str, ...]


def _snapshot_mapping(namespace: dict[str, object]) -> dict[str, object]:
    snapshot: dict[str, object] = {}
    for key, val in namespace.items():
        if key.startswith("__") or callable(val) or inspect.ismodule(val) or inspect.isclass(val):
            continue
        try:
            cloned = copy.deepcopy(val)
            snapshot[key] = cloned if cloned == val else repr(val)
        except Exception:
            snapshot[key] = repr(val)
    return snapshot


def check_source_file(path: Path) -> list[str]:
    if not path.exists():
        return []

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in FORBIDDEN_MODULES:
                    violations.append(f"forbidden import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".", 1)[0]
                if root in FORBIDDEN_MODULES:
                    violations.append(f"forbidden import: {node.module}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_BUILTINS:
                violations.append(f"forbidden builtin call: {node.func.id}()")
            elif (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "random"
                and node.func.attr != "Random"
            ):
                violations.append(f"global random call: random.{node.func.attr}() (use self.rng)")

    return sorted(set(violations))


def _check_source_ast(bot_cls: type[BaseBot]) -> list[str]:
    try:
        source_path = inspect.getsourcefile(bot_cls)
    except (TypeError, OSError):
        return []
    if source_path is None:
        return []
    return check_source_file(Path(source_path))


def validate_bot_class(
    bot_cls: type[BaseBot],
    num_players: int = 5,
    num_rounds: int = 25,
    check_source: bool = True,
) -> ValidationReport:
    failures: list[str] = []
    name = getattr(bot_cls, "family_name", bot_cls.__name__)

    if not name or name == "unnamed":
        failures.append("family_name must be overridden to a non-empty model identifier")

    if check_source:
        failures.extend(_check_source_ast(bot_cls))

    before_cls_attrs = _snapshot_mapping(dict(bot_cls.__dict__))
    mod = sys.modules.get(bot_cls.__module__)
    before_mod_attrs = _snapshot_mapping(dict(mod.__dict__)) if mod is not None else {}

    for cfg in build_variant_matrix(num_players=num_players, num_rounds=num_rounds):
        res = run_match([(name, bot_cls)] * num_players, cfg, seed=101)
        if res.init_errors:
            failures.append(f"{cfg.variant_label}: init errors {list(res.init_errors.values())}")
        total_forfeits = sum(res.forfeit_counts.values())
        total_hook_errors = sum(res.hook_errors.values())
        if total_forfeits > 0:
            failures.append(f"{cfg.variant_label}: {total_forfeits} bid forfeits")
        if total_hook_errors > 0:
            failures.append(f"{cfg.variant_label}: {total_hook_errors} hook errors/timeouts")

    for vis in HistoryVisibility:
        cfg = GameConfig(
            mode=GameMode.INTEGER,
            num_players=num_players,
            num_rounds=num_rounds,
            max_value=100.0,
            hide_num_players=True,
            history_visibility=vis,
        )
        res = run_match([(name, bot_cls)] * num_players, cfg, seed=202)
        if (
            res.init_errors
            or sum(res.forfeit_counts.values()) > 0
            or sum(res.hook_errors.values()) > 0
        ):
            failures.append(f"visibility={vis.value}: non-zero init/bid/hook errors")

    repro_cfg = GameConfig(mode=GameMode.INTEGER, num_players=3, num_rounds=20, max_value=50.0)
    run_a = run_match([(name, bot_cls)] * 3, repro_cfg, seed=777)
    run_b = run_match([(name, bot_cls)] * 3, repro_cfg, seed=777)
    if run_a.final_scores != run_b.final_scores:
        failures.append("non-deterministic under fixed seed (use self.rng instead of global RNG)")

    after_cls_attrs = _snapshot_mapping(dict(bot_cls.__dict__))
    if before_cls_attrs != after_cls_attrs:
        failures.append("mutated class-level attributes during match (shared state forbidden)")

    if mod is not None:
        after_mod_attrs = _snapshot_mapping(dict(mod.__dict__))
        if before_mod_attrs != after_mod_attrs:
            failures.append("mutated module-level globals during match (shared state forbidden)")

    return ValidationReport(bot_name=name, passed=len(failures) == 0, failures=tuple(failures))
