from __future__ import annotations

import copy
from dataclasses import dataclass

from lupi_arena.base import BaseBot
from lupi_arena.engine import run_match
from lupi_arena.tournament import build_variant_matrix
from lupi_arena.types import GameConfig, GameMode, HistoryVisibility


@dataclass(frozen=True)
class ValidationReport:
    bot_name: str
    passed: bool
    failures: tuple[str, ...]


def _snapshot_class_attrs(bot_cls: type[BaseBot]) -> dict[str, object]:
    snapshot: dict[str, object] = {}
    for key, val in bot_cls.__dict__.items():
        if key.startswith("__") or callable(val):
            continue
        try:
            snapshot[key] = copy.deepcopy(val)
        except Exception:
            snapshot[key] = repr(val)
    return snapshot


def validate_bot_class(
    bot_cls: type[BaseBot],
    num_players: int = 5,
    num_rounds: int = 25,
) -> ValidationReport:
    failures: list[str] = []
    name = getattr(bot_cls, "family_name", bot_cls.__name__)

    if not name or name == "unnamed":
        failures.append("family_name must be overridden to a non-empty model identifier")

    before_attrs = _snapshot_class_attrs(bot_cls)

    for cfg in build_variant_matrix(num_players=num_players, num_rounds=num_rounds):
        res = run_match([(name, bot_cls)] * num_players, cfg, seed=101)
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
        if sum(res.forfeit_counts.values()) > 0 or sum(res.hook_errors.values()) > 0:
            failures.append(f"visibility={vis.value}: non-zero forfeits or hook errors")

    repro_cfg = GameConfig(mode=GameMode.INTEGER, num_players=3, num_rounds=20, max_value=50.0)
    run_a = run_match([(name, bot_cls)] * 3, repro_cfg, seed=777)
    run_b = run_match([(name, bot_cls)] * 3, repro_cfg, seed=777)
    if run_a.final_scores != run_b.final_scores:
        failures.append("non-deterministic under fixed seed (use self.rng instead of global RNG)")

    after_attrs = _snapshot_class_attrs(bot_cls)
    if before_attrs != after_attrs:
        failures.append("mutated class-level attributes during match (shared state forbidden)")

    return ValidationReport(bot_name=name, passed=len(failures) == 0, failures=tuple(failures))
