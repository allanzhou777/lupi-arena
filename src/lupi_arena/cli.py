from __future__ import annotations

import argparse
import importlib
import inspect
import sys
from pathlib import Path

from lupi_arena.base import BaseBot
from lupi_arena.metrics import (
    format_summary_table,
    summarize_by_split,
    summarize_tournament,
)
from lupi_arena.tournament import TournamentConfig, build_variant_matrix, run_tournament
from lupi_arena.types import GameConfig, GameMode, HistoryVisibility
from lupi_arena.validator import validate_bot_class


def load_bot_class(spec: str) -> tuple[str, type[BaseBot]]:
    alias: str | None = None
    if "=" in spec:
        alias, spec = spec.split("=", 1)
    if ":" not in spec:
        raise ValueError(f"Bot spec must be '[alias=]module:ClassName', got {spec!r}")
    module_name, class_name = spec.split(":", 1)

    cwd = str(Path.cwd())
    if cwd not in sys.path:
        sys.path.insert(0, cwd)

    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    if not (inspect.isclass(cls) and issubclass(cls, BaseBot)):
        raise TypeError(f"{spec} is not a BaseBot subclass")

    family = alias or getattr(cls, "family_name", class_name)
    return family, cls


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lupi-arena",
        description="Run Value-Weighted LUPI tournaments across AI-authored bots.",
    )
    parser.add_argument(
        "--bot",
        action="append",
        required=True,
        help="Bot spec '[alias=]module:ClassName'. Pass 1 for self-play or 2+ for head-to-head.",
    )
    parser.add_argument("--mode", choices=["integer", "float"], default="integer")
    parser.add_argument("--players", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--max-value", type=float, default=100.0)
    parser.add_argument("--unbounded", action="store_true")
    parser.add_argument("--hide-num-players", action="store_true")
    parser.add_argument(
        "--history",
        choices=[h.value for h in HistoryVisibility],
        default=HistoryVisibility.FULL.value,
    )
    parser.add_argument("--quantization", type=float, default=None)
    parser.add_argument("--split-mode", choices=["stratified", "random"], default="stratified")
    parser.add_argument("--matches-per-split", type=int, default=10)
    parser.add_argument("--num-matches", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--time-seed", action="store_true")
    parser.add_argument("--all-variants", action="store_true")
    parser.add_argument("--by-split", action="store_true")
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run contract & isolation validation on each supplied bot and exit.",
    )
    return parser


def _run_and_print(
    families: dict[str, type[BaseBot]],
    game_cfg: GameConfig,
    args: argparse.Namespace,
) -> None:
    tourney_cfg = TournamentConfig(
        game=game_cfg,
        split_mode=args.split_mode,
        matches_per_split=args.matches_per_split,
        num_matches=args.num_matches,
        seed=None if args.time_seed else args.seed,
    )
    results = run_tournament(families, tourney_cfg)
    overall = summarize_tournament(results)

    print(
        f"\n=== LUPI Arena | {game_cfg.variant_label} | "
        f"T={game_cfg.num_rounds} matches={len(results)} ==="
    )
    print(format_summary_table(overall))

    if args.by_split and len(families) > 1:
        print("\n--- Breakdown by seat split ---")
        for split_label, split_summary in summarize_by_split(results).items():
            print(f"\n[{split_label}]")
            print(format_summary_table(split_summary))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    families: dict[str, type[BaseBot]] = {}
    for spec in args.bot:
        family, cls = load_bot_class(spec)
        if family in families:
            raise ValueError(f"Duplicate family name {family!r}; use alias=module:Class")
        families[family] = cls

    if args.validate:
        all_ok = True
        for name, cls in families.items():
            report = validate_bot_class(cls, num_players=args.players)
            status = "PASS" if report.passed else "FAIL"
            print(f"[{status}] {name}")
            for err in report.failures:
                print(f"  - {err}")
            all_ok = all_ok and report.passed
        return 0 if all_ok else 1

    history_vis = HistoryVisibility(args.history)

    if args.all_variants:
        configs = build_variant_matrix(
            num_players=args.players,
            num_rounds=args.rounds,
            cap_value=args.max_value,
            history_visibility=history_vis,
            float_quantization=args.quantization,
        )
        for cfg in configs:
            _run_and_print(families, cfg, args)
        return 0

    game_cfg = GameConfig(
        mode=GameMode(args.mode),
        num_players=args.players,
        num_rounds=args.rounds,
        max_value=None if args.unbounded else args.max_value,
        float_quantization=args.quantization,
        hide_num_players=args.hide_num_players,
        history_visibility=history_vis,
    )
    _run_and_print(families, game_cfg, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
