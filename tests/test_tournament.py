from __future__ import annotations

import json
import random

from bots.baselines import FixedMidBot, MinValueBot, UniformRandomBot
from lupi_arena.cli import main as cli_main
from lupi_arena.metrics import summarize_by_split, summarize_tournament
from lupi_arena.tournament import (
    TournamentConfig,
    build_variant_matrix,
    generate_splits,
    run_tournament,
)
from lupi_arena.types import GameConfig, GameMode


def test_generate_splits_stratified_two_families() -> None:
    rng = random.Random(0)
    splits = generate_splits(
        family_names=["astra_high", "neon_high"],
        num_players=5,
        split_mode="stratified",
        matches_per_split=3,
        num_matches=0,
        rng=rng,
    )
    assert len(splits) == 12
    for s in splits:
        assert s["astra_high"] >= 1 and s["neon_high"] >= 1
        assert s["astra_high"] + s["neon_high"] == 5


def test_generate_splits_single_family_self_play() -> None:
    rng = random.Random(0)
    splits = generate_splits(
        family_names=["baseline_uniform"],
        num_players=5,
        split_mode="stratified",
        matches_per_split=4,
        num_matches=0,
        rng=rng,
    )
    assert splits == [{"baseline_uniform": 5}] * 4


def test_generate_splits_random_guarantees_each_family() -> None:
    rng = random.Random(7)
    splits = generate_splits(
        family_names=["astra_high", "claude", "neon_high"],
        num_players=5,
        split_mode="random",
        matches_per_split=0,
        num_matches=25,
        rng=rng,
    )
    assert len(splits) == 25
    for s in splits:
        assert all(v >= 1 for v in s.values())
        assert sum(s.values()) == 5


def test_build_variant_matrix_produces_8_integer_variants() -> None:
    configs = build_variant_matrix(num_players=5, num_rounds=20, cap_value=100.0)
    assert len(configs) == 8
    assert all(c.mode == GameMode.INTEGER for c in configs)
    assert len({c.variant_label for c in configs}) == 8


def test_tournament_across_all_8_variants() -> None:
    families = {
        "mid": FixedMidBot,
        "uniform": UniformRandomBot,
    }
    for cfg in build_variant_matrix(num_players=5, num_rounds=15, cap_value=50.0):
        tcfg = TournamentConfig(
            game=cfg,
            split_mode="stratified",
            matches_per_split=1,
            seed=42,
        )
        results = run_tournament(families, tcfg)
        assert len(results) == 4
        summary = summarize_tournament(results)
        assert summary["mid"].forfeit_rate == 0.0
        assert summary["uniform"].forfeit_rate == 0.0
        assert summary["mid"].hook_error_rate == 0.0
        assert summary["uniform"].hook_error_rate == 0.0
        assert 1.0 <= summary["uniform"].mean_rank <= 5.0
        assert summary["uniform"].se_score_per_seat >= 0.0


def test_cli_json_output(tmp_path) -> None:
    out_file = tmp_path / "results.json"
    code = cli_main(
        [
            "--bot",
            "bots.baselines:MinValueBot",
            "--bot",
            "bots.baselines:UniformRandomBot",
            "--players",
            "3",
            "--rounds",
            "10",
            "--matches-per-split",
            "1",
            "--output",
            str(out_file),
        ]
    )
    assert code == 0
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert len(payload) == 1
    assert set(payload[0]["overall"].keys()) == {"baseline_min", "baseline_uniform"}


def test_unbounded_integer_tournament_zero_forfeits() -> None:
    families = {
        "min": MinValueBot,
        "uniform": UniformRandomBot,
    }
    cfg = GameConfig(mode=GameMode.INTEGER, num_players=5, num_rounds=15, max_value=None)
    tcfg = TournamentConfig(game=cfg, split_mode="random", num_matches=6, seed=1)
    results = run_tournament(families, tcfg)
    summary = summarize_tournament(results)
    assert summary["min"].forfeit_rate == 0.0
    assert summary["uniform"].forfeit_rate == 0.0
    assert len(summarize_by_split(results)) >= 1


def test_cli_float_mode_and_quantization(tmp_path) -> None:
    out_file = tmp_path / "float_results.json"
    code = cli_main(
        [
            "--bot",
            "bots.baselines:MinValueBot",
            "--bot",
            "bots.baselines:UniformRandomBot",
            "--mode",
            "float",
            "--quantization",
            "0.5",
            "--players",
            "3",
            "--rounds",
            "5",
            "--matches-per-split",
            "1",
            "--output",
            str(out_file),
        ]
    )
    assert code == 0
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload[0]["variant"].startswith("float|")
