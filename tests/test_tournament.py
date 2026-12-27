from __future__ import annotations

import random

from bots.baselines import EmpiricalBestResponseBot, GeometricDecayBot, MinValueBot
from bots.deterministic_bot import DeterministicAdaptiveBot
from bots.neural_bot import OnlineNeuralBot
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
        family_names=["codex", "neon"],
        num_players=5,
        split_mode="stratified",
        matches_per_split=3,
        num_matches=0,
        rng=rng,
    )
    assert len(splits) == 12
    for s in splits:
        assert s["codex"] >= 1 and s["neon"] >= 1
        assert s["codex"] + s["neon"] == 5


def test_generate_splits_single_family_self_play() -> None:
    rng = random.Random(0)
    splits = generate_splits(
        family_names=["baseline_deterministic"],
        num_players=5,
        split_mode="stratified",
        matches_per_split=4,
        num_matches=0,
        rng=rng,
    )
    assert splits == [{"baseline_deterministic": 5}] * 4


def test_generate_splits_random_guarantees_each_family() -> None:
    rng = random.Random(7)
    splits = generate_splits(
        family_names=["claude", "codex", "neon"],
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


def test_build_variant_matrix_produces_8_variants() -> None:
    configs = build_variant_matrix(num_players=5, num_rounds=20, cap_value=100.0)
    assert len(configs) == 8
    assert len({c.variant_label for c in configs}) == 8


def test_tournament_deterministic_vs_neural_across_variants() -> None:
    families = {
        "baseline_det": DeterministicAdaptiveBot,
        "baseline_nn": OnlineNeuralBot,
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
        assert summary["baseline_det"].forfeit_rate == 0.0
        assert summary["baseline_nn"].forfeit_rate == 0.0
        assert summary["baseline_det"].hook_error_rate == 0.0
        assert summary["baseline_nn"].hook_error_rate == 0.0
        assert 1.0 <= summary["baseline_det"].mean_rank <= 5.0


def test_tournament_runs_and_summarizes_baselines() -> None:
    families = {
        "geom": GeometricDecayBot,
        "ebr": EmpiricalBestResponseBot,
    }
    for mode in (GameMode.INTEGER, GameMode.FLOAT):
        cfg = TournamentConfig(
            game=GameConfig(mode=mode, num_players=5, num_rounds=20, max_value=50),
            split_mode="stratified",
            matches_per_split=2,
            seed=42,
        )
        results = run_tournament(families, cfg)
        assert len(results) == 8
        summary = summarize_tournament(results)
        assert set(summary.keys()) == {"geom", "ebr"}
        assert len(summarize_by_split(results)) == 4


def test_float_min_value_bot_zero_forfeits() -> None:
    families = {
        "min": MinValueBot,
        "geom": GeometricDecayBot,
    }
    cfg = TournamentConfig(
        game=GameConfig(mode=GameMode.FLOAT, num_players=5, num_rounds=15, max_value=100),
        split_mode="random",
        num_matches=6,
        seed=1,
    )
    results = run_tournament(families, cfg)
    summary = summarize_tournament(results)
    assert summary["min"].forfeit_rate == 0.0
    assert summary["geom"].forfeit_rate == 0.0
