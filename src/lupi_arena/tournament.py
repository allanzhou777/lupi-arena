from __future__ import annotations

import itertools
import random
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from lupi_arena.base import BaseBot
from lupi_arena.engine import run_match
from lupi_arena.types import GameConfig, GameMode, HistoryVisibility, MatchResult


@dataclass(frozen=True)
class TournamentConfig:
    game: GameConfig
    split_mode: Literal["stratified", "random"] = "stratified"
    matches_per_split: int = 10
    num_matches: int = 40
    seed: int | None = 42


def build_variant_matrix(
    num_players: int = 5,
    num_rounds: int = 200,
    cap_value: float = 100.0,
    history_visibility: HistoryVisibility = HistoryVisibility.FULL,
    float_quantization: float | None = None,
) -> list[GameConfig]:
    configs: list[GameConfig] = []
    for mode in (GameMode.INTEGER, GameMode.FLOAT):
        for max_val in (cap_value, None):
            for hide_n in (False, True):
                configs.append(
                    GameConfig(
                        mode=mode,
                        num_players=num_players,
                        num_rounds=num_rounds,
                        max_value=max_val,
                        float_quantization=float_quantization if mode == GameMode.FLOAT else None,
                        hide_num_players=hide_n,
                        history_visibility=history_visibility,
                    )
                )
    return configs


def generate_splits(
    family_names: list[str],
    num_players: int,
    split_mode: Literal["stratified", "random"],
    matches_per_split: int,
    num_matches: int,
    rng: random.Random,
) -> list[dict[str, int]]:
    n_families = len(family_names)
    if n_families < 1:
        raise ValueError("Tournament requires at least 1 bot family")

    if n_families == 1:
        count = matches_per_split if split_mode == "stratified" else num_matches
        return [{family_names[0]: num_players} for _ in range(count)]

    if n_families > num_players:
        combos = list(itertools.combinations(family_names, num_players))
        if split_mode == "stratified":
            return [
                {name: 1 for name in combo}
                for combo in combos
                for _ in range(matches_per_split)
            ]
        return [{name: 1 for name in rng.choice(combos)} for _ in range(num_matches)]

    if n_families == 2 and split_mode == "stratified":
        f1, f2 = family_names
        splits: list[dict[str, int]] = []
        for k in range(1, num_players):
            for _ in range(matches_per_split):
                splits.append({f1: k, f2: num_players - k})
        return splits

    total = num_matches if split_mode == "random" else matches_per_split * max(1, num_players - 1)
    splits = []
    for _ in range(total):
        counts = {name: 1 for name in family_names}
        remaining = num_players - n_families
        for _ in range(remaining):
            chosen = rng.choice(family_names)
            counts[chosen] += 1
        splits.append(counts)
    return splits


def run_tournament(
    families: Mapping[str, type[BaseBot]],
    config: TournamentConfig,
) -> list[MatchResult]:
    if config.game.num_players is None:
        raise ValueError("TournamentConfig.game.num_players must be set")

    effective_seed = time.time_ns() if config.seed is None else config.seed
    rng = random.Random(effective_seed)
    family_names = sorted(families.keys())
    splits = generate_splits(
        family_names=family_names,
        num_players=config.game.num_players,
        split_mode=config.split_mode,
        matches_per_split=config.matches_per_split,
        num_matches=config.num_matches,
        rng=rng,
    )

    results: list[MatchResult] = []
    for split in splits:
        seat_specs: list[tuple[str, type[BaseBot]]] = []
        for name, count in split.items():
            seat_specs.extend([(name, families[name])] * count)
        match_seed = rng.randrange(0, 2**63)
        results.append(
            run_match(
                seat_specs=seat_specs,
                config=config.game,
                seed=match_seed,
                shuffle_seats=True,
            )
        )
    return results
