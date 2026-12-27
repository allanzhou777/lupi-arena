from __future__ import annotations

import math
import random
import time
from collections import Counter
from collections.abc import Mapping, Sequence

from lupi_arena.base import BaseBot
from lupi_arena.types import (
    MAX_FINITE_BID,
    MAX_FINITE_INT_BID,
    GameConfig,
    GameMode,
    HistoryVisibility,
    MatchResult,
    RoundResult,
)

SEAT_SEED_MIXER = 0x9E3779B97F4A7C15


def validate_bid(value: object, config: GameConfig) -> tuple[int | float | None, str | None]:
    if isinstance(value, bool):
        return None, "bool is not a valid bid"

    if config.mode == GameMode.INTEGER:
        if not isinstance(value, int):
            return None, f"expected int in INTEGER mode, got {type(value).__name__}"
        if value < 1:
            return None, f"int bid {value} must be >= 1"
        upper_int = int(config.max_value) if config.max_value is not None else MAX_FINITE_INT_BID
        if value > upper_int:
            return None, f"int bid {value} exceeds upper bound {upper_int}"
        return value, None

    if not isinstance(value, (int, float)):
        return None, f"expected float or int in FLOAT mode, got {type(value).__name__}"
    try:
        fval = float(value)
    except OverflowError:
        return None, "float bid overflowed IEEE-754 float64"
    if math.isnan(fval) or math.isinf(fval):
        return None, f"non-finite float bid: {fval}"
    upper_float = config.max_value if config.max_value is not None else MAX_FINITE_BID
    if fval <= 0.0 or fval > upper_float:
        return None, f"float bid {fval} out of range (0, {upper_float:g}]"

    if config.float_quantization is not None:
        q = config.float_quantization
        grid_idx = round(fval / q)
        quantized = grid_idx * q
        if grid_idx <= 0 or quantized > upper_float:
            return None, f"quantized float bid {quantized} out of range (0, {upper_float:g}]"
        return quantized, None

    return fval, None


def _collision_key(bid: float, config: GameConfig) -> int | float:
    if config.mode == GameMode.FLOAT and config.float_quantization is not None:
        return round(float(bid) / config.float_quantization)
    return bid


def score_round(
    valid_bids: Mapping[int, int | float],
    config: GameConfig,
) -> tuple[int | None, int | float | None, float]:
    if not valid_bids:
        return None, None, 0.0

    key_by_player = {pid: _collision_key(val, config) for pid, val in valid_bids.items()}
    counts = Counter(key_by_player.values())

    unique_candidates = [
        (valid_bids[pid], pid) for pid, key in key_by_player.items() if counts[key] == 1
    ]
    if not unique_candidates:
        return None, None, 0.0

    winning_bid, winner_id = min(unique_candidates, key=lambda pair: pair[0])
    return winner_id, winning_bid, float(winning_bid)


def _build_bot_round_view(
    full_result: RoundResult,
    pid: int,
    visibility: HistoryVisibility,
) -> RoundResult:
    if visibility == HistoryVisibility.FULL:
        return full_result

    own_score = {pid: full_result.cumulative_scores[pid]}
    if visibility == HistoryVisibility.ANONYMIZED:
        return RoundResult(
            round_index=full_result.round_index,
            bids={},
            anonymous_bids=full_result.anonymous_bids,
            winner_id=pid if full_result.winner_id == pid else None,
            winning_bid=full_result.winning_bid,
            points_awarded=full_result.points_awarded,
            cumulative_scores=own_score,
            forfeits={},
        )

    if visibility == HistoryVisibility.WINNER_ONLY:
        return RoundResult(
            round_index=full_result.round_index,
            bids={},
            anonymous_bids=(),
            winner_id=pid if full_result.winner_id == pid else None,
            winning_bid=full_result.winning_bid,
            points_awarded=full_result.points_awarded,
            cumulative_scores=own_score,
            forfeits={},
        )

    return RoundResult(
        round_index=full_result.round_index,
        bids={},
        anonymous_bids=(),
        winner_id=None,
        winning_bid=None,
        points_awarded=0.0,
        cumulative_scores=own_score,
        forfeits={},
    )


def _derive_seat_seed(match_rng: random.Random, seat_id: int) -> int:
    return match_rng.randrange(0, 2**63) ^ ((seat_id + 1) * SEAT_SEED_MIXER)


def run_match(
    seat_specs: Sequence[tuple[str, type[BaseBot]]],
    config: GameConfig,
    seed: int | None = 0,
    shuffle_seats: bool = True,
) -> MatchResult:
    if config.num_players is None:
        raise ValueError("GameConfig.num_players must be set when running a match")
    if len(seat_specs) != config.num_players:
        raise ValueError(f"Expected {config.num_players} seats, got {len(seat_specs)}")

    effective_seed = time.time_ns() if seed is None else seed
    match_rng = random.Random(effective_seed)
    ordered_specs = list(seat_specs)
    if shuffle_seats:
        match_rng.shuffle(ordered_specs)

    bot_config = config.for_bot_view()
    seat_families: dict[int, str] = {}
    bots: dict[int, BaseBot] = {}
    for pid, (family, bot_cls) in enumerate(ordered_specs):
        seat_families[pid] = family
        bots[pid] = bot_cls(
            player_id=pid,
            config=bot_config,
            seed=_derive_seat_seed(match_rng, pid),
        )

    cumulative_scores: dict[int, float] = {pid: 0.0 for pid in bots}
    round_wins: dict[int, int] = {pid: 0 for pid in bots}
    forfeit_counts: dict[int, int] = {pid: 0 for pid in bots}
    hook_errors: dict[int, int] = {pid: 0 for pid in bots}
    rounds: list[RoundResult] = []

    for r in range(config.num_rounds):
        valid_bids: dict[int, int | float] = {}
        all_bids: dict[int, int | float | None] = {}
        forfeits: dict[int, str] = {}
        bid_elapsed_ms: dict[int, float] = {}

        for pid, bot in bots.items():
            t0 = time.perf_counter()
            try:
                raw_bid = bot.bid(r)
            except Exception as exc:
                forfeits[pid] = f"exception: {type(exc).__name__}: {exc}"
                forfeit_counts[pid] += 1
                all_bids[pid] = None
                bid_elapsed_ms[pid] = (time.perf_counter() - t0) * 1000.0
                continue
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            bid_elapsed_ms[pid] = elapsed_ms

            if elapsed_ms > config.round_timeout_ms:
                forfeits[pid] = (
                    f"timeout: {elapsed_ms:.2f}ms > {config.round_timeout_ms:.2f}ms"
                )
                forfeit_counts[pid] += 1
                all_bids[pid] = None
                continue

            normalized, err = validate_bid(raw_bid, config)
            if err is not None or normalized is None:
                forfeits[pid] = err or "invalid bid"
                forfeit_counts[pid] += 1
                all_bids[pid] = None
                continue

            valid_bids[pid] = normalized
            all_bids[pid] = normalized

        winner_id, winning_bid, points = score_round(valid_bids, config)
        if winner_id is not None:
            cumulative_scores[winner_id] += points
            round_wins[winner_id] += 1

        full_result = RoundResult(
            round_index=r,
            bids=all_bids,
            anonymous_bids=tuple(sorted(valid_bids.values())),
            winner_id=winner_id,
            winning_bid=winning_bid,
            points_awarded=points,
            cumulative_scores=cumulative_scores,
            forfeits=forfeits,
        )
        rounds.append(full_result)

        for pid, bot in bots.items():
            bot_view = _build_bot_round_view(full_result, pid, config.history_visibility)
            t0 = time.perf_counter()
            try:
                bot.on_round_end(bot_view)
            except Exception:
                hook_errors[pid] += 1
                continue
            hook_ms = (time.perf_counter() - t0) * 1000.0
            if bid_elapsed_ms[pid] + hook_ms > config.round_timeout_ms:
                hook_errors[pid] += 1

    return MatchResult(
        config=config,
        seat_families=seat_families,
        final_scores=cumulative_scores,
        round_wins=round_wins,
        forfeit_counts=forfeit_counts,
        hook_errors=hook_errors,
        rounds=tuple(rounds),
        seed=effective_seed,
    )
