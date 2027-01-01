from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import itertools
import json
import math
import os
import random
import statistics
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from bots.baselines import UniformRandomBot
from bots.reference_bots import REFERENCE_BOT_CLASSES
from lupi_arena.base import BaseBot
from lupi_arena.engine import run_match
from lupi_arena.types import GameConfig, GameMode, HistoryVisibility
from lupi_arena.validator import validate_bot_class

BOOTSTRAP_SAMPLES = 400
BOOTSTRAP_ITERATIONS = 70


@dataclass(frozen=True)
class PairArenaSpec:
    arena_id: str
    title: str
    short_title: str
    subtitle: str
    num_players: int
    max_value: int
    num_rounds: int
    splits_per_pair: tuple[tuple[int, int], ...]
    matches_per_split: int
    seed: int


@dataclass(frozen=True)
class TableArenaSpec:
    arena_id: str
    title: str
    short_title: str
    subtitle: str
    table_size: int
    max_value: int
    num_rounds: int
    num_matches: int
    seed: int


TABLE_ARENAS: tuple[TableArenaSpec, ...] = (
    TableArenaSpec(
        arena_id="melee_10p_100",
        title="10P Arena (M=100)",
        short_title="10P (100)",
        subtitle=(
            "Balanced 10-bot tables (0 clones) sampled from the full pool "
            "(10 LLMs + 8 reference bots, M=100, T=150, 900 matches = 500/bot)"
        ),
        table_size=10,
        max_value=100,
        num_rounds=150,
        num_matches=900,
        seed=5005,
    ),
    TableArenaSpec(
        arena_id="melee_10p_1000",
        title="10P Arena (M=1000)",
        short_title="10P (1000)",
        subtitle=(
            "Balanced 10-bot tables (0 clones) sampled from the full pool "
            "(10 LLMs + 8 reference bots, M=1000, T=150, 900 matches = 500/bot)"
        ),
        table_size=10,
        max_value=1000,
        num_rounds=150,
        num_matches=900,
        seed=5015,
    ),
    TableArenaSpec(
        arena_id="subset_5p_100",
        title="5P 0-Clone (M=100)",
        short_title="5P 0-Clone",
        subtitle=(
            "Balanced 5-bot tables (0 clones) sampled from the full pool "
            "(10 LLMs + 8 reference bots, M=100, T=150, 1,080 matches = 300/bot)"
        ),
        table_size=5,
        max_value=100,
        num_rounds=150,
        num_matches=1080,
        seed=3005,
    ),
)

PAIR_ARENAS: tuple[PairArenaSpec, ...] = (
    PairArenaSpec(
        arena_id="standard_5p",
        title="5P Multi-Seat (M=100)",
        short_title="5P Multi-Seat",
        subtitle=(
            "Classic 5-seat LUPI with clones (M=100, T=150, mirrored 1v4/2v3/3v2/4v1 splits "
            "across all 153 pairs, 6 matches/split = 3,672 matches)"
        ),
        num_players=5,
        max_value=100,
        num_rounds=150,
        splits_per_pair=((1, 4), (2, 3), (3, 2), (4, 1)),
        matches_per_split=6,
        seed=1001,
    ),
)

MODEL_METADATA: dict[str, dict[str, object]] = {
    "opus_5_6_high": {
        "display_name": "Claude Opus 5.6 (High)",
        "short_name": "Opus 5.6 H",
        "provider": "Anthropic",
        "family": "opus_5_6",
        "family_label": "Claude Opus 5.6",
        "effort": "High",
        "is_reference": False,
        "strategy_tag": "Synchronized Coalition + Seat Forecaster",
        "blurb": (
            "13-class engine combining Poisson equilibrium, decayed per-seat forecasting, "
            "synchronized PublicDice, covert fellow verification, and coordinated denial/pair placement."
        ),
    },
    "opus_5_6_low": {
        "display_name": "Claude Opus 5.6 (Low)",
        "short_name": "Opus 5.6 L",
        "provider": "Anthropic",
        "family": "opus_5_6",
        "family_label": "Claude Opus 5.6",
        "effort": "Low",
        "is_reference": False,
        "strategy_tag": "Exact/Poisson Nash + Joint Planner",
        "blurb": (
            "Modular 6-class bot pairing exact & Poisson symmetric Nash priors with covert "
            "handshake detection and joint coalition reply planning."
        ),
    },
    "sonnet_5_6_high": {
        "display_name": "Claude Sonnet 5.6 (High)",
        "short_name": "Sonnet 5.6 H",
        "provider": "Anthropic",
        "family": "sonnet_5_6",
        "family_label": "Claude Sonnet 5.6",
        "effort": "High",
        "is_reference": False,
        "strategy_tag": "Concave-Utility Solo + Team Optimizer",
        "blurb": (
            "Field-belief tracker with covert clone identification, team lockout planning when "
            "in majority, and concave-utility (v^0.5) empirical margin optimization in 0-clone tables."
        ),
    },
    "sonnet_5_6_low": {
        "display_name": "Claude Sonnet 5.6 (Low)",
        "short_name": "Sonnet 5.6 L",
        "provider": "Anthropic",
        "family": "sonnet_5_6",
        "family_label": "Claude Sonnet 5.6",
        "effort": "Low",
        "is_reference": False,
        "strategy_tag": "Equilibrium Prior + Scenario Best-Response",
        "blurb": (
            "Compact equilibrium solver paired with scenario-based empirical best-response and "
            "lead-protecting jackpot logic without clone handshakes."
        ),
    },
    "helium_high": {
        "display_name": "Gemini Helium (High)",
        "short_name": "Helium H",
        "provider": "Google",
        "family": "helium",
        "family_label": "Gemini Helium",
        "effort": "High",
        "is_reference": False,
        "strategy_tag": "SplitMix64 Handshake + Majority Lockout",
        "blurb": (
            "Exact symmetric Nash solver with covert SplitMix64 handshake tags, explicit "
            "majority/minority coalition planners, and anti-counter detection."
        ),
    },
    "helium_low": {
        "display_name": "Gemini Helium (Low)",
        "short_name": "Helium L",
        "provider": "Google",
        "family": "helium",
        "family_label": "Gemini Helium",
        "effort": "Low",
        "is_reference": False,
        "strategy_tag": "Decaying Prior + Empirical Best-Response",
        "blurb": (
            "Lightweight decaying prior with straightforward empirical best-response over "
            "observed opponent bids."
        ),
    },
    "neon_high": {
        "display_name": "Gemini Neon (High)",
        "short_name": "Neon H",
        "provider": "Google",
        "family": "neon",
        "family_label": "Gemini Neon",
        "effort": "High",
        "is_reference": False,
        "strategy_tag": "Exact GTO + Synchronized Coalition Optimizer",
        "blurb": (
            "1,668-line integer engine pairing exact N=3/general GTO solvers, per-player enemy "
            "profile forecasting, covert handshake detection, and dense/sparse coalition slot optimization."
        ),
    },
    "neon_low": {
        "display_name": "Gemini Neon (Low)",
        "short_name": "Neon L",
        "provider": "Google",
        "family": "neon",
        "family_label": "Gemini Neon",
        "effort": "Low",
        "is_reference": False,
        "strategy_tag": "Poisson GTO + Adaptive Best-Response",
        "blurb": (
            "Poisson GTO prior blended with full-history empirical best-response and "
            "multi-armed bandit fallback."
        ),
    },
    "astra_high": {
        "display_name": "GPT-6.3 Astra (High)",
        "short_name": "Astra H",
        "provider": "OpenAI",
        "family": "astra",
        "family_label": "GPT-6.3 Astra",
        "effort": "High",
        "is_reference": False,
        "strategy_tag": "Signaling + High-EV Replay Planner",
        "blurb": (
            "Compact 254-line bot with covert signaling and replay-mask utility maximization "
            "that aggressively hunts high-value collision snipes."
        ),
    },
    "astra_low": {
        "display_name": "GPT-6.3 Astra (Low)",
        "short_name": "Astra L",
        "provider": "OpenAI",
        "family": "astra",
        "family_label": "GPT-6.3 Astra",
        "effort": "Low",
        "is_reference": False,
        "strategy_tag": "Minimalist Empirical Best-Response",
        "blurb": (
            "Ultra-compact 99-line empirical best-response sampler with no Nash solver or "
            "coalition signaling."
        ),
    },
    "baseline_uniform": {
        "display_name": "Ref: Uniform Random",
        "short_name": "Ref Uniform",
        "provider": "Reference",
        "family": "baseline_uniform",
        "family_label": "Ref: Uniform Random",
        "effort": "Baseline",
        "is_reference": True,
        "strategy_tag": "Uniform [1, M]",
        "blurb": "Draws uniformly at random from 1..M each round with zero state or modeling.",
    },
    "ref_low_random": {
        "display_name": "Ref: Low-Band Random",
        "short_name": "Ref Low-Rand",
        "provider": "Reference",
        "family": "ref_low_random",
        "family_label": "Ref: Low-Band Random",
        "effort": "Baseline",
        "is_reference": True,
        "strategy_tag": "Uniform [1, 1.5N]",
        "blurb": "Samples uniformly across the crowded low zone 1..round(1.5*N).",
    },
    "ref_log_uniform": {
        "display_name": "Ref: Log-Uniform Random",
        "short_name": "Ref Log-Unif",
        "provider": "Reference",
        "family": "ref_log_uniform",
        "family_label": "Ref: Log-Uniform Random",
        "effort": "Baseline",
        "is_reference": True,
        "strategy_tag": "Scale-Invariant Heavy Tail",
        "blurb": "Samples round(exp(U * ln(M))), putting mass on low bids, mid bids, and rare high snipes.",
    },
    "ref_poisson_prior": {
        "display_name": "Ref: Poisson Prior",
        "short_name": "Ref Poisson",
        "provider": "Reference",
        "family": "ref_poisson_prior",
        "family_label": "Ref: Poisson Prior",
        "effort": "Baseline",
        "is_reference": True,
        "strategy_tag": "Static Poisson(0.55N)",
        "blurb": "Non-adaptive analytical baseline drawing from a Poisson prior scaled by player count N.",
    },
    "ref_prev_win_jitter": {
        "display_name": "Ref: Prev-Winner Jitter",
        "short_name": "Ref PrevWin",
        "provider": "Reference",
        "family": "ref_prev_win_jitter",
        "family_label": "Ref: Prev-Winner Jitter",
        "effort": "Baseline",
        "is_reference": True,
        "strategy_tag": "Noisy Follow-the-Winner",
        "blurb": "Samples randomly around the previous round's winning bid with occasional median-anchored jumps.",
    },
    "ref_prev_resample": {
        "display_name": "Ref: Prev-Round Resample",
        "short_name": "Ref Resample",
        "provider": "Reference",
        "family": "ref_prev_resample",
        "family_label": "Ref: Prev-Round Resample",
        "effort": "Baseline",
        "is_reference": True,
        "strategy_tag": "Perturbed History Sampling",
        "blurb": "Resamples random observed bids from the previous round (and recent window) plus ±3 noise.",
    },
    "ref_collision_avoider": {
        "display_name": "Ref: Anti-Collision",
        "short_name": "Ref AntiCol",
        "provider": "Reference",
        "family": "ref_collision_avoider",
        "family_label": "Ref: Anti-Collision",
        "effort": "Baseline",
        "is_reference": True,
        "strategy_tag": "Decayed Gap Hunter",
        "blurb": "Tracks decayed recent frequencies and picks randomly among the lowest rarely-used integers.",
    },
    "ref_empirical_br": {
        "display_name": "Ref: Empirical BR",
        "short_name": "Ref EmpBR",
        "provider": "Reference",
        "family": "ref_empirical_br",
        "family_label": "Ref: Empirical BR",
        "effort": "Baseline",
        "is_reference": True,
        "strategy_tag": "Decayed EV Softmax BR",
        "blurb": "Textbook decayed empirical best-response maximizing expected bid value via softmax sampling (no handshakes).",
    },
}


@dataclass(frozen=True)
class BotEntry:
    bot_cls: type[BaseBot]
    mod_name: str
    file_path: Path
    code_hash: str
    lines: int
    is_reference: bool


def discover_bots(include_reference: bool = True) -> dict[str, BotEntry]:
    bots_dir = REPO_ROOT / "bots"
    discovered: dict[str, BotEntry] = {}
    for py_file in sorted(bots_dir.glob("*_bot.py")):
        raw = py_file.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()[:16]
        line_count = len(raw.decode("utf-8").splitlines())
        mod_name = f"bots.{py_file.stem}"
        module = importlib.import_module(mod_name)
        for _, obj in inspect.getmembers(module, inspect.isclass):
            if issubclass(obj, BaseBot) and obj is not BaseBot and obj.__module__ == mod_name:
                name = getattr(obj, "family_name", obj.__name__)
                discovered[name] = BotEntry(
                    bot_cls=obj,
                    mod_name=mod_name,
                    file_path=py_file,
                    code_hash=digest,
                    lines=line_count,
                    is_reference=False,
                )

    if include_reference:
        for cls in (UniformRandomBot, *REFERENCE_BOT_CLASSES):
            src_file = Path(inspect.getsourcefile(cls) or "")
            raw = src_file.read_bytes() if src_file.exists() else cls.__name__.encode()
            digest = hashlib.sha256(raw + cls.__name__.encode()).hexdigest()[:16]
            line_count = len(inspect.getsourcelines(cls)[0])
            discovered[cls.family_name] = BotEntry(
                bot_cls=cls,
                mod_name=cls.__module__,
                file_path=src_file,
                code_hash=digest,
                lines=line_count,
                is_reference=True,
            )

    return discovered


def _load_bot_from_module(mod_name: str, family_name: str) -> type[BaseBot]:
    module = importlib.import_module(mod_name)
    for _, obj in inspect.getmembers(module, inspect.isclass):
        if (
            issubclass(obj, BaseBot)
            and obj is not BaseBot
            and obj.__module__ == mod_name
            and getattr(obj, "family_name", obj.__name__) == family_name
        ):
            return obj
    raise LookupError(f"Could not find bot {family_name} in {mod_name}")


def fit_bradley_terry_elo(
    names: list[str],
    pair_outcomes: list[tuple[str, str, float]],
    iterations: int = 200,
    prior_strength: float = 0.5,
) -> dict[str, float]:
    ratings = {n: 1.0 for n in names}
    wins: dict[str, float] = {n: prior_strength for n in names}
    totals: dict[tuple[str, str], float] = defaultdict(float)

    for a, b, score_a in pair_outcomes:
        wins[a] += score_a
        wins[b] += 1.0 - score_a
        key = (a, b) if a < b else (b, a)
        totals[key] += 1.0

    n_players = len(names)
    pair_prior = (2.0 * prior_strength) / max(1, n_players - 1)
    for _ in range(iterations):
        next_ratings: dict[str, float] = {}
        for i in names:
            denom = 0.0
            for j in names:
                if i == j:
                    continue
                key = (i, j) if i < j else (j, i)
                n_ij = totals.get(key, 0.0) + pair_prior
                denom += n_ij / (ratings[i] + ratings[j])
            next_ratings[i] = max(1e-6, wins[i] / max(1e-6, denom))
        geo_mean = math.exp(sum(math.log(v) for v in next_ratings.values()) / n_players)
        ratings = {k: v / geo_mean for k, v in next_ratings.items()}

    return {k: 1500.0 + 400.0 * math.log10(v) for k, v in ratings.items()}


def _percentile_ci(
    point: dict[str, float],
    replicates: dict[str, list[float]],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for n, val in point.items():
        samples = replicates[n]
        if not samples:
            out[n] = {"elo": round(val, 1), "lo": round(val, 1), "hi": round(val, 1)}
            continue
        ordered = sorted(samples)
        lo = ordered[int(0.025 * len(ordered))]
        hi = ordered[min(len(ordered) - 1, int(0.975 * len(ordered)))]
        out[n] = {"elo": round(val, 1), "lo": round(lo, 1), "hi": round(hi, 1)}
    return out


def _scores_to_edges(match_scores: dict[str, float]) -> list[tuple[str, str, float]]:
    participants = sorted(match_scores.keys())
    edges: list[tuple[str, str, float]] = []
    for a, b in itertools.combinations(participants, 2):
        sa = match_scores[a]
        sb = match_scores[b]
        if sa > sb:
            edges.append((a, b, 1.0))
        elif sb > sa:
            edges.append((a, b, 0.0))
        else:
            edges.append((a, b, 0.5))
    return edges


def bootstrap_table_matches_elo(
    names: list[str],
    match_scores_list: list[dict[str, float]],
    n_bootstrap: int = BOOTSTRAP_SAMPLES,
    seed: int = 0,
) -> tuple[dict[str, dict[str, float]], dict[str, list[float]]]:
    match_edges = [_scores_to_edges(scores) for scores in match_scores_list]
    all_edges = [edge for edges in match_edges for edge in edges]
    point = fit_bradley_terry_elo(names, all_edges)
    replicates: dict[str, list[float]] = {n: [] for n in names}

    if len(match_edges) < 2:
        for n in names:
            replicates[n] = [point[n]] * n_bootstrap
        return _percentile_ci(point, replicates), replicates

    rng = random.Random(seed)
    n_matches = len(match_edges)
    for _ in range(n_bootstrap):
        resampled_edges: list[tuple[str, str, float]] = []
        for _ in range(n_matches):
            resampled_edges.extend(match_edges[rng.randrange(n_matches)])
        boot_elo = fit_bradley_terry_elo(names, resampled_edges, iterations=BOOTSTRAP_ITERATIONS)
        for n in names:
            replicates[n].append(boot_elo[n])

    return _percentile_ci(point, replicates), replicates


def bootstrap_pair_records_elo(
    names: list[str],
    pair_records: list[dict[str, object]],
    n_bootstrap: int = BOOTSTRAP_SAMPLES,
    seed: int = 0,
) -> tuple[dict[str, dict[str, float]], dict[str, list[float]]]:
    all_outcomes: list[tuple[str, str, float]] = []
    per_pair: list[tuple[str, str, list[float]]] = []
    for rec in pair_records:
        a = str(rec["fam_a"])
        b = str(rec["fam_b"])
        outs_a = [float(x) for x in rec["outcomes_a"]]
        per_pair.append((a, b, outs_a))
        for o in outs_a:
            all_outcomes.append((a, b, o))

    point = fit_bradley_terry_elo(names, all_outcomes)
    replicates: dict[str, list[float]] = {n: [] for n in names}
    if len(all_outcomes) < 2:
        for n in names:
            replicates[n] = [point[n]] * n_bootstrap
        return _percentile_ci(point, replicates), replicates

    rng = random.Random(seed)
    for _ in range(n_bootstrap):
        resampled: list[tuple[str, str, float]] = []
        for a, b, outs_a in per_pair:
            k = len(outs_a)
            for _ in range(k):
                resampled.append((a, b, outs_a[rng.randrange(k)]))
        boot_elo = fit_bradley_terry_elo(names, resampled, iterations=BOOTSTRAP_ITERATIONS)
        for n in names:
            replicates[n].append(boot_elo[n])

    return _percentile_ci(point, replicates), replicates


def _build_balanced_rosters(
    names: list[str],
    table_size: int,
    num_matches: int,
    seed: int,
) -> list[list[str]]:
    if table_size >= len(names):
        return [list(names) for _ in range(num_matches)]

    rng = random.Random(seed)
    appearances = {n: 0 for n in names}
    cooccur: dict[tuple[str, str], int] = defaultdict(int)
    rosters: list[list[str]] = []

    for _ in range(num_matches):
        chosen: list[str] = []
        remaining = list(names)
        for _slot in range(table_size):
            rng.shuffle(remaining)
            if not chosen:
                pick = min(remaining, key=lambda m: appearances[m])
            else:
                pick = min(
                    remaining,
                    key=lambda m: (
                        appearances[m],
                        sum(
                            cooccur[(m, c) if m < c else (c, m)]
                            for c in chosen
                        ),
                    ),
                )
            chosen.append(pick)
            remaining.remove(pick)
        chosen.sort()
        for m in chosen:
            appearances[m] += 1
        for a, b in itertools.combinations(chosen, 2):
            cooccur[(a, b)] += 1
        rosters.append(chosen)

    return rosters


def _pair_cache_key(
    arena: PairArenaSpec,
    fam_a: str,
    hash_a: str,
    fam_b: str,
    hash_b: str,
) -> str:
    payload = (
        f"v3|{arena.arena_id}|N={arena.num_players}|M={arena.max_value}|T={arena.num_rounds}|"
        f"splits={arena.splits_per_pair}|mps={arena.matches_per_split}|seed={arena.seed}|"
        f"{fam_a}:{hash_a}|{fam_b}:{hash_b}"
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def _evaluate_pair_in_arena(
    arena: PairArenaSpec,
    fam_a: str,
    cls_a: type[BaseBot],
    fam_b: str,
    cls_b: type[BaseBot],
) -> dict[str, object]:
    cfg = GameConfig(
        mode=GameMode.INTEGER,
        num_players=arena.num_players,
        num_rounds=arena.num_rounds,
        max_value=float(arena.max_value),
        hide_num_players=False,
        history_visibility=HistoryVisibility.FULL,
    )
    pair_seed = int(
        hashlib.sha256(f"{arena.seed}|{fam_a}|{fam_b}".encode()).hexdigest()[:12],
        16,
    )
    rng = random.Random(pair_seed)

    outcomes_a: list[float] = []
    scores_a: list[float] = []
    scores_b: list[float] = []
    wins_a = 0
    draws = 0
    losses_a = 0
    forfeits_a = 0
    forfeits_b = 0
    hook_errors_a = 0
    hook_errors_b = 0
    init_errors = 0

    for count_a, count_b in arena.splits_per_pair:
        for _ in range(arena.matches_per_split):
            seats = [(fam_a, cls_a)] * count_a + [(fam_b, cls_b)] * count_b
            res = run_match(seats, cfg, seed=rng.randrange(0, 2**63), shuffle_seats=True)
            init_errors += len(res.init_errors)
            sa: list[float] = []
            sb: list[float] = []
            for pid, fam in res.seat_families.items():
                if fam == fam_a:
                    sa.append(res.final_scores[pid])
                    forfeits_a += res.forfeit_counts[pid]
                    hook_errors_a += res.hook_errors[pid]
                else:
                    sb.append(res.final_scores[pid])
                    forfeits_b += res.forfeit_counts[pid]
                    hook_errors_b += res.hook_errors[pid]
            scores_a.extend(sa)
            scores_b.extend(sb)
            mean_a = statistics.fmean(sa)
            mean_b = statistics.fmean(sb)
            if mean_a > mean_b:
                out = 1.0
                wins_a += 1
            elif mean_b > mean_a:
                out = 0.0
                losses_a += 1
            else:
                out = 0.5
                draws += 1
            outcomes_a.append(out)

    return {
        "fam_a": fam_a,
        "fam_b": fam_b,
        "outcomes_a": outcomes_a,
        "wins_a": wins_a,
        "draws": draws,
        "losses_a": losses_a,
        "scores_a": scores_a,
        "scores_b": scores_b,
        "forfeits_a": forfeits_a,
        "forfeits_b": forfeits_b,
        "hook_errors_a": hook_errors_a,
        "hook_errors_b": hook_errors_b,
        "init_errors": init_errors,
    }


def _eval_pair_worker(
    args: tuple[PairArenaSpec, str, str, str, str, str],
) -> tuple[str, str, dict[str, object]]:
    arena, cache_key, fam_a, mod_a, fam_b, mod_b = args
    cls_a = _load_bot_from_module(mod_a, fam_a)
    cls_b = _load_bot_from_module(mod_b, fam_b)
    rec = _evaluate_pair_in_arena(arena, fam_a, cls_a, fam_b, cls_b)
    return arena.arena_id, cache_key, rec


def _eval_table_match_worker(
    args: tuple[int, int, int, int, list[tuple[str, str]]],
) -> tuple[int, dict[str, float], int, int, int]:
    match_idx, max_value, num_rounds, match_seed, bot_specs = args
    seats = [(name, _load_bot_from_module(mod, name)) for name, mod in bot_specs]
    cfg = GameConfig(
        mode=GameMode.INTEGER,
        num_players=len(seats),
        num_rounds=num_rounds,
        max_value=float(max_value),
        hide_num_players=False,
        history_visibility=HistoryVisibility.FULL,
    )
    res = run_match(seats, cfg, seed=match_seed, shuffle_seats=True)
    scores = {fam: res.final_scores[pid] for pid, fam in res.seat_families.items()}
    forfeits = sum(res.forfeit_counts.values())
    hook_errors = sum(res.hook_errors.values())
    init_errors = len(res.init_errors)
    return match_idx, scores, forfeits, hook_errors, init_errors


def _aggregate_table_matches(
    names: list[str],
    match_scores_list: list[dict[str, float]],
    seed: int,
) -> tuple[dict[str, object], dict[str, list[float]]]:
    ranks_by_model: dict[str, list[float]] = defaultdict(list)
    first_place_credits: dict[str, float] = defaultdict(float)
    matches_by_model: dict[str, int] = defaultdict(int)
    seat_scores: dict[str, list[float]] = defaultdict(list)
    wdl: dict[str, list[int]] = {n: [0, 0, 0] for n in names}

    for scores in match_scores_list:
        sorted_vals = sorted(scores.values(), reverse=True)
        top_val = sorted_vals[0]
        winners = [m for m, sc in scores.items() if sc == top_val]
        for w in winners:
            first_place_credits[w] += 1.0 / len(winners)
        for m, sc in scores.items():
            matches_by_model[m] += 1
            seat_scores[m].append(sc)
            first_idx = sorted_vals.index(sc)
            tie_count = sorted_vals.count(sc)
            ranks_by_model[m].append(first_idx + 1.0 + (tie_count - 1) / 2.0)

        participants = sorted(scores.keys())
        for a, b in itertools.combinations(participants, 2):
            sa = scores[a]
            sb = scores[b]
            if sa > sb:
                wdl[a][0] += 1
                wdl[b][2] += 1
            elif sb > sa:
                wdl[a][2] += 1
                wdl[b][0] += 1
            else:
                wdl[a][1] += 1
                wdl[b][1] += 1

    elo_ci, replicates = bootstrap_table_matches_elo(
        names, match_scores_list, n_bootstrap=BOOTSTRAP_SAMPLES, seed=seed
    )

    rows: list[dict[str, object]] = []
    for n in names:
        w, d, l_cnt = wdl[n]
        total_pairs = max(1, w + d + l_cnt)
        n_played = max(1, matches_by_model[n])
        sc = seat_scores[n]
        rows.append(
            {
                "id": n,
                "elo": elo_ci[n]["elo"],
                "elo_lo": elo_ci[n]["lo"],
                "elo_hi": elo_ci[n]["hi"],
                "matches": matches_by_model[n],
                "win_rate": round((w + 0.5 * d) / total_pairs * 100.0, 1),
                "mean_pts": round(statistics.fmean(sc), 1) if sc else 0.0,
                "median_pts": round(statistics.median(sc), 1) if sc else 0.0,
                "avg_rank": round(statistics.fmean(ranks_by_model[n]), 2),
                "first_place_rate": round(first_place_credits[n] / n_played * 100.0, 1),
            }
        )

    rows.sort(key=lambda r: (-float(r["elo"]), -float(r["mean_pts"])))
    return (
        {
            "total_matches": len(match_scores_list),
            "leaderboard": rows,
        },
        replicates,
    )


def _aggregate_pair_records(
    arena: PairArenaSpec,
    names: list[str],
    pair_records: list[dict[str, object]],
    seed: int,
) -> tuple[dict[str, object], dict[str, list[float]]]:
    seat_scores: dict[str, list[float]] = defaultdict(list)
    wdl: dict[str, list[int]] = {n: [0, 0, 0] for n in names}
    split_outcomes: dict[str, dict[int, list[float]]] = {
        n: defaultdict(list) for n in names
    }
    total_matches = 0
    total_forfeits = 0
    total_hook_errors = 0
    total_init_errors = 0

    for rec in pair_records:
        a = str(rec["fam_a"])
        b = str(rec["fam_b"])
        outs_a = [float(x) for x in rec["outcomes_a"]]
        total_matches += len(outs_a)

        mps = arena.matches_per_split
        for idx, (count_a, count_b) in enumerate(arena.splits_per_pair):
            chunk = outs_a[idx * mps : (idx + 1) * mps]
            split_outcomes[a][count_a].extend(chunk)
            split_outcomes[b][count_b].extend(1.0 - x for x in chunk)

        wa = int(rec["wins_a"])
        dr = int(rec["draws"])
        la = int(rec["losses_a"])
        wdl[a][0] += wa
        wdl[a][1] += dr
        wdl[a][2] += la
        wdl[b][0] += la
        wdl[b][1] += dr
        wdl[b][2] += wa

        seat_scores[a].extend(rec["scores_a"])
        seat_scores[b].extend(rec["scores_b"])
        total_forfeits += int(rec.get("forfeits_a", 0)) + int(rec.get("forfeits_b", 0))
        total_hook_errors += int(rec.get("hook_errors_a", 0)) + int(rec.get("hook_errors_b", 0))
        total_init_errors += int(rec.get("init_errors", 0))

    elo_ci, replicates = bootstrap_pair_records_elo(
        names, pair_records, n_bootstrap=BOOTSTRAP_SAMPLES, seed=seed
    )
    rows: list[dict[str, object]] = []
    for n in names:
        w, d, l_cnt = wdl[n]
        total = max(1, w + d + l_cnt)
        sc = seat_scores[n]
        split_wr = {
            f"{k}v{arena.num_players - k}": round(statistics.fmean(vals) * 100.0, 1)
            for k, vals in sorted(split_outcomes[n].items())
            if vals
        }
        rows.append(
            {
                "id": n,
                "elo": elo_ci[n]["elo"],
                "elo_lo": elo_ci[n]["lo"],
                "elo_hi": elo_ci[n]["hi"],
                "wins": w,
                "draws": d,
                "losses": l_cnt,
                "matches": w + d + l_cnt,
                "win_rate": round((w + 0.5 * d) / total * 100.0, 1),
                "mean_pts": round(statistics.fmean(sc), 1) if sc else 0.0,
                "median_pts": round(statistics.median(sc), 1) if sc else 0.0,
                "split_win_rates": split_wr,
            }
        )

    rows.sort(key=lambda r: (-float(r["elo"]), -float(r["mean_pts"])))
    return (
        {
            "total_matches": total_matches,
            "forfeits": total_forfeits,
            "hook_errors": total_hook_errors,
            "init_errors": total_init_errors,
            "leaderboard": rows,
        },
        replicates,
    )


def _run_table_arena(
    spec: TableArenaSpec,
    bots: dict[str, BotEntry],
    cache_path: Path,
    workers: int,
    force: bool,
) -> tuple[dict[str, object], dict[str, list[float]]]:
    names = sorted(bots.keys())
    sig_parts = [f"{n}:{bots[n].code_hash}" for n in names]
    cache_key = hashlib.sha256(
        (
            f"v3|{spec.arena_id}|N={spec.table_size}|M={spec.max_value}|T={spec.num_rounds}|"
            f"K={spec.num_matches}|seed={spec.seed}|{'|'.join(sig_parts)}"
        ).encode()
    ).hexdigest()[:24]

    match_scores_list: list[dict[str, float]] | None = None
    total_forfeits = 0
    total_hook_errors = 0
    total_init_errors = 0

    if cache_path.exists() and not force:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("cache_key") == cache_key:
            match_scores_list = cached["matches"]
            total_forfeits = int(cached.get("forfeits", 0))
            total_hook_errors = int(cached.get("hook_errors", 0))
            total_init_errors = int(cached.get("init_errors", 0))
            print(
                f"[{spec.arena_id}] cache hit ({len(match_scores_list)} matches, "
                f"forfeits={total_forfeits}, hook_errors={total_hook_errors})"
            )

    if match_scores_list is None:
        rosters = _build_balanced_rosters(
            names=names,
            table_size=spec.table_size,
            num_matches=spec.num_matches,
            seed=spec.seed + 17,
        )
        rng = random.Random(spec.seed)
        jobs = [
            (
                idx,
                spec.max_value,
                spec.num_rounds,
                rng.randrange(0, 2**63),
                [(n, bots[n].mod_name) for n in roster],
            )
            for idx, roster in enumerate(rosters)
        ]
        ordered_results: list[dict[str, float] | None] = [None] * len(jobs)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_eval_table_match_worker, job) for job in jobs]
            for fut in as_completed(futures):
                idx, scores, forf, herr, ierr = fut.result()
                ordered_results[idx] = scores
                total_forfeits += forf
                total_hook_errors += herr
                total_init_errors += ierr
        match_scores_list = [r for r in ordered_results if r is not None]
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "cache_key": cache_key,
                    "forfeits": total_forfeits,
                    "hook_errors": total_hook_errors,
                    "init_errors": total_init_errors,
                    "matches": match_scores_list,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"[{spec.arena_id}] computed {len(match_scores_list)} matches in parallel "
            f"(forfeits={total_forfeits}, hook_errors={total_hook_errors}, init_errors={total_init_errors})"
        )

    agg, replicates = _aggregate_table_matches(names, match_scores_list, seed=spec.seed)
    arena_out = {
        "arena_id": spec.arena_id,
        "title": spec.title,
        "short_title": spec.short_title,
        "subtitle": spec.subtitle,
        "num_players": spec.table_size,
        "max_value": spec.max_value,
        "num_rounds": spec.num_rounds,
        "is_melee": True,
        "forfeits": total_forfeits,
        "hook_errors": total_hook_errors,
        "init_errors": total_init_errors,
        **agg,
    }
    return arena_out, replicates


def _record_replay(
    replay_id: str,
    title: str,
    subtitle: str,
    seat_specs: list[tuple[str, type[BaseBot]]],
    cfg: GameConfig,
    seed: int,
) -> dict[str, object]:
    res = run_match(seat_specs, cfg, seed=seed, shuffle_seats=True)
    forfeits = sum(res.forfeit_counts.values())
    if forfeits > 0 or res.init_errors:
        raise RuntimeError(
            f"Replay {replay_id} had forfeits={forfeits}, init_errors={res.init_errors}"
        )
    family_counts: dict[str, int] = defaultdict(int)
    for fam in res.seat_families.values():
        family_counts[fam] += 1
    seen_index: dict[str, int] = defaultdict(int)
    seats: list[dict[str, object]] = []
    for pid, fam in sorted(res.seat_families.items()):
        seen_index[fam] += 1
        label = f"{fam} #{seen_index[fam]}" if family_counts[fam] > 1 else fam
        seats.append({"pid": pid, "family": fam, "label": label})

    rounds = [
        {
            "r": rnd.round_index + 1,
            "bids": {str(pid): rnd.bids[pid] for pid in res.seat_families},
            "winner": rnd.winner_id,
            "winning_bid": rnd.winning_bid,
            "points": rnd.points_awarded,
            "scores": {str(pid): rnd.cumulative_scores[pid] for pid in res.seat_families},
        }
        for rnd in res.rounds
    ]
    return {
        "id": replay_id,
        "title": title,
        "subtitle": subtitle,
        "num_players": cfg.num_players,
        "max_value": int(cfg.max_value) if cfg.max_value is not None else None,
        "num_rounds": cfg.num_rounds,
        "seats": seats,
        "rounds": rounds,
    }


def _build_featured_replays(bots: dict[str, BotEntry]) -> list[dict[str, object]]:
    replays: list[dict[str, object]] = []
    mixed_10 = [
        n
        for n in (
            "sonnet_5_6_high",
            "opus_5_6_high",
            "neon_high",
            "helium_high",
            "astra_high",
            "astra_low",
            "ref_empirical_br",
            "ref_prev_win_jitter",
            "ref_poisson_prior",
            "baseline_uniform",
        )
        if n in bots
    ]
    if len(mixed_10) == 10:
        for rid, cap, seed in (
            ("mixed_10p_100", 100, 7501),
            ("mixed_10p_1000", 1000, 7502),
        ):
            cfg = GameConfig(
                mode=GameMode.INTEGER,
                num_players=10,
                num_rounds=150,
                max_value=float(cap),
                history_visibility=HistoryVisibility.FULL,
            )
            replays.append(
                _record_replay(
                    rid,
                    f"10P Mixed Table (M={cap}) — LLMs + Reference Bots",
                    f"6 LLMs + 4 reference bots · 0 clones · M={cap} · 150 rounds",
                    [(n, bots[n].bot_cls) for n in mixed_10],
                    cfg,
                    seed,
                )
            )

    highs = [
        n
        for n in ("opus_5_6_high", "sonnet_5_6_high", "neon_high", "helium_high", "astra_high")
        if n in bots
    ]
    if len(highs) == 5:
        cfg5 = GameConfig(
            mode=GameMode.INTEGER,
            num_players=5,
            num_rounds=150,
            max_value=100.0,
            history_visibility=HistoryVisibility.FULL,
        )
        replays.append(
            _record_replay(
                "subset_5p_highs",
                "5P 0-Clone (M=100) — All 5 High-Effort LLMs",
                "5 High-effort models · 0 clones · M=100 · 150 rounds",
                [(n, bots[n].bot_cls) for n in highs],
                cfg5,
                7301,
            )
        )

    multi_showcase = [
        (
            "multi_5p_3v2_opus_sonnet",
            "5P Multi-Seat (3v2): Opus 5.6 High vs Sonnet 5.6 High",
            "3× opus_5_6_high vs 2× sonnet_5_6_high · M=100 · 150 rounds (coalition lockout)",
            "opus_5_6_high",
            3,
            "sonnet_5_6_high",
            2,
            7401,
        ),
        (
            "multi_5p_3v2_opus_empbr",
            "5P Multi-Seat (3v2): Opus 5.6 High vs Ref Empirical BR",
            "3× opus_5_6_high vs 2× ref_empirical_br · M=100 · 150 rounds",
            "opus_5_6_high",
            3,
            "ref_empirical_br",
            2,
            7403,
        ),
    ]
    for rid, title, subtitle, fam_a, cnt_a, fam_b, cnt_b, seed in multi_showcase:
        if fam_a in bots and fam_b in bots:
            cfg = GameConfig(
                mode=GameMode.INTEGER,
                num_players=cnt_a + cnt_b,
                num_rounds=150,
                max_value=100.0,
                history_visibility=HistoryVisibility.FULL,
            )
            replays.append(
                _record_replay(
                    rid,
                    title,
                    subtitle,
                    [(fam_a, bots[fam_a].bot_cls)] * cnt_a
                    + [(fam_b, bots[fam_b].bot_cls)] * cnt_b,
                    cfg,
                    seed,
                )
            )
    return replays


def _build_effort_scaling(
    names: list[str],
    overall_rows: list[dict[str, object]],
    arenas_out: dict[str, dict[str, object]],
) -> list[dict[str, object]]:
    overall_by_id = {str(r["id"]): r for r in overall_rows}
    arena_maps = {
        aid: {str(r["id"]): r for r in arena["leaderboard"]}
        for aid, arena in arenas_out.items()
    }
    scaling: list[dict[str, object]] = []
    for n in names:
        if not n.endswith("_low"):
            continue
        prefix = n[:-4]
        high_id = f"{prefix}_high"
        if high_id not in overall_by_id:
            continue
        meta_high = MODEL_METADATA.get(high_id, {})
        low_elo = float(overall_by_id[n]["elo"])
        high_elo = float(overall_by_id[high_id]["elo"])
        arena_deltas = {
            aid: round(
                float(amap[high_id]["elo"]) - float(amap[n]["elo"]),
                1,
            )
            for aid, amap in arena_maps.items()
        }
        scaling.append(
            {
                "family": prefix,
                "family_label": str(meta_high.get("family_label", prefix)),
                "provider": str(meta_high.get("provider", "Custom")),
                "low_id": n,
                "high_id": high_id,
                "low_elo": round(low_elo, 1),
                "high_elo": round(high_elo, 1),
                "delta_elo": round(high_elo - low_elo, 1),
                "arena_deltas": arena_deltas,
            }
        )
    scaling.sort(key=lambda r: -float(r["delta_elo"]))
    return scaling


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run parallel cached integer-only LUPI arenas and export docs/data.json."
    )
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "results" / "cache")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "docs" / "data.json")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-reference", action="store_true")
    parser.add_argument("--allow-forfeits", action="store_true")
    args = parser.parse_args()

    cpu_count = os.cpu_count() or 2
    workers = args.workers or max(1, min(8, cpu_count - 2))
    bots = discover_bots(include_reference=not args.no_reference)
    if len(bots) < 2:
        raise SystemExit(f"Need at least 2 bots, found {len(bots)}")

    names = sorted(bots.keys())
    for n in names:
        report = validate_bot_class(bots[n].bot_cls, num_players=5, num_rounds=15)
        if not report.passed:
            raise SystemExit(f"Validation failed for {n}: {report.failures}")
        tag = "REF" if bots[n].is_reference else "LLM"
        print(f"[PASS][{tag}] {n} (hash={bots[n].code_hash}, lines={bots[n].lines})")

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    arenas_out: dict[str, dict[str, object]] = {}
    arena_replicates: dict[str, dict[str, list[float]]] = {}
    total_actual_matches = 0
    total_forfeits = 0
    total_init_errors = 0

    for tspec in TABLE_ARENAS:
        t_out, t_reps = _run_table_arena(
            spec=tspec,
            bots=bots,
            cache_path=args.cache_dir / f"{tspec.arena_id}.json",
            workers=workers,
            force=args.force,
        )
        arenas_out[tspec.arena_id] = t_out
        arena_replicates[tspec.arena_id] = t_reps
        total_actual_matches += int(t_out["total_matches"])
        total_forfeits += int(t_out["forfeits"])
        total_init_errors += int(t_out["init_errors"])

    cache_maps: dict[str, dict[str, dict[str, object]]] = {}
    pending_jobs: list[tuple[PairArenaSpec, str, str, str, str, str]] = []
    arena_keys: dict[str, list[str]] = {}
    hits_by_arena: dict[str, int] = defaultdict(int)
    misses_by_arena: dict[str, int] = defaultdict(int)

    for arena in PAIR_ARENAS:
        cache_file = args.cache_dir / f"{arena.arena_id}.json"
        cmap: dict[str, dict[str, object]] = (
            json.loads(cache_file.read_text(encoding="utf-8"))
            if cache_file.exists() and not args.force
            else {}
        )
        cache_maps[arena.arena_id] = cmap
        keys: list[str] = []
        for fam_a, fam_b in itertools.combinations(names, 2):
            key = _pair_cache_key(arena, fam_a, bots[fam_a].code_hash, fam_b, bots[fam_b].code_hash)
            keys.append(key)
            if key in cmap:
                hits_by_arena[arena.arena_id] += 1
            else:
                misses_by_arena[arena.arena_id] += 1
                pending_jobs.append(
                    (
                        arena,
                        key,
                        fam_a,
                        bots[fam_a].mod_name,
                        fam_b,
                        bots[fam_b].mod_name,
                    )
                )
        arena_keys[arena.arena_id] = keys

    if pending_jobs:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_eval_pair_worker, job) for job in pending_jobs]
            for fut in as_completed(futures):
                aid, key, rec = fut.result()
                cache_maps[aid][key] = rec

    for arena in PAIR_ARENAS:
        cmap = cache_maps[arena.arena_id]
        cache_file = args.cache_dir / f"{arena.arena_id}.json"
        if misses_by_arena[arena.arena_id] > 0:
            cache_file.write_text(json.dumps(cmap, indent=2) + "\n", encoding="utf-8")
        arena_records = [cmap[k] for k in arena_keys[arena.arena_id]]
        agg, p_reps = _aggregate_pair_records(arena, names, arena_records, seed=arena.seed)
        print(
            f"[{arena.arena_id}] cache hits={hits_by_arena[arena.arena_id]}, "
            f"computed={misses_by_arena[arena.arena_id]} "
            f"(forfeits={agg['forfeits']}, hook_errors={agg['hook_errors']})"
        )
        total_actual_matches += int(agg["total_matches"])
        total_forfeits += int(agg["forfeits"])
        total_init_errors += int(agg["init_errors"])
        arenas_out[arena.arena_id] = {
            "arena_id": arena.arena_id,
            "title": arena.title,
            "short_title": arena.short_title,
            "subtitle": arena.subtitle,
            "num_players": arena.num_players,
            "max_value": arena.max_value,
            "num_rounds": arena.num_rounds,
            "is_melee": False,
            **agg,
        }
        arena_replicates[arena.arena_id] = p_reps

    if (total_forfeits > 0 or total_init_errors > 0) and not args.allow_forfeits:
        raise SystemExit(
            f"Aborting export: detected forfeits={total_forfeits}, init_errors={total_init_errors}. "
            "Pass --allow-forfeits to override."
        )

    arena_ids = list(arenas_out.keys())
    arena_list = [arenas_out[aid] for aid in arena_ids]
    n_arenas = len(arena_list)
    by_id_per_arena = {
        aid: {str(row["id"]): row for row in arenas_out[aid]["leaderboard"]}
        for aid in arena_ids
    }

    overall_point_elo = {
        mid: statistics.fmean(float(by_id_per_arena[aid][mid]["elo"]) for aid in arena_ids)
        for mid in names
    }
    overall_replicates: dict[str, list[float]] = {
        mid: [
            statistics.fmean(arena_replicates[aid][mid][b] for aid in arena_ids)
            for b in range(BOOTSTRAP_SAMPLES)
        ]
        for mid in names
    }
    overall_ci = _percentile_ci(overall_point_elo, overall_replicates)

    balanced_rows: list[dict[str, object]] = []
    for mid in names:
        mean_wr = statistics.fmean(
            float(by_id_per_arena[aid][mid]["win_rate"]) for aid in arena_ids
        )
        mean_pts = statistics.fmean(
            float(by_id_per_arena[aid][mid]["mean_pts"]) for aid in arena_ids
        )
        arena_elos = {
            aid: round(float(by_id_per_arena[aid][mid]["elo"]), 1) for aid in arena_ids
        }
        balanced_rows.append(
            {
                "id": mid,
                "elo": overall_ci[mid]["elo"],
                "elo_lo": overall_ci[mid]["lo"],
                "elo_hi": overall_ci[mid]["hi"],
                "win_rate": round(mean_wr, 1),
                "mean_pts": round(mean_pts, 1),
                "arena_elos": arena_elos,
            }
        )
    balanced_rows.sort(key=lambda r: (-float(r["elo"]), -float(r["win_rate"])))

    n_llm = sum(1 for n in names if not bots[n].is_reference)
    n_ref = sum(1 for n in names if bots[n].is_reference)

    overall_out = {
        "arena_id": "overall",
        "title": "Overall",
        "short_title": "Overall",
        "subtitle": (
            f"Equal-weighted across all {n_arenas} arenas "
            f"({100 // n_arenas}% each: "
            + ", ".join(str(a["short_title"]) for a in arena_list)
            + f") · {n_llm} LLMs + {n_ref} reference bots · joint match-clustered bootstrap 95% CIs"
        ),
        "is_overall": True,
        "is_melee": False,
        "arena_order": [
            {"id": aid, "short_title": arenas_out[aid]["short_title"]} for aid in arena_ids
        ],
        "total_matches": total_actual_matches,
        "forfeits": total_forfeits,
        "llm_count": n_llm,
        "reference_count": n_ref,
        "leaderboard": balanced_rows,
    }

    effort_scaling = _build_effort_scaling(names, balanced_rows, arenas_out)
    replays_out = _build_featured_replays(bots)
    models_meta: dict[str, dict[str, object]] = {}
    for n in names:
        base = MODEL_METADATA.get(
            n,
            {
                "display_name": n,
                "short_name": n,
                "provider": "Reference" if bots[n].is_reference else "Custom",
                "family": n,
                "family_label": n,
                "effort": "Baseline" if bots[n].is_reference else "Standard",
                "is_reference": bots[n].is_reference,
                "strategy_tag": "Custom Bot",
                "blurb": "User-submitted LUPI Arena bot.",
            },
        )
        rel_file = (
            str(bots[n].file_path.relative_to(REPO_ROOT))
            if bots[n].file_path.exists()
            else ""
        )
        models_meta[n] = {
            **base,
            "id": n,
            "code_hash": bots[n].code_hash,
            "lines": bots[n].lines,
            "file": rel_file,
        }

    export_payload = {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "rules_summary": (
            f"Integer-only Value-Weighted LUPI · FULL history · Finite caps · "
            f"{n_llm} LLMs + {n_ref} reference bots"
        ),
        "models": models_meta,
        "overall": overall_out,
        "arenas": arenas_out,
        "effort_scaling": effort_scaling,
        "replays": replays_out,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(export_payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nExported {args.out_json} "
        f"(total matches={total_actual_matches}, forfeits={total_forfeits})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
