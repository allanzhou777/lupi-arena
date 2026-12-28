from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import itertools
import json
import math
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

from lupi_arena.base import BaseBot
from lupi_arena.engine import run_match
from lupi_arena.types import GameConfig, GameMode, HistoryVisibility
from lupi_arena.validator import validate_bot_class


@dataclass(frozen=True)
class PairArenaSpec:
    arena_id: str
    title: str
    subtitle: str
    num_players: int
    max_value: int
    num_rounds: int
    splits_per_pair: tuple[tuple[int, int], ...]
    matches_per_split: int
    seed: int


@dataclass(frozen=True)
class MeleeArenaSpec:
    arena_id: str
    title: str
    subtitle: str
    max_value: int
    num_rounds: int
    num_matches: int
    seed: int


PAIR_ARENAS: tuple[PairArenaSpec, ...] = (
    PairArenaSpec(
        arena_id="duel_1v1",
        title="1v1 Matrix (M=100)",
        subtitle="Pure 1v1 head-to-head (N=2, M=100, T=150, 0 clones, 20 matches per pair)",
        num_players=2,
        max_value=100,
        num_rounds=150,
        splits_per_pair=((1, 1),),
        matches_per_split=20,
        seed=6001,
    ),
    PairArenaSpec(
        arena_id="standard_5p",
        title="5P Multi-Seat (M=100)",
        subtitle="Classic 5-seat LUPI (M=100, T=150, mirrored 1v4/2v3/3v2/4v1 splits)",
        num_players=5,
        max_value=100,
        num_rounds=150,
        splits_per_pair=((1, 4), (2, 3), (3, 2), (4, 1)),
        matches_per_split=6,
        seed=1001,
    ),
)

MELEE_ARENAS: tuple[MeleeArenaSpec, ...] = (
    MeleeArenaSpec(
        arena_id="melee_10p_100",
        title="10P Arena (M=100)",
        subtitle="All 10 models simultaneous at one table (0 clones, M=100, T=150, 80 matches)",
        max_value=100,
        num_rounds=150,
        num_matches=80,
        seed=5005,
    ),
    MeleeArenaSpec(
        arena_id="melee_10p_1000",
        title="10P Arena (M=1000)",
        subtitle="All 10 models simultaneous at one table (0 clones, M=1000, T=150, 80 matches)",
        max_value=1000,
        num_rounds=150,
        num_matches=80,
        seed=5015,
    ),
)

MODEL_METADATA: dict[str, dict[str, str]] = {
    "opus_5_6_high": {
        "display_name": "Claude Opus 5.6 (High)",
        "provider": "Anthropic",
        "family": "opus_5_6",
        "effort": "High",
        "strategy_tag": "Synchronized Coalition + Seat Forecaster",
        "blurb": "13-class engine combining Poisson equilibrium, decayed per-seat forecasting, synchronized PublicDice, covert fellow verification, and coordinated denial/pair placement.",
    },
    "opus_5_6_low": {
        "display_name": "Claude Opus 5.6 (Low)",
        "provider": "Anthropic",
        "family": "opus_5_6",
        "effort": "Low",
        "strategy_tag": "Exact/Poisson Nash + Joint Planner",
        "blurb": "Modular 6-class bot pairing exact & Poisson symmetric Nash priors with covert handshake detection and joint coalition reply planning.",
    },
    "sonnet_5_6_high": {
        "display_name": "Claude Sonnet 5.6 (High)",
        "provider": "Anthropic",
        "family": "sonnet_5_6",
        "effort": "High",
        "strategy_tag": "Hybrid Solo/Team Margin Optimizer",
        "blurb": "Field-belief tracker with covert clone identification, team lockout planning when in majority, and margin-aware solo sniping/jackpot defense when outnumbered or in 10P Arena.",
    },
    "sonnet_5_6_low": {
        "display_name": "Claude Sonnet 5.6 (Low)",
        "provider": "Anthropic",
        "family": "sonnet_5_6",
        "effort": "Low",
        "strategy_tag": "Equilibrium Prior + Scenario Best-Response",
        "blurb": "Compact equilibrium solver paired with scenario-based empirical best-response and lead-protecting jackpot logic without clone handshakes.",
    },
    "helium_high": {
        "display_name": "Gemini Helium (High)",
        "provider": "Google",
        "family": "helium",
        "effort": "High",
        "strategy_tag": "SplitMix64 Handshake + Majority Lockout",
        "blurb": "Exact symmetric Nash solver with covert SplitMix64 handshake tags, explicit majority/minority coalition planners, and anti-counter detection.",
    },
    "helium_low": {
        "display_name": "Gemini Helium (Low)",
        "provider": "Google",
        "family": "helium",
        "effort": "Low",
        "strategy_tag": "Decaying Prior + Empirical Best-Response",
        "blurb": "Lightweight decaying prior with straightforward empirical best-response over observed opponent bids.",
    },
    "neon_high": {
        "display_name": "Gemini Neon (High)",
        "provider": "Google",
        "family": "neon",
        "effort": "High",
        "strategy_tag": "Exact GTO + Synchronized Coalition Optimizer",
        "blurb": "1,668-line integer engine pairing exact N=3/general GTO solvers, per-player enemy profile forecasting, covert handshake detection, and dense/sparse coalition slot optimization.",
    },
    "neon_low": {
        "display_name": "Gemini Neon (Low)",
        "provider": "Google",
        "family": "neon",
        "effort": "Low",
        "strategy_tag": "Poisson GTO + Adaptive Best-Response",
        "blurb": "Poisson GTO prior blended with full-history empirical best-response and multi-armed bandit fallback.",
    },
    "astra_high": {
        "display_name": "GPT-6.3 Astra (High)",
        "provider": "OpenAI",
        "family": "astra",
        "effort": "High",
        "strategy_tag": "Signaling + High-EV Replay Planner",
        "blurb": "Compact 254-line bot with covert signaling and replay-mask utility maximization that aggressively hunts high-value collision snipes.",
    },
    "astra_low": {
        "display_name": "GPT-6.3 Astra (Low)",
        "provider": "OpenAI",
        "family": "astra",
        "effort": "Low",
        "strategy_tag": "Minimalist Empirical Best-Response",
        "blurb": "Ultra-compact 99-line empirical best-response sampler with no Nash solver or coalition signaling.",
    },
}


def discover_bots() -> dict[str, tuple[type[BaseBot], Path, str, int]]:
    bots_dir = REPO_ROOT / "bots"
    discovered: dict[str, tuple[type[BaseBot], Path, str, int]] = {}
    for py_file in sorted(bots_dir.glob("*_bot.py")):
        raw = py_file.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()[:16]
        line_count = len(raw.decode("utf-8").splitlines())
        mod_name = f"bots.{py_file.stem}"
        module = importlib.import_module(mod_name)
        for _, obj in inspect.getmembers(module, inspect.isclass):
            if issubclass(obj, BaseBot) and obj is not BaseBot and obj.__module__ == mod_name:
                name = getattr(obj, "family_name", obj.__name__)
                discovered[name] = (obj, py_file, digest, line_count)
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


def bootstrap_elo_ci(
    names: list[str],
    pair_outcomes: list[tuple[str, str, float]],
    n_bootstrap: int = 250,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    point = fit_bradley_terry_elo(names, pair_outcomes)
    if len(pair_outcomes) < 2:
        return {n: {"elo": point[n], "lo": point[n], "hi": point[n]} for n in names}

    rng = random.Random(seed)
    samples: dict[str, list[float]] = {n: [] for n in names}
    m = len(pair_outcomes)
    for _ in range(n_bootstrap):
        resampled = [pair_outcomes[rng.randrange(m)] for _ in range(m)]
        boot_elo = fit_bradley_terry_elo(names, resampled, iterations=70)
        for n in names:
            samples[n].append(boot_elo[n])

    out: dict[str, dict[str, float]] = {}
    for n in names:
        ordered = sorted(samples[n])
        lo = ordered[int(0.025 * len(ordered))]
        hi = ordered[min(len(ordered) - 1, int(0.975 * len(ordered)))]
        out[n] = {"elo": round(point[n], 1), "lo": round(lo, 1), "hi": round(hi, 1)}
    return out


def _pair_cache_key(
    arena: PairArenaSpec,
    fam_a: str,
    hash_a: str,
    fam_b: str,
    hash_b: str,
) -> str:
    payload = (
        f"{arena.arena_id}|N={arena.num_players}|M={arena.max_value}|T={arena.num_rounds}|"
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

    for count_a, count_b in arena.splits_per_pair:
        for _ in range(arena.matches_per_split):
            seats = [(fam_a, cls_a)] * count_a + [(fam_b, cls_b)] * count_b
            res = run_match(seats, cfg, seed=rng.randrange(0, 2**63), shuffle_seats=True)
            sa = [res.final_scores[p] for p, f in res.seat_families.items() if f == fam_a]
            sb = [res.final_scores[p] for p, f in res.seat_families.items() if f == fam_b]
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
    }


def _eval_pair_worker(
    args: tuple[PairArenaSpec, str, str, str, str, str],
) -> tuple[str, str, dict[str, object]]:
    arena, cache_key, fam_a, mod_a, fam_b, mod_b = args
    cls_a = _load_bot_from_module(mod_a, fam_a)
    cls_b = _load_bot_from_module(mod_b, fam_b)
    rec = _evaluate_pair_in_arena(arena, fam_a, cls_a, fam_b, cls_b)
    return arena.arena_id, cache_key, rec


def _eval_melee_match_worker(
    args: tuple[str, int, int, int, list[tuple[str, str]]],
) -> dict[str, float]:
    _, max_value, num_rounds, match_seed, bot_specs = args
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
    return {fam: res.final_scores[pid] for pid, fam in res.seat_families.items()}


def _aggregate_pair_records(
    names: list[str],
    pair_records: list[dict[str, object]],
    seed: int,
    extra_metrics: dict[str, dict[str, float]] | None = None,
) -> dict[str, object]:
    outcomes: list[tuple[str, str, float]] = []
    pw_wins: dict[str, dict[str, list[float]]] = {a: {b: [] for b in names} for a in names}
    pw_wdl: dict[str, dict[str, list[int]]] = {a: {b: [0, 0, 0] for b in names} for a in names}
    seat_scores: dict[str, list[float]] = defaultdict(list)
    wdl: dict[str, list[int]] = {n: [0, 0, 0] for n in names}

    for rec in pair_records:
        a = str(rec["fam_a"])
        b = str(rec["fam_b"])
        outs_a: list[float] = list(rec["outcomes_a"])
        for o in outs_a:
            outcomes.append((a, b, o))
            pw_wins[a][b].append(o)
            pw_wins[b][a].append(1.0 - o)

        wa = int(rec["wins_a"])
        dr = int(rec["draws"])
        la = int(rec["losses_a"])
        wdl[a][0] += wa
        wdl[a][1] += dr
        wdl[a][2] += la
        wdl[b][0] += la
        wdl[b][1] += dr
        wdl[b][2] += wa
        pw_wdl[a][b][0] += wa
        pw_wdl[a][b][1] += dr
        pw_wdl[a][b][2] += la
        pw_wdl[b][a][0] += la
        pw_wdl[b][a][1] += dr
        pw_wdl[b][a][2] += wa

        seat_scores[a].extend(rec["scores_a"])
        seat_scores[b].extend(rec["scores_b"])

    elo_ci = bootstrap_elo_ci(names, outcomes, n_bootstrap=250, seed=seed)
    rows: list[dict[str, object]] = []
    for n in names:
        w, d, l_cnt = wdl[n]
        total = max(1, w + d + l_cnt)
        sc = seat_scores[n]
        row: dict[str, object] = {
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
        }
        if extra_metrics and n in extra_metrics:
            row.update(extra_metrics[n])
        rows.append(row)

    rows.sort(key=lambda r: (-float(r["elo"]), -float(r["mean_pts"])))
    pairwise = {
        a: {
            b: {
                "win_rate": round(statistics.fmean(pw_wins[a][b]) * 100.0, 1)
                if pw_wins[a][b]
                else None,
                "wdl": pw_wdl[a][b],
            }
            for b in names
        }
        for a in names
    }
    return {
        "total_matches": len(outcomes),
        "leaderboard": rows,
        "pairwise": pairwise,
    }


def _melee_scores_to_pair_records(
    names: list[str],
    match_scores_list: list[dict[str, float]],
) -> tuple[list[dict[str, object]], dict[str, dict[str, float]]]:
    ranks_by_model: dict[str, list[float]] = defaultdict(list)
    first_place_credits: dict[str, float] = defaultdict(float)

    for scores in match_scores_list:
        sorted_vals = sorted(scores.values(), reverse=True)
        top_val = sorted_vals[0]
        winners = [m for m, sc in scores.items() if sc == top_val]
        for w in winners:
            first_place_credits[w] += 1.0 / len(winners)
        for m, sc in scores.items():
            first_idx = sorted_vals.index(sc)
            tie_count = sorted_vals.count(sc)
            ranks_by_model[m].append(first_idx + 1.0 + (tie_count - 1) / 2.0)

    pair_records: list[dict[str, object]] = []
    for fam_a, fam_b in itertools.combinations(names, 2):
        outcomes_a: list[float] = []
        scores_a: list[float] = []
        scores_b: list[float] = []
        wa = dr = la = 0
        for scores in match_scores_list:
            sa = scores[fam_a]
            sb = scores[fam_b]
            scores_a.append(sa)
            scores_b.append(sb)
            if sa > sb:
                outcomes_a.append(1.0)
                wa += 1
            elif sb > sa:
                outcomes_a.append(0.0)
                la += 1
            else:
                outcomes_a.append(0.5)
                dr += 1
        pair_records.append(
            {
                "fam_a": fam_a,
                "fam_b": fam_b,
                "outcomes_a": outcomes_a,
                "wins_a": wa,
                "draws": dr,
                "losses_a": la,
                "scores_a": scores_a,
                "scores_b": scores_b,
            }
        )

    n_matches = max(1, len(match_scores_list))
    extra = {
        m: {
            "avg_rank": round(statistics.fmean(ranks_by_model[m]), 2),
            "first_place_rate": round(first_place_credits[m] / n_matches * 100.0, 1),
        }
        for m in names
    }
    return pair_records, extra


def _run_melee_arena(
    spec: MeleeArenaSpec,
    bots: dict[str, tuple[type[BaseBot], Path, str, int]],
    cache_path: Path,
    workers: int | None,
    force: bool,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    names = sorted(bots.keys())
    sig_parts = [f"{n}:{bots[n][2]}" for n in names]
    cache_key = hashlib.sha256(
        f"{spec.arena_id}|M={spec.max_value}|T={spec.num_rounds}|K={spec.num_matches}|seed={spec.seed}|{'|'.join(sig_parts)}".encode()
    ).hexdigest()[:24]

    match_scores_list: list[dict[str, float]] | None = None
    if cache_path.exists() and not force:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("cache_key") == cache_key:
            print(f"[{spec.arena_id}] cache hit ({spec.num_matches} matches)")
            match_scores_list = cached["matches"]

    if match_scores_list is None:
        rng = random.Random(spec.seed)
        bot_specs = [(n, f"bots.{bots[n][1].stem}") for n in names]
        jobs = [
            (spec.arena_id, spec.max_value, spec.num_rounds, rng.randrange(0, 2**63), bot_specs)
            for _ in range(spec.num_matches)
        ]
        match_scores_list = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_eval_melee_match_worker, job) for job in jobs]
            for fut in as_completed(futures):
                match_scores_list.append(fut.result())
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps({"cache_key": cache_key, "matches": match_scores_list}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[{spec.arena_id}] computed {spec.num_matches} matches in parallel")

    pair_records, extra = _melee_scores_to_pair_records(names, match_scores_list)
    agg = _aggregate_pair_records(names, pair_records, seed=spec.seed, extra_metrics=extra)
    arena_out = {
        "arena_id": spec.arena_id,
        "title": spec.title,
        "subtitle": spec.subtitle,
        "num_players": len(names),
        "max_value": spec.max_value,
        "num_rounds": spec.num_rounds,
        "is_melee": True,
        **agg,
        "total_matches": spec.num_matches,
    }
    return arena_out, pair_records


def _record_replay(
    replay_id: str,
    title: str,
    subtitle: str,
    seat_specs: list[tuple[str, type[BaseBot]]],
    cfg: GameConfig,
    seed: int,
) -> dict[str, object]:
    res = run_match(seat_specs, cfg, seed=seed, shuffle_seats=True)
    seats = [{"pid": pid, "family": fam} for pid, fam in sorted(res.seat_families.items())]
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


def _build_featured_replays(
    bots: dict[str, tuple[type[BaseBot], Path, str, int]],
) -> list[dict[str, object]]:
    replays: list[dict[str, object]] = []
    names = sorted(bots.keys())
    if len(names) >= 3:
        for rid, cap, seed in (
            ("melee_10p_100", 100, 7101),
            ("melee_10p_1000", 1000, 7102),
        ):
            cfg = GameConfig(
                mode=GameMode.INTEGER,
                num_players=len(names),
                num_rounds=150,
                max_value=float(cap),
                history_visibility=HistoryVisibility.FULL,
            )
            replays.append(
                _record_replay(
                    rid,
                    f"10P Arena (M={cap}) — All {len(names)} Models Simultaneous",
                    f"{len(names)} models · 0 clones · M={cap} · 150 rounds",
                    [(n, bots[n][0]) for n in names],
                    cfg,
                    seed,
                )
            )

    duel_pairs = [
        ("duel_opus_sonnet", "opus_5_6_high", "sonnet_5_6_high", 7201),
        ("duel_opus_helium", "opus_5_6_high", "helium_high", 7202),
        ("duel_sonnet_astra", "sonnet_5_6_high", "astra_high", 7203),
    ]
    for rid, a, b, seed in duel_pairs:
        if a in bots and b in bots:
            cfg = GameConfig(
                mode=GameMode.INTEGER,
                num_players=2,
                num_rounds=150,
                max_value=100.0,
                history_visibility=HistoryVisibility.FULL,
            )
            replays.append(
                _record_replay(
                    rid,
                    f"1v1 Duel: {a} vs {b} (M=100)",
                    "2 models · 0 clones · M=100 · 150 rounds",
                    [(a, bots[a][0]), (b, bots[b][0])],
                    cfg,
                    seed,
                )
            )
    return replays


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run parallel cached integer-only LUPI arenas and export docs/data.json."
    )
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "results" / "cache")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "docs" / "data.json")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    bots = discover_bots()
    if len(bots) < 2:
        raise SystemExit(f"Need at least 2 bots in bots/*_bot.py, found {len(bots)}")

    names = sorted(bots.keys())
    for n in names:
        report = validate_bot_class(bots[n][0], num_players=5, num_rounds=15)
        if not report.passed:
            raise SystemExit(f"Validation failed for {n}: {report.failures}")
        print(f"[PASS] {n} (hash={bots[n][2]}, lines={bots[n][3]})")

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    arenas_out: dict[str, dict[str, object]] = {}
    all_pair_records: list[dict[str, object]] = []
    total_actual_matches = 0

    for mspec in MELEE_ARENAS:
        m_out, m_recs = _run_melee_arena(
            mspec,
            bots,
            args.cache_dir / f"{mspec.arena_id}.json",
            workers=args.workers,
            force=args.force,
        )
        arenas_out[mspec.arena_id] = m_out
        all_pair_records.extend(m_recs)
        total_actual_matches += mspec.num_matches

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
            key = _pair_cache_key(arena, fam_a, bots[fam_a][2], fam_b, bots[fam_b][2])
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
                        f"bots.{bots[fam_a][1].stem}",
                        fam_b,
                        f"bots.{bots[fam_b][1].stem}",
                    )
                )
        arena_keys[arena.arena_id] = keys

    if pending_jobs:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_eval_pair_worker, job) for job in pending_jobs]
            for fut in as_completed(futures):
                aid, key, rec = fut.result()
                cache_maps[aid][key] = rec

    for arena in PAIR_ARENAS:
        cmap = cache_maps[arena.arena_id]
        cache_file = args.cache_dir / f"{arena.arena_id}.json"
        if misses_by_arena[arena.arena_id] > 0:
            cache_file.write_text(json.dumps(cmap, indent=2) + "\n", encoding="utf-8")
        print(
            f"[{arena.arena_id}] cache hits={hits_by_arena[arena.arena_id]}, "
            f"computed={misses_by_arena[arena.arena_id]}"
        )
        arena_records = [cmap[k] for k in arena_keys[arena.arena_id]]
        all_pair_records.extend(arena_records)
        agg = _aggregate_pair_records(names, arena_records, seed=arena.seed)
        total_actual_matches += int(agg["total_matches"])
        arenas_out[arena.arena_id] = {
            "arena_id": arena.arena_id,
            "title": arena.title,
            "subtitle": arena.subtitle,
            "num_players": arena.num_players,
            "max_value": arena.max_value,
            "num_rounds": arena.num_rounds,
            "is_melee": False,
            **agg,
        }

    overall_agg = _aggregate_pair_records(names, all_pair_records, seed=9999)
    arena_list = list(arenas_out.values())
    n_arenas = len(arena_list)
    by_id_per_arena = [
        {row["id"]: row for row in a["leaderboard"]} for a in arena_list
    ]
    balanced_rows: list[dict[str, object]] = []
    for row in overall_agg["leaderboard"]:
        mid = str(row["id"])
        mean_elo = statistics.fmean(float(m[mid]["elo"]) for m in by_id_per_arena)
        mean_lo = statistics.fmean(float(m[mid]["elo_lo"]) for m in by_id_per_arena)
        mean_hi = statistics.fmean(float(m[mid]["elo_hi"]) for m in by_id_per_arena)
        mean_wr = statistics.fmean(float(m[mid]["win_rate"]) for m in by_id_per_arena)
        balanced_rows.append(
            {
                **row,
                "elo": round(mean_elo, 1),
                "elo_lo": round(mean_lo, 1),
                "elo_hi": round(mean_hi, 1),
                "win_rate": round(mean_wr, 1),
            }
        )
    balanced_rows.sort(key=lambda r: (-float(r["elo"]), -float(r["mean_pts"])))

    balanced_pairwise: dict[str, dict[str, dict[str, object]]] = {a: {} for a in names}
    for a in names:
        for b in names:
            if a == b:
                balanced_pairwise[a][b] = {"win_rate": None, "wdl": [0, 0, 0]}
            else:
                wrs = [float(ar["pairwise"][a][b]["win_rate"]) for ar in arena_list]
                wdl_sum = [
                    sum(int(ar["pairwise"][a][b]["wdl"][k]) for ar in arena_list) for k in range(3)
                ]
                balanced_pairwise[a][b] = {
                    "win_rate": round(statistics.fmean(wrs), 1),
                    "wdl": wdl_sum,
                }

    overall_out = {
        "arena_id": "overall",
        "title": "Overall",
        "subtitle": f"Equal-weighted across all {n_arenas} arenas (25% each: 10P M=100, 10P M=1000, 1v1 Matrix, 5P Multi-Seat)",
        "is_melee": False,
        "total_matches": total_actual_matches,
        "leaderboard": balanced_rows,
        "pairwise": balanced_pairwise,
    }

    replays_out = _build_featured_replays(bots)
    models_meta: dict[str, dict[str, object]] = {}
    for n in names:
        base = MODEL_METADATA.get(
            n,
            {
                "display_name": n,
                "provider": "Custom",
                "family": n,
                "effort": "Standard",
                "strategy_tag": "Custom Bot",
                "blurb": "User-submitted LUPI Arena bot.",
            },
        )
        models_meta[n] = {
            **base,
            "id": n,
            "code_hash": bots[n][2],
            "lines": bots[n][3],
            "file": f"bots/{bots[n][1].name}",
        }

    export_payload = {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "rules_summary": "Integer-only Value-Weighted LUPI · FULL history · Finite caps · 0-Clone 10P & 1v1 + 5P Multi-Seat",
        "models": models_meta,
        "overall": overall_out,
        "arenas": arenas_out,
        "replays": replays_out,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(export_payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nExported {args.out_json} (total matches={total_actual_matches})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
