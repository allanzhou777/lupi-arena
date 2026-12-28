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
from lupi_arena.metrics import summarize_tournament
from lupi_arena.types import GameConfig, GameMode, HistoryVisibility, MatchResult
from lupi_arena.validator import validate_bot_class


@dataclass(frozen=True)
class ArenaSpec:
    arena_id: str
    title: str
    subtitle: str
    num_players: int
    max_value: int
    num_rounds: int
    splits_per_pair: tuple[tuple[int, int], ...]
    matches_per_split: int
    seed: int


ARENAS: tuple[ArenaSpec, ...] = (
    ArenaSpec(
        arena_id="standard_5p",
        title="5P Standard (M=100)",
        subtitle="Classic 5-player integer LUPI, cap 100, FULL history, mirrored splits 1v4/2v3/3v2/4v1",
        num_players=5,
        max_value=100,
        num_rounds=150,
        splits_per_pair=((1, 4), (2, 3), (3, 2), (4, 1)),
        matches_per_split=6,
        seed=1001,
    ),
    ArenaSpec(
        arena_id="small_3p",
        title="3P Minimal (M=100)",
        subtitle="Smallest true LUPI game (3 seats), cap 100, FULL history, mirrored 1v2/2v1 splits",
        num_players=3,
        max_value=100,
        num_rounds=150,
        splits_per_pair=((1, 2), (2, 1)),
        matches_per_split=8,
        seed=2002,
    ),
    ArenaSpec(
        arena_id="large_10p",
        title="10P Large Field (M=200)",
        subtitle="Wide collision zone (10 seats), cap 200, FULL history, mirrored 1v9/3v7/5v5/7v3/9v1",
        num_players=10,
        max_value=200,
        num_rounds=150,
        splits_per_pair=((1, 9), (3, 7), (5, 5), (7, 3), (9, 1)),
        matches_per_split=3,
        seed=3003,
    ),
    ArenaSpec(
        arena_id="high_stakes_5p",
        title="5P High-Stakes (M=1000)",
        subtitle="High-reward sniping tension (5 seats), cap 1000, FULL history, mirrored 1v4/2v3/3v2/4v1",
        num_players=5,
        max_value=1000,
        num_rounds=150,
        splits_per_pair=((1, 4), (2, 3), (3, 2), (4, 1)),
        matches_per_split=6,
        seed=4004,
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
        "blurb": "Field-belief tracker with covert clone identification, team lockout planning when in majority, and margin-aware solo sniping/jackpot defense when outnumbered or in Grand Melee.",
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
        "strategy_tag": "Pure Single-Agent Exact Nash + Adaptive",
        "blurb": "Pure single-agent GTO shooting solver (exact & Poisson Nash), min-monopoly blocking, and trend-aware adaptive bidding with no clone signaling.",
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


def fit_bradley_terry_elo(
    names: list[str],
    pair_outcomes: list[tuple[str, str, float]],
    iterations: int = 200,
) -> dict[str, float]:
    ratings = {n: 1.0 for n in names}
    wins: dict[str, float] = {n: 0.0 for n in names}
    totals: dict[tuple[str, str], float] = defaultdict(float)

    for a, b, score_a in pair_outcomes:
        wins[a] += score_a
        wins[b] += 1.0 - score_a
        key = (a, b) if a < b else (b, a)
        totals[key] += 1.0

    for _ in range(iterations):
        next_ratings: dict[str, float] = {}
        for i in names:
            denom = 0.0
            for j in names:
                if i == j:
                    continue
                key = (i, j) if i < j else (j, i)
                n_ij = totals.get(key, 0.0)
                if n_ij > 0.0:
                    denom += n_ij / (ratings[i] + ratings[j])
            next_ratings[i] = max(1e-6, (wins[i] + 1e-3) / max(1e-6, denom))
        geo_mean = math.exp(sum(math.log(v) for v in next_ratings.values()) / len(names))
        ratings = {k: v / geo_mean for k, v in next_ratings.items()}

    return {k: 1500.0 + 400.0 * math.log10(v) for k, v in ratings.items()}


def bootstrap_elo_ci(
    names: list[str],
    pair_outcomes: list[tuple[str, str, float]],
    n_bootstrap: int = 300,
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
        boot_elo = fit_bradley_terry_elo(names, resampled, iterations=80)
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
    arena: ArenaSpec,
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
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _evaluate_pair_in_arena(
    arena: ArenaSpec,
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
    solo_a: list[float] = []
    maj_a: list[float] = []
    solo_b: list[float] = []
    maj_b: list[float] = []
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
            if count_a == 1:
                solo_a.append(out)
                maj_b.append(1.0 - out)
            elif count_b == 1:
                maj_a.append(out)
                solo_b.append(1.0 - out)

    return {
        "fam_a": fam_a,
        "fam_b": fam_b,
        "outcomes_a": outcomes_a,
        "wins_a": wins_a,
        "draws": draws,
        "losses_a": losses_a,
        "scores_a": scores_a,
        "scores_b": scores_b,
        "solo_a": solo_a,
        "maj_a": maj_a,
        "solo_b": solo_b,
        "maj_b": maj_b,
    }


def _aggregate_arena(
    names: list[str],
    pair_records: list[dict[str, object]],
    seed: int,
) -> dict[str, object]:
    outcomes: list[tuple[str, str, float]] = []
    pw_wins: dict[str, dict[str, list[float]]] = {a: {b: [] for b in names} for a in names}
    pw_wdl: dict[str, dict[str, list[int]]] = {a: {b: [0, 0, 0] for b in names} for a in names}
    seat_scores: dict[str, list[float]] = defaultdict(list)
    solo_scores: dict[str, list[float]] = defaultdict(list)
    maj_scores: dict[str, list[float]] = defaultdict(list)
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
        pw_wdl[a][b] = [wa, dr, la]
        pw_wdl[b][a] = [la, dr, wa]

        seat_scores[a].extend(rec["scores_a"])
        seat_scores[b].extend(rec["scores_b"])
        solo_scores[a].extend(rec["solo_a"])
        maj_scores[a].extend(rec["maj_a"])
        solo_scores[b].extend(rec["solo_b"])
        maj_scores[b].extend(rec["maj_b"])

    elo_ci = bootstrap_elo_ci(names, outcomes, n_bootstrap=300, seed=seed)
    rows: list[dict[str, object]] = []
    for n in names:
        w, d, l_cnt = wdl[n]
        total = max(1, w + d + l_cnt)
        sc = seat_scores[n]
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
                "mean_pts": round(statistics.fmean(sc), 2) if sc else 0.0,
                "median_pts": round(statistics.median(sc), 2) if sc else 0.0,
                "solo_win_rate": round(statistics.fmean(solo_scores[n]) * 100.0, 1)
                if solo_scores[n]
                else None,
                "maj_win_rate": round(statistics.fmean(maj_scores[n]) * 100.0, 1)
                if maj_scores[n]
                else None,
            }
        )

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


def _run_grand_melee(
    bots: dict[str, tuple[type[BaseBot], Path, str, int]],
    cache_path: Path,
    num_rounds: int = 150,
    num_matches: int = 40,
    max_value: int = 100,
    seed: int = 5005,
) -> dict[str, object]:
    names = sorted(bots.keys())
    sig_parts = [f"{n}:{bots[n][2]}" for n in names]
    cache_key = hashlib.sha256(
        f"melee|M={max_value}|T={num_rounds}|K={num_matches}|seed={seed}|{'|'.join(sig_parts)}".encode()
    ).hexdigest()[:24]

    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("cache_key") == cache_key:
            print("[CACHE HIT] grand_melee")
            return cached["data"]

    cfg = GameConfig(
        mode=GameMode.INTEGER,
        num_players=len(names),
        num_rounds=num_rounds,
        max_value=float(max_value),
        hide_num_players=False,
        history_visibility=HistoryVisibility.FULL,
    )
    rng = random.Random(seed)
    matches: list[MatchResult] = []
    for _ in range(num_matches):
        seats = [(n, bots[n][0]) for n in names]
        matches.append(run_match(seats, cfg, seed=rng.randrange(0, 2**63), shuffle_seats=True))

    summ = summarize_tournament(matches)
    rows = [
        {
            "id": n,
            "avg_rank": round(summ[n].mean_rank, 2),
            "first_place_rate": round(summ[n].seat_first_place_rate * 100.0, 1),
            "mean_pts": round(summ[n].mean_score_per_seat, 2),
            "median_pts": round(summ[n].median_score_per_seat, 2),
            "matches": num_matches,
        }
        for n in names
    ]
    rows.sort(key=lambda r: (float(r["avg_rank"]), -float(r["mean_pts"])))
    data = {
        "arena_id": "grand_melee",
        "title": f"{len(names)}P Grand Melee (0 Clones)",
        "subtitle": f"All {len(names)} models simultaneously at one table, cap {max_value}, FULL history, {num_matches} matches",
        "total_matches": num_matches,
        "leaderboard": rows,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({"cache_key": cache_key, "data": data}, indent=2) + "\n",
        encoding="utf-8",
    )
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description="Run cached integer-only LUPI arenas and export docs/data.json.")
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "results" / "cache")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "docs" / "data.json")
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

    for arena in ARENAS:
        cache_file = args.cache_dir / f"{arena.arena_id}.json"
        cache_map: dict[str, dict[str, object]] = (
            json.loads(cache_file.read_text(encoding="utf-8"))
            if cache_file.exists() and not args.force
            else {}
        )
        arena_records: list[dict[str, object]] = []
        hits = 0
        misses = 0

        for fam_a, fam_b in itertools.combinations(names, 2):
            key = _pair_cache_key(arena, fam_a, bots[fam_a][2], fam_b, bots[fam_b][2])
            if key in cache_map:
                rec = cache_map[key]
                hits += 1
            else:
                rec = _evaluate_pair_in_arena(arena, fam_a, bots[fam_a][0], fam_b, bots[fam_b][0])
                cache_map[key] = rec
                misses += 1
            arena_records.append(rec)
            all_pair_records.append(rec)

        cache_file.write_text(json.dumps(cache_map, indent=2) + "\n", encoding="utf-8")
        print(f"[{arena.arena_id}] cache hits={hits}, computed={misses}")

        agg = _aggregate_arena(names, arena_records, seed=arena.seed)
        arenas_out[arena.arena_id] = {
            "arena_id": arena.arena_id,
            "title": arena.title,
            "subtitle": arena.subtitle,
            "num_players": arena.num_players,
            "max_value": arena.max_value,
            "num_rounds": arena.num_rounds,
            **agg,
        }

    overall_agg = _aggregate_arena(names, all_pair_records, seed=9999)
    overall_out = {
        "arena_id": "overall",
        "title": "Overall Leaderboard",
        "subtitle": "Pooled across all 4 bounded integer FULL-history arenas (3P, 5P M=100, 10P M=200, 5P M=1000)",
        **overall_agg,
    }

    melee_cache = args.cache_dir / "grand_melee.json"
    if args.force and melee_cache.exists():
        melee_cache.unlink()
    grand_melee_out = _run_grand_melee(bots, melee_cache)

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

    low_vs_high: list[dict[str, object]] = []
    elo_by_id = {row["id"]: row for row in overall_out["leaderboard"]}
    for n in names:
        if n.endswith("_low"):
            prefix = n[:-4]
            high_id = f"{prefix}_high"
            if high_id in elo_by_id:
                low_vs_high.append(
                    {
                        "family": prefix,
                        "provider": models_meta[high_id]["provider"],
                        "low_id": n,
                        "high_id": high_id,
                        "low_elo": elo_by_id[n]["elo"],
                        "high_elo": elo_by_id[high_id]["elo"],
                        "delta_elo": round(
                            float(elo_by_id[high_id]["elo"]) - float(elo_by_id[n]["elo"]), 1
                        ),
                        "low_pts": elo_by_id[n]["mean_pts"],
                        "high_pts": elo_by_id[high_id]["mean_pts"],
                        "direct_high_win_rate": overall_out["pairwise"][high_id][n]["win_rate"],
                    }
                )
    low_vs_high.sort(key=lambda r: -float(r["high_elo"]))

    export_payload = {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "rules_summary": "Integer-only Value-Weighted LUPI | FULL history | Bounded finite caps | Stratified mirrored splits",
        "models": models_meta,
        "overall": overall_out,
        "arenas": arenas_out,
        "grand_melee": grand_melee_out,
        "low_vs_high": low_vs_high,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(export_payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nExported {args.out_json} (overall matches={overall_out['total_matches']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
