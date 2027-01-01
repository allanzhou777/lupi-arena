from __future__ import annotations

import argparse
import importlib
import inspect
import itertools
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from lupi_arena.base import BaseBot
from lupi_arena.engine import run_match
from lupi_arena.metrics import summarize_by_split, summarize_tournament
from lupi_arena.tournament import TournamentConfig, build_variant_matrix, run_tournament
from lupi_arena.types import GameConfig, HistoryVisibility, MatchResult
from lupi_arena.validator import validate_bot_class


def discover_bots(include_baselines: bool) -> dict[str, type[BaseBot]]:
    bots_dir = REPO_ROOT / "bots"
    discovered: dict[str, type[BaseBot]] = {}
    for py_file in sorted(bots_dir.glob("*_bot.py")):
        mod_name = f"bots.{py_file.stem}"
        module = importlib.import_module(mod_name)
        for _, obj in inspect.getmembers(module, inspect.isclass):
            if issubclass(obj, BaseBot) and obj is not BaseBot and obj.__module__ == mod_name:
                name = getattr(obj, "family_name", obj.__name__)
                discovered[name] = obj

    if include_baselines:
        from bots.baselines import FixedMidBot, MinValueBot, UniformRandomBot

        for cls in (MinValueBot, FixedMidBot, UniformRandomBot):
            discovered[cls.family_name] = cls

    return discovered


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
    n_bootstrap: int = 200,
    seed: int = 0,
) -> dict[str, tuple[float, float, float]]:
    point = fit_bradley_terry_elo(names, pair_outcomes)
    if len(pair_outcomes) < 2:
        return {n: (point[n], point[n], point[n]) for n in names}

    rng = random.Random(seed)
    samples: dict[str, list[float]] = {n: [] for n in names}
    m = len(pair_outcomes)
    for _ in range(n_bootstrap):
        resampled = [pair_outcomes[rng.randrange(m)] for _ in range(m)]
        boot_elo = fit_bradley_terry_elo(names, resampled, iterations=80)
        for n in names:
            samples[n].append(boot_elo[n])

    ci: dict[str, tuple[float, float, float]] = {}
    for n in names:
        ordered = sorted(samples[n])
        lo = ordered[int(0.025 * len(ordered))]
        hi = ordered[min(len(ordered) - 1, int(0.975 * len(ordered)))]
        ci[n] = (point[n], lo, hi)
    return ci


def match_family_outcome(match: MatchResult, fam_a: str, fam_b: str) -> float:
    scores_a = [match.final_scores[pid] for pid, f in match.seat_families.items() if f == fam_a]
    scores_b = [match.final_scores[pid] for pid, f in match.seat_families.items() if f == fam_b]
    mean_a = statistics.fmean(scores_a)
    mean_b = statistics.fmean(scores_b)
    if mean_a > mean_b:
        return 1.0
    if mean_b > mean_a:
        return 0.0
    return 0.5


def run_grand_melee(
    bots: dict[str, type[BaseBot]],
    num_rounds: int,
    melee_matches: int,
    seed: int,
) -> dict[str, dict[str, object]]:
    names = sorted(bots.keys())
    n_players = len(names)
    rng = random.Random(seed)
    all_matches: list[MatchResult] = []
    per_variant: dict[str, list[MatchResult]] = defaultdict(list)

    for cfg in build_variant_matrix(num_players=n_players, num_rounds=num_rounds, cap_value=100.0):
        for _ in range(melee_matches):
            seats = [(name, bots[name]) for name in names]
            res = run_match(seats, cfg, seed=rng.randrange(0, 2**63), shuffle_seats=True)
            all_matches.append(res)
            per_variant[cfg.variant_label].append(res)

    return {
        "overall": {k: v.to_dict() for k, v in summarize_tournament(all_matches).items()},
        "by_variant": {
            label: {k: v.to_dict() for k, v in summarize_tournament(ms).items()}
            for label, ms in per_variant.items()
        },
    }


def render_report(payload: dict[str, object]) -> str:
    lines: list[str] = [
        "# LUPI Arena — Full Benchmark Report",
        "",
        "## Primary Metric Choice",
        "- **Universal hillclimbing metric (Capped + Unbounded):** Match-level **Bradley-Terry Elo** (from pairwise `FamWin%`) paired with **`AvgRank`** (lower is better). Within each match, higher cumulative points wins (rewarding high-value sniping), while across matches each win counts equally so unbounded `10**150` jackpots cannot distort the leaderboard.",
        "- **Capped-only EV metric:** `MeanPts ± SE` (and `MedPts`) on `cap=100` tracks.",
        "",
        "## 1. Validation Gate",
        "",
        "| Model | Status | Failures |",
        "| :--- | :---: | :--- |",
    ]
    for name, info in sorted(payload["validation"].items()):
        status = "PASS" if info["passed"] else "FAIL"
        errs = "; ".join(info["failures"]) if info["failures"] else "—"
        lines.append(f"| `{name}` | {status} | {errs} |")

    lines.extend(
        [
            "",
            "## 2. All-Pairs Round-Robin Leaderboard (N=5, 8 Integer Variants)",
            "",
            "| Rank | Model | Elo (95% CI) | Overall FamWin% | FULL Hist Win% | NONE Hist Win% | Solo (1v4) Win% | Majority (4v1) Win% | Capped MeanPts |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    elo_table = payload["round_robin"]["elo_ci"]
    stats = payload["round_robin"]["model_stats"]
    ordered = sorted(elo_table.keys(), key=lambda m: elo_table[m]["elo"], reverse=True)
    for rank, m in enumerate(ordered, start=1):
        e = elo_table[m]
        st = stats[m]
        lines.append(
            f"| {rank} | `{m}` | **{e['elo']:.1f}** ({e['lo']:.1f}–{e['hi']:.1f}) | "
            f"{st['overall_win_rate'] * 100:.1f}% | {st['full_hist_win_rate'] * 100:.1f}% | "
            f"{st['none_hist_win_rate'] * 100:.1f}% | {st['solo_1v4_win_rate'] * 100:.1f}% | "
            f"{st['maj_4v1_win_rate'] * 100:.1f}% | {st['capped_mean_pts']:.2f} |"
        )

    lines.extend(["", "## 3. Pairwise Win-Rate Matrix (Row vs. Column)", ""])
    header = "| Model | " + " | ".join(f"`{m}`" for m in ordered) + " |"
    sep = "| :--- | " + " | ".join(":---:" for _ in ordered) + " |"
    lines.extend([header, sep])
    pw = payload["round_robin"]["pairwise_win_rate"]
    for a in ordered:
        cells = []
        for b in ordered:
            if a == b:
                cells.append("—")
            else:
                cells.append(f"{pw[a][b] * 100:.1f}%")
        lines.append(f"| `{a}` | " + " | ".join(cells) + " |")

    if payload["low_vs_high"]:
        lines.extend(
            [
                "",
                "## 4. Reasoning-Effort Scaling (Low vs. High Within Family)",
                "",
                "| Family | Low Elo | High Elo | Elo Delta | Direct High Win% |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for fam, row in sorted(payload["low_vs_high"].items()):
            delta = row["high_elo"] - row["low_elo"]
            lines.append(
                f"| `{fam}` | {row['low_elo']:.1f} | {row['high_elo']:.1f} | "
                f"{delta:+.1f} | {row['direct_high_win_rate'] * 100:.1f}% |"
            )

    if payload["grand_melee"]:
        lines.extend(
            [
                "",
                f"## 5. Grand Melee (All {len(ordered)} Models Simultaneous, 0 Clones)",
                "",
                "| Model | AvgRank | 1stPlace% | MedPts | MeanPts | Forf% |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        melee_overall = payload["grand_melee"]["overall"]
        for m in sorted(melee_overall.keys(), key=lambda k: melee_overall[k]["mean_rank"]):
            s = melee_overall[m]
            lines.append(
                f"| `{m}` | **{s['mean_rank']:.2f}** | {s['seat_first_place_rate'] * 100:.1f}% | "
                f"{s['median_score_per_seat']:.2f} | {s['mean_score_per_seat']:.2f} | "
                f"{s['forfeit_rate'] * 100:.2f}% |"
            )

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full multi-model LUPI Arena benchmark.")
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--matches-per-split", type=int, default=5)
    parser.add_argument("--melee-matches", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-baselines", action="store_true")
    parser.add_argument("--allow-invalid", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results")
    args = parser.parse_args()

    discovered = discover_bots(include_baselines=args.include_baselines)
    if len(discovered) < 2:
        raise SystemExit(
            f"Need at least 2 bots in bots/*_bot.py (found {len(discovered)}). "
            "Pass --include-baselines for a dry run."
        )

    validation: dict[str, dict[str, object]] = {}
    active_bots: dict[str, type[BaseBot]] = {}
    for name, cls in sorted(discovered.items()):
        report = validate_bot_class(cls, num_players=5, num_rounds=20)
        validation[name] = {"passed": report.passed, "failures": list(report.failures)}
        if report.passed or args.allow_invalid:
            active_bots[name] = cls
        print(f"[{'PASS' if report.passed else 'FAIL'}] {name}")

    if len(active_bots) < 2:
        raise SystemExit("Fewer than 2 valid bots passed validation.")

    names = sorted(active_bots.keys())
    variants: list[GameConfig] = build_variant_matrix(
        num_players=5,
        num_rounds=args.rounds,
        cap_value=100.0,
    )

    pair_outcomes: list[tuple[str, str, float]] = []
    pairwise_scores: dict[str, dict[str, list[float]]] = {
        a: {b: [] for b in names} for a in names
    }
    full_hist_outcomes: dict[str, list[float]] = defaultdict(list)
    none_hist_outcomes: dict[str, list[float]] = defaultdict(list)
    solo_1v4_outcomes: dict[str, list[float]] = defaultdict(list)
    maj_4v1_outcomes: dict[str, list[float]] = defaultdict(list)
    capped_seat_scores: dict[str, list[float]] = defaultdict(list)

    for pair_idx, (fam_a, fam_b) in enumerate(itertools.combinations(names, 2)):
        pair_map = {fam_a: active_bots[fam_a], fam_b: active_bots[fam_b]}
        for var_idx, cfg in enumerate(variants):
            tcfg = TournamentConfig(
                game=cfg,
                split_mode="stratified",
                matches_per_split=args.matches_per_split,
                seed=args.seed + pair_idx * 1000 + var_idx * 17,
            )
            matches = run_tournament(pair_map, tcfg)
            for m in matches:
                out_a = match_family_outcome(m, fam_a, fam_b)
                out_b = 1.0 - out_a
                pair_outcomes.append((fam_a, fam_b, out_a))
                pairwise_scores[fam_a][fam_b].append(out_a)
                pairwise_scores[fam_b][fam_a].append(out_b)

                if cfg.history_visibility == HistoryVisibility.FULL:
                    full_hist_outcomes[fam_a].append(out_a)
                    full_hist_outcomes[fam_b].append(out_b)
                else:
                    none_hist_outcomes[fam_a].append(out_a)
                    none_hist_outcomes[fam_b].append(out_b)

                if cfg.max_value is not None:
                    for pid, fam in m.seat_families.items():
                        capped_seat_scores[fam].append(m.final_scores[pid])

            by_split = summarize_by_split(matches)
            for split_summary in by_split.values():
                for fam, summ in split_summary.items():
                    seats_per_match = summ.seats_played / max(1, summ.matches_played)
                    if seats_per_match == 1.0:
                        solo_1v4_outcomes[fam].append(summ.family_mean_win_rate)
                    elif seats_per_match == 4.0:
                        maj_4v1_outcomes[fam].append(summ.family_mean_win_rate)

    elo_ci_raw = bootstrap_elo_ci(names, pair_outcomes, n_bootstrap=200, seed=args.seed)
    elo_ci = {
        m: {"elo": vals[0], "lo": vals[1], "hi": vals[2]} for m, vals in elo_ci_raw.items()
    }
    pairwise_win_rate = {
        a: {
            b: (statistics.fmean(pairwise_scores[a][b]) if pairwise_scores[a][b] else 0.5)
            for b in names
        }
        for a in names
    }
    model_stats = {}
    for m in names:
        all_o = [sc for b in names if b != m for sc in pairwise_scores[m][b]]
        model_stats[m] = {
            "overall_win_rate": statistics.fmean(all_o) if all_o else 0.5,
            "full_hist_win_rate": statistics.fmean(full_hist_outcomes[m])
            if full_hist_outcomes[m]
            else 0.5,
            "none_hist_win_rate": statistics.fmean(none_hist_outcomes[m])
            if none_hist_outcomes[m]
            else 0.5,
            "solo_1v4_win_rate": statistics.fmean(solo_1v4_outcomes[m])
            if solo_1v4_outcomes[m]
            else 0.5,
            "maj_4v1_win_rate": statistics.fmean(maj_4v1_outcomes[m])
            if maj_4v1_outcomes[m]
            else 0.5,
            "capped_mean_pts": statistics.fmean(capped_seat_scores[m])
            if capped_seat_scores[m]
            else 0.0,
        }

    low_vs_high: dict[str, dict[str, float]] = {}
    for m in names:
        if m.endswith("_low"):
            prefix = m[:-4]
            high_name = f"{prefix}_high"
            if high_name in active_bots:
                low_vs_high[prefix] = {
                    "low_elo": elo_ci[m]["elo"],
                    "high_elo": elo_ci[high_name]["elo"],
                    "direct_high_win_rate": pairwise_win_rate[high_name][m],
                }

    grand_melee = (
        run_grand_melee(active_bots, args.rounds, args.melee_matches, seed=args.seed + 99999)
        if len(active_bots) >= 3
        else {}
    )

    payload: dict[str, object] = {
        "config": {
            "rounds": args.rounds,
            "matches_per_split": args.matches_per_split,
            "melee_matches": args.melee_matches,
            "seed": args.seed,
            "variants": [c.variant_label for c in variants],
        },
        "validation": validation,
        "round_robin": {
            "elo_ci": elo_ci,
            "pairwise_win_rate": pairwise_win_rate,
            "model_stats": model_stats,
        },
        "low_vs_high": low_vs_high,
        "grand_melee": grand_melee,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "benchmark_raw.json"
    report_path = args.out_dir / "REPORT.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(render_report(payload), encoding="utf-8")
    print(f"\nWrote {json_path}")
    print(f"Wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
