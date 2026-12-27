from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from lupi_arena.types import MatchResult


@dataclass(frozen=True)
class FamilySummary:
    family: str
    matches_played: int
    seats_played: int
    mean_score_per_seat: float
    se_score_per_seat: float
    median_score_per_seat: float
    mean_points_per_round: float
    mean_rank: float
    seat_first_place_rate: float
    family_mean_win_rate: float
    forfeit_rate: float
    hook_error_rate: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _compute_seat_ranks(final_scores: dict[int, float]) -> dict[int, float]:
    sorted_scores = sorted(final_scores.values(), reverse=True)
    ranks: dict[int, float] = {}
    for pid, sc in final_scores.items():
        first_idx = sorted_scores.index(sc)
        tie_count = sorted_scores.count(sc)
        ranks[pid] = first_idx + 1.0 + (tie_count - 1) / 2.0
    return ranks


def _standard_error(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    return statistics.stdev(values) / math.sqrt(n)


def summarize_tournament(results: Sequence[MatchResult]) -> dict[str, FamilySummary]:
    seat_scores: dict[str, list[float]] = defaultdict(list)
    points_per_round: dict[str, list[float]] = defaultdict(list)
    seat_ranks: dict[str, list[float]] = defaultdict(list)
    matches_played: Counter[str] = Counter()
    first_place_credits: defaultdict[str, float] = defaultdict(float)
    family_mean_wins: defaultdict[str, float] = defaultdict(float)
    forfeits_total: Counter[str] = Counter()
    hook_errors_total: Counter[str] = Counter()
    rounds_total: Counter[str] = Counter()

    for match in results:
        present_families = set(match.seat_families.values())
        for fam in present_families:
            matches_played[fam] += 1

        ranks = _compute_seat_ranks(dict(match.final_scores))
        for pid, fam in match.seat_families.items():
            score = match.final_scores[pid]
            seat_scores[fam].append(score)
            points_per_round[fam].append(score / match.config.num_rounds)
            seat_ranks[fam].append(ranks[pid])
            forfeits_total[fam] += match.forfeit_counts[pid]
            hook_errors_total[fam] += match.hook_errors[pid]
            rounds_total[fam] += match.config.num_rounds

        max_seat_score = max(match.final_scores.values())
        top_seats = [pid for pid, sc in match.final_scores.items() if sc == max_seat_score]
        credit = 1.0 / len(top_seats)
        for pid in top_seats:
            first_place_credits[match.seat_families[pid]] += credit

        fam_means: dict[str, float] = {}
        for fam in present_families:
            f_scores = [
                match.final_scores[pid]
                for pid, f in match.seat_families.items()
                if f == fam
            ]
            fam_means[fam] = statistics.fmean(f_scores)
        best_mean = max(fam_means.values())
        top_fams = [f for f, m in fam_means.items() if m == best_mean]
        fam_credit = 1.0 / len(top_fams)
        for fam in top_fams:
            family_mean_wins[fam] += fam_credit

    summaries: dict[str, FamilySummary] = {}
    for fam in sorted(seat_scores.keys()):
        m_count = matches_played[fam]
        r_count = max(1, rounds_total[fam])
        summaries[fam] = FamilySummary(
            family=fam,
            matches_played=m_count,
            seats_played=len(seat_scores[fam]),
            mean_score_per_seat=statistics.fmean(seat_scores[fam]),
            se_score_per_seat=_standard_error(seat_scores[fam]),
            median_score_per_seat=statistics.median(seat_scores[fam]),
            mean_points_per_round=statistics.fmean(points_per_round[fam]),
            mean_rank=statistics.fmean(seat_ranks[fam]),
            seat_first_place_rate=first_place_credits[fam] / m_count,
            family_mean_win_rate=family_mean_wins[fam] / m_count,
            forfeit_rate=forfeits_total[fam] / r_count,
            hook_error_rate=hook_errors_total[fam] / r_count,
        )
    return summaries


def summarize_by_split(results: Sequence[MatchResult]) -> dict[str, dict[str, FamilySummary]]:
    grouped: dict[str, list[MatchResult]] = defaultdict(list)
    for match in results:
        counts = Counter(match.seat_families.values())
        key = ", ".join(f"{fam}={counts[fam]}" for fam in sorted(counts.keys()))
        grouped[key].append(match)
    return {key: summarize_tournament(matches) for key, matches in sorted(grouped.items())}


def format_summary_table(summaries: dict[str, FamilySummary]) -> str:
    header = (
        f"{'Family':<20} {'Seats':>5} {'MeanPts':>10} {'SE':>7} {'MedPts':>10} "
        f"{'AvgRank':>8} {'1stPlace%':>10} {'FamWin%':>8} {'Forf%':>7} {'HookErr%':>9}"
    )
    lines = [header, "-" * len(header)]
    ordered = sorted(
        summaries.values(),
        key=lambda s: (-s.mean_score_per_seat, s.mean_rank),
    )
    for s in ordered:
        lines.append(
            f"{s.family:<20} {s.seats_played:>5} {s.mean_score_per_seat:>10.2f} "
            f"{s.se_score_per_seat:>7.2f} {s.median_score_per_seat:>10.2f} "
            f"{s.mean_rank:>8.2f} {s.seat_first_place_rate * 100:>9.1f}% "
            f"{s.family_mean_win_rate * 100:>7.1f}% {s.forfeit_rate * 100:>6.2f}% "
            f"{s.hook_error_rate * 100:>8.2f}%"
        )
    return "\n".join(lines)
