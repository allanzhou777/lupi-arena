"""Value-weighted LUPI bot built from opponent modelling and Bayesian inference.

With full history every seat is forecast by a Bayesian mixture of small experts, joint outcomes are
simulated from those forecasts, and the best response is played. Seats that prove membership through
a bid signature are planned for jointly. Without history, the bot infers the opposing population from
its own score changes and plays a smoothed best response to the posterior.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import accumulate

from lupi_arena.base import BaseBot
from lupi_arena.types import MAX_FINITE_INT_BID, GameConfig, HistoryVisibility, RoundResult

UnitSource = Callable[[], float]

WORD_MASK = (1 << 64) - 1
UNIT_BITS = 53
SMALL_SCALE = 100
EXACT_GRID_LIMIT = 256
TOP_PERCENTILES = (10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 95, 98)
OPEN_EXPONENTS = tuple(2 + step / 4 for step in range(1, 592))
BLIND_EXPONENTS = (3, 4, 6, 9, 15, 30, 50, 75, 100, 120, 135, 142, 145, 147, 148, 149)
PLAUSIBLE_TABLE_SIZES = (2, 3, 5, 10, 20)


def mix_word(word: int) -> int:
    word = (word + 0x9E3779B97F4A7C15) & WORD_MASK
    word = ((word ^ (word >> 30)) * 0xBF58476D1CE4E5B9) & WORD_MASK
    word = ((word ^ (word >> 27)) * 0x94D049BB133111EB) & WORD_MASK
    return word ^ (word >> 31)


def fold_words(words: Iterable[int]) -> int:
    digest = 0x6C757069
    for word in words:
        digest = mix_word(digest ^ (word & WORD_MASK) ^ mix_word(word >> 64))
    return digest


class PublicDice:
    """Reproducible uniform stream keyed by information every seat can observe."""

    def __init__(self, key: int) -> None:
        self._state = key & WORD_MASK

    def unit(self) -> float:
        self._state = mix_word(self._state)
        return (self._state >> (64 - UNIT_BITS)) / (1 << UNIT_BITS)


def scale_unit(width: int, unit: float) -> int:
    return (width * int(unit * (1 << UNIT_BITS))) >> UNIT_BITS


class BidGrid:
    """Partition of the legal bids into singleton tokens and geometric buckets."""

    def __init__(self, limit: int, exponents: Iterable[float]) -> None:
        self.limit = limit
        if limit <= EXACT_GRID_LIMIT:
            lows = list(range(1, limit + 1))
        else:
            powers = (round(1000 * 10 ** (e % 1)) * 10 ** int(e) // 1000 for e in exponents)
            upper = {limit * percent // 100 for percent in TOP_PERCENTILES} | {limit}
            crest = min(upper)
            upper.update(power for power in powers if power < crest)
            lows = [*range(1, SMALL_SCALE + 1), *sorted(v for v in upper if v > SMALL_SCALE)]
        self.lows = lows
        self.size = len(lows)
        self.widths = [high - low for low, high in zip(lows, lows[1:] + [limit + 1], strict=True)]
        self.exact = [width == 1 for width in self.widths]

    def token(self, value: int) -> int:
        return bisect_right(self.lows, value) - 1

    def undercut_value(self, token: int, unit: float) -> int:
        return self.lows[token] + scale_unit(max(1, self.widths[token] // 20), unit)

    def spread_value(self, token: int, unit: float) -> int:
        return self.lows[token] + scale_unit(self.widths[token], unit)


class TokenLaw:
    """Fixed probability law over grid tokens."""

    def __init__(self, grid: BidGrid, weights: Sequence[float]) -> None:
        total = sum(weights)
        self.grid = grid
        self.probabilities = [weight / total for weight in weights]
        self.cumulative = list(accumulate(self.probabilities))

    def draw(self, unit: UnitSource) -> int:
        token = min(self.grid.size - 1, bisect_right(self.cumulative, unit()))
        return self.grid.spread_value(token, unit())


def poisson_equilibrium(size: int, rivals: int) -> list[float]:
    """Indifference solution of value-weighted LUPI with a Poisson number of rivals."""

    def intensities(value: float) -> list[float]:
        survival = 1.0
        result = []
        for bid in range(1, size + 1):
            rate = max(0.0, math.log(max(bid * survival, 1e-300) / value))
            survival *= 1.0 - rate * math.exp(-rate)
            result.append(rate)
        return result

    low, high = 1e-9, float(size)
    for _ in range(36):
        middle = math.sqrt(low * high)
        if sum(intensities(middle)) > rivals:
            low = middle
        else:
            high = middle
    rates = intensities(high)
    total = sum(rates)
    return [rate / total for rate in rates] if total > 0 else [1.0] + [0.0] * (size - 1)


class DecayedTally:
    """Exponentially discounted token counts with constant-time updates."""

    def __init__(self, decay: float) -> None:
        self.growth = 1.0 / decay
        self.increment = 1.0
        self.total = 0.0
        self.counts: dict[int, float] = {}

    def add(self, token: int) -> None:
        self.increment *= self.growth
        self.counts[token] = self.counts.get(token, 0.0) + self.increment
        self.total += self.increment
        if self.increment > 1e100:
            self.counts = {key: weight / self.increment for key, weight in self.counts.items()}
            self.total /= self.increment
            self.increment = 1.0

    def share(self, token: int) -> float:
        return self.counts.get(token, 0.0) / self.total if self.total else 0.0


def smallest_unique(values: Sequence[int]) -> int | None:
    counts = Counter(values)
    return min((value for value, count in counts.items() if count == 1), default=None)


def rival_minima(bids: dict[int, int], ceiling: int) -> dict[int, int]:
    """Smallest unique bid each seat had to stay below, with ceiling + 1 when none existed."""
    counts = Counter(bids.values())
    uniques = sorted(value for value, count in counts.items() if count == 1)
    first = uniques[0] if uniques else ceiling + 1
    second = uniques[1] if len(uniques) > 1 else ceiling + 1
    minima = {}
    for seat, value in bids.items():
        if counts[value] == 1:
            minima[seat] = second if value == first else first
        elif counts[value] == 2:
            minima[seat] = min(first, value)
        else:
            minima[seat] = first
    return minima


def hindsight_bid(minima: Sequence[int], decay: float) -> int:
    """Bid with the best discounted payoff against remembered rival minima."""
    weighted = sorted(
        ((minimum, decay**lag) for lag, minimum in enumerate(reversed(minima))), reverse=True
    )
    best_bid, best_score, reach = 1, -1.0, 0.0
    for minimum, weight in weighted:
        reach += weight
        if (minimum - 1) * reach > best_score:
            best_bid, best_score = max(1, minimum - 1), (minimum - 1) * reach
    return best_bid


class SeatForecaster:
    """Bayesian mixture of behavioural experts predicting one seat's next bid."""

    SLOW_DECAY = 0.98
    FAST_DECAY = 0.7
    SWITCH_RATE = 0.03
    FLOOR = 0.04
    POINT_OFFSETS = ((0, 0.8), (-1, 0.1), (-2, 0.04), (1, 0.03))
    MEMORY = 30

    def __init__(self, grid: BidGrid, equilibrium: TokenLaw, broad: TokenLaw) -> None:
        self.grid = grid
        self.laws = (equilibrium, broad)
        self.bids: list[int] = []
        self.minima: list[int] = []
        self.latest: dict[int, int] = {}
        self.slow = DecayedTally(self.SLOW_DECAY)
        self.fast = DecayedTally(self.FAST_DECAY)
        self.successors: dict[int, list[int]] = {}
        self.kernel_radius = max(1, min(4, grid.size // 25))
        self.points: list[int] = []
        self.weights = [0.3, 0.3, 0.1, 0.05, 0.1, 0.05, 0.025, 0.025, 0.025, 0.025]

    def _successor_share(self, token: int) -> float:
        followers = self.successors.get(self.grid.token(self.bids[-1]), []) if self.bids else []
        if not followers:
            return self.slow.share(token)
        recent = followers[-8:]
        return sum(self.grid.token(value) == token for value in recent) / len(recent)

    def _point_share(self, point: int, token: int) -> float:
        offset = token - self.grid.token(point)
        return next((weight for shift, weight in self.POINT_OFFSETS if shift == offset), 0.0)

    def _likelihoods(self, token: int) -> list[float]:
        radius = self.kernel_radius
        kernel = sum(self.slow.share(token + shift) for shift in range(-radius, radius + 1))
        shares = [law.probabilities[token] for law in self.laws]
        shares += [self.slow.share(token), self.fast.share(token), kernel / (2 * radius + 1)]
        shares.append(self._successor_share(token))
        shares += [self._point_share(point, token) for point in self.points]
        return shares

    def observe(self, value: int, rival_minimum: int) -> None:
        token = self.grid.token(value)
        if self.points:
            floor = self.FLOOR / self.grid.size
            scored = [
                weight * ((1.0 - self.FLOOR) * share + floor)
                for weight, share in zip(self.weights, self._likelihoods(token), strict=True)
            ]
            total = sum(scored)
            reset = self.SWITCH_RATE / len(scored)
            self.weights = [(1.0 - self.SWITCH_RATE) * s / total + reset for s in scored]
        if self.bids:
            self.successors.setdefault(self.grid.token(self.bids[-1]), []).append(value)
        self.bids.append(value)
        self.minima.append(rival_minimum)
        self.latest[token] = value
        self.slow.add(token)
        self.fast.add(token)
        self._refresh_points()

    def _refresh_points(self) -> None:
        recent = self.minima[-self.MEMORY :]
        previous = self.bids[-2] if len(self.bids) > 1 else self.bids[-1]
        trend = 2 * self.bids[-1] - previous
        self.points = [
            max(1, recent[-1] - 1),
            hindsight_bid(recent, 0.97),
            hindsight_bid(recent, 0.75),
            min(self.grid.limit, max(1, trend)),
        ]

    def density(self) -> list[float]:
        """Mixture probability of every token for the next bid."""
        size = self.grid.size
        equilibrium, broad, slow, fast, kernel, successor, *points = self.weights
        first, second = (law.probabilities for law in self.laws)
        if not self.bids:
            total = equilibrium + broad
            return [
                (equilibrium * p + broad * q) / total for p, q in zip(first, second, strict=True)
            ]
        radius = self.kernel_radius
        steps = [0.0] * (size + 1)
        unit = kernel / ((2 * radius + 1) * self.slow.total)
        for token, count in self.slow.counts.items():
            steps[max(0, token - radius)] += unit * count
            steps[min(size, token + radius + 1)] -= unit * count
        result = [
            equilibrium * p + broad * q + smooth
            for p, q, smooth in zip(first, second, accumulate(steps), strict=False)
        ]
        followers = self.successors.get(self.grid.token(self.bids[-1]), [])[-8:]
        if followers:
            for value in followers:
                result[self.grid.token(value)] += successor / len(followers)
        else:
            slow += successor
        for tally, weight in ((self.slow, slow), (self.fast, fast)):
            for token, count in tally.counts.items():
                result[token] += weight * count / tally.total
        for point, weight in zip(self.points, points, strict=True):
            token = self.grid.token(point)
            for shift, share in self.POINT_OFFSETS:
                if 0 <= token + shift < size:
                    result[token + shift] += weight * share
        total = sum(result)
        return [value / total for value in result]


@dataclass(frozen=True)
class Stakes:
    """Utility of a winning bid, optionally adding a small-scale term for unbounded play."""

    limit: int
    local_scale: float = 1.0
    local_weight: float = 0.0

    def worth(self, value: int) -> float:
        share = value / self.limit
        if self.local_weight <= 0.0:
            return share
        return share + self.local_weight * min(1.0, value / self.local_scale)


class ScenarioBoard:
    """Scores coalition bids against weighted samples of a few outsiders' joint bids."""

    def __init__(
        self, grid: BidGrid, stakes: Stakes, scenarios: Counter[tuple[int, ...]], denial: float
    ) -> None:
        self.grid = grid
        self.denial = denial
        self.worth = stakes.worth
        self.token_worth = [stakes.worth(low) for low in grid.lows]
        self.scenarios = []
        for bids, weight in scenarios.items():
            counts = Counter(bids)
            uniques = sorted(value for value, count in counts.items() if count == 1)
            repeated = [value for value, count in counts.items() if count > 1]
            self.scenarios.append((uniques, repeated, counts, float(weight)))

    def _contests(
        self, own: list[int]
    ) -> Iterable[tuple[list[int], list[int], list[float], float]]:
        """Yield leading unique bids, blocked bids, outcome values and weight per scenario."""
        own_counts = Counter(own)
        singles = sorted(value for value, count in own_counts.items() if count == 1)
        own_repeated = [value for value, count in own_counts.items() if count > 1]
        for uniques, repeated, counts, weight in self.scenarios:
            rivals = [value for value in uniques if value not in own_counts][:2]
            allies = [value for value in singles if value not in counts][:2]
            leaders = sorted(rivals + allies)[:2]
            values = [
                self.worth(value) if value in own_counts else -self.denial * self.worth(value)
                for value in leaders
            ]
            shared = [value for value in uniques if value in own_counts]
            blocked = repeated + own_repeated + shared
            yield leaders, blocked, values, weight

    def single_scores(self, own: list[int]) -> list[float]:
        """Value of adding one bid at every token."""
        grid, size, worth = self.grid, self.grid.size, self.token_worth
        reach = [0.0] * (size + 1)
        forgone = [0.0] * (size + 1)
        correction = [0.0] * size
        baseline = 0.0
        for leaders, blocked, values, weight in self._contests(own):
            base = values[0] if values else 0.0
            baseline += weight * base
            edge = size
            if leaders:
                edge = grid.token(leaders[0])
                if grid.exact[edge]:
                    after = values[1] if len(values) > 1 else 0.0
                    correction[edge] += weight * (after - base)
                elif leaders[0] > grid.lows[edge] + grid.widths[edge] // 20:
                    edge += 1
            reach[edge] += weight
            forgone[edge] += weight * base
            for value in set(blocked):
                token = grid.token(value)
                if token < edge and grid.exact[token]:
                    correction[token] -= weight * (worth[token] - base)
        reachable = list(accumulate(reversed(reach)))[::-1]
        displaced = list(accumulate(reversed(forgone)))[::-1]
        return [
            baseline + worth[t] * reachable[t + 1] - displaced[t + 1] + correction[t]
            for t in range(size)
        ]

    def best_pair(self, own: list[int]) -> tuple[int, float]:
        """Token whose double occupation helps most, with the improvement it brings."""
        gains: dict[int, float] = {}
        for leaders, _, values, weight in self._contests(own):
            if leaders:
                token = self.grid.token(leaders[0])
                if self.grid.exact[token]:
                    after = values[1] if len(values) > 1 else 0.0
                    gains[token] = gains.get(token, 0.0) + weight * (after - values[0])
        token = max(gains, key=gains.__getitem__, default=0)
        return token, gains.get(token, 0.0)


class DensityBoard:
    """Scores coalition bids analytically, treating token counts of many outsiders as independent."""

    def __init__(
        self, grid: BidGrid, stakes: Stakes, densities: list[list[float]], denial: float
    ) -> None:
        self.grid = grid
        self.worth = [stakes.worth(low) for low in grid.lows]
        self.empty = []
        self.idle = []
        self.occupied = []
        for exact, worth, column in zip(
            grid.exact, self.worth, zip(*densities, strict=True), strict=True
        ):
            vacant, odds = 1.0, 0.0
            for share in column:
                absent = max(1e-4, 1.0 - share)
                vacant *= absent
                odds += share / absent
            lone = min(1.0, vacant * odds) if exact else 1.0 - vacant
            self.empty.append(vacant)
            self.idle.append((-denial * worth * lone, 1.0 - lone))
            self.occupied.append((worth * vacant, 1.0 - vacant) if exact else (worth, 0.0))

    def _profile(
        self, own: list[int]
    ) -> tuple[list[float], list[float], list[float], dict[int, int]]:
        counts = Counter(self.grid.token(value) for value in own)
        cells = list(self.idle)
        for token, count in counts.items():
            if count == 1 or not self.grid.exact[token]:
                cells[token] = self.occupied[token]
            else:
                cells[token] = (0.0, 1.0)
        reach, earned = [1.0], [0.0]
        for gain, clear in cells:
            earned.append(earned[-1] + reach[-1] * gain)
            reach.append(reach[-1] * clear)
        future = [0.0]
        for gain, clear in reversed(cells):
            future.append(gain + clear * future[-1])
        return reach, earned, future[::-1], counts

    def single_scores(self, own: list[int]) -> list[float]:
        reach, earned, future, counts = self._profile(own)
        scores = [
            before + chance * (gain + clear * later)
            for before, chance, (gain, clear), later in zip(
                earned, reach, self.occupied, future[1:], strict=False
            )
        ]
        for token in counts:
            if self.grid.exact[token]:
                scores[token] = earned[token] + reach[token] * future[token + 1]
        return scores

    def best_pair(self, own: list[int]) -> tuple[int, float]:
        reach, _, future, _ = self._profile(own)
        gains = [
            chance * (after - now) if exact else 0.0
            for chance, now, after, exact in zip(
                reach, future, future[1:], self.grid.exact, strict=False
            )
        ]
        token = max(range(self.grid.size), key=gains.__getitem__)
        return token, gains[token]


class JointPlanner:
    """Coordinate ascent over the bids of one coalition."""

    ACTIVE_MEMBERS = 10
    ASCENT_STEPS = 16

    def __init__(
        self, grid: BidGrid, board: ScenarioBoard | DensityBoard, unit: UnitSource
    ) -> None:
        self.grid = grid
        self.board = board
        self.unit = unit

    def _ascend(self, bids: list[int], seats: Iterable[int]) -> float:
        score = 0.0
        for seat in seats:
            scores = self.board.single_scores(bids[:seat] + bids[seat + 1 :])
            score = max(scores)
            bids[seat] = self.grid.undercut_value(scores.index(score), self.unit())
        return score

    def _place_pairs(self, bids: list[int]) -> int:
        start = 1
        while start + 1 < len(bids):
            token, gain = self.board.best_pair(bids)
            if gain <= 0.0:
                break
            bids[start] = bids[start + 1] = self.grid.lows[token]
            start += 2
        return start

    def plan(self, members: int) -> list[int]:
        """Return the collector's bid followed by the supporting bids."""
        spread = [self.grid.limit] * members
        self._ascend(spread, [0])
        if members == 1:
            return spread
        active = min(members, self.ACTIVE_MEMBERS)
        guarded = list(spread)
        spread_score = self._ascend(
            spread, [*range(1, active), *range(active)][: self.ASCENT_STEPS]
        )
        loose = self._place_pairs(guarded)
        guarded_score = self._ascend(guarded, [*range(loose, min(members, loose + 4)), 0])
        return spread if spread_score > guarded_score else guarded


class OpenTablePolicy:
    """Policy for matches in which every bid is revealed after each round."""

    LOCAL_STAKE = 20.0
    LOCAL_QUANTILE = 0.75
    RIVALRY = 2.0
    DUEL_RIVALRY = 0.9
    RELIEF = 0.9
    SETTLING_ROUNDS = 20
    MANY_OUTSIDERS = 5
    LATTICE_SIZE = 151
    REPLAY_SHARE = 0.3
    REPLAY_MEMORY = 40
    REPLAY_WARMUP = 6

    def __init__(self, seat: int, config: GameConfig, limit: int, private_unit: UnitSource) -> None:
        self.seat = seat
        self.config = config
        self.private_unit = private_unit
        self.bounded = config.max_value is not None
        self.grid = BidGrid(limit, OPEN_EXPONENTS)
        self.profiles: list[dict[int, int]] = []
        self.forecasters: dict[int, SeatForecaster] = {}
        self.scores: dict[int, float] = {}
        self.outsider_minima: list[int] = []
        self.fellows: set[int] | None = None
        self.expected: dict[int, int] = {}
        self.public_key = fold_words([config.num_rounds, limit])
        self.laws = self._build_laws((config.num_players or 5) - 1)
        self.duel = config.num_players == 2
        self.signature_rounds = (
            self._signature_length() if config.allow_signaling and not self.duel else 0
        )

    def _build_laws(self, rivals: int) -> tuple[TokenLaw, TokenLaw]:
        grid = self.grid
        small = min(grid.limit, SMALL_SCALE)
        equilibrium = poisson_equilibrium(small, rivals) + [0.0] * (grid.size - small)
        broad = [1.0 / small] * small + [0.0] * (grid.size - small)
        if grid.size > small:
            upper = grid.size - small
            top = [grid.lows[t] >= grid.limit // 2 for t in range(grid.size)]
            broad = [
                0.4 * weight + (0.2 / upper if t >= small else 0.0) + 0.4 * top[t] / sum(top)
                for t, weight in enumerate(broad)
            ]
        return TokenLaw(grid, equilibrium), TokenLaw(grid, broad)

    def _signature_length(self) -> int:
        if self.grid.limit < 2:
            return 0
        return max(1, min(6, math.ceil(math.log(5000) / math.log(self.grid.limit))))

    def _signature(self, seat: int, round_index: int) -> int:
        unit = PublicDice(fold_words([seat, round_index, self.grid.limit])).unit()
        if self.grid.limit > EXACT_GRID_LIMIT:
            half = self.grid.limit // 2
            return half + scale_unit(half - half // 5, unit)
        return 1 + scale_unit(self.grid.limit, unit)

    def _stakes(self) -> Stakes:
        if self.bounded:
            return Stakes(self.grid.limit)
        rounds_left = max(4, self.config.num_rounds - len(self.profiles))
        best = max(self.scores.values(), default=0.0)
        rate = best / max(1, len(self.profiles))
        recent = sorted(self.outsider_minima[-self.REPLAY_MEMORY :])
        winnable = recent[int(self.LOCAL_QUANTILE * len(recent))] if recent else SMALL_SCALE
        scale = max(1.0, rate, float(min(winnable, self.grid.limit)))
        return Stakes(self.grid.limit, scale, self.LOCAL_STAKE / rounds_left)

    def _sample_profiles(
        self, outsiders: list[int], densities: list[list[float]], unit: UnitSource
    ) -> Counter[tuple[int, ...]]:
        """Lattice-sample independent forecasts and blend in remembered joint profiles."""
        count = self.LATTICE_SIZE
        columns = []
        for seat, density in zip(outsiders, densities, strict=True):
            cumulative = list(accumulate(density))
            latest = self.forecasters[seat].latest
            stride, origin = 1 + int(unit() * (count - 1)), unit()
            column = []
            for index in range(count):
                position = (index * stride + origin) % count / count
                token = min(self.grid.size - 1, bisect_right(cumulative, position))
                value = latest.get(token)
                column.append(self.grid.spread_value(token, unit()) if value is None else value)
            columns.append(column)
        scenarios = Counter(tuple(sorted(row)) for row in zip(*columns, strict=True))
        if len(self.profiles) > self.REPLAY_WARMUP:
            recent = self.profiles[-self.REPLAY_MEMORY :]
            decays = [0.93**lag for lag in range(len(recent))]
            scale = self.REPLAY_SHARE * count / sum(decays)
            for profile, decay in zip(reversed(recent), decays, strict=True):
                row = tuple(sorted(profile[p] for p in outsiders if p in profile))
                scenarios[row] += scale * decay
        return scenarios

    def _denial(self, coalition: Sequence[int], outsiders: Sequence[int]) -> float:
        """Weight on rival gains, relaxed once the coalition is comfortably ahead."""
        if not outsiders:
            return 0.0
        rivalry = self.DUEL_RIVALRY if len(self.forecasters) == 2 else self.RIVALRY
        rival_best = max(self.scores.get(p, 0.0) for p in outsiders)
        own_worst = min(self.scores.get(p, 0.0) for p in coalition)
        pressure = 1.0 if rival_best >= own_worst else rival_best / own_worst
        settled = min(1.0, len(self.profiles) / self.SETTLING_ROUNDS)
        relief = settled * (1.0 - pressure)
        rivalry *= 1.0 - self.RELIEF * relief
        return rivalry * len(coalition) / len(outsiders)

    def _coordinated_bids(self, coalition: list[int]) -> dict[int, int]:
        round_index = len(self.profiles)
        unit = self.private_unit if len(coalition) == 1 else PublicDice(self.public_key).unit
        outsiders = sorted(p for p in self.forecasters if p not in coalition)
        densities = [self.forecasters[p].density() for p in outsiders]
        stakes, denial = self._stakes(), self._denial(coalition, outsiders)
        board: ScenarioBoard | DensityBoard
        if len(outsiders) >= self.MANY_OUTSIDERS:
            board = DensityBoard(self.grid, stakes, densities, denial)
        else:
            scenarios = self._sample_profiles(outsiders, densities, unit)
            board = ScenarioBoard(self.grid, stakes, scenarios, denial)
        ranking = sorted(
            coalition, key=lambda p: (self.scores.get(p, 0.0), fold_words([p, round_index]))
        )
        plan = JointPlanner(self.grid, board, unit).plan(len(coalition))
        return dict(zip(ranking, plan, strict=True))

    def _rival_never_left_floor(self) -> bool:
        """A duel against a constant minimum bid is worth nothing beyond a tie."""
        return all(v == 1 for bids in self.profiles for p, v in bids.items() if p != self.seat)

    def bid(self, round_index: int) -> int:
        self.expected = {}
        if round_index < self.signature_rounds:
            return self._signature(self.seat, round_index)
        if self.duel and self._rival_never_left_floor():
            return 1
        if not self.forecasters:
            return self.laws[0].draw(self.private_unit)
        coalition = sorted((self.fellows or set()) | {self.seat})
        self.expected = self._coordinated_bids(coalition)
        return self.expected[self.seat]

    def observe(self, result: RoundResult) -> None:
        bids = {p: int(v) for p, v in sorted(result.bids.items()) if v is not None}
        self._verify_fellows(result.round_index, bids)
        minima = rival_minima(bids, self.grid.limit)
        for seat in sorted(result.bids):
            if seat not in self.forecasters:
                self.forecasters[seat] = SeatForecaster(self.grid, *self.laws)
            if seat in bids:
                self.forecasters[seat].observe(bids[seat], minima[seat])
        insiders = (self.fellows or set()) | {self.seat}
        contested = smallest_unique([v for p, v in bids.items() if p not in insiders])
        self.outsider_minima.append(self.grid.limit if contested is None else contested)
        self.scores = dict(result.cumulative_scores)
        self.profiles.append(bids)
        self.public_key = fold_words([self.public_key, *(w for pair in bids.items() for w in pair)])

    def _verify_fellows(self, round_index: int, bids: dict[int, int]) -> None:
        if not self.signature_rounds:
            return
        if self.fellows is None:
            self.fellows = set(bids)
        signing = round_index < self.signature_rounds
        if not signing and not self.expected:
            return
        self.fellows = {
            p
            for p in self.fellows
            if p not in bids
            or bids[p] == (self._signature(p, round_index) if signing else self.expected.get(p))
        }


@dataclass(frozen=True)
class Population:
    """Hypothesis about rivals with the implied payoffs and win chance for every token."""

    win_payoff: list[float]
    denial_payoff: list[float]
    win_chance: list[float]


class BlindPolicy:
    """Bayesian policy for matches that reveal only the bot's own score."""

    TEMPERATURE = 0.1
    LOCAL_STAKE = 20.0
    RIVALRY = 4.0
    DUEL_RIVALRY = 1.3
    FORGETTING = 0.999
    PSEUDO_PLAYS = 1.0
    BAND_PRIOR = 0.2
    ACTIVE_POPULATIONS = 14

    def __init__(self, config: GameConfig, limit: int, unit: UnitSource) -> None:
        self.config = config
        self.unit = unit
        self.grid = BidGrid(limit, BLIND_EXPONENTS)
        self.bounded = config.max_value is not None
        self.populations: list[Population] = []
        self.log_weights: list[float] = []
        sizes = PLAUSIBLE_TABLE_SIZES if config.num_players is None else (config.num_players,)
        for size in sizes:
            self._add_populations(size - 1)
        self.plays = [0.0] * self.grid.size
        self.wins = [0.0] * self.grid.size
        self.score = 0.0
        self.token = 0

    def _habits(self, rivals: int) -> list[tuple[float, list[float]]]:
        grid = self.grid
        small = min(grid.limit, SMALL_SCALE)
        tail = [0.0] * (grid.size - small)

        def shaped(weight_of: Callable[[int], float]) -> list[float]:
            weights = [weight_of(bid) for bid in range(1, small + 1)] + tail
            total = sum(weights)
            return [weight / total for weight in weights]

        peak = max(1.0, small / (rivals + 1))
        habits = [
            (3.0, poisson_equilibrium(small, rivals) + tail),
            (2.0, shaped(lambda bid: 1.0)),
            (1.0, shaped(lambda bid: float(bid == 1))),
            (0.5, shaped(lambda bid: float(bid == max(1, small // 2)))),
            (1.0, shaped(lambda bid: 0.7**bid)),
            (1.0, shaped(lambda bid: 0.9**bid)),
            (1.0, shaped(lambda bid: math.exp(-(((bid - peak) / (0.4 * peak + 1.0)) ** 2)))),
            (0.7, shaped(lambda bid: 0.8 ** (small - bid))),
        ]
        if grid.size > small:
            highs = [grid.lows[t] >= grid.limit // 2 for t in range(grid.size)]
            habits += [
                (1.5, [float(t == grid.size - 1) for t in range(grid.size)]),
                (1.5, [high / sum(highs) for high in highs]),
                (1.0, [float(t >= small) / (grid.size - small) for t in range(grid.size)]),
            ]
        return habits

    def _add_populations(self, rivals: int) -> None:
        habits = self._habits(rivals)
        for first, (first_weight, first_law) in enumerate(habits):
            for second_weight, second_law in habits[first:]:
                law = [0.5 * (a + b) for a, b in zip(first_law, second_law, strict=True)]
                self.populations.append(self._evaluate(law, rivals))
                self.log_weights.append(math.log(first_weight * second_weight))
        for token in range(self.grid.size):
            if not self.grid.exact[token] and self.grid.lows[token] * 4 < self.grid.limit:
                band = [0.0] * self.grid.size
                band[token] = 0.7
                band[token + 1] = 0.3
                self.populations.append(self._evaluate(band, rivals))
                self.log_weights.append(math.log(self.BAND_PRIOR))

    def _win_and_kill(self, law: list[float], rivals: int) -> tuple[list[float], list[float]]:
        exact = self.grid.exact
        wins, kills = [], []
        if rivals > 4:
            clear = 1.0
            for token, share in enumerate(law):
                rate = rivals * share
                lone = rate * math.exp(-rate)
                if exact[token]:
                    wins.append(clear * math.exp(-rate))
                    kills.append(clear * lone)
                    clear *= 1.0 - lone
                else:
                    wins.append(clear * math.exp(-0.5 * rate))
                    kills.append(0.0)
                    clear *= math.exp(-rate)
            return wins, kills
        states = [0.0] * rivals + [1.0]
        above = 1.0
        for token, share in enumerate(law):
            above = max(0.0, above - share)
            edge = above if exact[token] else above + 0.5 * share
            wins.append(sum(weight * edge**left for left, weight in enumerate(states)))
            lone = sum(w * r * share * above ** (r - 1) for r, w in enumerate(states) if r)
            kills.append(lone if exact[token] else 0.0)
            if share > 0.0 and exact[token]:
                states = [
                    sum(
                        states[left + tied] * math.comb(left + tied, tied) * share**tied
                        for tied in range(rivals - left + 1)
                        if tied != 1
                    )
                    for left in range(rivals + 1)
                ]
        return wins, kills

    def _evaluate(self, law: list[float], rivals: int) -> Population:
        wins, kills = self._win_and_kill(law, rivals)
        lows = self.grid.lows
        stakes = Stakes(self.grid.limit)
        if not self.bounded:
            contested = next((t for t, chance in enumerate(wins) if chance < 0.5), 0)
            scale = max(float(SMALL_SCALE), float(lows[contested]))
            stakes = Stakes(self.grid.limit, scale, self.LOCAL_STAKE / self.config.num_rounds)
        denial = (self.DUEL_RIVALRY if rivals == 1 else self.RIVALRY) / rivals
        worths = [stakes.worth(low) for low in lows]
        return Population(
            [worth * win for worth, win in zip(worths, wins, strict=True)],
            [worth * kill * denial for worth, kill in zip(worths, kills, strict=True)],
            wins,
        )

    def _expected_payoffs(self) -> list[float]:
        top = max(self.log_weights)
        ranked = sorted(range(len(self.log_weights)), key=lambda i: -self.log_weights[i])
        active = [
            (math.exp(self.log_weights[i] - top), self.populations[i])
            for i in ranked[: self.ACTIVE_POPULATIONS]
        ]
        total = sum(weight for weight, _ in active)
        gains = [0.0] * self.grid.size
        denials = [0.0] * self.grid.size
        chances = [0.0] * self.grid.size
        for weight, population in active:
            share = weight / total
            gains = [g + share * p for g, p in zip(gains, population.win_payoff, strict=True)]
            denials = [
                d + share * p for d, p in zip(denials, population.denial_payoff, strict=True)
            ]
            chances = [c + share * p for c, p in zip(chances, population.win_chance, strict=True)]
        for token, plays in enumerate(self.plays):
            if plays > 0.0 and chances[token] > 0.0:
                blended = self.PSEUDO_PLAYS * chances[token] + self.wins[token]
                gains[token] *= blended / (self.PSEUDO_PLAYS + plays) / chances[token]
        return [gain + denial for gain, denial in zip(gains, denials, strict=True)]

    def bid(self, round_index: int) -> int:
        if self.config.num_players == 2 and self.score <= 0.0:
            self.token = 0
            return 1
        payoffs = self._expected_payoffs()
        best = max(payoffs)
        if best <= 0.0:
            self.token = 0
            return 1
        cumulative = list(
            accumulate(math.exp((payoff / best - 1.0) / self.TEMPERATURE) for payoff in payoffs)
        )
        pick = bisect_right(cumulative, self.unit() * cumulative[-1])
        self.token = min(self.grid.size - 1, pick)
        return self.grid.spread_value(self.token, self.unit())

    def observe(self, own_score: float) -> None:
        won = own_score > self.score
        self.score = own_score
        for index, population in enumerate(self.populations):
            chance = min(0.985, max(0.015, population.win_chance[self.token]))
            evidence = math.log(chance if won else 1.0 - chance)
            self.log_weights[index] = self.FORGETTING * self.log_weights[index] + evidence
        for shift, weight in ((-1, 0.4), (0, 1.0), (1, 0.4)):
            token = self.token + shift
            if shift == 0 or (0 <= token < self.grid.size - 1 and self.grid.exact[token]):
                self.plays[token] = 0.97 * self.plays[token] + weight
                self.wins[token] = 0.97 * self.wins[token] + weight * won


class Opus56HighBot(BaseBot):
    """Dispatches to the policy that matches the information revealed by the match."""

    family_name = "opus_5_6_high"

    def __init__(self, player_id: int, config: GameConfig, seed: int) -> None:
        super().__init__(player_id, config, seed)
        limit = MAX_FINITE_INT_BID if config.max_value is None else int(config.max_value)
        self.open_table: OpenTablePolicy | None = None
        self.blind: BlindPolicy | None = None
        if config.history_visibility == HistoryVisibility.FULL:
            self.open_table = OpenTablePolicy(player_id, config, limit, self.rng.random)
        else:
            self.blind = BlindPolicy(config, limit, self.rng.random)

    def bid(self, round_index: int) -> int:
        if self.open_table is not None:
            return self.open_table.bid(round_index)
        return self.blind.bid(round_index)

    def on_round_end(self, result: RoundResult) -> None:
        if self.open_table is not None:
            self.open_table.observe(result)
        else:
            self.blind.observe(result.cumulative_scores.get(self.player_id, 0.0))
