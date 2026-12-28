"""Adaptive value-weighted LUPI bot.

With visible history the bot predicts every opponent with a Bayesian mixture of simple
forecasters, samples plausible rounds, and best-responds to them. Sibling instances recognise
each other purely through public bids (each opening bid is an equilibrium draw derived from
public information) and then best-respond jointly. With hidden history the bot keeps a posterior
over opponent fields, updated only by its own wins and losses.
"""

from __future__ import annotations

import math
import random
from bisect import bisect_left
from collections import Counter, defaultdict, deque
from collections.abc import Iterator, Mapping, Sequence
from itertools import accumulate

from lupi_arena.base import BaseBot
from lupi_arena.types import MAX_FINITE_INT_BID, GameConfig, HistoryVisibility, RoundResult

DENSE_LIMIT = 150
LOW_RANGE = 100
DEFAULT_PLAYERS = 5
EXACT_PLAYER_LIMIT = 6
PLAUSIBLE_PLAYER_COUNTS = (2, 3, 5, 10, 20)
TYPICAL_LOW_WIN = 5.0
RIVAL_POINT_WEIGHT = 0.6
JACKPOT_STAKE = 2.0
HANDSHAKE_EVIDENCE = math.log(20_000.0)
HANDSHAKE_MAX_ROUNDS = 14
HIGH_FRACTIONS = (0.99, 0.9, 0.75, 0.5, 0.3, 0.1, 0.01)


def extend_no_unique(state: Sequence[float], mass: float) -> list[float]:
    """Fold one more bid into the generating function of rivals with no unique bid."""
    size = len(state)
    factor = [mass**k / math.factorial(k) for k in range(size)]
    factor[1] = 0.0
    return [
        sum(state[used] * factor[total - used] for used in range(total + 1))
        for total in range(size)
    ]


def equilibrium_bids(num_players: int, limit: int) -> list[float]:
    """Return symmetric equilibrium bid probabilities for 1..limit."""
    if num_players <= EXACT_PLAYER_LIMIT:
        return exact_equilibrium(num_players, limit)
    return poisson_equilibrium(num_players, limit)


def exact_equilibrium(num_players: int, limit: int) -> list[float]:
    rivals = num_players - 1

    def allocate(value: float) -> tuple[list[float], float]:
        state = [1.0] + [0.0] * rivals
        remaining = 1.0
        masses = []
        for bid in range(1, limit + 1):
            target = value / (bid * math.factorial(rivals))
            powers = [state[rivals - k] / math.factorial(k) for k in range(rivals + 1)]
            if powers[0] >= target:
                masses.append(remaining)
                return masses + [0.0] * (limit - bid), 0.0
            above = remaining
            for _ in range(25):
                height = sum(weight * above**k for k, weight in enumerate(powers)) - target
                slope = sum(k * powers[k] * above ** (k - 1) for k in range(1, rivals + 1))
                if height <= 1e-13 or slope <= 0.0:
                    break
                above = max(0.0, above - height / slope)
            mass = remaining - above
            masses.append(mass)
            if mass > 0.0:
                state = extend_no_unique(state, mass)
            remaining = above
        return masses, remaining

    low, high = 1e-6, float(limit)
    for _ in range(20):
        middle = math.sqrt(low * high)
        if allocate(middle)[1] > 0.0:
            high = middle
        else:
            low = middle
    masses, _ = allocate(low)
    total = sum(masses)
    return [mass / total for mass in masses]


def poisson_equilibrium(num_players: int, limit: int) -> list[float]:
    """Approximate the equilibrium for larger fields by Poisson bid counts."""

    def intensities(value: float) -> list[float]:
        survival = 1.0
        result = []
        for bid in range(1, limit + 1):
            intensity = max(0.0, math.log(max(bid * survival / value, 1e-300)))
            result.append(intensity)
            survival *= 1.0 - intensity * math.exp(-intensity)
        return result

    low, high = 1e-12, float(limit)
    for _ in range(45):
        middle = math.sqrt(low * high)
        if sum(intensities(middle)) > num_players - 1:
            low = middle
        else:
            high = middle
    weights = intensities(low)
    total = sum(weights)
    return [weight / total for weight in weights]


def field_win_probabilities(field: Sequence[float], rivals: int) -> list[float]:
    """Return each ordered bid's win chance against independent rivals.

    Small fields are exact; larger ones use Poisson bid counts.
    """
    if rivals >= EXACT_PLAYER_LIMIT:
        survival = 1.0
        approximate = []
        for mass in field:
            absent = math.exp(-rivals * mass)
            approximate.append(survival * absent)
            survival *= 1.0 - rivals * mass * absent
        return approximate
    inverse_factorials = [1.0 / math.factorial(k) for k in range(rivals + 1)]
    no_unique_below = [1.0] + [0.0] * rivals
    mass_above = 1.0
    chances = []
    for mass in field:
        mass_above = max(0.0, mass_above - mass)
        chance = sum(
            no_unique_below[used] * mass_above ** (rivals - used) * inverse_factorials[rivals - used]
            for used in range(rivals + 1)
        )
        chances.append(min(1.0, chance * math.factorial(rivals)))
        if mass > 0.0:
            no_unique_below = extend_no_unique(no_unique_below, mass)
    return chances


def lowest_two_unique(bids: Sequence[int]) -> tuple[int | None, int | None]:
    unique = sorted(bid for bid, count in Counter(bids).items() if count == 1)
    first = unique[0] if unique else None
    second = unique[1] if len(unique) > 1 else None
    return first, second


class BidPool:
    """Smoothed bid density shared by every rival of a match."""

    def __init__(self, top: int) -> None:
        self.top = top
        self.density: defaultdict[int, float] = defaultdict(float)
        self.total = 0.0
        self._support: list[int] = []
        self._cumulative: list[float] = []

    def add(self, bid: int) -> None:
        reach = bid // 6 if bid <= DENSE_LIMIT else 0
        neighbours = range(bid - reach, min(self.top, bid + reach) + 1)
        for neighbour in neighbours:
            self.density[neighbour] += 1.0 / len(neighbours)
        self.total += 1.0
        self._support = []

    def draw(self, count: int, rng: random.Random) -> list[int]:
        if not self._support:
            self._support = list(self.density)
            self._cumulative = list(accumulate(self.density.values()))
        return rng.choices(self._support, cum_weights=self._cumulative, k=count)


class OpponentModel:
    """Bayesian mixture of forecasters for one opponent's next bid."""

    FORECASTERS = 7
    NOVELTY = 0.08
    NOVEL_BID_DENSITY = 0.01
    MEMORY = 0.96

    def __init__(self) -> None:
        self.bids: list[int] = []
        self.overall: Counter[int] = Counter()
        self.recent: deque[int] = deque(maxlen=12)
        self.successors: defaultdict[int, Counter[int]] = defaultdict(Counter)
        self.winner_offsets: Counter[int] = Counter()
        self.lag_scores = [0.0] * 12
        self.log_weights = [0.0] * self.FORECASTERS

    def forecasts(self, last_winner: int | None, pool: BidPool) -> list[Mapping[int, float]]:
        if not self.bids:
            return [pool.density] * self.FORECASTERS
        last = self.bids[-1]
        lag = max(range(len(self.lag_scores)), key=lambda k: (self.lag_scores[k], -k)) + 1
        periodic = self.bids[-lag] if len(self.bids) >= lag else last
        step = last - self.bids[-2] if len(self.bids) > 1 else 0
        reactive: Mapping[int, float] = {}
        if last_winner is not None:
            reactive = {last_winner + gap: n for gap, n in self.winner_offsets.items()}
        return [
            self.overall,
            Counter(self.recent),
            self.successors.get(last) or self.overall,
            {periodic: 1.0},
            {last + step: 1.0},
            reactive or self.overall,
            pool.density,
        ]

    def observe(self, bid: int, last_winner: int | None, pool: BidPool) -> None:
        for index, forecast in enumerate(self.forecasts(last_winner, pool)):
            total = pool.total if forecast is pool.density else sum(forecast.values())
            hit = forecast.get(bid, 0) / total if total else 0.0
            likelihood = (1.0 - self.NOVELTY) * hit + self.NOVELTY * self.NOVEL_BID_DENSITY
            self.log_weights[index] = self.MEMORY * self.log_weights[index] + math.log(likelihood)
        for index in range(min(len(self.lag_scores), len(self.bids))):
            matched = self.bids[-index - 1] == bid
            self.lag_scores[index] = 0.9 * self.lag_scores[index] + matched
        if self.bids:
            self.successors[self.bids[-1]][bid] += 1
        if last_winner is not None:
            self.winner_offsets[bid - last_winner] += 1
        self.bids.append(bid)
        self.overall[bid] += 1
        self.recent.append(bid)

    def sample(
        self,
        count: int,
        last_winner: int | None,
        pool: BidPool,
        fallback: Sequence[float],
        top: int,
        rng: random.Random,
    ) -> list[int]:
        peak = max(self.log_weights)
        weights = [math.exp(weight - peak) for weight in self.log_weights]
        novelty = self.NOVELTY if self.bids or pool.total else 1.0
        weights = [(1.0 - novelty) * weight / sum(weights) for weight in weights]
        sources = [*self.forecasts(last_winner, pool), dict(enumerate(fallback, start=1))]
        chosen = Counter(rng.choices(range(len(sources)), weights=[*weights, novelty], k=count))
        draws: list[int] = []
        for index, amount in sorted(chosen.items()):
            source = sources[index]
            if source is pool.density:
                draws += pool.draw(amount, rng)
            else:
                draws += rng.choices(list(source), weights=list(source.values()), k=amount)
        rng.shuffle(draws)
        return [min(top, max(1, bid)) for bid in draws]


class JointPlanner:
    """Coordinate-ascent best response of a team against sampled rival bids."""

    def __init__(
        self,
        scenarios: Sequence[Sequence[int]],
        candidates: Sequence[int],
        utility_cap: float,
        team_size: int,
        rival_weight: float,
    ) -> None:
        self.scenarios = Counter(tuple(sorted(scenario)) for scenario in scenarios)
        self.candidates = sorted(set(candidates))
        self.positions = {bid: index for index, bid in enumerate(self.candidates)}
        self.utilities = [min(float(bid), utility_cap) for bid in self.candidates]
        self.utility_cap = utility_cap
        self.team_size = team_size
        self.rival_weight = rival_weight

    def _outcome(self, winner: int | None, team: Sequence[int]) -> float:
        if winner is None:
            return 0.0
        utility = min(float(winner), self.utility_cap)
        return utility if winner in team else -self.rival_weight * utility

    def best_reply(self, teammates: Sequence[int]) -> tuple[int, float]:
        constant = 0.0
        gains = [0.0] * len(self.candidates)
        for rivals, weight in self.scenarios.items():
            bids = [*rivals, *teammates]
            first, second = lowest_two_unique(bids)
            baseline = self._outcome(first, teammates)
            constant += weight * baseline
            limit = len(gains) if first is None else bisect_left(self.candidates, first)
            occupied = {self.positions.get(bid) for bid in bids}
            for index in range(limit):
                if index not in occupied:
                    gains[index] += weight * (self.utilities[index] - baseline)
            if first in self.positions:
                blocked = self._outcome(second, teammates)
                gains[self.positions[first]] += weight * (blocked - baseline)
        best = max(range(len(gains)), key=gains.__getitem__)
        return self.candidates[best], constant + gains[best]

    def _improve(self, team: list[int]) -> tuple[float, list[int]]:
        value = -math.inf
        for member in range(len(team)):
            teammates = team[:member] + team[member + 1 :]
            team[member], value = self.best_reply(teammates)
        return value, team

    def plan(self) -> list[int]:
        greedy: list[int] = []
        for _ in range(self.team_size):
            greedy.append(self.best_reply(greedy)[0])
        if self.team_size == 1:
            return greedy
        options = [self._improve(greedy)]
        if self.team_size >= 3:
            shielded = [self.candidates[0]] * (self.team_size - 1) + [self.candidates[-1]]
            options.append(self._improve(shielded))
        return max(options, key=lambda option: option[0])[1]


class VisibleHistoryPolicy:
    """Predict, recognise siblings, and best-respond when all bids are public."""

    def __init__(self, player_id: int, config: GameConfig, top: int, rng: random.Random) -> None:
        self.player_id = player_id
        self.config = config
        self.top = top
        self.rng = rng
        self.dense = top <= DENSE_LIMIT
        self.low_limit = min(top, LOW_RANGE)
        self.num_players = config.num_players or DEFAULT_PLAYERS
        self.equilibrium = equilibrium_bids(self.num_players, self.low_limit)
        self.models: dict[int, OpponentModel] = {}
        self.pool = BidPool(self.top)
        self.scores: Mapping[int, float] = {}
        self.wins: list[int] = []
        self.last_winner: int | None = None
        self.public_key = "opening"
        self.evidence: dict[int, float] = {}
        self.siblings: set[int] = set()
        self.handshaking = config.allow_signaling
        self.reply_value = 0.0
        self.equilibrium_value = 0.0
        self.planned_reply: int | None = None

    def _public_draw(self, player_id: int, round_index: int) -> int:
        source = random.Random(f"{self.public_key}/{round_index}/{player_id}")
        return source.choices(range(1, self.low_limit + 1), weights=self.equilibrium)[0]

    def _private_draw(self) -> int:
        return self.rng.choices(range(1, self.low_limit + 1), weights=self.equilibrium)[0]

    def _utility_cap(self) -> float:
        if self.dense:
            return math.inf
        ordered = sorted(self.wins)
        typical = float(ordered[len(ordered) // 2]) if ordered else TYPICAL_LOW_WIN
        leader = max(self.scores.values(), default=0.0)
        stake = JACKPOT_STAKE * self.config.num_rounds * typical / self.num_players
        return max(stake, leader)

    def _candidates(
        self, scenarios: Sequence[Sequence[int]], source: random.Random
    ) -> Iterator[int]:
        yield from range(1, self.low_limit + 1)
        if self.dense:
            yield from range(self.low_limit + 1, self.top + 1)
            return
        yield self.top
        yield self.top - 1
        yield self.top - source.randrange(2, max(3, self.top // 1000))
        for fraction in HIGH_FRACTIONS:
            yield max(1, self.top * int(fraction * 100) // 100 - source.randrange(1000))
        for rivals in scenarios[:40]:
            first, _ = lowest_two_unique(rivals)
            if first is not None and first > 1:
                yield first
                yield first - 1

    def _joint_reply(self, round_index: int) -> int:
        team = sorted(self.siblings | {self.player_id})
        source = self.rng
        if len(team) > 1:
            source = random.Random(f"{self.public_key}/{round_index}/team")
        count = max(12, 120 // len(team))
        rivals = [pid for pid in sorted(self.models) if pid not in team]
        columns = [
            self.models[pid].sample(
                count, self.last_winner, self.pool, self.equilibrium, self.top, source
            )
            for pid in rivals
        ]
        scenarios = list(zip(*columns, strict=True)) if columns else [()]
        candidates = list(self._candidates(scenarios, source))
        rival_weight = RIVAL_POINT_WEIGHT * len(team) / max(1, len(rivals))
        plan = JointPlanner(
            scenarios, candidates, self._utility_cap(), len(team), rival_weight
        ).plan()
        if len(team) == 1:
            return plan[0]
        credits = Counter(
            lowest_two_unique([*scenario, *plan])[0] for scenario in scenarios
        )
        roles = sorted(plan, key=lambda bid: (-credits[bid] * float(bid), bid))
        source.shuffle(team)
        team.sort(key=lambda pid: self.scores.get(pid, 0.0))
        return roles[team.index(self.player_id)]

    def bid(self, round_index: int) -> int:
        self.planned_reply = None
        if self.handshaking:
            return self._public_draw(self.player_id, round_index)
        if not self.models:
            return self._private_draw()
        reply = self._joint_reply(round_index)
        if not self.siblings:
            self.planned_reply = reply
            if self.dense and self.equilibrium_value > 1.15 * self.reply_value + 1.0:
                return self._private_draw()
        return reply

    def _update_handshake(self, bids: Mapping[int, int], round_index: int) -> None:
        for pid, actual in bids.items():
            expected = self._public_draw(pid, round_index)
            if actual == expected:
                gained = -math.log(max(self.equilibrium[expected - 1], 1e-9))
                self.evidence[pid] = self.evidence.get(pid, 0.0) + gained
            else:
                self.evidence[pid] = -math.inf
        undecided = [
            pid for pid, score in self.evidence.items() if 0.0 <= score < HANDSHAKE_EVIDENCE
        ]
        if not undecided or round_index + 1 >= HANDSHAKE_MAX_ROUNDS:
            self.handshaking = False
            recognised = {
                pid for pid, score in self.evidence.items() if score >= HANDSHAKE_EVIDENCE
            }
            if self.player_id in recognised:
                self.siblings = recognised - {self.player_id}
            self.pool = BidPool(self.top)
            for pid, model in self.models.items():
                if pid not in recognised and pid != self.player_id:
                    for bid in model.bids:
                        self.pool.add(bid)

    def _score_alternatives(self, rivals: Sequence[int]) -> None:
        if self.planned_reply is None or not self.dense:
            return
        first, _ = lowest_two_unique(rivals)
        occupied = set(rivals)
        limit = self.top + 1 if first is None else first
        reply_points = self.planned_reply if (
            self.planned_reply < limit and self.planned_reply not in occupied
        ) else 0
        mixed_points = sum(
            bid * mass
            for bid, mass in enumerate(self.equilibrium, start=1)
            if bid < limit and bid not in occupied
        )
        self.reply_value = 0.95 * self.reply_value + reply_points
        self.equilibrium_value = 0.95 * self.equilibrium_value + mixed_points

    def observe(self, result: RoundResult) -> None:
        bids = {pid: int(bid) for pid, bid in result.bids.items() if bid is not None}
        if self.handshaking:
            self._update_handshake(bids, result.round_index)
        rivals = {pid: bid for pid, bid in bids.items() if pid != self.player_id}
        self._score_alternatives(list(rivals.values()))
        for pid, bid in bids.items():
            model = self.models.setdefault(pid, OpponentModel())
            model.observe(bid, self.last_winner, self.pool)
        for pid, bid in rivals.items():
            if pid not in self.siblings:
                self.pool.add(bid)
        if len(result.bids) != self.num_players:
            self.num_players = max(2, len(result.bids))
            self.equilibrium = equilibrium_bids(self.num_players, self.low_limit)
        self.last_winner = None if result.winning_bid is None else int(result.winning_bid)
        if self.last_winner is not None:
            self.wins.append(self.last_winner)
        self.scores = result.cumulative_scores
        self.public_key = ",".join(f"{pid}:{bids[pid]}" for pid in sorted(bids))


class HiddenHistoryPolicy:
    """Infer the opponent field from private wins and losses only."""

    PRIOR_STRENGTH = 8.0
    TEMPERATURE = 0.07
    RETENTION = 0.99

    def __init__(self, player_id: int, config: GameConfig, top: int, rng: random.Random) -> None:
        self.player_id = player_id
        self.config = config
        self.top = top
        self.rng = rng
        self.dense = top <= DENSE_LIMIT
        self.low_limit = top if self.dense else LOW_RANGE
        self.actions = list(range(1, self.low_limit + 1))
        if not self.dense:
            high = {max(1, top * int(f * 100) // 100) for f in HIGH_FRACTIONS} | {top - 1, top}
            self.actions += sorted(level for level in high if level > self.low_limit)
        players = config.num_players or DEFAULT_PLAYERS
        stake = JACKPOT_STAKE * config.num_rounds * TYPICAL_LOW_WIN / players
        cap = math.inf if self.dense else stake
        self.utilities = [min(float(action), cap) for action in self.actions]
        counts = (config.num_players,) if config.num_players else PLAUSIBLE_PLAYER_COUNTS
        balanced = {count: equilibrium_bids(count, self.low_limit) for count in counts}
        profiles = [
            (count, *profile)
            for count in counts
            for profile in self._profiles(count, balanced[count])
        ]
        size = len(self.actions)
        self.anchor = [0.03 / size] * size
        for count in counts:
            for index, mass in enumerate(balanced[count]):
                self.anchor[index] += 0.97 * mass / len(counts)
        for index in range(self.low_limit, size):
            self.anchor[index] = 0.1
        described = [(count, field) for count, _, field in profiles]
        self.fields = [field_win_probabilities(field, count - 1) for count, field in described]
        self.log_posterior = [math.log(prior) for _, prior, _ in profiles]
        self.concessions = [self._conceded(count, field) for count, field in described]
        self.plays = [0.0] * len(self.actions)
        self.victories = [0.0] * len(self.actions)
        self.score = 0.0
        self.last_index = 0

    def _profiles(
        self, count: int, equilibrium: Sequence[float]
    ) -> Iterator[tuple[float, list[float]]]:
        size = len(self.actions)
        high_size = size - self.low_limit
        padding = [0.0] * high_size
        balanced = [*equilibrium, *padding]
        uniform = [1.0 / self.low_limit] * self.low_limit + padding
        lowest = [1.0] + [0.0] * (size - 1)
        middle = [0.0] * size
        middle[max(0, self.low_limit // 2 - 1)] = 1.0
        harmonic_total = sum(1.0 / bid for bid in range(1, self.low_limit + 1))
        harmonic = [1.0 / (bid * harmonic_total) for bid in range(1, self.low_limit + 1)] + padding
        yield 0.7, balanced
        yield 0.1, harmonic
        yield 0.05, uniform
        yield 0.2 if count == 2 else 0.02, lowest
        yield 0.02, middle
        if high_size:
            spread = [0.0] * self.low_limit + [1.0 / high_size] * high_size
            yield 0.1, spread
            yield 0.1, [0.0] * (size - 1) + [1.0]
            yield 0.1, [(a + b) / 2.0 for a, b in zip(balanced, spread, strict=True)]

    def _conceded(self, count: int, field: Sequence[float]) -> list[float]:
        """Return the weighted points a lone rival wins below each action."""
        if count != 2:
            return [0.0] * len(field)
        conceded = []
        running = 0.0
        for mass, utility in zip(field, self.utilities, strict=True):
            conceded.append(RIVAL_POINT_WEIGHT * running)
            running += mass * utility
        return conceded

    def _action_values(self) -> list[float]:
        peak = max(self.log_posterior)
        weights = [math.exp(value - peak) for value in self.log_posterior]
        total = sum(weights)
        active = [
            (weight / total, field, conceded)
            for weight, field, conceded in zip(
                weights, self.fields, self.concessions, strict=True
            )
            if weight / total > 1e-4
        ]
        values = []
        for index, utility in enumerate(self.utilities):
            expected = sum(weight * field[index] for weight, field, _ in active)
            loss = sum(weight * conceded[index] for weight, _, conceded in active)
            numerator = self.PRIOR_STRENGTH * expected + self.victories[index]
            values.append(utility * numerator / (self.PRIOR_STRENGTH + self.plays[index]) - loss)
        return values

    def _quantile(self, round_index: int) -> float:
        if self.config.num_players is None or not self.config.allow_signaling:
            return self.rng.random()
        shared = random.Random(f"hidden/{round_index}").random()
        return (shared + self.player_id / self.config.num_players) % 1.0

    def bid(self, round_index: int) -> int:
        values = self._action_values()
        best = max(values)
        scale = max(abs(best) * self.TEMPERATURE, 1e-3)
        weights = [
            prior * math.exp((value - best) / scale)
            for prior, value in zip(self.anchor, values, strict=True)
        ]
        target = self._quantile(round_index) * sum(weights)
        self.last_index = len(weights) - 1
        for index, weight in enumerate(weights):
            target -= weight
            if target <= 0.0:
                self.last_index = index
                break
        action = self.actions[self.last_index]
        if self.low_limit < action < self.top - 1:
            return action - self.rng.randrange(max(1, min(action // 100, action - self.low_limit)))
        return action

    def observe(self, result: RoundResult) -> None:
        score = float(result.cumulative_scores.get(self.player_id, self.score))
        won = score > self.score
        self.score = score
        index = self.last_index
        self.plays[index] += 1.0
        self.victories[index] += won
        for position, field in enumerate(self.fields):
            chance = min(0.98, max(0.02, field[index]))
            self.log_posterior[position] = self.RETENTION * self.log_posterior[position] + math.log(
                chance if won else 1.0 - chance
            )


class Opus56LowBot(BaseBot):
    family_name = "opus_5_6_low"

    def __init__(self, player_id: int, config: GameConfig, seed: int) -> None:
        super().__init__(player_id, config, seed)
        top = MAX_FINITE_INT_BID if config.max_value is None else max(1, int(config.max_value))
        visible = config.history_visibility == HistoryVisibility.FULL
        policy_type = VisibleHistoryPolicy if visible else HiddenHistoryPolicy
        self.top = top
        self.policy = policy_type(player_id, config, top, self.rng)

    def bid(self, round_index: int) -> int:
        return min(self.top, max(1, self.policy.bid(round_index)))

    def on_round_end(self, result: RoundResult) -> None:
        self.policy.observe(result)
