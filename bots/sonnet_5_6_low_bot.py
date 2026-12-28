from __future__ import annotations

import math
from collections import Counter, deque

from lupi_arena.base import BaseBot
from lupi_arena.types import MAX_FINITE_INT_BID, GameConfig, HistoryVisibility, RoundResult

DEFAULT_TABLE_SIZE = 5
MEMORY = 40
DECAY = 0.9
SCENARIOS = 220
PRIOR_WEIGHT = 1.5
JACKPOT_THRESHOLD = 10**100


class Sonnet56LowBot(BaseBot):
    family_name = "sonnet_5_6_low"

    def __init__(self, player_id: int, config: GameConfig, seed: int) -> None:
        super().__init__(player_id, config, seed)
        self.cap = int(config.max_value) if config.max_value is not None else None
        self.upper = self.cap if self.cap is not None else MAX_FINITE_INT_BID
        self.table_size = config.num_players
        self.history: dict[int, deque[int]] = {}
        self.own_score = 0.0
        self.best_rival = 0.0
        self._build_prior(self.table_size or DEFAULT_TABLE_SIZE)

    def _build_prior(self, table_size: int) -> None:
        opponents = min(max(table_size - 1, 1), 30)
        if self.cap is None:
            size = min(3 * opponents + 8, 60)
        else:
            size = min(self.cap, 100)
        self.support = list(range(1, size + 1))
        if opponents == 1:
            self.prior = [1.0] + [0.0] * (size - 1)
        else:
            self.prior = self._equilibrium(size, opponents)

    def _equilibrium(self, size: int, opponents: int) -> list[float]:
        weights = [1.0 / (i + 1) for i in range(size)]
        total = sum(weights)
        probs = [w / total for w in weights]
        average = [0.0] * size
        iterations = max(16, min(160, 500_000 // (size * opponents * opponents)))
        for step in range(iterations):
            payoff = [(i + 1) * p for i, p in enumerate(self._win_chances(probs, opponents))]
            mean = sum(p * v for p, v in zip(probs, payoff)) or 1.0
            rate = 0.6 / math.sqrt(1.0 + step / 8.0)
            probs = [
                p * math.exp(rate * max(-3.0, min(3.0, v / mean - 1.0))) + 1e-7
                for p, v in zip(probs, payoff)
            ]
            total = sum(probs)
            probs = [p / total for p in probs]
            if step >= iterations // 2:
                average = [a + p for a, p in zip(average, probs)]
        total = sum(average)
        return [a / total for a in average]

    @staticmethod
    def _win_chances(probs: list[float], opponents: int) -> list[float]:
        blocked = [1.0] + [0.0] * opponents
        falling = [math.perm(opponents, m) for m in range(opponents + 1)]
        remaining = 1.0
        chances = []
        for p in probs:
            remaining = max(remaining - p, 0.0)
            chance = 0.0
            rest = 1.0
            for m in range(opponents, -1, -1):
                chance += blocked[m] * falling[m] * rest
                rest *= remaining
            chances.append(min(chance, 1.0))
            terms = []
            term = p
            for k in range(2, opponents + 1):
                term *= p / k
                terms.append(term)
            for m in range(opponents, 1, -1):
                blocked[m] += sum(blocked[m - k] * terms[k - 2] for k in range(2, m + 1))
        return chances

    def bid(self, round_index: int) -> int:
        if self.cap is None and self._holds_winning_jackpot():
            return 1
        if self.history:
            choice = self._best_response()
        else:
            choice = self._blind_choice()
        return max(1, min(int(choice), self.upper))

    def _holds_winning_jackpot(self) -> bool:
        return self.own_score >= JACKPOT_THRESHOLD and self.own_score > self.best_rival

    def _jackpot(self) -> int:
        return self.rng.randint(1, 9) * 10 ** self.rng.randint(125, 149)

    def _blind_choice(self) -> int:
        if self.cap is None:
            if self.table_size is None:
                rate = 0.1
            elif self.table_size == 2:
                rate = 0.0
            else:
                rate = 0.15 if self.table_size <= 5 else 0.08
            if self.rng.random() < rate:
                return self._jackpot()
        return self.rng.choices(self.support, weights=self.prior)[0]

    def _scenarios(self) -> list[tuple[int, ...]]:
        columns = []
        for bids in self.history.values():
            count = len(bids)
            weights = [DECAY ** (count - 1 - i) for i in range(count)]
            trust = sum(weights)
            own_share = trust / (trust + PRIOR_WEIGHT)
            column = self.rng.choices(list(bids), weights=weights, k=SCENARIOS)
            fallback = self.rng.choices(self.support, weights=self.prior, k=SCENARIOS)
            columns.append(
                [a if self.rng.random() < own_share else b for a, b in zip(column, fallback)]
            )
        return list(zip(*columns))

    def _candidates(self) -> set[int]:
        limit = min(self.upper, max(12, 3 * len(self.history) + 6))
        candidates = set(range(1, limit + 1))
        if self.cap is not None:
            candidates.update(range(1, min(self.cap, 100) + 1, 5))
            candidates.add(self.cap)
        recent = Counter()
        for bids in self.history.values():
            recent.update(list(bids)[-8:])
        for value, _ in recent.most_common(40):
            for near in (value - 2, value - 1, value, value + 1):
                if 1 <= near <= self.upper:
                    candidates.add(near)
        if self.cap is None and len(self.history) >= 2:
            candidates.update(self._jackpot() for _ in range(4))
        return candidates

    def _best_response(self) -> int:
        outcomes: Counter = Counter()
        for scenario in self._scenarios():
            counts = Counter(scenario)
            uniques = sorted(value for value, n in counts.items() if n == 1)
            first = uniques[0] if uniques else None
            second = uniques[1] if len(uniques) > 1 else 0
            outcomes[(frozenset(v for v in counts if first is None or v <= first), first, second)] += 1
        denial = 1.0 / len(self.history)
        rows = list(outcomes.items())
        baseline = sum(float(first or 0) * n for (_, first, _), n in rows)
        scores = {}
        for b in sorted(self._candidates()):
            gain = 0.0
            conceded = baseline
            for (taken, first, second), n in rows:
                if first is not None and b > first:
                    continue
                if b == first:
                    conceded -= (float(b) - float(second)) * n
                elif b not in taken:
                    gain += float(b) * n
                    conceded -= float(first or 0) * n
            scores[b] = (gain - denial * conceded) / SCENARIOS
        best = max(scores.values())
        margin = abs(best) * 0.08 + 1e-9
        near_best = [b for b, s in scores.items() if s >= best - margin]
        return self.rng.choice(near_best)

    def on_round_end(self, result: RoundResult) -> None:
        self.own_score = result.cumulative_scores.get(self.player_id, self.own_score)
        if self.config.history_visibility != HistoryVisibility.FULL:
            return
        rivals = [s for pid, s in result.cumulative_scores.items() if pid != self.player_id]
        self.best_rival = max(rivals, default=0.0)
        for pid, value in result.bids.items():
            if pid != self.player_id and value is not None:
                self.history.setdefault(pid, deque(maxlen=MEMORY)).append(int(value))
        if self.table_size is None and len(result.bids) >= 2:
            self.table_size = len(result.bids)
