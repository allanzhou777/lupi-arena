from collections import Counter, deque

from lupi_arena.base import BaseBot
from lupi_arena.types import GameConfig, RoundResult


class AstraLowBot(BaseBot):
    family_name = "astra_low"

    def __init__(self, player_id: int, config: GameConfig, seed: int) -> None:
        super().__init__(player_id, config, seed)
        self.cap = int(config.max_value) if config.max_value is not None else 10**150
        self.players = config.num_players or 5
        self.history: deque[tuple[int, set[int]]] = deque(maxlen=64)
        self.score = 0.0
        self.last_bid = 1
        self.trials: Counter[int] = Counter()
        self.wins: Counter[int] = Counter()
        self.probes = sorted(
            {min(self.cap, x) for x in (1, 2, 3, 4, 5, 7, 10, 15, 22, 32, 49, 70, self.cap)}
        )

    def bid(self, round_index: int) -> int:
        if self.history:
            self.last_bid = self._best_response()
        else:
            self.last_bid = self._blind_bid(round_index)
        return self.last_bid

    def _best_response(self) -> int:
        candidates = set(range(1, min(self.cap, 2 * self.players + 4) + 1))
        for limit, occupied in self.history:
            while limit in occupied:
                limit -= 1
            if limit > 0:
                candidates.add(limit)
        pursue_ceiling = self.cap > 1000 and self.rng.random() < 1 / self.players
        if pursue_ceiling:
            candidates.add(self.cap - self.rng.randrange(100))
        weights = [0.94**age for age in range(len(self.history))]
        samples = list(zip(weights, reversed(self.history)))
        best, best_value = 1, 0.0
        for bid in sorted(candidates):
            if bid > 1000 and not pursue_ceiling and bid == self.cap:
                continue
            success = sum(
                weight
                for weight, (limit, occupied) in samples
                if bid <= limit and bid not in occupied
            )
            value = bid * success * self.rng.uniform(0.78, 1.22)
            if value > best_value:
                best, best_value = bid, value
        if best_value == 0 and self.players > 2:
            return self.rng.randint(1, min(self.cap, self.players))
        if 6 <= best <= 1000:
            return self.rng.randint(best * 2 // 3, best)
        return best

    def _blind_bid(self, round_index: int) -> int:
        if self.players == 2 and round_index % 12 and not any(b > 1 for b in self.wins):
            return 1
        if self.cap > 1000 and self.players > 2 and self.rng.random() < 0.035:
            return self.cap - self.rng.randrange(100)
        if round_index < 4 and self.players > 2:
            return self.rng.randint(1, min(self.cap, max(2, self.players // 2)))
        return self._sample_bid()

    def _sample_bid(self) -> int:
        best, best_value = 1, 0.0
        for bid in self.probes:
            wins = self.wins[bid]
            if bid > 1000 and not wins:
                continue
            losses = self.trials[bid] - wins
            prior = 0.8 / bid + 0.06
            probability = self.rng.betavariate(wins + prior, losses + 2.0)
            value = bid * probability
            if value > best_value:
                best, best_value = bid, value
        return best

    def on_round_end(self, result: RoundResult) -> None:
        if result.bids:
            self.players = len(result.bids)
            counts = Counter(
                int(bid)
                for pid, bid in result.bids.items()
                if pid != self.player_id and bid is not None
            )
            limit = min((bid - 1 for bid, count in counts.items() if count == 1), default=self.cap)
            self.history.append((limit, set(counts)))
        else:
            score = result.cumulative_scores[self.player_id]
            arm = self.cap if self.last_bid > 1000 else self.last_bid
            self.trials[arm] += 1
            if score > self.score:
                self.wins[arm] += 1
            self.score = score
