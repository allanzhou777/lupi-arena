from __future__ import annotations

import math
from collections import Counter

from lupi_arena.base import BaseBot
from lupi_arena.types import GameConfig, GameMode, RoundResult


class MinValueBot(BaseBot):
    family_name = "baseline_min"

    def bid(self, round_index: int) -> int | float:
        if self.config.mode == GameMode.INTEGER:
            return 1
        if self.config.float_quantization is not None:
            return self.config.float_quantization
        return math.nextafter(0.0, 1.0)


class UniformRandomBot(BaseBot):
    family_name = "baseline_uniform"

    def bid(self, round_index: int) -> int | float:
        cap = self.config.max_value if self.config.max_value is not None else 100.0
        if self.config.mode == GameMode.INTEGER:
            return self.rng.randint(1, int(cap))
        val = self.rng.uniform(0.0, cap)
        return val if val > 0.0 else math.nextafter(0.0, 1.0)


class GeometricDecayBot(BaseBot):
    family_name = "baseline_geometric"

    def __init__(self, player_id: int, config: GameConfig, seed: int) -> None:
        super().__init__(player_id, config, seed)
        est_n = config.num_players if config.num_players is not None else 5
        self._p = 1.0 / max(2.0, est_n * 0.8)
        self._snipe_prob = 0.08 if est_n >= 3 else 0.0

    def bid(self, round_index: int) -> int | float:
        cap = self.config.max_value if self.config.max_value is not None else 100.0
        if self.rng.random() < self._snipe_prob:
            return int(cap) if self.config.mode == GameMode.INTEGER else cap

        if self.config.mode == GameMode.INTEGER:
            max_int = int(cap)
            k = 1
            while k < max_int and self.rng.random() > self._p:
                k += 1
            return k

        est_n = self.config.num_players if self.config.num_players is not None else 5
        raw = self.rng.expovariate(1.0 / max(1.0, est_n * 0.5))
        return min(cap, max(math.nextafter(0.0, 1.0), raw))


class EmpiricalBestResponseBot(BaseBot):
    family_name = "baseline_empirical_br"

    def __init__(self, player_id: int, config: GameConfig, seed: int) -> None:
        super().__init__(player_id, config, seed)
        self._opp_history: list[list[int | float]] = []
        self._window = 40
        self._est_n = config.num_players if config.num_players is not None else 5

    def on_round_end(self, result: RoundResult) -> None:
        if result.bids:
            opp_bids = [
                b for pid, b in result.bids.items() if pid != self.player_id and b is not None
            ]
            self._est_n = len(result.bids)
        elif result.anonymous_bids:
            opp_bids = list(result.anonymous_bids)
            self._est_n = len(result.anonymous_bids)
        else:
            opp_bids = []

        if opp_bids:
            self._opp_history.append(opp_bids)
            if len(self._opp_history) > self._window:
                self._opp_history.pop(0)

    def _candidate_pool(self) -> list[int | float]:
        cap = self.config.max_value if self.config.max_value is not None else 100.0
        if self.config.mode == GameMode.INTEGER:
            max_int = int(cap)
            low = list(range(1, min(max_int, self._est_n * 3 + 5) + 1))
            if max_int not in low:
                low.append(max_int)
            return low

        q = self.config.float_quantization
        tiny = q if q is not None else math.nextafter(0.0, 1.0)
        return [
            tiny,
            min(cap, 1e-6),
            min(cap, 0.1),
            min(cap, 1.0),
            min(cap, 5.0),
            cap,
        ]

    def bid(self, round_index: int) -> int | float:
        candidates = self._candidate_pool()
        if len(self._opp_history) < 3 or self.rng.random() < 0.15:
            return self.rng.choice(candidates)

        best_ev = -1.0
        best_candidates: list[int | float] = []
        for cand in candidates:
            total_payoff = 0.0
            for opp_bids in self._opp_history:
                counts = Counter(opp_bids)
                counts[cand] += 1
                uniques = [v for v, c in counts.items() if c == 1]
                if uniques and min(uniques) == cand:
                    total_payoff += float(cand)
            ev = total_payoff / len(self._opp_history)
            if ev > best_ev + 1e-12:
                best_ev = ev
                best_candidates = [cand]
            elif abs(ev - best_ev) <= 1e-12:
                best_candidates.append(cand)

        return self.rng.choice(best_candidates)
