from __future__ import annotations

import math
from collections import Counter

from lupi_arena.base import BaseBot
from lupi_arena.types import GameConfig, GameMode, HistoryVisibility, RoundResult


class DeterministicAdaptiveBot(BaseBot):
    family_name = "baseline_deterministic"

    def __init__(self, player_id: int, config: GameConfig, seed: int) -> None:
        super().__init__(player_id, config, seed)
        self._est_n: int = config.num_players if config.num_players is not None else 5
        self._opp_history: list[list[int | float]] = []
        self._winning_bids: list[float] = []
        self._window: int = 35
        self._last_bid: int | float | None = None
        self._own_score: float = 0.0
        self._max_other_score: float = 0.0
        self._unbounded_ceiling: float = 100.0
        self._temp_scale: float = 0.35 + 0.25 * ((player_id % 5) / 4.0)

    def _effective_cap(self) -> float:
        if self.config.max_value is not None:
            return float(self.config.max_value)
        return self._unbounded_ceiling

    def _tiny_float(self) -> float:
        if self.config.float_quantization is not None:
            return self.config.float_quantization
        return math.nextafter(0.0, 1.0)

    def _clamp_bid(self, value: float) -> int | float:
        cap = self.config.max_value
        if self.config.mode == GameMode.INTEGER:
            ival = max(1, round(value))
            if cap is not None:
                ival = min(int(cap), ival)
            return ival

        fval = max(self._tiny_float(), float(value))
        if cap is not None:
            fval = min(float(cap), fval)
        return fval

    def on_round_end(self, result: RoundResult) -> None:
        self._own_score = result.cumulative_scores.get(self.player_id, self._own_score)
        other_scores = [
            sc for pid, sc in result.cumulative_scores.items() if pid != self.player_id
        ]
        if other_scores:
            self._max_other_score = max(other_scores)

        if result.winning_bid is not None:
            wb = float(result.winning_bid)
            self._winning_bids.append(wb)
            if len(self._winning_bids) > self._window:
                self._winning_bids.pop(0)
            if self.config.max_value is None and wb > 0:
                self._unbounded_ceiling = max(
                    self._unbounded_ceiling,
                    min(1e6, wb * 1.5),
                )

        opp_bids: list[int | float] = []
        if result.bids:
            self._est_n = len(result.bids)
            opp_bids = [
                b for pid, b in result.bids.items() if pid != self.player_id and b is not None
            ]
        elif result.anonymous_bids:
            self._est_n = len(result.anonymous_bids)
            opp_bids = list(result.anonymous_bids)
            if self._last_bid is not None and self._last_bid in opp_bids:
                opp_bids.remove(self._last_bid)

        if opp_bids:
            self._opp_history.append(opp_bids)
            if len(self._opp_history) > self._window:
                self._opp_history.pop(0)

    def _candidate_pool(self) -> list[int | float]:
        cap = self._effective_cap()
        if self.config.mode == GameMode.INTEGER:
            max_int = max(1, int(cap))
            span = min(max_int, max(6, self._est_n * 3 + 4))
            cands: list[int | float] = list(range(1, span + 1))
            for mult in (0.5, 0.75, 1.0):
                val = max(1, int(max_int * mult))
                if val not in cands:
                    cands.append(val)
            return cands

        tiny = self._tiny_float()
        raw_grid = [
            tiny,
            tiny * 2.0,
            1e-9,
            1e-4,
            0.01,
            0.05,
            0.1,
            0.25,
            0.5,
            1.0,
            2.0,
            5.0,
            10.0,
            cap * 0.25,
            cap * 0.5,
            cap,
        ]
        if self.config.float_quantization is None:
            raw_grid.extend(
                [
                    self.rng.uniform(0.01, max(0.02, min(cap, self._est_n * 0.5))),
                    self.rng.uniform(max(0.02, cap * 0.6), cap),
                ]
            )
        seen: set[float] = set()
        out: list[int | float] = []
        for v in raw_grid:
            clamped = float(self._clamp_bid(v))
            if clamped not in seen:
                seen.add(clamped)
                out.append(clamped)
        return out

    def _prior_bid(self) -> int | float:
        cap = self._effective_cap()
        if self._est_n == 2:
            return self._clamp_bid(
                1 if self.config.mode == GameMode.INTEGER else self._tiny_float()
            )

        if self.rng.random() < 0.08:
            return self._clamp_bid(cap)

        if self.config.mode == GameMode.INTEGER:
            p = 1.0 / max(1.8, self._est_n * 0.75)
            max_int = int(cap)
            k = 1
            while k < max_int and self.rng.random() > p:
                k += 1
            return k

        lo = math.log(max(1e-9, self._tiny_float()))
        hi = math.log(max(1e-8, cap))
        return self._clamp_bid(math.exp(self.rng.uniform(lo, hi)))

    def _softmax_sample(self, candidates: list[int | float], scores: list[float]) -> int | float:
        max_sc = max(scores)
        spread = max(1.0, max_sc - min(scores))
        temp = max(1e-6, spread * self._temp_scale)
        weights = [math.exp((sc - max_sc) / temp) for sc in scores]
        total = sum(weights)
        r = self.rng.random() * total
        acc = 0.0
        for cand, w in zip(candidates, weights, strict=True):
            acc += w
            if r <= acc:
                return cand
        return candidates[-1]

    def _should_freeze_lead(self, round_index: int) -> bool:
        progress = round_index / max(1, self.config.num_rounds)
        return (
            progress > 0.85
            and self.config.history_visibility == HistoryVisibility.FULL
            and self._own_score > self._max_other_score + self._effective_cap() * 0.25
            and self.rng.random() < 0.65
        )

    def bid(self, round_index: int) -> int | float:
        if self._should_freeze_lead(round_index):
            chosen = self._clamp_bid(
                1 if self.config.mode == GameMode.INTEGER else self._tiny_float()
            )
            self._last_bid = chosen
            return chosen

        if len(self._opp_history) < 2:
            chosen = self._prior_bid()
            self._last_bid = chosen
            return chosen

        candidates = self._candidate_pool()
        decay = 0.92
        n_hist = len(self._opp_history)
        ev_scores: list[float] = []
        for cand in candidates:
            weighted_payoff = 0.0
            weight_sum = 0.0
            for idx, opp_bids in enumerate(self._opp_history):
                w = decay ** (n_hist - 1 - idx)
                weight_sum += w
                counts = Counter(opp_bids)
                counts[cand] += 1
                uniques = [v for v, c in counts.items() if c == 1]
                if uniques and min(uniques) == cand:
                    weighted_payoff += w * float(cand)
            ev_scores.append(weighted_payoff / max(1e-9, weight_sum))

        chosen = self._softmax_sample(candidates, ev_scores)
        self._last_bid = chosen
        return chosen
