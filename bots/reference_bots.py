from __future__ import annotations

import math

from lupi_arena.base import BaseBot
from lupi_arena.types import GameConfig, HistoryVisibility, RoundResult

MAX_UNBOUNDED = 10**150


def _effective_cap(config: GameConfig) -> int:
    if config.max_value is not None:
        return int(config.max_value)
    return 100


def _clamp(value: int, cap: int, is_unbounded: bool) -> int:
    upper = MAX_UNBOUNDED if is_unbounded else cap
    return max(1, min(upper, value))


class LowBandRandomBot(BaseBot):
    family_name = "ref_low_random"

    def __init__(self, player_id: int, config: GameConfig, seed: int) -> None:
        super().__init__(player_id, config, seed)
        self.cap = _effective_cap(config)
        self.is_unbounded = config.max_value is None

    def bid(self, round_index: int) -> int:
        n = self.config.num_players or 5
        band = max(3, min(self.cap, round(1.5 * n)))
        return _clamp(self.rng.randint(1, band), self.cap, self.is_unbounded)


class LogUniformBot(BaseBot):
    family_name = "ref_log_uniform"

    def __init__(self, player_id: int, config: GameConfig, seed: int) -> None:
        super().__init__(player_id, config, seed)
        self.cap = _effective_cap(config)
        self.is_unbounded = config.max_value is None

    def bid(self, round_index: int) -> int:
        upper = self.cap if not self.is_unbounded else 1000
        raw = int(round(math.exp(self.rng.random() * math.log(upper))))
        return _clamp(raw, self.cap, self.is_unbounded)


class PoissonPriorBot(BaseBot):
    family_name = "ref_poisson_prior"

    def __init__(self, player_id: int, config: GameConfig, seed: int) -> None:
        super().__init__(player_id, config, seed)
        self.cap = _effective_cap(config)
        self.is_unbounded = config.max_value is None

    def bid(self, round_index: int) -> int:
        n = self.config.num_players or 5
        lam = max(0.8, 0.55 * n)
        limit = math.exp(-lam)
        k = 0
        prod = 1.0
        while prod > limit and k < self.cap:
            k += 1
            prod *= self.rng.random()
        return _clamp(max(1, k), self.cap, self.is_unbounded)


class PrevWinnerJitterBot(BaseBot):
    family_name = "ref_prev_win_jitter"

    def __init__(self, player_id: int, config: GameConfig, seed: int) -> None:
        super().__init__(player_id, config, seed)
        self.cap = _effective_cap(config)
        self.is_unbounded = config.max_value is None
        self.last_winning_bid: int | None = None
        self.last_median_bid: int | None = None

    def bid(self, round_index: int) -> int:
        if self.config.history_visibility == HistoryVisibility.NONE or self.last_winning_bid is None:
            n = self.config.num_players or 5
            band = max(3, min(self.cap, 2 * n))
            return _clamp(self.rng.randint(1, band), self.cap, self.is_unbounded)

        if self.rng.random() < 0.2:
            anchor = self.last_median_bid if self.last_median_bid is not None else self.last_winning_bid
            raw = int(round(math.exp(self.rng.random() * math.log(max(2, min(self.cap, anchor * 2))))))
            return _clamp(raw, self.cap, self.is_unbounded)

        spread = max(2, min(12, self.last_winning_bid // 2 + 2))
        lo = max(1, self.last_winning_bid - spread)
        hi = min(self.cap if not self.is_unbounded else MAX_UNBOUNDED, self.last_winning_bid + spread)
        return _clamp(self.rng.randint(lo, hi), self.cap, self.is_unbounded)

    def on_round_end(self, result: RoundResult) -> None:
        if result.winning_bid is not None:
            self.last_winning_bid = int(result.winning_bid)
        if result.anonymous_bids:
            mid = len(result.anonymous_bids) // 2
            self.last_median_bid = int(result.anonymous_bids[mid])
        elif self.last_winning_bid is None and result.bids:
            vals = sorted(int(v) for v in result.bids.values() if v is not None)
            if vals:
                self.last_winning_bid = vals[0]
                self.last_median_bid = vals[len(vals) // 2]


class PrevRoundResampleBot(BaseBot):
    family_name = "ref_prev_resample"

    def __init__(self, player_id: int, config: GameConfig, seed: int) -> None:
        super().__init__(player_id, config, seed)
        self.cap = _effective_cap(config)
        self.is_unbounded = config.max_value is None
        self.recent_rounds: list[list[int]] = []

    def bid(self, round_index: int) -> int:
        if self.config.history_visibility == HistoryVisibility.NONE or not self.recent_rounds:
            n = self.config.num_players or 5
            band = max(4, min(self.cap, 2 * n + 2))
            return _clamp(self.rng.randint(1, band), self.cap, self.is_unbounded)

        if self.rng.random() < 0.15:
            return _clamp(self.rng.randint(1, self.cap), self.cap, self.is_unbounded)

        if self.rng.random() < 0.6:
            pool = self.recent_rounds[-1]
        else:
            pool = self.recent_rounds[self.rng.randrange(len(self.recent_rounds))]
        chosen = pool[self.rng.randrange(len(pool))]
        delta = self.rng.randint(-3, 3)
        return _clamp(chosen + delta, self.cap, self.is_unbounded)

    def on_round_end(self, result: RoundResult) -> None:
        if result.bids:
            vals = [int(v) for pid, v in result.bids.items() if pid != self.player_id and v is not None]
        elif result.anonymous_bids:
            vals = [int(v) for v in result.anonymous_bids]
        else:
            return
        if vals:
            self.recent_rounds.append(vals)
            if len(self.recent_rounds) > 12:
                self.recent_rounds.pop(0)


class AntiCollisionBot(BaseBot):
    family_name = "ref_collision_avoider"

    def __init__(self, player_id: int, config: GameConfig, seed: int) -> None:
        super().__init__(player_id, config, seed)
        self.cap = _effective_cap(config)
        self.is_unbounded = config.max_value is None
        self.decay = 0.85
        self.freq: dict[int, float] = {}
        self.seen_players = config.num_players

    def bid(self, round_index: int) -> int:
        if self.config.history_visibility == HistoryVisibility.NONE or round_index == 0:
            n = self.seen_players or 5
            band = max(3, min(self.cap, n + 3))
            return _clamp(self.rng.randint(1, band), self.cap, self.is_unbounded)

        if self.rng.random() < 0.12:
            n = self.seen_players or 5
            band = max(5, min(self.cap, 3 * n))
            return _clamp(self.rng.randint(1, band), self.cap, self.is_unbounded)

        n = self.seen_players or 5
        horizon = min(self.cap, max(12, 4 * n))
        best_score = float("inf")
        scores: list[tuple[int, float]] = []
        for k in range(1, horizon + 1):
            c = self.freq.get(k, 0.0)
            score = c + 0.04 * k
            scores.append((k, score))
            if score < best_score:
                best_score = score
        candidates = [k for k, sc in scores if sc <= best_score + 0.35]
        return _clamp(self.rng.choice(candidates), self.cap, self.is_unbounded)

    def on_round_end(self, result: RoundResult) -> None:
        if result.bids:
            self.seen_players = len(result.bids)
            vals = [int(v) for pid, v in result.bids.items() if pid != self.player_id and v is not None]
        elif result.anonymous_bids:
            self.seen_players = len(result.anonymous_bids)
            vals = [int(v) for v in result.anonymous_bids]
        else:
            return
        for k in list(self.freq.keys()):
            val = self.freq[k] * self.decay
            if val < 1e-4:
                del self.freq[k]
            else:
                self.freq[k] = val
        for v in vals:
            if 1 <= v <= self.cap:
                self.freq[v] = self.freq.get(v, 0.0) + 1.0


class EmpiricalBestResponseBot(BaseBot):
    family_name = "ref_empirical_br"

    def __init__(self, player_id: int, config: GameConfig, seed: int) -> None:
        super().__init__(player_id, config, seed)
        self.cap = _effective_cap(config)
        self.is_unbounded = config.max_value is None
        self.decay = 0.92
        self.history_len = 0
        self.freq: dict[int, float] = {}
        self.seen_players = config.num_players

    def bid(self, round_index: int) -> int:
        if self.config.history_visibility == HistoryVisibility.NONE or self.history_len == 0:
            n = self.seen_players or 5
            band = max(3, min(self.cap, n + 2))
            return _clamp(self.rng.randint(1, band), self.cap, self.is_unbounded)

        rivals = max(1, (self.seen_players or 5) - 1)
        total = sum(self.freq.values())
        if total <= 0.0:
            return 1

        max_scan = min(self.cap, max(30, 6 * (rivals + 1)))
        candidates = set(range(1, max_scan + 1))
        if self.cap > max_scan:
            candidates.add(self.cap)
            candidates.update(k for k in self.freq if k <= self.cap)
            top_extra = [k + 1 for k in self.freq if k + 1 <= self.cap]
            candidates.update(top_extra[:12])
        cand_list = sorted(candidates)

        alpha = 0.25
        denom = total + alpha * self.cap
        p_by_k = {k: (self.freq.get(k, 0.0) + alpha) / denom for k in cand_list}

        no_lower_unique = 1.0
        evs: list[float] = []
        for k in cand_list:
            pk = p_by_k[k]
            win_prob = max(0.0, 1.0 - pk) ** rivals * no_lower_unique
            evs.append(k * win_prob)
            p_k_unique = rivals * pk * (max(0.0, 1.0 - pk) ** max(0, rivals - 1))
            no_lower_unique *= max(0.0, 1.0 - p_k_unique)

        best = max(evs)
        if best <= 0.0:
            return 1
        temp = 0.18 * max(best, 1.0)
        weights = [math.exp(max(-25.0, (ev - best) / temp)) for ev in evs]
        return _clamp(self.rng.choices(cand_list, weights=weights)[0], self.cap, self.is_unbounded)

    def on_round_end(self, result: RoundResult) -> None:
        if result.bids:
            self.seen_players = len(result.bids)
            vals = [int(v) for pid, v in result.bids.items() if pid != self.player_id and v is not None]
        elif result.anonymous_bids:
            self.seen_players = len(result.anonymous_bids)
            vals = [int(v) for v in result.anonymous_bids]
        else:
            return
        if not vals:
            return
        self.history_len += 1
        for k in list(self.freq.keys()):
            val = self.freq[k] * self.decay
            if val < 1e-4:
                del self.freq[k]
            else:
                self.freq[k] = val
        for v in vals:
            if 1 <= v <= self.cap:
                self.freq[v] = self.freq.get(v, 0.0) + 1.0


REFERENCE_BOT_CLASSES: tuple[type[BaseBot], ...] = (
    LowBandRandomBot,
    LogUniformBot,
    PoissonPriorBot,
    PrevWinnerJitterBot,
    PrevRoundResampleBot,
    AntiCollisionBot,
    EmpiricalBestResponseBot,
)
