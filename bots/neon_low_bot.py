from __future__ import annotations

import math
from collections import Counter

from lupi_arena.base import BaseBot
from lupi_arena.types import MAX_FINITE_INT_BID, GameConfig, RoundResult


def _compute_poisson_gto(num_players: int, upper: int) -> tuple[list[int], list[float]]:
    if upper <= 1:
        return [1], [1.0]

    if num_players <= 2:
        limit = min(upper, 60)
        values = list(range(1, limit + 1))
        weights = [1.0 / (k ** 0.65) for k in values]
        total = sum(weights)
        return values, [w / total for w in weights]

    k_max = min(upper, max(30, min(250, 8 * num_players)))
    values = list(range(1, k_max + 1))
    opponents = float(num_players - 1)
    probs = [1.0 / k_max] * k_max

    for _ in range(45):
        payoffs: list[float] = [0.0] * k_max
        prefix_no_unique = 1.0
        for idx in range(k_max):
            lam = opponents * probs[idx]
            exp_neg = math.exp(-lam)
            win_prob = exp_neg * prefix_no_unique
            payoffs[idx] = float(idx + 1) * win_prob
            no_unique_here = max(1e-12, 1.0 - lam * exp_neg)
            prefix_no_unique *= no_unique_here

        mean_payoff = sum(p * u for p, u in zip(probs, payoffs))
        if mean_payoff <= 0.0:
            break
        scale = 0.25 / mean_payoff
        new_probs = [
            max(1e-9, p * math.exp(max(-2.0, min(2.0, scale * (u - mean_payoff)))))
            for p, u in zip(probs, payoffs)
        ]
        total = sum(new_probs)
        probs = [p / total for p in new_probs]

    return values, probs


def _build_bandit_arms(
    gto_values: list[int],
    gto_probs: list[float],
    upper: int,
    is_unbounded: bool,
    num_players: int | None,
) -> list[int | None]:
    ranked = sorted(range(len(gto_values)), key=lambda i: gto_probs[i], reverse=True)
    arms: list[int | None] = [gto_values[i] for i in ranked[:18]]
    if not is_unbounded and upper > len(gto_values):
        for frac in (0.25, 0.5, 0.75, 0.95):
            cand = max(1, min(upper, int(upper * frac)))
            if cand not in arms:
                arms.append(cand)
    if is_unbounded and (num_players is None or num_players >= 3):
        arms.append(None)
    return arms


class NeonLowBot(BaseBot):
    family_name = "neon_low"

    def __init__(self, player_id: int, config: GameConfig, seed: int) -> None:
        super().__init__(player_id, config, seed)
        self._is_unbounded = config.max_value is None
        self._upper = MAX_FINITE_INT_BID if self._is_unbounded else int(config.max_value)
        self._known_n: int | None = config.num_players
        self._effective_n = config.num_players if config.num_players is not None else 5

        self._gto_values, self._gto_probs = _compute_poisson_gto(
            self._effective_n, self._upper
        )
        self._gto_cdf = self._build_cdf(self._gto_probs)

        self._opp_history: list[tuple[int | None, frozenset[int]]] = []
        self._last_score = 0.0
        self._last_bid = 1
        self._last_arm_idx: int | None = None

        self._arms = _build_bandit_arms(
            self._gto_values,
            self._gto_probs,
            self._upper,
            self._is_unbounded,
            self._known_n,
        )
        self._arm_pulls = [0.0] * len(self._arms)
        self._arm_rewards = [0.0] * len(self._arms)
        self._arm_log_rewards = [0.0] * len(self._arms)

    @staticmethod
    def _build_cdf(probs: list[float]) -> list[float]:
        cdf: list[float] = []
        acc = 0.0
        for p in probs:
            acc += p
            cdf.append(acc)
        if cdf:
            cdf[-1] = 1.0
        return cdf

    def _sample_gto(self) -> int:
        u = self.rng.random()
        lo = 0
        hi = len(self._gto_cdf) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if self._gto_cdf[mid] < u:
                lo = mid + 1
            else:
                hi = mid
        return self._gto_values[lo]

    def _sample_high_bid(self) -> int:
        offset_cap = min(1_000_000_000, max(1, self._upper - 1))
        offset = self.rng.randint(0, offset_cap)
        return max(1, self._upper - offset)

    def _clamp_bid(self, value: int) -> int:
        if value < 1:
            return 1
        if value > self._upper:
            return self._upper
        return int(value)

    def _bid_from_full_history(self) -> int:
        if self.rng.random() < 0.15:
            if self._is_unbounded and self._effective_n >= 3 and self.rng.random() < 0.25:
                return self._sample_high_bid()
            return self._sample_gto()

        candidates: set[int] = set(range(1, min(self._upper, max(25, 4 * self._effective_n)) + 1))
        for u_t, opp_set in self._opp_history[-20:]:
            if u_t is not None:
                if u_t > 1:
                    candidates.add(u_t - 1)
                if u_t + 1 <= self._upper:
                    candidates.add(u_t + 1)
            for b in opp_set:
                if 1 < b <= self._upper:
                    candidates.add(b - 1)
                if b + 1 <= self._upper:
                    candidates.add(b + 1)

        if not self._is_unbounded and self._upper > 30:
            for frac in (0.25, 0.5, 0.75, 0.9, 1.0):
                candidates.add(max(1, min(self._upper, int(self._upper * frac))))
            for _ in range(6):
                candidates.add(self.rng.randint(1, self._upper))

        high_candidate: int | None = None
        if self._is_unbounded and self._effective_n >= 3:
            high_candidate = self._sample_high_bid()
            candidates.add(high_candidate)

        decay = 0.93
        hist = self._opp_history
        n_hist = len(hist)
        weights = [decay ** (n_hist - 1 - i) for i in range(n_hist)]
        total_w = sum(weights)

        scored: list[tuple[float, int]] = []
        for cand in candidates:
            win_w = 0.0
            for idx, (u_t, opp_set) in enumerate(hist):
                if cand not in opp_set and (u_t is None or cand < u_t):
                    win_w += weights[idx]
            win_rate = win_w / total_w
            ev = float(cand) * win_rate
            scored.append((ev, cand))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        top = scored[:12]
        best_ev = top[0][0]
        if best_ev <= 0.0:
            if high_candidate is not None and self.rng.random() < 0.2:
                return high_candidate
            return self._sample_gto()

        temp = max(1e-9, best_ev * 0.18)
        exps = [math.exp(max(-30.0, (ev - best_ev) / temp)) for ev, _ in top]
        total_exp = sum(exps)
        r = self.rng.random() * total_exp
        acc = 0.0
        for weight, (_, cand) in zip(exps, top):
            acc += weight
            if acc >= r:
                return self._clamp_bid(cand)
        return self._clamp_bid(top[0][1])

    def _bid_from_bandit(self, round_index: int) -> int:
        if round_index == 0 or self.rng.random() < 0.25:
            self._last_arm_idx = None
            if self._is_unbounded and (self._known_n is None or self._known_n >= 3):
                prob_high = 0.25 if self._known_n is not None else 0.15
                if self.rng.random() < prob_high:
                    for idx, arm in enumerate(self._arms):
                        if arm is None:
                            self._last_arm_idx = idx
                            return self._sample_high_bid()
            return self._sample_gto()

        total_pulls = sum(self._arm_pulls) + 1.0
        scores: list[float] = []
        for idx in range(len(self._arms)):
            pulls = self._arm_pulls[idx]
            if pulls < 1.0:
                scores.append(1e9 + self.rng.random())
            else:
                mean_log = self._arm_log_rewards[idx] / pulls
                bonus = math.sqrt(2.0 * math.log(total_pulls) / pulls)
                scores.append(mean_log + bonus)

        max_s = max(scores)
        exps = [math.exp(max(-20.0, min(0.0, (s - max_s) * 2.5))) for s in scores]
        total_exp = sum(exps)
        r = self.rng.random() * total_exp
        acc = 0.0
        chosen_idx = 0
        for idx, weight in enumerate(exps):
            acc += weight
            if acc >= r:
                chosen_idx = idx
                break

        self._last_arm_idx = chosen_idx
        arm_val = self._arms[chosen_idx]
        if arm_val is None:
            return self._sample_high_bid()
        return self._clamp_bid(arm_val)

    def bid(self, round_index: int) -> int:
        if self._opp_history:
            self._last_arm_idx = None
            chosen = self._bid_from_full_history()
        else:
            chosen = self._bid_from_bandit(round_index)
        self._last_bid = self._clamp_bid(chosen)
        return self._last_bid

    def on_round_end(self, result: RoundResult) -> None:
        new_score = result.cumulative_scores.get(self.player_id, self._last_score)
        delta = max(0.0, new_score - self._last_score)
        self._last_score = new_score

        if self._last_arm_idx is not None:
            idx = self._last_arm_idx
            self._arm_pulls[idx] = self._arm_pulls[idx] * 0.96 + 1.0
            self._arm_rewards[idx] = self._arm_rewards[idx] * 0.96 + delta
            self._arm_log_rewards[idx] = (
                self._arm_log_rewards[idx] * 0.96 + math.log1p(delta)
            )

        if result.bids:
            if self._known_n is None:
                self._known_n = len(result.bids)
                self._effective_n = max(2, self._known_n)
                self._gto_values, self._gto_probs = _compute_poisson_gto(
                    self._effective_n, self._upper
                )
                self._gto_cdf = self._build_cdf(self._gto_probs)

            opp_bids = [
                int(b)
                for pid, b in result.bids.items()
                if pid != self.player_id and b is not None
            ]
            counts = Counter(opp_bids)
            uniques = [b for b, c in counts.items() if c == 1]
            u_t = min(uniques) if uniques else None
            self._opp_history.append((u_t, frozenset(counts.keys())))
            if len(self._opp_history) > 60:
                del self._opp_history[:-60]
