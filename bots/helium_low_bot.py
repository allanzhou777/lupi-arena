from __future__ import annotations

import math

from lupi_arena.base import BaseBot
from lupi_arena.types import MAX_FINITE_INT_BID, GameConfig, HistoryVisibility, RoundResult


class HeliumLowBot(BaseBot):
    family_name = "helium_low"

    def __init__(self, player_id: int, config: GameConfig, seed: int) -> None:
        super().__init__(player_id, config, seed)
        self._is_capped = config.max_value is not None
        self._max_bid = int(config.max_value) if config.max_value is not None else MAX_FINITE_INT_BID
        self._history_mode = config.history_visibility
        self._estimated_n = config.num_players if config.num_players is not None else 5
        self._decay = 0.90
        self._opp_counts: dict[int, float] = {}
        self._total_opp_weight = 0.0
        self._rounds_seen = 0
        self._last_bid: int | None = None
        self._last_score = 0.0
        self._prior_bids: list[int] = []
        self._prior_cdf: list[float] = []
        self._bucket_scores: dict[int, float] = {}
        self._bucket_counts: dict[int, float] = {}
        self._build_prior()

    def _build_prior(self) -> None:
        n = max(2, self._estimated_n)
        if self._is_capped:
            cap = self._max_bid
            if cap <= 2:
                self._prior_bids = [1] if cap == 1 else [1, 2]
                self._prior_cdf = [1.0] if cap == 1 else [0.65, 1.0]
                return
            k_max = min(cap, 80 if n >= 3 else min(cap, 120))
            if n == 2:
                weights = [1.0 / (k * (k + 1)) for k in range(1, k_max + 1)]
                if k_max < cap:
                    weights.append(1.0 / (k_max + 1))
                    bids = list(range(1, k_max + 1)) + [min(cap, max(k_max + 1, cap // 2))]
                else:
                    bids = list(range(1, k_max + 1))
            else:
                bids = list(range(1, k_max + 1))
                scale = max(2.0, k_max / (n * 0.85))
                weights = [math.exp(-((k - 1) / scale)) * (1.0 + 0.12 * math.log1p(k)) for k in bids]
                probs = [w / sum(weights) for w in weights]
                for _ in range(12):
                    evs = []
                    surv = 1.0
                    n_opp = n - 1
                    for idx, k in enumerate(bids):
                        p = min(0.999999, probs[idx])
                        p_empty = (1.0 - p) ** n_opp
                        evs.append(k * p_empty * surv)
                        p_one = n_opp * p * ((1.0 - p) ** (n_opp - 1))
                        surv *= max(0.0, 1.0 - p_one)
                    ev_sum = sum(evs)
                    if ev_sum <= 0.0:
                        break
                    target = [e / ev_sum for e in evs]
                    probs = [0.65 * probs[i] + 0.35 * target[i] for i in range(len(bids))]
                weights = probs
        else:
            if n == 2:
                bids = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987]
                weights = [1.0 / (1.0 + 0.15 * i) for i in range(len(bids))]
            else:
                k_max = min(60, max(12, n * 4))
                bids = list(range(1, k_max + 1))
                scale = max(2.5, n * 1.15)
                weights = [math.exp(-((k - 1) / scale)) * (1.0 + 0.25 * math.log1p(k)) for k in bids]

        total = sum(weights)
        if total <= 0.0:
            self._prior_bids = [1]
            self._prior_cdf = [1.0]
            return

        cdf: list[float] = []
        acc = 0.0
        for w in weights:
            acc += w / total
            cdf.append(acc)
        cdf[-1] = 1.0
        self._prior_bids = bids
        self._prior_cdf = cdf

    def _sample_prior(self) -> int:
        r = self.rng.random()
        for b, c in zip(self._prior_bids, self._prior_cdf, strict=True):
            if r <= c:
                return min(max(1, b), self._max_bid)
        return min(max(1, self._prior_bids[-1]), self._max_bid)

    def _sample_none_history(self) -> int:
        if self._rounds_seen < 6 or not self._bucket_counts or self.rng.random() < 0.35:
            return self._sample_prior()
        best_val = 1
        best_score = -1.0
        for b, cnt in self._bucket_counts.items():
            mean_val = self._bucket_scores.get(b, 0.0) / max(1.0, cnt)
            bonus = math.sqrt(2.0 * math.log(self._rounds_seen + 2.0) / max(1.0, cnt))
            score = mean_val + 0.5 * bonus + self.rng.random() * 1e-6
            if score > best_score:
                best_score = score
                best_val = b
        jitter = self.rng.randint(-1, 1)
        return min(self._max_bid, max(1, best_val + jitter))

    def _choose_best_response(self) -> int:
        n_opp = max(1, self._estimated_n - 1)
        total_w = self._total_opp_weight
        if total_w <= 0.0:
            return self._sample_prior()

        candidates: set[int] = set()
        small_limit = min(self._max_bid, 24)
        for v in range(1, small_limit + 1):
            candidates.add(v)

        top_observed = sorted(
            self._opp_counts.items(),
            key=lambda pair: pair[1],
            reverse=True,
        )[:45]
        for v, _ in top_observed:
            if 1 <= v <= self._max_bid:
                candidates.add(v)
            if v - 1 >= 1:
                candidates.add(v - 1)
            if v + 1 <= self._max_bid:
                candidates.add(v + 1)

        if not self._is_capped:
            max_obs = max((v for v, _ in top_observed), default=1)
            if max_obs < self._max_bid:
                candidates.add(min(self._max_bid, max_obs + 1))

        sorted_cands = sorted(candidates)
        scored: list[tuple[float, int]] = []
        surv = 1.0
        for k in sorted_cands:
            p = min(0.999999, self._opp_counts.get(k, 0.0) / total_w)
            p_empty = (1.0 - p) ** n_opp
            ev = k * p_empty * surv
            scored.append((ev, k))
            if p > 0.0:
                p_one = n_opp * p * ((1.0 - p) ** (n_opp - 1))
                surv *= max(0.0, 1.0 - p_one)
                if surv <= 1e-12:
                    break

        if not scored:
            return self._sample_prior()

        scored.sort(key=lambda pair: pair[0], reverse=True)
        top_k = scored[: min(5, len(scored))]
        max_ev = top_k[0][0]
        if max_ev <= 0.0:
            return self._sample_prior()

        weights = [math.exp(max(-20.0, (ev - max_ev) / max(1e-6, max_ev * 0.28))) for ev, _ in top_k]
        w_sum = sum(weights)
        r = self.rng.random() * w_sum
        acc = 0.0
        for (_, k), w in zip(top_k, weights, strict=True):
            acc += w
            if r <= acc:
                return min(self._max_bid, max(1, k))
        return min(self._max_bid, max(1, top_k[0][1]))

    def bid(self, round_index: int) -> int:
        if self._history_mode == HistoryVisibility.NONE:
            chosen = self._sample_none_history()
        elif self._rounds_seen < 2 or self._total_opp_weight <= 0.0:
            chosen = self._sample_prior()
        elif self.rng.random() < 0.15:
            chosen = self._sample_prior()
        else:
            chosen = self._choose_best_response()
        chosen = min(self._max_bid, max(1, int(chosen)))
        self._last_bid = chosen
        return chosen

    def on_round_end(self, result: RoundResult) -> None:
        self._rounds_seen += 1
        new_score = float(result.cumulative_scores.get(self.player_id, self._last_score))
        gain = max(0.0, new_score - self._last_score)
        self._last_score = new_score

        if self._last_bid is not None:
            b = self._last_bid
            self._bucket_counts[b] = self._bucket_counts.get(b, 0.0) * 0.96 + 1.0
            self._bucket_scores[b] = self._bucket_scores.get(b, 0.0) * 0.96 + gain

        if self._history_mode == HistoryVisibility.NONE:
            return

        if result.bids:
            observed_n = len(result.bids)
            if self.config.num_players is None and observed_n >= 2 and observed_n != self._estimated_n:
                self._estimated_n = observed_n
                self._build_prior()
            opp_vals = [
                int(v)
                for pid, v in result.bids.items()
                if pid != self.player_id and isinstance(v, int) and not isinstance(v, bool) and v >= 1
            ]
        elif result.anonymous_bids:
            observed_n = len(result.anonymous_bids)
            if self.config.num_players is None and observed_n >= 2 and observed_n != self._estimated_n:
                self._estimated_n = observed_n
                self._build_prior()
            opp_vals = [
                int(v)
                for v in result.anonymous_bids
                if isinstance(v, int) and not isinstance(v, bool) and v >= 1
            ]
            if self._last_bid in opp_vals:
                opp_vals.remove(self._last_bid)
        else:
            return

        if not opp_vals:
            return

        for k in list(self._opp_counts):
            new_w = self._opp_counts[k] * self._decay
            if new_w < 1e-4:
                del self._opp_counts[k]
            else:
                self._opp_counts[k] = new_w
        self._total_opp_weight *= self._decay

        for v in opp_vals:
            self._opp_counts[v] = self._opp_counts.get(v, 0.0) + 1.0
            self._total_opp_weight += 1.0
