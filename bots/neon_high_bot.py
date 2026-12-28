from __future__ import annotations

import bisect
import math
from collections import Counter

from lupi_arena.base import BaseBot
from lupi_arena.types import (
    MAX_FINITE_BID,
    MAX_FINITE_INT_BID,
    GameConfig,
    GameMode,
    HistoryVisibility,
    RoundResult,
)


def _binomial_table(max_m: int) -> list[list[int]]:
    return [[math.comb(i, j) for j in range(i + 1)] for i in range(max_m + 1)]


def _win_probs_exact(probs: list[float], m: int, comb: list[list[int]]) -> list[float]:
    k_count = len(probs)
    b = [0.0] * (m + 1)
    b[0] = 1.0
    win_probs = [0.0] * k_count
    rem = 1.0
    cm = comb[m]
    for idx in range(k_count):
        pk = probs[idx]
        rem -= pk
        if rem < 0.0:
            rem = 0.0
        val = 0.0
        for t in range(m + 1):
            val = val * rem + cm[t] * b[t]
        win_probs[idx] = val
        if pk > 1e-15:
            p_pow = [1.0] * (m + 1)
            for c in range(1, m + 1):
                p_pow[c] = p_pow[c - 1] * pk
            new_b = list(b)
            for t in range(2, m + 1):
                acc = b[t]
                ct = comb[t]
                for c in range(2, t + 1):
                    acc += ct[c] * p_pow[c] * b[t - c]
                new_b[t] = acc
            b = new_b
    return win_probs


def _win_probs_poisson(probs: list[float], m: int) -> list[float]:
    k_count = len(probs)
    win_probs = [0.0] * k_count
    prefix_clear = 1.0
    for idx in range(k_count):
        lam = m * probs[idx]
        e_neg = math.exp(-lam) if lam < 700.0 else 0.0
        win_probs[idx] = prefix_clear * e_neg
        single_prob = lam * e_neg
        prefix_clear *= max(0.0, 1.0 - single_prob)
    return win_probs


def _shoot_exact_sne(
    m: int,
    k_count: int,
    target_v: float,
    comb: list[list[int]],
) -> tuple[list[float], bool]:
    b = [0.0] * (m + 1)
    b[0] = 1.0
    probs = [0.0] * k_count
    rem = 1.0
    cm = comb[m]
    for k in range(1, k_count + 1):
        target = target_v / k
        val_hi = 0.0
        for t in range(m + 1):
            val_hi = val_hi * rem + cm[t] * b[t]
        if val_hi <= target:
            probs[k - 1] = 0.0
            continue
        if b[m] >= target:
            probs[k - 1] = rem
            return probs, True
        s = rem
        for _ in range(9):
            f_val = 0.0
            df_val = 0.0
            for t in range(m):
                cb = cm[t] * b[t]
                f_val = f_val * s + cb
                df_val = df_val * s + (m - t) * cb
            f_val = f_val * s + cm[m] * b[m]
            err = f_val - target
            if abs(err) <= 1e-10 * max(1.0, target) or df_val <= 0.0:
                break
            s_new = s - err / df_val
            if s_new <= 0.0:
                s = 0.5 * s
            elif s_new >= rem:
                s = 0.5 * (s + rem)
            else:
                s = s_new
        pk = rem - s
        probs[k - 1] = pk
        rem = s
        if pk > 1e-15:
            p_pow = [1.0] * (m + 1)
            for c in range(1, m + 1):
                p_pow[c] = p_pow[c - 1] * pk
            new_b = list(b)
            for t in range(2, m + 1):
                acc = b[t]
                ct = comb[t]
                for c in range(2, t + 1):
                    acc += ct[c] * p_pow[c] * b[t - c]
                new_b[t] = acc
            b = new_b
    return probs, False


def _shoot_poisson_sne(m: int, k_count: int, target_v: float) -> tuple[list[float], float]:
    prefix_clear = 1.0
    lams = [0.0] * k_count
    total = 0.0
    for k in range(1, k_count + 1):
        val = k * prefix_clear
        if val > target_v:
            lam = math.log(val / target_v)
            lams[k - 1] = lam
            total += lam
            prefix_clear *= max(0.0, 1.0 - lam * math.exp(-lam))
    return lams, total


def _solve_discrete_gto(
    n_players: int,
    k_count: int,
    allow_exact: bool = True,
) -> tuple[list[float], float]:
    if k_count <= 1:
        return [1.0], 1.0
    if n_players <= 2:
        c_shift = max(1.0, 0.15 * k_count)
        weights = [1.0 / (k + c_shift) for k in range(1, k_count)] + [0.0]
        total = sum(weights)
        probs = [w / total for w in weights]
        return probs, max(1.0, 0.25 * k_count)

    m = n_players - 1
    if allow_exact and m <= 11 and k_count <= 300:
        comb = _binomial_table(m)
        lo = 1e-9
        hi = float(k_count)
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            _, too_small = _shoot_exact_sne(m, k_count, mid, comb)
            if too_small:
                lo = mid
            else:
                hi = mid
        v_star = 0.5 * (lo + hi)
        probs, _ = _shoot_exact_sne(m, k_count, v_star, comb)
        total = sum(probs)
        if total > 0.0:
            probs = [x / total for x in probs]
        else:
            probs = [1.0 / k_count] * k_count
        return probs, v_star

    lo = 1e-9
    hi = float(k_count)
    for _ in range(34):
        mid = 0.5 * (lo + hi)
        _, tot = _shoot_poisson_sne(m, k_count, mid)
        if tot > m:
            lo = mid
        else:
            hi = mid
    v_star = 0.5 * (lo + hi)
    lams, total = _shoot_poisson_sne(m, k_count, v_star)
    if total > 0.0:
        probs = [x / total for x in lams]
    else:
        probs = [1.0 / k_count] * k_count
    return probs, v_star


def _normalize_weights(weights: list[float]) -> list[float]:
    total = sum(weights)
    if total <= 0.0 or not math.isfinite(total):
        n = len(weights)
        return [1.0 / n] * n if n > 0 else []
    return [w / total for w in weights]


def _sample_index(rng, probs: list[float]) -> int:
    u = rng.random()
    acc = 0.0
    last = len(probs) - 1
    for i, p in enumerate(probs):
        acc += p
        if u <= acc:
            return i
    return last


def _median_sorted(vals: list[float]) -> float:
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return vals[mid]
    return 0.5 * (vals[mid - 1] + vals[mid])


class NeonHighBot(BaseBot):
    family_name = "neon_high"

    def __init__(self, player_id: int, config: GameConfig, seed: int) -> None:
        super().__init__(player_id, config, seed)
        self._is_integer = config.mode == GameMode.INTEGER
        self._quant = config.float_quantization if not self._is_integer else None
        self._is_unbounded = config.max_value is None
        self._vis = config.history_visibility

        if self._is_integer:
            self._upper_int = (
                int(config.max_value) if config.max_value is not None else MAX_FINITE_INT_BID
            )
            self._upper_float = float(min(self._upper_int, MAX_FINITE_INT_BID))
            self._max_grid = self._upper_int
            self._min_atom = 1.0
        else:
            self._upper_float = (
                float(config.max_value) if config.max_value is not None else MAX_FINITE_BID
            )
            self._upper_int = MAX_FINITE_INT_BID
            if self._quant is not None:
                self._max_grid = self._compute_max_grid(self._upper_float, self._quant)
                self._min_atom = self._quant
            else:
                self._max_grid = 0
                self._min_atom = math.nextafter(0.0, 1.0)

        self._n_known = config.num_players is not None
        self._n_est = config.num_players if config.num_players is not None else 5

        self._use_discrete = (
            not self._is_unbounded
            and (self._is_integer or self._quant is not None)
            and 1 <= self._max_grid <= 500
        )

        self._rounds_seen = 0
        self._prev_score = 0.0
        self._last_bid: int | float = 1 if self._is_integer else 1.0
        self._last_bin_idx = 0
        self._wins_seen = 0
        self._loss_streak = 0
        self._scale_downs = 0
        self._recent_wins: list[int] = []

        self._min_present_num = 0.0
        self._min_camp_num = 0.0
        self._min_camp_den = 0.0
        self._opp_min_hits: dict[int, float] = {}
        self._opp_seen_weight = 0.0

        self._gto_probs: list[float] = []
        self._gto_value = 1.0
        self._gto_dist = 0.0
        self._comb: list[list[int]] = []
        self._seat_phase = self.rng.uniform(0.0, 2.0 * math.pi)
        self._seat_freq = self.rng.uniform(0.65, 1.35)
        self._seat_jitter: list[float] = []

        self._opp_counts: list[float] = []
        self._opp_count_weight = 0.0
        self._replay_num: list[float] = []
        self._replay_wins: list[float] = []
        self._replay_den = 0.0
        self._opp_deny_num: list[float] = []
        self._hedge_logw: list[float] = []
        self._last_round_payoff: list[float] = []

        self._wo_surv_num: list[float] = []
        self._wo_surv_den: list[float] = []
        self._wo_col_num: list[float] = []
        self._wo_col_den: list[float] = []
        self._arm_est: list[float] = []

        self._none_bins: list[tuple[int, int]] = []
        self._none_bin_scores: list[float] = []
        self._none_bin_pulls: list[float] = []

        self._cont_u_mins: list[float] = []
        self._cont_opp_multisets: list[Counter[float]] = []
        self._cont_cancel_num = 0.0
        self._cont_cancel_den = 0.0
        self._cont_cancel_count = 0
        self._cont_max_finite_bid = 0.0
        self._cont_scale = self._initial_continuous_scale()
        self._cont_bandit_offsets = (
            0.03,
            0.09,
            0.22,
            0.45,
            0.75,
            1.15,
            1.8,
            3.0,
            6.0,
            14.0,
            32.0,
        )
        self._cont_bandit_sum = [0.0] * len(self._cont_bandit_offsets)
        self._cont_bandit_pulls = [0.0] * len(self._cont_bandit_offsets)
        self._capped_none_bins: list[tuple[float, float]] = []
        self._capped_none_sum: list[float] = []
        self._capped_none_pulls: list[float] = []

        self._unb_int_gto_probs: list[float] = []
        self._unb_int_gto_val = 1.0
        self._unb_int_comb: list[list[int]] = []

        if self._use_discrete:
            self._init_discrete_state(allow_exact=True)
        else:
            if self._is_integer and self._is_unbounded:
                self._unb_int_gto_probs, self._unb_int_gto_val = _solve_discrete_gto(
                    self._n_est, 100, allow_exact=(self._n_est <= 10)
                )
                m = max(1, self._n_est - 1)
                self._unb_int_comb = _binomial_table(m) if m <= 9 else []
            if not self._is_unbounded and self._vis == HistoryVisibility.NONE:
                self._build_capped_float_none_bins()

    def _compute_max_grid(self, upper: float, q: float) -> int:
        if upper >= MAX_FINITE_BID and q <= 1.0:
            return 10**9
        raw = upper / q
        if not math.isfinite(raw) or raw > 10**9:
            return 10**9
        k = int(raw) + 1
        while k > 1 and (k * q > upper or round((k * q) / q) != k):
            k -= 1
        return max(1, k)

    def _initial_continuous_scale(self) -> float:
        if not self._is_unbounded:
            return max(1e-12, self._upper_float / max(2, self._n_est))
        if self._is_integer:
            return max(4.0, 30.0 / max(2, self._n_est))
        return max(1.0, 50.0 / max(2, self._n_est))

    def _build_capped_float_none_bins(self) -> None:
        edges = [0.002, 0.008, 0.02, 0.045, 0.09, 0.16, 0.26, 0.40, 0.58, 0.78, 0.94, 1.0]
        bins: list[tuple[float, float]] = []
        prev = math.nextafter(0.0, 1.0)
        for frac in edges:
            hi = self._upper_float * frac
            if hi > prev:
                bins.append((prev, hi))
                prev = hi
        if not bins:
            bins = [(math.nextafter(0.0, 1.0), self._upper_float)]
        self._capped_none_bins = bins
        self._capped_none_sum = [0.0] * len(bins)
        self._capped_none_pulls = [0.0] * len(bins)

    def _init_discrete_state(self, allow_exact: bool) -> None:
        k_count = self._max_grid
        self._gto_probs, self._gto_value = _solve_discrete_gto(
            self._n_est, k_count, allow_exact=allow_exact
        )
        m = max(1, self._n_est - 1)
        self._comb = _binomial_table(m) if (m <= 9 and k_count <= 250) else []
        self._opp_counts = [0.0] * k_count
        self._opp_count_weight = 0.0
        self._replay_num = [0.0] * k_count
        self._replay_wins = [0.0] * k_count
        self._replay_den = 0.0
        self._opp_deny_num = [0.0] * k_count
        self._hedge_logw = [0.0] * k_count
        self._last_round_payoff = [0.0] * k_count
        self._wo_surv_num = [0.0] * k_count
        self._wo_surv_den = [0.0] * k_count
        self._wo_col_num = [0.0] * k_count
        self._wo_col_den = [0.0] * k_count
        self._arm_est = [self._gto_value] * k_count
        self._seat_jitter = [
            0.09 * math.sin(self._seat_freq * i + self._seat_phase) + self.rng.uniform(-0.04, 0.04)
            for i in range(k_count)
        ]
        self._build_none_bins(k_count)

    def _refresh_discrete_gto(self) -> None:
        k_count = self._max_grid
        allow_exact = self._n_est <= 9 and k_count <= 220
        self._gto_probs, self._gto_value = _solve_discrete_gto(
            self._n_est, k_count, allow_exact=allow_exact
        )
        m = max(1, self._n_est - 1)
        self._comb = _binomial_table(m) if (m <= 9 and k_count <= 250) else []

    def _build_none_bins(self, k_count: int) -> None:
        bins: list[tuple[int, int]] = []
        lo = 0
        width = 1.0
        while lo < k_count:
            step = max(1, int(round(width)))
            hi = min(k_count, lo + step)
            bins.append((lo, hi))
            lo = hi
            width *= 1.55
        self._none_bins = bins
        self._none_bin_scores = [0.0] * len(bins)
        self._none_bin_pulls = [0.0] * len(bins)

    def _to_grid_idx(self, value: int | float) -> int | None:
        if self._is_integer:
            idx = int(value)
        elif self._quant is not None:
            idx = round(float(value) / self._quant)
        else:
            return None
        if 1 <= idx <= self._max_grid:
            return idx
        return None

    def _emit_grid_bid(self, idx_zero_based: int) -> int | float:
        k = max(1, min(self._max_grid, idx_zero_based + 1))
        if self._is_integer:
            return int(k)
        if self._quant is not None:
            val = k * self._quant
            while k > 1 and (val > self._upper_float or round(val / self._quant) != k):
                k -= 1
                val = k * self._quant
            return float(val)
        return float(k)

    def _sanitize_bid(self, raw: int | float) -> int | float:
        if self._is_integer:
            if isinstance(raw, bool):
                return 1
            try:
                iv = int(round(raw)) if isinstance(raw, float) else int(raw)
            except (OverflowError, ValueError):
                iv = self._upper_int
            return max(1, min(self._upper_int, iv))

        if isinstance(raw, bool):
            fv = math.nextafter(0.0, 1.0)
        else:
            try:
                fv = float(raw)
            except (OverflowError, ValueError):
                fv = self._upper_float
        if not math.isfinite(fv) or fv <= 0.0:
            fv = math.nextafter(0.0, 1.0)
        if fv > self._upper_float:
            fv = self._upper_float

        if self._quant is not None:
            q = self._quant
            k = max(1, round(fv / q))
            if k > self._max_grid:
                k = self._max_grid
            val = k * q
            while k > 1 and (val > self._upper_float or round(val / q) != k):
                k -= 1
                val = k * q
            return float(val)
        return float(fv)

    def _should_block_min_monopoly(self) -> bool:
        if self._n_est == 2 and self._rounds_seen >= 3 and self._min_camp_den >= 1.5:
            return (self._min_camp_num / self._min_camp_den) >= 0.80
        if self._rounds_seen < 5 or self._min_camp_den < 2.0:
            return False
        camp_rate = self._min_camp_num / self._min_camp_den
        present_rate = self._min_present_num / self._min_camp_den
        if self._n_est == 2:
            return camp_rate >= 0.70

        has_dedicated_camper = False
        if self._vis == HistoryVisibility.FULL and self._opp_seen_weight > 2.0:
            for hits in self._opp_min_hits.values():
                if hits / self._opp_seen_weight >= 0.85:
                    has_dedicated_camper = True
                    break
        elif self._vis == HistoryVisibility.ANONYMIZED:
            has_dedicated_camper = present_rate >= 0.90

        if not has_dedicated_camper or camp_rate < 0.22:
            return False
        p_block = min(0.32, 1.15 / max(3, self._n_est))
        return self.rng.random() < p_block

    def bid(self, round_index: int) -> int | float:
        if self._should_block_min_monopoly():
            chosen: int | float = 1 if self._is_integer else self._min_atom
        elif self._use_discrete:
            chosen = self._bid_discrete(round_index)
        else:
            chosen = self._bid_continuous(round_index)
        sanitized = self._sanitize_bid(chosen)
        self._last_bid = sanitized
        return sanitized

    def _discrete_policy(self, round_index: int) -> list[float]:
        k_count = self._max_grid
        if k_count == 1:
            return [1.0]
        if round_index == 0 or self._rounds_seen == 0:
            return self._gto_probs

        if self._vis in (HistoryVisibility.FULL, HistoryVisibility.ANONYMIZED):
            data_conf = min(1.0, self._rounds_seen / 14.0)
            gto_match = max(0.0, min(1.0, 1.0 - 2.4 * max(0.0, self._gto_dist - 0.16)))
            anchor_w = 1.0 - data_conf * (1.0 - gto_match)
            floor = (0.04 + 0.96 * (1.0 - anchor_w)) / k_count
            prior_scale = 1.0 - (0.04 + 0.96 * (1.0 - anchor_w))
            opt_scale = self._discrete_opt_scale(gto_match)
            log_p = [0.0] * k_count
            max_lp = -1e300
            for i in range(k_count):
                base = math.log(prior_scale * self._gto_probs[i] + floor)
                jitter = (
                    self._seat_jitter[i] * (1.0 - 0.7 * gto_match) if self._seat_jitter else 0.0
                )
                lp = base + self._hedge_logw[i] + opt_scale * self._last_round_payoff[i] + jitter
                log_p[i] = lp
                if lp > max_lp:
                    max_lp = lp
            weights = [math.exp(max(-60.0, lp - max_lp)) for lp in log_p]
            return _normalize_weights(weights)

        if self._vis == HistoryVisibility.WINNER_ONLY:
            floor = 0.08 / k_count
            prior_scale = 0.92
            log_p = [0.0] * k_count
            max_lp = -1e300
            for i in range(k_count):
                base = math.log(prior_scale * self._gto_probs[i] + floor)
                lp = base + self._hedge_logw[i]
                log_p[i] = lp
                if lp > max_lp:
                    max_lp = lp
            weights = [math.exp(max(-60.0, lp - max_lp)) for lp in log_p]
            return _normalize_weights(weights)

        return self._gto_probs

    def _discrete_opt_scale(self, gto_match: float) -> float:
        max_r = max(self._last_round_payoff) if self._last_round_payoff else 0.0
        scale = max(self._gto_value, max_r * 0.35, 1.0)
        strength = 0.04 + 0.12 * (1.0 - gto_match)
        return strength / scale

    def _bid_discrete(self, round_index: int) -> int | float:
        if self._vis == HistoryVisibility.NONE and self._rounds_seen > 0:
            return self._bid_discrete_none()
        probs = self._discrete_policy(round_index)
        idx = _sample_index(self.rng, probs)
        self._last_bin_idx = idx
        return self._emit_grid_bid(idx)

    def _bid_discrete_none(self) -> int | float:
        n_bins = len(self._none_bins)
        scale = max(self._gto_value, 1.0)
        for b_idx in range(n_bins):
            if self._none_bin_pulls[b_idx] > 0.0:
                mean_r = self._none_bin_scores[b_idx] / self._none_bin_pulls[b_idx]
                if mean_r > scale:
                    scale = mean_r
        eta = 1.8 / max(scale, 1e-9)
        raw_logits: list[float] = []
        max_l = -1e300
        for b_idx, (lo, hi) in enumerate(self._none_bins):
            p_mass = sum(self._gto_probs[lo:hi])
            pulls = self._none_bin_pulls[b_idx]
            mean_r = self._none_bin_scores[b_idx] / pulls if pulls > 0.0 else self._gto_value
            ucb_bonus = 0.35 * scale / math.sqrt(pulls + 1.0)
            logit = math.log(0.92 * p_mass + 0.08 / n_bins) + eta * (mean_r + ucb_bonus)
            raw_logits.append(logit)
            if logit > max_l:
                max_l = logit
        bin_probs = _normalize_weights(
            [math.exp(max(-50.0, l_val - max_l)) for l_val in raw_logits]
        )
        chosen_bin = _sample_index(self.rng, bin_probs)
        self._last_bin_idx = chosen_bin
        lo, hi = self._none_bins[chosen_bin]
        sub_weights = [self._gto_probs[i] + 0.15 / self._max_grid for i in range(lo, hi)]
        sub_probs = _normalize_weights(sub_weights)
        offset = _sample_index(self.rng, sub_probs)
        return self._emit_grid_bid(lo + offset)

    def _sample_pareto_interval(self, low: float, high: float, n_eff: int) -> float:
        if high <= low:
            return low
        alpha = 1.0 / max(1.0, float(n_eff - 1))
        ratio = low / high
        r_pow = ratio**alpha if ratio > 0.0 else 0.0
        u = self.rng.random()
        denom = 1.0 - u * (1.0 - r_pow)
        if denom <= 1e-15:
            return high
        val = low * (denom ** (-1.0 / alpha))
        return min(high, max(low, val))

    def _bid_continuous(self, round_index: int) -> int | float:
        if round_index == 0 or self._rounds_seen == 0:
            return self._bid_continuous_prior()

        if self._vis == HistoryVisibility.NONE:
            return self._bid_continuous_none()

        p_cancel = (
            self._cont_cancel_num / self._cont_cancel_den if self._cont_cancel_den > 0.0 else 0.0
        )

        if self._is_unbounded and self._should_snipe_unbounded(p_cancel):
            return self._sample_unbounded_sniper()

        if not self._is_unbounded and p_cancel >= 0.35:
            snipe_prob = min(0.92, p_cancel + 0.15)
            if self.rng.random() < snipe_prob:
                return self._sample_near_cap()

        if (
            self._is_integer
            and self._is_unbounded
            and self._vis in (HistoryVisibility.FULL, HistoryVisibility.ANONYMIZED)
            and 0.0 < self._cont_max_finite_bid <= 250.0
        ):
            return self._bid_unbounded_small_int()

        return self._bid_continuous_adaptive()

    def _bid_continuous_prior(self) -> int | float:
        n_eff = max(2, self._n_est)
        if not self._is_unbounded:
            if n_eff == 2:
                low = 0.2 * self._upper_float
                high = 0.85 * self._upper_float
            else:
                low = self._upper_float / (n_eff * max(2.0, math.log(n_eff + 1.0)))
                high = self._upper_float
            val = self._sample_pareto_interval(low, high, n_eff)
            return max(1, int(round(val))) if self._is_integer else val

        if self._is_integer and self._unb_int_gto_probs:
            return _sample_index(self.rng, self._unb_int_gto_probs) + 1

        low = max(0.5, 25.0 / n_eff)
        high = 200.0
        val = self._sample_pareto_interval(low, high, n_eff)
        return max(1, int(round(val))) if self._is_integer else val

    def _should_snipe_unbounded(self, p_cancel: float) -> bool:
        if p_cancel <= 0.0:
            return False
        if self._cont_cancel_count < 2 and p_cancel < 0.45:
            return False
        if p_cancel >= 0.55:
            snipe_prob = min(0.92, p_cancel + 0.1)
        elif p_cancel >= 0.12:
            snipe_prob = min(0.45, 1.8 * p_cancel)
        elif self._cont_cancel_count >= 3 and p_cancel >= 0.03:
            snipe_prob = min(0.20, 2.0 * p_cancel)
        else:
            return False
        return self.rng.random() < snipe_prob

    def _sample_unbounded_sniper(self) -> int | float:
        base_scale = max(self._cont_max_finite_bid, self._cont_scale, 100.0)
        low = min(1e11, max(1000.0, 10.0 * base_scale))
        high = min(1e12, max(1e6, 1e4 * low))
        if high <= low:
            high = min(1e13, low * 100.0)
        val = self._sample_pareto_interval(low, high, max(2, self._n_est))
        if self._is_integer:
            return max(1, int(round(val)))
        return val

    def _sample_near_cap(self) -> int | float:
        if self._is_integer:
            span = max(1, min(5, self._upper_int // 50))
            return self.rng.randint(max(1, self._upper_int - span), self._upper_int)
        low = self._upper_float * 0.995
        return self.rng.uniform(low, self._upper_float)

    def _bid_unbounded_small_int(self) -> int:
        k_dyn = max(30, min(250, int(round(self._cont_max_finite_bid)) + 5))
        gamma = 0.94
        n_obs = len(self._cont_opp_multisets)
        opp_c = [0.0] * k_dyn
        opp_w = 0.0
        rep_num = [0.0] * k_dyn
        rep_wins = [0.0] * k_dyn
        rep_den = 0.0
        w = 1.0
        for idx in range(n_obs - 1, -1, -1):
            ms = self._cont_opp_multisets[idx]
            u_val = self._cont_u_mins[idx]
            u_int = int(round(u_val)) if math.isfinite(u_val) else k_dyn + 1
            for fv, cnt in ms.items():
                iv = int(round(fv))
                if 1 <= iv <= k_dyn:
                    opp_c[iv - 1] += w * cnt
                    opp_w += w * cnt
            rep_den += w
            limit = min(k_dyn, u_int - 1)
            for j in range(limit):
                if ms.get(float(j + 1), 0) == 0:
                    rep_num[j] += w * (j + 1)
                    rep_wins[j] += w
            w *= gamma

        if rep_den <= 0.0:
            return int(self._bid_continuous_prior())

        m = max(1, self._n_est - 1)
        gto_p = self._unb_int_gto_probs
        gto_len = len(gto_p)
        alpha_p = 1.5 * m
        denom = opp_w + alpha_p
        p_opp = [0.0] * k_dyn
        for i in range(k_dyn):
            gp = gto_p[i] if i < gto_len else 0.0
            p_opp[i] = (opp_c[i] + alpha_p * gp) / denom

        if self._unb_int_comb and m == len(self._unb_int_comb) - 1 and k_dyn <= 220:
            w_mod = _win_probs_exact(p_opp, m, self._unb_int_comb)
        else:
            w_mod = _win_probs_poisson(p_opp, m)

        gto_dist = 0.5 * sum(
            abs(p_opp[i] - (gto_p[i] if i < gto_len else 0.0)) for i in range(k_dyn)
        )
        t_factor = self._rounds_seen / (self._rounds_seen + 8.0)
        u_est = [0.0] * k_dyn
        for i in range(k_dyn):
            u_m = (i + 1) * w_mod[i]
            u_r = rep_num[i] / rep_den
            if u_r > u_m:
                beta = t_factor * (rep_wins[i] / (rep_wins[i] + 3.5))
            else:
                beta = self._rounds_seen / (self._rounds_seen + 10.0)
            u_est[i] = (1.0 - beta) * u_m + beta * u_r

        max_u = max(u_est)
        if max_u <= 0.0:
            return int(self._bid_continuous_prior())

        gto_match = max(0.0, min(1.0, 1.0 - 2.4 * max(0.0, gto_dist - 0.16)))
        temp = max(max_u * (0.11 + 0.16 * gto_match), 0.15)
        floor = (0.08 + 0.92 * (1.0 - gto_match)) / k_dyn
        prior_s = 1.0 - (0.08 + 0.92 * (1.0 - gto_match))
        logits: list[float] = []
        max_l = -1e300
        for i in range(k_dyn):
            gp = gto_p[i] if i < gto_len else 0.0
            base = math.log(prior_s * gp + floor)
            lv = base + (u_est[i] - max_u) / temp
            logits.append(lv)
            if lv > max_l:
                max_l = lv
        probs = _normalize_weights([math.exp(max(-50.0, lv - max_l)) for lv in logits])
        return _sample_index(self.rng, probs) + 1

    def _detect_trend(self) -> tuple[float, float, float]:
        finite_recent = [u for u in self._cont_u_mins[-18:] if math.isfinite(u) and u > 0.0]
        if len(finite_recent) < 10:
            return 0.93, 0.13, 1.0
        recent_slice = sorted(finite_recent[-6:])
        older_slice = sorted(finite_recent[:-6])
        r_med = _median_sorted(recent_slice)
        o_med = _median_sorted(older_slice)
        if o_med <= 0.0:
            return 0.93, 0.13, 1.0
        ratio = r_med / o_med
        recent_max = max(finite_recent[-4:])
        if ratio < 0.62 or recent_max < o_med * 0.85:
            return 0.74, 0.075, max(0.45, ratio)
        if ratio > 1.55:
            return 0.76, 0.09, min(2.2, ratio)
        return 0.93, 0.13, 1.0

    def _bid_continuous_adaptive(self) -> int | float:
        gamma, temp_rel, trend_ratio = self._detect_trend()
        n_obs = len(self._cont_u_mins)
        weighted_finite: list[tuple[float, float]] = []
        total_w = 0.0
        w = 1.0
        for idx in range(n_obs - 1, -1, -1):
            u_val = self._cont_u_mins[idx]
            total_w += w
            if math.isfinite(u_val) and u_val > 0.0:
                weighted_finite.append((u_val, w))
            w *= gamma

        if not weighted_finite:
            if not self._is_unbounded:
                return self._sample_near_cap()
            return self._sample_unbounded_sniper()

        weighted_finite.sort(key=lambda pair: pair[0])
        u_vals = [pair[0] for pair in weighted_finite]
        prefix_w: list[float] = []
        acc_w = 0.0
        for _, wt in weighted_finite:
            acc_w += wt
            prefix_w.append(acc_w)
        finite_w_total = acc_w
        cancel_w_total = max(0.0, total_w - finite_w_total)

        atom_counts: dict[float, float] = {}
        w = 1.0
        for idx in range(len(self._cont_opp_multisets) - 1, -1, -1):
            multiset = self._cont_opp_multisets[idx]
            for val_k, cnt in multiset.items():
                if cnt >= 1:
                    atom_counts[val_k] = atom_counts.get(val_k, 0.0) + w
            w *= gamma

        u_min_lo = u_vals[0]
        u_min_hi = u_vals[-1]
        if self._is_unbounded:
            upper_bound = max(u_min_hi * 1.15, self._cont_max_finite_bid * 1.02)
            if self._is_integer:
                upper_bound = max(upper_bound, 2.0)
        else:
            upper_bound = self._upper_float

        if self._is_integer:
            lo_floor = 1.0
        else:
            lo_floor = max(math.nextafter(0.0, 1.0), u_min_lo * 0.04)

        anchors: list[float] = []
        for mult in (0.15, 0.35, 0.55, 0.72, 0.85, 0.94, 0.985):
            cand = u_min_lo * mult
            if lo_floor <= cand <= upper_bound:
                anchors.append(cand)

        if trend_ratio < 0.85:
            proj = u_min_lo * trend_ratio
            for mult in (0.6, 0.8, 0.95):
                cand = proj * mult
                if lo_floor <= cand <= upper_bound:
                    anchors.append(cand)

        quantiles = (0.04, 0.1, 0.18, 0.28, 0.38, 0.5, 0.62, 0.74, 0.84, 0.92, 0.97)
        for q_frac in quantiles:
            target_w = q_frac * finite_w_total
            pos = bisect.bisect_left(prefix_w, target_w)
            pos = min(pos, len(u_vals) - 1)
            qv = u_vals[pos]
            if self._is_integer:
                anchors.append(qv)
                if qv > 1.0:
                    anchors.append(qv - 1.0)
            else:
                anchors.append(qv * 0.995)
                anchors.append(qv * 0.95)
                anchors.append(qv * 0.88)

        active_hi = min(upper_bound, max(u_min_hi * 1.05, lo_floor * 2.0))
        log_lo = math.log(max(lo_floor, 1e-300))
        log_hi = math.log(max(active_hi, lo_floor * 1.02))
        for step in range(28):
            frac = step / 27.0
            anchors.append(math.exp(log_lo + frac * (log_hi - log_lo)))

        if not self._is_unbounded and cancel_w_total > 0.05 * total_w:
            anchors.append(upper_bound * 0.995)
            anchors.append(upper_bound)

        if self._is_integer and u_min_lo <= 40.0:
            int_hi = min(int(upper_bound), max(25, int(min(u_min_hi, 60.0))))
            for iv in range(1, int_hi + 1):
                anchors.append(float(iv))

        raw_sorted = sorted(
            {max(lo_floor, min(upper_bound, a)) for a in anchors if math.isfinite(a) and a > 0.0}
        )
        if not raw_sorted:
            return self._bid_continuous_prior()

        if self._is_integer:
            filtered = raw_sorted
        else:
            filtered = [raw_sorted[0]]
            for val in raw_sorted[1:]:
                if val >= filtered[-1] * 1.015:
                    filtered.append(val)
            if filtered[-1] < raw_sorted[-1]:
                filtered.append(raw_sorted[-1])

        prior_n = 1.5 / (1.0 + 0.45 * self._rounds_seen)
        n_eff = max(2, self._n_est)
        prior_cap = max(u_min_hi * 1.02, lo_floor * 2.0)
        bins: list[tuple[float, float]] = []
        bin_ev: list[float] = []

        if self._is_integer:
            cand_ints = sorted({max(1, min(self._upper_int, int(round(x)))) for x in filtered})
            for iv in cand_ints:
                fv = float(iv)
                pos = bisect.bisect_right(u_vals, fv)
                w_below = prefix_w[pos - 1] if pos > 0 else 0.0
                w_surv = (finite_w_total - w_below) + cancel_w_total
                col_rate = min(0.99, atom_counts.get(fv, 0.0) / max(total_w, 1e-12))
                prior_surv = max(0.0, 1.0 - fv / (prior_cap + 1.0)) ** (n_eff - 1)
                surv = (w_surv + prior_n * prior_surv) / (total_w + prior_n)
                ev = fv * surv * (1.0 - col_rate)
                if self._n_est == 2 and fv >= upper_bound and not self._is_unbounded:
                    ev = 0.0
                bins.append((fv, fv))
                bin_ev.append(ev)
        else:
            for i in range(len(filtered)):
                lo_b = filtered[i - 1] if i > 0 else lo_floor
                hi_b = filtered[i]
                mid = math.sqrt(lo_b * hi_b) if hi_b > lo_b else hi_b
                pos = bisect.bisect_right(u_vals, mid)
                w_below = prefix_w[pos - 1] if pos > 0 else 0.0
                w_surv = (finite_w_total - w_below) + cancel_w_total
                prior_surv = max(0.0, 1.0 - mid / (prior_cap * 1.001)) ** (n_eff - 1)
                surv = (w_surv + prior_n * prior_surv) / (total_w + prior_n)
                ev = mid * surv
                if self._n_est == 2 and not self._is_unbounded and hi_b >= upper_bound * 0.9999:
                    ev *= 0.2
                bins.append((lo_b, hi_b))
                bin_ev.append(ev)

        max_ev = max(bin_ev) if bin_ev else 0.0
        if max_ev <= 0.0:
            if self._n_est == 2 and u_min_lo > 0.0:
                return u_min_lo
            return self._bid_continuous_prior()

        temp = max(max_ev * temp_rel, 1e-300)
        weights = [math.exp(max(-40.0, (ev - max_ev) / temp)) for ev in bin_ev]
        probs = _normalize_weights(weights)
        chosen = _sample_index(self.rng, probs)
        lo_c, hi_c = bins[chosen]
        if self._is_integer:
            return int(round(lo_c))
        if hi_c <= lo_c:
            return lo_c
        return self.rng.uniform(lo_c, hi_c)

    def _bid_continuous_none(self) -> int | float:
        if not self._is_unbounded and self._capped_none_bins:
            n_bins = len(self._capped_none_bins)
            means: list[float] = []
            max_m = self._upper_float / max(4, 2 * self._n_est)
            for i in range(n_bins):
                pulls = self._capped_none_pulls[i]
                m_val = self._capped_none_sum[i] / pulls if pulls > 0.0 else 0.0
                means.append(m_val)
                if m_val > max_m:
                    max_m = m_val
            eta = 1.9 / max(max_m, 1e-300)
            logits: list[float] = []
            max_l = -1e300
            for i in range(n_bins):
                pulls = self._capped_none_pulls[i]
                bonus = 0.45 * max_m / math.sqrt(pulls + 1.0)
                lv = eta * (means[i] + bonus)
                logits.append(lv)
                if lv > max_l:
                    max_l = lv
            probs = _normalize_weights([math.exp(max(-40.0, lv - max_l)) for lv in logits])
            chosen = _sample_index(self.rng, probs)
            self._last_bin_idx = chosen
            lo_b, hi_b = self._capped_none_bins[chosen]
            return self.rng.uniform(lo_b, hi_b)

        n_arms = len(self._cont_bandit_offsets)
        scale = max(self._cont_scale, 1e-300)
        means = [
            self._cont_bandit_sum[i] / self._cont_bandit_pulls[i]
            if self._cont_bandit_pulls[i] > 0.0
            else 0.0
            for i in range(n_arms)
        ]
        max_est = max(means) if means else 0.0
        norm = max(max_est, scale / max(2, self._n_est), 1e-300)
        eta = 1.7 / norm
        logits = []
        max_l = -1e300
        for i in range(n_arms):
            pulls = self._cont_bandit_pulls[i]
            bonus = 0.42 * norm / math.sqrt(pulls + 1.0)
            logit = eta * (means[i] + bonus)
            logits.append(logit)
            if logit > max_l:
                max_l = logit
        probs = _normalize_weights([math.exp(max(-40.0, l_val - max_l)) for l_val in logits])
        chosen = _sample_index(self.rng, probs)
        self._last_bin_idx = chosen
        mult = self._cont_bandit_offsets[chosen]
        lo_m = mult * 0.78
        hi_m = mult * 1.25
        val = self.rng.uniform(lo_m * scale, hi_m * scale)
        if not self._is_unbounded:
            val = min(self._upper_float, val)
        if self._is_integer:
            return max(1, int(round(val)))
        return val

    def on_round_end(self, result: RoundResult) -> None:
        self._rounds_seen += 1
        new_score = float(result.cumulative_scores.get(self.player_id, self._prev_score))
        earned = max(0.0, new_score - self._prev_score)
        self._prev_score = new_score
        won = earned > 0.0
        if won:
            self._wins_seen += 1
            self._loss_streak = 0
            self._scale_downs = 0
        else:
            self._loss_streak += 1
        self._recent_wins.append(1 if won else 0)
        if len(self._recent_wins) > 25:
            self._recent_wins.pop(0)

        if not self._n_known:
            observed_n = 0
            if self._vis == HistoryVisibility.FULL and result.bids:
                observed_n = len(result.bids)
            elif self._vis == HistoryVisibility.ANONYMIZED and result.anonymous_bids:
                observed_n = len(result.anonymous_bids)
            if observed_n >= 2 and observed_n != self._n_est:
                self._n_est = max(self._n_est, observed_n) if self._rounds_seen > 1 else observed_n
                if self._use_discrete:
                    self._refresh_discrete_gto()
                elif self._is_integer and self._is_unbounded:
                    self._unb_int_gto_probs, self._unb_int_gto_val = _solve_discrete_gto(
                        self._n_est, 100, allow_exact=(self._n_est <= 9)
                    )
                    m = max(1, self._n_est - 1)
                    self._unb_int_comb = _binomial_table(m) if m <= 9 else []

        self._update_min_camp_stats(result)

        if self._use_discrete:
            self._update_discrete(result, won, earned)
        else:
            self._update_continuous(result, won, earned)

    def _is_min_atom(self, val: int | float) -> bool:
        if self._is_integer:
            return int(val) == 1
        if self._quant is not None:
            return round(float(val) / self._quant) == 1
        return float(val) <= self._min_atom * 4.0

    def _update_min_camp_stats(self, result: RoundResult) -> None:
        if self._vis not in (HistoryVisibility.FULL, HistoryVisibility.ANONYMIZED):
            return
        gamma = 0.90
        self._min_present_num *= gamma
        self._min_camp_num *= gamma
        self._min_camp_den = self._min_camp_den * gamma + 1.0

        if self._vis == HistoryVisibility.FULL and result.bids:
            self._opp_seen_weight = self._opp_seen_weight * gamma + 1.0
            for pid in list(self._opp_min_hits.keys()):
                self._opp_min_hits[pid] *= gamma
            min_count = 0
            for pid, val in result.bids.items():
                if pid == self.player_id or val is None:
                    continue
                if self._is_min_atom(val):
                    min_count += 1
                    self._opp_min_hits[pid] = self._opp_min_hits.get(pid, 0.0) + 1.0
            if min_count >= 1:
                self._min_present_num += 1.0
            if min_count == 1:
                self._min_camp_num += 1.0
            return

        opp_bids = self._extract_opponent_bids(result)
        min_count = sum(1 for v in opp_bids if self._is_min_atom(v))
        if min_count >= 1:
            self._min_present_num += 1.0
        if min_count == 1:
            self._min_camp_num += 1.0

    def _extract_opponent_bids(self, result: RoundResult) -> list[int | float]:
        if self._vis == HistoryVisibility.FULL and result.bids:
            return [
                val for pid, val in result.bids.items() if pid != self.player_id and val is not None
            ]
        if self._vis == HistoryVisibility.ANONYMIZED and result.anonymous_bids:
            opp: list[int | float] = []
            removed = False
            own_key = self._collision_val(self._last_bid)
            for val in result.anonymous_bids:
                if not removed and self._collision_val(val) == own_key:
                    removed = True
                    continue
                opp.append(val)
            return opp
        return []

    def _collision_val(self, val: int | float) -> int | float:
        if self._is_integer:
            return int(val)
        if self._quant is not None:
            return round(float(val) / self._quant)
        return float(val)

    def _update_discrete(self, result: RoundResult, won: bool, earned: float) -> None:
        k_count = self._max_grid
        if self._vis in (HistoryVisibility.FULL, HistoryVisibility.ANONYMIZED):
            opp_bids = self._extract_opponent_bids(result)
            opp_indices: list[int] = []
            counts: Counter[int] = Counter()
            for v in opp_bids:
                idx = self._to_grid_idx(v)
                if idx is not None:
                    opp_indices.append(idx)
                    counts[idx] += 1

            gamma_c = 0.95
            for i in range(k_count):
                self._opp_counts[i] *= gamma_c
            self._opp_count_weight *= gamma_c
            for idx, cnt in counts.items():
                self._opp_counts[idx - 1] += cnt
                self._opp_count_weight += cnt

            u_min = k_count + 1
            for idx, cnt in counts.items():
                if cnt == 1 and idx < u_min:
                    u_min = idx

            gamma_r = 0.93
            self._replay_den = gamma_r * self._replay_den + 1.0
            round_pay = [0.0] * k_count
            for i in range(k_count):
                k_val = i + 1
                is_win = k_val < u_min and counts.get(k_val, 0) == 0
                r_k = float(k_val) if is_win else 0.0
                round_pay[i] = r_k
                self._replay_num[i] = gamma_r * self._replay_num[i] + r_k
                self._replay_wins[i] = gamma_r * self._replay_wins[i] + (1.0 if is_win else 0.0)

            if self._n_est == 2 and len(opp_indices) == 1:
                opp_k = opp_indices[0]
                for i in range(k_count):
                    k_val = i + 1
                    opp_r = float(opp_k) if k_val > opp_k else 0.0
                    self._opp_deny_num[i] = gamma_r * self._opp_deny_num[i] + opp_r

            self._last_round_payoff = round_pay

            m = max(1, self._n_est - 1)
            alpha_prior = 1.5 * m
            denom_p = self._opp_count_weight + alpha_prior
            p_opp = [
                (self._opp_counts[i] + alpha_prior * self._gto_probs[i]) / denom_p
                for i in range(k_count)
            ]
            self._gto_dist = 0.5 * sum(abs(p_opp[i] - self._gto_probs[i]) for i in range(k_count))

            if self._comb and m == len(self._comb) - 1:
                w_model = _win_probs_exact(p_opp, m, self._comb)
            else:
                w_model = _win_probs_poisson(p_opp, m)

            t_hi = self._rounds_seen / (self._rounds_seen + 8.0)
            t_lo = self._rounds_seen / (self._rounds_seen + 10.0)
            u_est = [0.0] * k_count
            max_own_replay = 0.0
            for i in range(k_count):
                u_rep = self._replay_num[i] / self._replay_den
                if u_rep > max_own_replay:
                    max_own_replay = u_rep
            for i in range(k_count):
                u_mod = (i + 1) * w_model[i]
                u_rep = self._replay_num[i] / self._replay_den
                if u_rep > u_mod:
                    beta = t_hi * (self._replay_wins[i] / (self._replay_wins[i] + 3.5))
                else:
                    beta = t_lo
                u_val = (1.0 - beta) * u_mod + beta * u_rep
                if self._n_est == 2:
                    deny_w = 0.85 if max_own_replay < 0.25 else 0.10
                    u_val -= deny_w * (self._opp_deny_num[i] / self._replay_den)
                u_est[i] = u_val

            cur_policy = self._discrete_policy(self._rounds_seen)
            avg_u = sum(cur_policy[i] * u_est[i] for i in range(k_count))
            max_u = max(u_est)
            min_u = min(u_est)
            u_spread = max_u - min_u
            gto_match = max(0.0, min(1.0, 1.0 - 2.4 * max(0.0, self._gto_dist - 0.16)))

            if self._n_est == 2 and max_own_replay < 0.25:
                scale = max(u_spread * 0.5, 0.35)
                eta = 1.2 / scale
                gamma_h = 0.90
                lw_cap = 12.0
            else:
                scale = max(self._gto_value * (0.4 + 0.6 * gto_match), u_spread * 0.45, 0.85)
                eta = (0.16 + 0.26 * (1.0 - gto_match)) / scale
                gamma_h = 0.91 + 0.04 * gto_match
                lw_cap = 4.6

            for i in range(k_count):
                lw = gamma_h * self._hedge_logw[i] + eta * (u_est[i] - avg_u)
                if lw > lw_cap:
                    lw = lw_cap
                elif lw < -lw_cap:
                    lw = -lw_cap
                self._hedge_logw[i] = lw
            return

        if self._vis == HistoryVisibility.WINNER_ONLY:
            own_idx = self._to_grid_idx(self._last_bid)
            win_idx = (
                self._to_grid_idx(result.winning_bid) if result.winning_bid is not None else None
            )
            gamma_w = 0.95
            for i in range(k_count):
                self._wo_surv_num[i] *= gamma_w
                self._wo_surv_den[i] *= gamma_w
                self._wo_col_num[i] *= gamma_w
                self._wo_col_den[i] *= gamma_w

            if won and own_idx is not None:
                for i in range(own_idx):
                    self._wo_surv_num[i] += 1.0
                    self._wo_surv_den[i] += 1.0
                self._wo_col_den[own_idx - 1] += 1.0
            elif win_idx is not None:
                for i in range(k_count):
                    self._wo_surv_den[i] += 1.0
                    if i + 1 < win_idx:
                        self._wo_surv_num[i] += 1.0
                self._wo_col_num[win_idx - 1] += 0.7
                self._wo_col_den[win_idx - 1] += 0.7
                if own_idx is not None and win_idx > own_idx:
                    self._wo_col_num[own_idx - 1] += 1.0
                    self._wo_col_den[own_idx - 1] += 1.0
            elif own_idx is not None:
                self._wo_col_num[own_idx - 1] += 1.0
                self._wo_col_den[own_idx - 1] += 1.0

            prior_s = 2.0
            prior_c = 2.0
            u_est = [0.0] * k_count
            for i in range(k_count):
                k_val = i + 1
                gto_w = min(1.0, self._gto_value / k_val)
                surv = (self._wo_surv_num[i] + prior_s * gto_w) / (self._wo_surv_den[i] + prior_s)
                col = self._wo_col_num[i] / (self._wo_col_den[i] + prior_c)
                u_est[i] = k_val * surv * (1.0 - col)

            if own_idx is not None:
                arm_i = own_idx - 1
                own_pay = float(own_idx) if won else 0.0
                self._arm_est[arm_i] = 0.75 * self._arm_est[arm_i] + 0.25 * own_pay
                u_est[arm_i] = 0.7 * u_est[arm_i] + 0.3 * self._arm_est[arm_i]

            cur_policy = self._discrete_policy(self._rounds_seen)
            avg_u = sum(cur_policy[i] * u_est[i] for i in range(k_count))
            scale = max(self._gto_value, max(u_est) * 0.35, 1.0)
            eta = 0.42 / scale
            gamma_h = 0.94
            for i in range(k_count):
                lw = gamma_h * self._hedge_logw[i] + eta * (u_est[i] - avg_u)
                self._hedge_logw[i] = max(-12.0, min(12.0, lw))
            return

        b_idx = self._last_bin_idx
        if 0 <= b_idx < len(self._none_bins):
            reward = earned / self._quant if self._quant is not None else earned
            decay = 0.95
            for j in range(len(self._none_bins)):
                self._none_bin_scores[j] *= decay
                self._none_bin_pulls[j] *= decay
            self._none_bin_scores[b_idx] += reward
            self._none_bin_pulls[b_idx] += 1.0

    def _update_continuous(self, result: RoundResult, won: bool, earned: float) -> None:
        if self._vis in (HistoryVisibility.FULL, HistoryVisibility.ANONYMIZED):
            opp_bids = self._extract_opponent_bids(result)
            counts: Counter[float] = Counter()
            for v in opp_bids:
                fv = float(v)
                if math.isfinite(fv) and fv > 0.0:
                    counts[fv] += 1
                    if fv > self._cont_max_finite_bid:
                        self._cont_max_finite_bid = fv
            u_min = math.inf
            for fv, cnt in counts.items():
                if cnt == 1 and fv < u_min:
                    u_min = fv
            self._record_continuous_obs(u_min, counts)
            return

        if self._vis == HistoryVisibility.WINNER_ONLY:
            win_b = float(result.winning_bid) if result.winning_bid is not None else None
            if win_b is not None and math.isfinite(win_b) and win_b > 0.0:
                if win_b > self._cont_max_finite_bid:
                    self._cont_max_finite_bid = win_b
            counts_wo: Counter[float] = Counter()
            if won:
                own_f = float(self._last_bid)
                recent_wr = (
                    sum(self._recent_wins[-4:]) / len(self._recent_wins[-4:])
                    if len(self._recent_wins) >= 3
                    else 0.0
                )
                mult = 3.2 if (self._is_unbounded and recent_wr >= 0.75) else 1.4
                est_u = own_f * mult if self._is_unbounded else min(self._upper_float, own_f * mult)
                if est_u > self._cont_max_finite_bid:
                    self._cont_max_finite_bid = est_u
                self._record_continuous_obs(est_u, counts_wo)
            elif win_b is not None:
                counts_wo[win_b] = 1
                self._record_continuous_obs(win_b, counts_wo)
            else:
                self._record_continuous_obs(math.inf, counts_wo)
            return

        if not self._is_unbounded and self._capped_none_bins:
            arm = self._last_bin_idx
            if 0 <= arm < len(self._capped_none_bins):
                decay = 0.94
                for j in range(len(self._capped_none_bins)):
                    self._capped_none_sum[j] *= decay
                    self._capped_none_pulls[j] *= decay
                self._capped_none_sum[arm] += earned
                self._capped_none_pulls[arm] += 1.0
            return

        arm = self._last_bin_idx
        if 0 <= arm < len(self._cont_bandit_sum):
            decay = 0.94
            for j in range(len(self._cont_bandit_sum)):
                self._cont_bandit_pulls[j] *= decay
                self._cont_bandit_sum[j] *= decay
            self._cont_bandit_pulls[arm] += 1.0
            self._cont_bandit_sum[arm] += earned

        own_f = float(self._last_bid)
        if won:
            self._cont_scale = max(
                1e-300,
                math.exp(
                    0.70 * math.log(max(self._cont_scale, 1e-300))
                    + 0.30 * math.log(max(own_f, 1e-300))
                ),
            )
            if len(self._recent_wins) >= 4 and sum(self._recent_wins[-4:]) >= 3:
                self._cont_scale = min(1e140, self._cont_scale * 4.5)
                if not self._is_unbounded:
                    self._cont_scale = min(self._cont_scale, self._upper_float)
                self._cont_bandit_sum = [0.0] * len(self._cont_bandit_sum)
                self._cont_bandit_pulls = [0.0] * len(self._cont_bandit_pulls)
        elif self._loss_streak >= (3 if self._wins_seen == 0 else max(4, min(7, self._n_est + 1))):
            self._scale_downs += 1
            step_down = 0.04 if self._scale_downs >= 2 else 0.14
            self._cont_scale *= step_down
            if self._is_integer:
                self._cont_scale = max(1.0, self._cont_scale)
            else:
                self._cont_scale = max(1e-20, self._cont_scale)
            self._loss_streak = 0
            self._cont_bandit_sum = [0.0] * len(self._cont_bandit_sum)
            self._cont_bandit_pulls = [0.0] * len(self._cont_bandit_pulls)

    def _record_continuous_obs(self, u_min: float, opp_counts: Counter[float]) -> None:
        self._cont_u_mins.append(u_min)
        self._cont_opp_multisets.append(opp_counts)
        if len(self._cont_u_mins) > 75:
            self._cont_u_mins.pop(0)
            self._cont_opp_multisets.pop(0)

        gamma = 0.94
        self._cont_cancel_num *= gamma
        self._cont_cancel_den = self._cont_cancel_den * gamma + 1.0
        if not math.isfinite(u_min):
            self._cont_cancel_num += 1.0
            self._cont_cancel_count += 1
        elif u_min > 0.0:
            self._cont_scale = math.exp(
                0.85 * math.log(max(self._cont_scale, 1e-300)) + 0.15 * math.log(max(u_min, 1e-300))
            )
