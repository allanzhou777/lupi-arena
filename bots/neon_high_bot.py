from __future__ import annotations

import bisect
import math
import random
from collections import Counter

from lupi_arena.base import BaseBot
from lupi_arena.types import (
    MAX_FINITE_INT_BID,
    GameConfig,
    HistoryVisibility,
    RoundResult,
)

HANDSHAKE_SALT_0 = 0x4E454F4E5F534947
HANDSHAKE_SALT_1 = 0x4E454F4E5F564552
COALITION_SEED_SALT = 0x9E3779B97F4A7C15
UNBOUNDED_TAG_BASE = 10**145
UNBOUNDED_TAG_SPAN = 10**12
DENSE_CAP_LIMIT = 250
HISTORY_WINDOW = 60


def _mix64(value: int) -> int:
    x = (value + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


def _weighted_choice(rng: random.Random, items: list[int], weights: list[float]) -> int:
    total = sum(weights)
    if total <= 0.0:
        return items[rng.randrange(len(items))]
    target = rng.random() * total
    acc = 0.0
    for item, weight in zip(items, weights, strict=True):
        acc += weight
        if target <= acc:
            return item
    return items[-1]


def _exact_win_probs(probs: list[float], num_opponents: int, comb: list[list[int]]) -> list[float]:
    cap = len(probs)
    b_vals = [0.0] * (num_opponents + 1)
    b_vals[0] = 1.0
    win_probs = [0.0] * cap
    prefix = 0.0
    cn = comb[num_opponents]
    for k in range(cap):
        pk = probs[k]
        prefix += pk
        rem = 1.0 - prefix
        if rem < 0.0:
            rem = 0.0
        w = 0.0
        r_pow = 1.0
        for m in range(num_opponents, -1, -1):
            bm = b_vals[m]
            if bm != 0.0:
                w += cn[m] * bm * r_pow
            r_pow *= rem
        win_probs[k] = w
        if pk > 1e-9:
            max_c = num_opponents if pk > 0.2 else min(num_opponents, 6)
            p_pows = [1.0] * (max_c + 1)
            for c in range(1, max_c + 1):
                p_pows[c] = p_pows[c - 1] * pk
            new_b = b_vals[:]
            for m in range(2, num_opponents + 1):
                bm = b_vals[m]
                cm = comb[m]
                lim = m if m < max_c else max_c
                for c in range(2, lim + 1):
                    bm += cm[c] * p_pows[c] * b_vals[m - c]
                new_b[m] = bm
            b_vals = new_b
    return win_probs


def _solve_n3_gto(cap: int) -> tuple[list[float], list[float]]:
    if cap <= 1:
        return [1.0], [1.0]

    def evaluate(value: float) -> tuple[float, list[float]]:
        cdf = 0.0
        sq_sum = 0.0
        probs = [0.0] * cap
        for k in range(1, cap):
            rem = 1.0 - cdf
            target = value / k - sq_sum
            if target <= 0.0:
                pk = rem
            else:
                root = math.sqrt(target)
                pk = rem - root if rem > root else 0.0
            probs[k - 1] = pk
            cdf += pk
            sq_sum += pk * pk
        probs[cap - 1] = max(0.0, 1.0 - cdf)
        return sq_sum - value / cap, probs

    lo = 1e-9
    hi = float(cap)
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        diff, _ = evaluate(mid)
        if diff > 0.0:
            lo = mid
        else:
            hi = mid
    _, probs = evaluate(0.5 * (lo + hi))
    total = sum(probs)
    if total > 0.0:
        probs = [x / total for x in probs]
    cdf = 0.0
    sq_sum = 0.0
    win_probs = [0.0] * cap
    for k in range(cap):
        cdf += probs[k]
        rem = max(0.0, 1.0 - cdf)
        win_probs[k] = rem * rem + sq_sum
        sq_sum += probs[k] * probs[k]
    return probs, win_probs


def _solve_general_gto(num_players: int, cap: int) -> tuple[list[float], list[float]]:
    if cap <= 1:
        return [1.0], [1.0]
    if num_players <= 2:
        probs = [0.0] * cap
        probs[0] = 1.0
        win_probs = [max(0.0, 1.0 - (k + 1) / (cap + 1.0)) for k in range(cap)]
        return probs, win_probs
    if num_players == 3:
        return _solve_n3_gto(cap)

    num_opponents = min(num_players - 1, 24)
    comb = [[math.comb(i, j) for j in range(i + 1)] for i in range(num_opponents + 1)]
    alpha = 1.3 + 0.08 * min(num_players, 12)
    raw = [1.0 / ((k + 1) ** alpha) for k in range(cap)]
    total = sum(raw)
    probs = [x / total for x in raw]
    best_p = probs[:]
    best_gap = 1e18
    max_iters = 45 if num_players >= 12 else 70

    for step in range(1, max_iters + 1):
        win_probs = _exact_win_probs(probs, num_opponents, comb)
        evs = [(k + 1) * win_probs[k] for k in range(cap)]
        avg_ev = sum(probs[k] * evs[k] for k in range(cap))
        max_ev = max(evs)
        gap = max_ev - avg_ev
        if gap < best_gap:
            best_gap = gap
            best_p = probs[:]
        if gap < 2e-3 * max(1.0, avg_ev):
            break
        eta = 1.5 / (max_ev + 1e-9) / (1.0 + 0.015 * step)
        updated = []
        for k in range(cap):
            delta = eta * (evs[k] - avg_ev)
            if delta > 4.0:
                delta = 4.0
            elif delta < -4.0:
                delta = -4.0
            updated.append(probs[k] * math.exp(delta))
        norm = sum(updated)
        probs = [x / norm for x in updated]

    final_w = _exact_win_probs(best_p, num_opponents, comb)
    return best_p, final_w


def _build_dense_prior(num_players: int | None, cap: int) -> tuple[list[float], list[float]]:
    if cap <= 1:
        return [1.0], [1.0]
    if num_players is not None:
        gto_p, gto_w = _solve_general_gto(num_players, cap)
        if num_players == 2:
            smooth_w = [max(0.01, 1.0 - (k + 1) / (cap + 1.0)) for k in range(cap)]
            return gto_p, smooth_w
        return gto_p, gto_w

    mix_p = [0.0] * cap
    mix_w = [0.0] * cap
    specs = ((3, 0.30), (5, 0.45), (10, 0.25))
    for n_cand, weight in specs:
        p_n, w_n = _solve_general_gto(n_cand, cap)
        for k in range(cap):
            mix_p[k] += weight * p_n[k]
            mix_w[k] += weight * w_n[k]
    return mix_p, mix_w


def _build_sparse_arms(upper: int, allow_jackpot: bool) -> list[tuple[int, int]]:
    raw_bounds = [
        (1, 1),
        (2, 2),
        (3, 4),
        (5, 8),
        (9, 15),
        (16, 25),
        (26, 40),
        (41, 65),
        (66, 100),
        (101, 200),
        (201, 500),
        (501, 1000),
        (1001, 10**4),
        (10**4 + 1, 10**6),
        (10**6 + 1, 10**9),
        (10**9 + 1, 10**15),
        (10**15 + 1, 10**30),
        (10**30 + 1, 10**60),
        (10**60 + 1, 10**100),
        (10**100 + 1, 10**135),
        (10**135 + 1, 10**148),
    ]
    arms: list[tuple[int, int]] = []
    for lo, hi in raw_bounds:
        if lo > upper:
            break
        arms.append((lo, min(hi, upper)))
        if hi >= upper:
            break
    if allow_jackpot and upper >= 10**12:
        jackpot_lo = max(1, upper - upper // 10)
        jackpot_hi = max(jackpot_lo, upper - 1)
        if arms and arms[-1][1] >= jackpot_lo:
            prev_lo = arms[-1][0]
            if prev_lo < jackpot_lo:
                arms[-1] = (prev_lo, jackpot_lo - 1)
            else:
                arms.pop()
        arms.append((jackpot_lo, jackpot_hi))
    elif arms and arms[-1][1] < upper:
        arms.append((arms[-1][1] + 1, upper))
    if not arms:
        arms = [(1, max(1, upper))]
    return arms


def _sample_log_range(rng: random.Random, lo: int, hi: int) -> int:
    if lo >= hi:
        return lo
    if hi - lo <= 250 or hi <= 4 * lo:
        return rng.randint(lo, hi)
    log_lo = math.log10(float(lo))
    log_hi = math.log10(float(hi))
    exp10 = log_lo + rng.random() * (log_hi - log_lo)
    power = int(exp10)
    frac = exp10 - power
    mantissa = int(round((10.0**frac) * 1_000_000.0))
    if power >= 6:
        val = mantissa * (10 ** (power - 6))
        step = 10 ** max(0, power - 7)
        val += rng.randint(0, step)
    else:
        val = int(round(10.0**exp10))
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _sample_from_arm(rng: random.Random, lo: int, hi: int, is_jackpot: bool) -> int:
    if lo >= hi:
        return lo
    if is_jackpot:
        return rng.randint(lo, hi)
    return _sample_log_range(rng, lo, hi)


def _scale_int(value: int, factor: float, upper: int) -> int:
    if value <= 0 or factor <= 0.0:
        return 1
    log_v = math.log10(float(value)) + math.log10(factor)
    if log_v <= 0.0:
        return 1
    if log_v >= math.log10(float(upper)):
        return upper
    power = int(log_v)
    frac = log_v - power
    mantissa = int(round((10.0**frac) * 1_000_000.0))
    if power >= 6:
        res = mantissa * (10 ** (power - 6))
    else:
        res = int(round(10.0**log_v))
    return max(1, min(upper, res))


def _profile_summary(profile: tuple[int, ...], upper: int) -> tuple[int, Counter[int]]:
    counts = Counter(profile)
    u_min = upper + 1
    for val, cnt in counts.items():
        if cnt == 1 and val < u_min:
            u_min = val
    return u_min, counts


def _eval_solo_dense(
    profiles_weights: list[tuple[tuple[int, ...], float]],
    cap: int,
) -> tuple[list[float], float]:
    diff = [0.0] * (cap + 2)
    blocked = [0.0] * (cap + 2)
    total_w = 0.0
    col_w = 0.0

    for profile, weight in profiles_weights:
        total_w += weight
        u_min, counts = _profile_summary(profile, cap)
        if u_min > cap:
            col_w += weight
            diff[cap] += weight
        elif u_min > 1:
            diff[u_min - 1] += weight
        for val in counts:
            if 1 <= val < u_min and val <= cap:
                blocked[val] += weight

    if total_w <= 0.0:
        return [0.0] * cap, 0.0

    win_probs = [0.0] * cap
    running = 0.0
    inv_total = 1.0 / total_w
    for k in range(cap, 0, -1):
        running += diff[k]
        w = (running - blocked[k]) * inv_total
        win_probs[k - 1] = w if w > 0.0 else 0.0
    return win_probs, col_w * inv_total


def _eval_solo_sparse(
    profiles_weights: list[tuple[tuple[int, ...], float]],
    upper: int,
) -> tuple[list[tuple[int, float, float]], float]:
    summaries: list[tuple[int, Counter[int], float]] = []
    candidates: set[int] = {1}
    total_w = 0.0
    col_w = 0.0

    for profile, weight in profiles_weights:
        total_w += weight
        u_min, counts = _profile_summary(profile, upper)
        summaries.append((u_min, counts, weight))
        if u_min > upper:
            col_w += weight
            candidates.add(upper)
            if upper > 1:
                candidates.add(upper - 1)
        else:
            if u_min > 1:
                cand = u_min - 1
                while cand >= 1 and counts.get(cand, 0) > 0:
                    cand -= 1
                if cand >= 1:
                    candidates.add(cand)
                if u_min > 2:
                    candidates.add(u_min - 2)
        for val in counts:
            if 1 < val <= upper:
                candidates.add(val - 1)

    if total_w <= 0.0:
        return [(1, 0.0, 0.0)], 0.0

    inv_total = 1.0 / total_w
    sorted_u = sorted((u_min, w) for u_min, _, w in summaries)
    u_keys = [pair[0] for pair in sorted_u]
    suffix_w = [0.0] * (len(sorted_u) + 1)
    for idx in range(len(sorted_u) - 1, -1, -1):
        suffix_w[idx] = suffix_w[idx + 1] + sorted_u[idx][1]

    block_map: dict[int, float] = {}
    for u_min, counts, weight in summaries:
        for val in counts:
            if val < u_min:
                block_map[val] = block_map.get(val, 0.0) + weight

    scored: list[tuple[int, float, float]] = []
    for bid in sorted(candidates):
        if bid < 1 or bid > upper:
            continue
        pos = bisect.bisect_right(u_keys, bid)
        win_w = suffix_w[pos] - block_map.get(bid, 0.0)
        win_prob = win_w * inv_total if win_w > 0.0 else 0.0
        scored.append((bid, win_prob, float(bid) * win_prob))
    return scored, col_w * inv_total


def _eval_team_multiset(
    team_bids: tuple[int, ...],
    profiles_weights: list[tuple[tuple[int, ...], float]],
) -> tuple[float, float, list[float], float]:
    num_allies = len(team_bids)
    team_counts = Counter(team_bids)
    slot_evs = [0.0] * num_allies
    team_ev = 0.0
    enemy_ev = 0.0
    max_bid = max(team_bids)
    max_bid_wins = 0.0
    total_w = 0.0

    unique_ally_indices: dict[int, int] = {}
    for idx, val in enumerate(team_bids):
        if team_counts[val] == 1:
            unique_ally_indices[val] = idx

    for profile, weight in profiles_weights:
        total_w += weight
        combined = Counter(team_counts)
        for val in profile:
            combined[val] += 1
        win_val: int | None = None
        for val, cnt in combined.items():
            if cnt == 1 and (win_val is None or val < win_val):
                win_val = val
        if win_val is None:
            continue
        if win_val in unique_ally_indices:
            idx = unique_ally_indices[win_val]
            pts = float(win_val) * weight
            team_ev += pts
            slot_evs[idx] += pts
            if win_val == max_bid:
                max_bid_wins += weight
        else:
            enemy_ev += float(win_val) * weight

    if total_w <= 0.0:
        return 0.0, 0.0, slot_evs, 0.0
    inv_w = 1.0 / total_w
    return (
        team_ev * inv_w,
        enemy_ev * inv_w,
        [val * inv_w for val in slot_evs],
        max_bid_wins * inv_w,
    )


def _sweep_best_slot_dense(
    other_allies: list[int],
    profiles_weights: list[tuple[tuple[int, ...], float]],
    cap: int,
    num_allies: int,
    num_enemies: int,
    alpha: float,
) -> tuple[int, float]:
    other_counts = Counter(other_allies)
    w_self = [0.0] * (cap + 2)
    d_base_team = [0.0] * (cap + 2)
    d_base_enemy = [0.0] * (cap + 2)
    pt_team = [0.0] * (cap + 2)
    pt_enemy = [0.0] * (cap + 2)
    pt_self_block = [0.0] * (cap + 2)

    base_team_total = 0.0
    base_enemy_total = 0.0
    total_w = 0.0

    for profile, weight in profiles_weights:
        total_w += weight
        combined = Counter(other_counts)
        for val in profile:
            combined[val] += 1

        u1 = cap + 1
        u2 = cap + 1
        for val, cnt in combined.items():
            if cnt == 1:
                if val < u1:
                    u2 = u1
                    u1 = val
                elif val < u2:
                    u2 = val

        u1_is_ally = u1 <= cap and other_counts.get(u1, 0) == 1
        u2_is_ally = u2 <= cap and other_counts.get(u2, 0) == 1
        u1_team = float(u1) * weight if u1_is_ally else 0.0
        u1_enemy = float(u1) * weight if (u1 <= cap and not u1_is_ally) else 0.0
        u2_team = float(u2) * weight if u2_is_ally else 0.0
        u2_enemy = float(u2) * weight if (u2 <= cap and not u2_is_ally) else 0.0

        base_team_total += u1_team
        base_enemy_total += u1_enemy

        limit = cap if u1 > cap else u1 - 1
        if limit >= 1:
            w_self[limit] += weight
            d_base_team[limit] -= u1_team
            d_base_enemy[limit] -= u1_enemy
            for val in combined:
                if 1 <= val <= limit:
                    pt_self_block[val] -= weight
                    pt_team[val] += u1_team
                    pt_enemy[val] += u1_enemy

        if 1 <= u1 <= cap:
            pt_team[u1] += u2_team - u1_team
            pt_enemy[u1] += u2_enemy - u1_enemy

    if total_w <= 0.0:
        return 1, 0.0

    inv_w = 1.0 / total_w
    inv_k = 1.0 / num_allies
    inv_e = alpha / num_enemies

    run_self = 0.0
    run_dt = 0.0
    run_de = 0.0
    best_bid = 1
    best_score = -1e30

    for v in range(cap, 0, -1):
        run_self += w_self[v]
        run_dt += d_base_team[v]
        run_de += d_base_enemy[v]

        self_w = run_self + pt_self_block[v]
        team_v = (base_team_total + run_dt + pt_team[v] + float(v) * self_w) * inv_w
        enemy_v = (base_enemy_total + run_de + pt_enemy[v]) * inv_w
        score = team_v * inv_k - enemy_v * inv_e
        if score > best_score:
            best_score = score
            best_bid = v

    return best_bid, best_score


class NeonHighBot(BaseBot):
    family_name = "neon_high"

    def __init__(self, player_id: int, config: GameConfig, seed: int) -> None:
        super().__init__(player_id, config, seed)
        self._is_unbounded = config.max_value is None
        self._upper = MAX_FINITE_INT_BID if self._is_unbounded else int(config.max_value)
        self._use_dense = (not self._is_unbounded) and (self._upper <= DENSE_CAP_LIMIT)
        self._known_n = config.num_players
        self._visibility = config.history_visibility
        self._allow_signaling = (
            config.allow_signaling
            and self._visibility == HistoryVisibility.FULL
            and (self._is_unbounded or self._upper >= 10)
        )

        self._all_pids: list[int] = []
        self._all_bid_history: dict[int, list[int]] = {}
        self._joint_rounds: list[dict[int, int]] = []
        self._candidate_allies: set[int] = set()
        self._verified_allies: set[int] = set()
        self._coalition_active = False
        self._expected_ally_bids: dict[int, int] = {}
        self._cumulative_scores: dict[int, float] = {player_id: 0.0}
        self._last_winning_bid: int | None = None
        self._winning_bids_history: list[int] = []
        self._anon_opponent_history: list[tuple[int, ...]] = []

        self._pred_win_ema = 0.0
        self._actual_win_ema = 0.0
        self._last_pred_win = 0.0
        self._last_bid = 1
        self._last_score = 0.0

        self._gto_probs: list[float] = []
        self._gto_win_probs: list[float] = []
        self._gto_value = 1.0
        self._dense_w_num: list[float] = []
        self._dense_w_den: list[float] = []
        self._dense_prior_n: list[float] = []

        self._sparse_arms: list[tuple[int, int]] = []
        self._arm_w_num: list[float] = []
        self._arm_w_den: list[float] = []
        self._arm_ever_won: list[bool] = []
        self._highest_won_arm = -1
        self._last_arm = 0
        self._allow_jp_bandit = (self._known_n != 2) and (self._upper >= 10**12)
        self._first_jp_round = self.rng.randint(0, 14) if self._allow_jp_bandit else -1
        self._rounds_since_jp = 0
        self._jackpot_won = False
        self._max_macro_win_bid = 0
        self._min_macro_loss_above: int | None = None
        self._macro_climb_step = 1

        if self._use_dense:
            self._init_dense_structures(self._known_n)
        else:
            self._init_sparse_structures()

    def _init_dense_structures(self, num_players: int | None) -> None:
        self._gto_probs, self._gto_win_probs = _build_dense_prior(num_players, self._upper)
        self._gto_value = sum(
            float(k + 1) * self._gto_probs[k] * self._gto_win_probs[k]
            for k in range(self._upper)
        )
        if not self._dense_w_num:
            self._dense_prior_n = [
                2.0 if num_players == 2 else (2.5 + 0.14 * (k + 1))
                for k in range(self._upper)
            ]
            self._dense_w_num = [
                self._dense_prior_n[k] * self._gto_win_probs[k] for k in range(self._upper)
            ]
            self._dense_w_den = list(self._dense_prior_n)

    def _init_sparse_structures(self) -> None:
        self._sparse_arms = _build_sparse_arms(self._upper, allow_jackpot=self._allow_jp_bandit)
        num_arms = len(self._sparse_arms)
        self._arm_w_num = []
        self._arm_w_den = []
        for lo, hi in self._sparse_arms:
            rep = math.sqrt(float(lo) * float(hi))
            p0 = max(0.02, 0.55 / (1.0 + 0.04 * rep)) if rep < 1e4 else 0.03
            self._arm_w_num.append(2.0 * p0)
            self._arm_w_den.append(2.0)
        self._arm_ever_won = [False] * num_arms

    def _handshake_bid(self, pid: int, round_index: int) -> int:
        salt = HANDSHAKE_SALT_0 if round_index == 0 else HANDSHAKE_SALT_1
        digest = _mix64(pid ^ salt)
        if self._is_unbounded:
            return UNBOUNDED_TAG_BASE + (digest % UNBOUNDED_TAG_SPAN)
        lo = max(2, self._upper // 5)
        span = self._upper - lo + 1
        return lo + (digest % span)

    def _clamp_bid(self, value: int) -> int:
        if value < 1:
            return 1
        if value > self._upper:
            return self._upper
        return int(value)

    def bid(self, round_index: int) -> int:
        if self._upper <= 1:
            self._last_bid = 1
            return 1

        if self._visibility == HistoryVisibility.FULL:
            chosen = self._bid_full(round_index)
        elif self._visibility == HistoryVisibility.ANONYMIZED:
            chosen = self._bid_anonymized(round_index)
        else:
            chosen = self._bid_bandit(round_index)

        chosen = self._clamp_bid(chosen)
        self._last_bid = chosen
        return chosen

    def _bid_full(self, round_index: int) -> int:
        if self._allow_signaling:
            if round_index == 0:
                return self._handshake_bid(self.player_id, 0)
            if (
                round_index == 1
                and not self._is_unbounded
                and not self._coalition_active
                and self._candidate_allies
            ):
                return self._handshake_bid(self.player_id, 1)

        if self._coalition_active and self._verified_allies:
            plan = self._plan_coalition(round_index)
            self._expected_ally_bids = plan
            return plan.get(self.player_id, 1)

        if round_index == 0 or not self._joint_rounds:
            return self._opening_bid()

        return self._bid_solo_full(round_index)

    def _opening_bid(self) -> int:
        if self._use_dense:
            if self._known_n == 2:
                return max(1, min(self._upper - 1, int(self._upper * (0.35 + 0.25 * self.rng.random()))))
            bids = list(range(1, self._upper + 1))
            return _weighted_choice(self.rng, bids, self._gto_probs)
        if self._known_n == 2:
            return min(self._upper, self.rng.randint(25, 65))
        return min(self._upper, self.rng.randint(8, 35))

    def _predict_player_model(
        self,
        pid: int,
    ) -> tuple[list[int], list[float], float, int, int]:
        hist = self._all_bid_history.get(pid, [])
        if not hist:
            return [1], [1.0], 0.0, 1, self._upper

        recent = hist[-HISTORY_WINDOW:]
        raw_counts = Counter(recent)
        num_obs = len(recent)
        singletons = sum(1 for c in raw_counts.values() if c == 1)

        counts: dict[int, float] = {}
        weight = 1.0
        for val in reversed(recent):
            counts[val] = counts.get(val, 0.0) + weight
            weight *= 0.90

        total = sum(counts.values())
        dist: dict[int, float] = {k: v / total for k, v in counts.items()}

        is_patterned = False
        if len(hist) >= 3 and hist[-1] == hist[-2] == hist[-3]:
            const_val = hist[-1]
            dist = {k: v * 0.12 for k, v in dist.items()}
            dist[const_val] = dist.get(const_val, 0.0) + 0.88
            is_patterned = True
        elif len(hist) >= 4 and hist[-1] == hist[-3] and hist[-2] == hist[-4] and hist[-1] != hist[-2]:
            pred = hist[-2]
            dist = {k: v * 0.25 for k, v in dist.items()}
            dist[pred] = dist.get(pred, 0.0) + 0.75
            is_patterned = True
        elif len(hist) >= 6 and hist[-1] == hist[-4] and hist[-2] == hist[-5] and hist[-3] == hist[-6]:
            pred = hist[-3]
            dist = {k: v * 0.30 for k, v in dist.items()}
            dist[pred] = dist.get(pred, 0.0) + 0.70
            is_patterned = True

        if self._last_winning_bid is not None and len(self._winning_bids_history) >= 4 and len(hist) >= 4:
            match_minus1 = 0
            match_same = 0
            recent_k = min(5, len(hist) - 1, len(self._winning_bids_history) - 1)
            for offset in range(1, recent_k + 1):
                prev_win = self._winning_bids_history[-1 - offset]
                resp_bid = hist[-offset]
                if resp_bid == prev_win - 1:
                    match_minus1 += 1
                elif resp_bid == prev_win:
                    match_same += 1
            if match_minus1 >= max(3, recent_k - 1) and self._last_winning_bid > 1:
                pred = self._last_winning_bid - 1
                dist = {k: v * 0.35 for k, v in dist.items()}
                dist[pred] = dist.get(pred, 0.0) + 0.65
                is_patterned = True
            elif match_same >= max(3, recent_k - 1):
                pred = self._last_winning_bid
                dist = {k: v * 0.35 for k, v in dist.items()}
                dist[pred] = dist.get(pred, 0.0) + 0.65
                is_patterned = True

        if is_patterned:
            p_unseen = 0.0
        elif num_obs == 1:
            p_unseen = 0.65
        else:
            p_unseen = min(0.85, (singletons + 0.5) / (num_obs + 1.0))

        min_seen = min(recent)
        max_seen = max(recent)
        if self._use_dense:
            if max_seen - min_seen >= self._upper // 4 or num_obs <= 3:
                smooth_lo = 1
                smooth_hi = self._upper
            else:
                pad = max(2, (max_seen - min_seen) // 3)
                smooth_lo = max(1, min_seen - pad)
                smooth_hi = min(self._upper, max_seen + pad)
        else:
            if num_obs <= 2:
                smooth_lo = 1
                smooth_hi = max(100, max_seen)
            else:
                smooth_lo = max(1, min_seen - max(1, (max_seen - min_seen) // 10))
                smooth_hi = min(self._upper, max_seen + max(1, (max_seen - min_seen) // 10))

        items = sorted(dist.items(), key=lambda pair: -pair[1])[:30]
        vals = [v for v, _ in items]
        probs = [p for _, p in items]
        total_p = sum(probs)
        cdf: list[float] = []
        acc = 0.0
        for p in probs:
            acc += p / total_p
            cdf.append(acc)
        cdf[-1] = 1.0
        return vals, cdf, p_unseen, smooth_lo, smooth_hi

    def _build_enemy_profiles(
        self,
        enemy_pids: list[int],
        mc_samples: int,
        hist_cap: int,
        rng: random.Random,
    ) -> list[tuple[tuple[int, ...], float]]:
        profiles_weights: list[tuple[tuple[int, ...], float]] = []
        if not enemy_pids:
            return profiles_weights

        models = [self._predict_player_model(eid) for eid in enemy_pids]
        avg_unseen = sum(m[2] for m in models) / len(models)

        hist_share = 0.15 + 0.55 * (1.0 - avg_unseen)
        mc_share = 1.0 - hist_share

        recent_rounds = self._joint_rounds[-hist_cap:]
        hist_weight = 1.0
        hist_entries: list[tuple[tuple[int, ...], float]] = []
        for r_bids in reversed(recent_rounds):
            prof = tuple(r_bids[eid] for eid in enemy_pids if eid in r_bids)
            if prof:
                hist_entries.append((prof, hist_weight))
                hist_weight *= 0.90

        hist_total = sum(w for _, w in hist_entries)
        if hist_total > 0.0:
            scale = hist_share / hist_total
            for prof, w in hist_entries:
                profiles_weights.append((prof, w * scale))
        else:
            mc_share = 1.0

        mc_weight = mc_share / max(1, mc_samples)
        for _ in range(mc_samples):
            sample: list[int] = []
            for vals, cdf, p_unseen, smooth_lo, smooth_hi in models:
                if p_unseen > 0.0 and rng.random() < p_unseen:
                    if smooth_hi - smooth_lo <= 10000 or smooth_hi <= 1000 * max(1, smooth_lo):
                        draw = rng.randint(smooth_lo, smooth_hi)
                    else:
                        draw = _sample_log_range(rng, smooth_lo, smooth_hi)
                    sample.append(draw)
                else:
                    u = rng.random()
                    pos = bisect.bisect_left(cdf, u)
                    if pos >= len(vals):
                        pos = len(vals) - 1
                    sample.append(vals[pos])
            profiles_weights.append((tuple(sample), mc_weight))

        return profiles_weights

    def _bid_solo_full(self, round_index: int) -> int:
        enemies = [pid for pid in self._all_pids if pid != self.player_id]
        if not enemies:
            return self._upper

        profiles_weights = self._build_enemy_profiles(
            enemies,
            mc_samples=80,
            hist_cap=HISTORY_WINDOW,
            rng=self.rng,
        )
        if self._use_dense:
            return self._select_solo_dense(profiles_weights, round_index)
        return self._select_solo_sparse(profiles_weights, round_index, enemies)

    def _select_solo_dense(
        self,
        profiles_weights: list[tuple[tuple[int, ...], float]],
        round_index: int,
    ) -> int:
        win_probs, _ = _eval_solo_dense(profiles_weights, self._upper)
        evs = [(k + 1) * win_probs[k] for k in range(self._upper)]
        max_ev = max(evs)

        if max_ev <= 1e-9:
            self._last_pred_win = 0.0
            if self._known_n == 2:
                return 1
            return _weighted_choice(self.rng, list(range(1, self._upper + 1)), self._gto_probs)

        adaptive_gap = max(0.0, self._pred_win_ema - self._actual_win_ema)
        gto_blend = min(0.28, 0.04 + 0.75 * adaptive_gap)
        if self._known_n == 2:
            gto_blend = 0.0
        elif round_index < 5:
            gto_blend = max(gto_blend, 0.14)

        if self.rng.random() < gto_blend and self._gto_probs:
            chosen = _weighted_choice(self.rng, list(range(1, self._upper + 1)), self._gto_probs)
            self._last_pred_win = win_probs[chosen - 1]
            return chosen

        beta = 16.0 if adaptive_gap < 0.08 else max(4.0, 14.0 - 35.0 * adaptive_gap)
        threshold = max_ev * (0.88 if adaptive_gap < 0.08 else 0.72)
        cand_bids: list[int] = []
        cand_weights: list[float] = []
        for k in range(self._upper):
            if evs[k] >= threshold:
                cand_bids.append(k + 1)
                cand_weights.append(math.exp(beta * (evs[k] - max_ev) / max_ev))

        chosen = _weighted_choice(self.rng, cand_bids, cand_weights)
        self._last_pred_win = win_probs[chosen - 1]
        return chosen

    def _select_solo_sparse(
        self,
        profiles_weights: list[tuple[tuple[int, ...], float]],
        round_index: int,
        enemies: list[int],
    ) -> int:
        scored, col_rate = _eval_solo_sparse(profiles_weights, self._upper)
        remaining = max(1, self.config.num_rounds - round_index)

        own_score = self._cumulative_scores.get(self.player_id, 0.0)
        max_enemy_score = max(
            (self._cumulative_scores.get(eid, 0.0) for eid in enemies),
            default=0.0,
        )
        enemy_hit_jackpot = (
            max_enemy_score > 1e6 and max_enemy_score > 25.0 * max(1.0, own_score)
        )

        jackpot_threshold = max(10**12, self._upper // 10**6)
        jackpot_cands = [item for item in scored if item[0] >= jackpot_threshold and item[1] > 0.0]
        comp_floor = max(0.035, 1.5 / (remaining + 10.0))
        comp_cands = [item for item in scored if item[1] >= comp_floor]
        if not comp_cands:
            comp_cands = [item for item in scored if item[1] > 0.0]

        best_jackpot_bid = self._choose_jackpot_bid(jackpot_cands, enemies)
        best_jackpot_prob = col_rate
        if jackpot_cands:
            best_j = max(jackpot_cands, key=lambda x: x[2])
            best_jackpot_prob = max(col_rate, best_j[1])

        play_jackpot = False
        if self._known_n != 2 and self._upper >= 10**12:
            if enemy_hit_jackpot:
                play_jackpot = True
            elif best_jackpot_prob >= 3.0 / remaining:
                jackpot_freq = min(0.85, max(0.35, 5.0 / (remaining * best_jackpot_prob)))
                if best_jackpot_prob >= 0.15:
                    jackpot_freq = 0.85
                play_jackpot = self.rng.random() < jackpot_freq
            elif own_score >= 0.01 * float(self._upper) and best_jackpot_prob > 0.0:
                play_jackpot = self.rng.random() < 0.70
            elif remaining > 12 and self.rng.random() < 0.06:
                play_jackpot = True

        if play_jackpot:
            self._last_pred_win = best_jackpot_prob
            return best_jackpot_bid

        if not comp_cands:
            self._last_pred_win = 0.0
            return self.rng.randint(1, min(self._upper, 20))

        best_comp = max(comp_cands, key=lambda x: x[2])
        max_ev = best_comp[2]
        if max_ev <= 0.0:
            self._last_pred_win = 0.0
            return 1

        top_cands = [item for item in comp_cands if item[2] >= 0.85 * max_ev]
        bids = [item[0] for item in top_cands]
        weights = [math.exp(10.0 * (item[2] - max_ev) / max_ev) for item in top_cands]
        chosen = _weighted_choice(self.rng, bids, weights)

        chosen_prob = best_comp[1]
        for b_val, w_prob, _ in top_cands:
            if b_val == chosen:
                chosen_prob = w_prob
                break
        self._last_pred_win = chosen_prob

        if chosen > 5 and self.rng.random() < 0.15:
            jitter = self.rng.randint(0, max(1, min(3, chosen // 20)))
            chosen = max(1, chosen - jitter)
        return chosen

    def _choose_jackpot_bid(
        self,
        jackpot_cands: list[tuple[int, float, float]],
        enemies: list[int],
    ) -> int:
        huge_enemy_bids: list[int] = []
        threshold = max(10**12, self._upper // 10**6)
        for eid in enemies:
            for val in self._all_bid_history.get(eid, [])[-15:]:
                if val >= threshold:
                    huge_enemy_bids.append(val)

        if huge_enemy_bids:
            min_huge = min(huge_enemy_bids)
            if min_huge > 10:
                offset = self.rng.randint(1, min(1000, max(1, min_huge // 1000)))
                return max(1, min_huge - offset)

        if jackpot_cands:
            best_b = max(jackpot_cands, key=lambda x: x[2])[0]
            if best_b == self._upper and self._upper > 10**6:
                return self._upper - self.rng.randint(1, 10**6)
            return best_b

        if self._upper > 10**6:
            return self._upper - self.rng.randint(1, 10**6)
        return self._upper

    def _shared_coalition_rng(self, round_index: int, allies: list[int]) -> random.Random:
        seed_val = _mix64(round_index ^ COALITION_SEED_SALT)
        for pid in allies:
            seed_val = _mix64(seed_val ^ pid)
        if self._joint_rounds:
            last_round = self._joint_rounds[-1]
            for pid in sorted(last_round.keys()):
                seed_val = _mix64(seed_val ^ (pid * 1315423911 + last_round[pid]))
        return random.Random(seed_val)

    def _plan_coalition(self, round_index: int) -> dict[int, int]:
        allies = sorted(self._verified_allies | {self.player_id})
        enemies = sorted(
            pid for pid in self._all_pids if pid not in self._verified_allies and pid != self.player_id
        )
        num_allies = len(allies)
        num_enemies = len(enemies)

        if num_enemies == 0:
            scorer_idx = round_index % num_allies
            plan: dict[int, int] = {}
            if num_allies == 2:
                scorer_bid = max(1, self._upper - 1)
                helper_bid = self._upper
                for idx, pid in enumerate(allies):
                    plan[pid] = scorer_bid if idx == scorer_idx else helper_bid
                return plan
            for idx, pid in enumerate(allies):
                plan[pid] = self._upper if idx == scorer_idx else 1
            return plan

        shared_rng = self._shared_coalition_rng(round_index, allies)
        mc_n = 28 if num_allies <= 8 else 20
        profiles_weights = self._build_enemy_profiles(
            enemies,
            mc_samples=mc_n,
            hist_cap=20,
            rng=shared_rng,
        )

        if self._use_dense:
            team_bids, slot_evs = self._optimize_dense_coalition(
                num_allies,
                num_enemies,
                profiles_weights,
                shared_rng,
                self._upper,
            )
        else:
            team_bids, slot_evs = self._optimize_sparse_coalition(
                num_allies,
                num_enemies,
                enemies,
                allies,
                profiles_weights,
                round_index,
                shared_rng,
            )

        return self._assign_coalition_slots(allies, team_bids, slot_evs, round_index)

    def _assign_coalition_slots(
        self,
        allies: list[int],
        team_bids: list[int],
        slot_evs: list[float],
        round_index: int,
    ) -> dict[int, int]:
        num_allies = len(allies)
        ordered_slots = sorted(
            range(num_allies),
            key=lambda i: (-slot_evs[i], -team_bids[i], i),
        )
        ordered_allies = sorted(
            range(num_allies),
            key=lambda i: (
                self._cumulative_scores.get(allies[i], 0.0),
                (i - round_index) % num_allies,
            ),
        )
        plan: dict[int, int] = {}
        for rank_idx in range(num_allies):
            ally_pid = allies[ordered_allies[rank_idx]]
            bid_val = team_bids[ordered_slots[rank_idx]]
            plan[ally_pid] = self._clamp_bid(bid_val)
        return plan

    def _optimize_dense_coalition(
        self,
        num_allies: int,
        num_enemies: int,
        profiles_weights: list[tuple[tuple[int, ...], float]],
        shared_rng: random.Random,
        local_cap: int,
    ) -> tuple[list[int], list[float]]:
        enemy_freq: dict[int, float] = {}
        umin_freq: dict[int, float] = {}
        for prof, w in profiles_weights:
            u_min, counts = _profile_summary(prof, local_cap)
            if 1 <= u_min <= local_cap:
                umin_freq[u_min] = umin_freq.get(u_min, 0.0) + w
            for val in counts:
                if 1 <= val <= local_cap:
                    enemy_freq[val] = enemy_freq.get(val, 0.0) + w

        top_umin = [k for k, _ in sorted(umin_freq.items(), key=lambda x: -x[1])[:8]]
        top_enemy = [k for k, _ in sorted(enemy_freq.items(), key=lambda x: -x[1])[:8]]

        solo_w, _ = _eval_solo_dense(profiles_weights, local_cap)
        solo_evs = sorted(
            range(1, local_cap + 1),
            key=lambda b: -(b * solo_w[b - 1]),
        )
        top_solo = solo_evs[:8]

        high_scorer = local_cap
        while high_scorer > 1 and enemy_freq.get(high_scorer, 0.0) > 0.25:
            high_scorer -= 1

        templates: list[list[int]] = []
        max_pairs = (num_allies - 1) // 2
        blocker_pool = top_umin if top_umin else top_enemy
        if not blocker_pool:
            blocker_pool = [1]

        for num_pairs in range(0, min(max_pairs, 4) + 1):
            chosen_pairs = [blocker_pool[i % len(blocker_pool)] for i in range(num_pairs)]
            rem_slots = num_allies - 1 - 2 * num_pairs
            base_bids: list[int] = []
            for p_val in chosen_pairs:
                base_bids.append(p_val)
                base_bids.append(p_val)
            used = set(chosen_pairs)
            solo_fill = [b for b in top_solo if b not in used]
            if not solo_fill:
                solo_fill = [1]
            for s_idx in range(rem_slots):
                base_bids.append(solo_fill[s_idx % len(solo_fill)])
            base_bids.append(high_scorer)
            templates.append(base_bids)

        if num_allies >= 3 and top_solo:
            lead = max(2, top_solo[0] // 2)
            pair_b = max(1, lead - 1)
            rem = num_allies - 2
            templates.append([pair_b] * (2 * (rem // 2)) + [lead] * (rem % 2) + [lead, high_scorer])

        distinct_t = [top_solo[i % len(top_solo)] for i in range(num_allies)]
        templates.append(distinct_t)

        alpha = 0.90

        def objective(bids_list: list[int]) -> tuple[float, list[float]]:
            t_ev, e_ev, s_evs, _ = _eval_team_multiset(tuple(bids_list), profiles_weights)
            score = (t_ev / num_allies) - alpha * (e_ev / num_enemies)
            return score, s_evs

        best_bids = templates[0]
        best_score, _ = objective(best_bids)
        for cand in templates[1:]:
            sc, _ = objective(cand)
            if sc > best_score:
                best_score = sc
                best_bids = cand

        current = best_bids[:]
        passes = 2 if num_allies <= 8 else 1
        for _ in range(passes):
            improved = False
            for slot in range(num_allies):
                others = current[:slot] + current[slot + 1 :]
                new_val, new_score = _sweep_best_slot_dense(
                    others,
                    profiles_weights,
                    local_cap,
                    num_allies,
                    num_enemies,
                    alpha,
                )
                if new_score > best_score + 1e-6 and new_val != current[slot]:
                    current[slot] = new_val
                    best_score = new_score
                    improved = True
            if not improved:
                break

        if shared_rng.random() < 0.10:
            jitter_slot = shared_rng.randrange(num_allies)
            alt_val = current[jitter_slot]
            if 2 < alt_val < local_cap:
                trial = current[:]
                trial[jitter_slot] = alt_val - 1
                sc, _ = objective(trial)
                if sc >= best_score * 0.97:
                    current = trial

        _, _, final_slot_evs, _ = _eval_team_multiset(tuple(current), profiles_weights)
        return current, final_slot_evs

    def _optimize_sparse_coalition(
        self,
        num_allies: int,
        num_enemies: int,
        enemies: list[int],
        allies: list[int],
        profiles_weights: list[tuple[tuple[int, ...], float]],
        round_index: int,
        shared_rng: random.Random,
    ) -> tuple[list[int], list[float]]:
        remaining = max(1, self.config.num_rounds - round_index)

        threshold = max(10**12, self._upper // 10**6)
        huge_enemy_bids: list[int] = []
        max_recent_enemy_bid = 1
        for eid in enemies:
            for val in self._all_bid_history.get(eid, [])[-15:]:
                if val > max_recent_enemy_bid:
                    max_recent_enemy_bid = val
                if val >= threshold:
                    huge_enemy_bids.append(val)

        if huge_enemy_bids:
            min_huge = min(huge_enemy_bids)
            offset = shared_rng.randint(1, min(1000, max(1, min_huge // 1000)))
            jackpot_bid = max(1, min_huge - offset)
        else:
            offset = shared_rng.randint(1, min(10**6, max(1, self._upper // 100)))
            jackpot_bid = max(1, self._upper - offset)

        umin_freq: dict[int, float] = {}
        for prof, w in profiles_weights:
            u_min, _ = _profile_summary(prof, self._upper)
            if 1 <= u_min < jackpot_bid:
                umin_freq[u_min] = umin_freq.get(u_min, 0.0) + w

        top_umin = [k for k, _ in sorted(umin_freq.items(), key=lambda x: -x[1])[:10]]
        if not top_umin:
            top_umin = [1]

        scored_solo, _ = _eval_solo_sparse(profiles_weights, self._upper)
        comp_scored = sorted(
            (x for x in scored_solo if x[0] < threshold and x[1] >= 0.03),
            key=lambda x: -x[2],
        )
        comp_solo = [item[0] for item in comp_scored[:8]]
        if not comp_solo:
            comp_solo = [max(1, top_umin[0] - 1)]

        best_c_val = comp_solo[0]
        conservative_c = max(1, best_c_val // 2)
        tight_c = max(1, (best_c_val * 2) // 5)

        alpha = 0.90
        jackpot_templates: list[list[int]] = []
        rem_helpers = num_allies - 1

        if rem_helpers == 1:
            jackpot_templates.append([top_umin[0], jackpot_bid])
            jackpot_templates.append([best_c_val, jackpot_bid])
            jackpot_templates.append([conservative_c, jackpot_bid])
        elif rem_helpers % 2 == 0:
            num_pairs = rem_helpers // 2
            bids_j: list[int] = []
            for p_idx in range(num_pairs):
                val = top_umin[p_idx % len(top_umin)]
                bids_j.append(val)
                bids_j.append(val)
            bids_j.append(jackpot_bid)
            jackpot_templates.append(bids_j)
        else:
            if rem_helpers >= 5:
                num_pairs_triple = (rem_helpers - 3) // 2
                bids_t = [top_umin[0], top_umin[0], top_umin[0]]
                for p_idx in range(1, num_pairs_triple + 1):
                    val = top_umin[p_idx % len(top_umin)]
                    bids_t.append(val)
                    bids_t.append(val)
                bids_t.append(jackpot_bid)
                jackpot_templates.append(bids_t)

            num_pairs_single = (rem_helpers - 1) // 2
            for s_target in (top_umin[0], best_c_val, conservative_c, tight_c):
                p_val = max(1, s_target - 1) if s_target > 1 else s_target + 1
                bids_h = [p_val, p_val] * num_pairs_single + [s_target, jackpot_bid]
                jackpot_templates.append(bids_h)

        best_j_bids = jackpot_templates[0]
        best_j_evs = [0.0] * num_allies
        best_j_prob = -1.0
        best_j_comp_score = -1e30

        for cand in jackpot_templates:
            t_ev, e_ev, s_evs, j_prob = _eval_team_multiset(tuple(cand), profiles_weights)
            comp_t = max(0.0, t_ev - float(jackpot_bid) * j_prob)
            comp_sc = (comp_t / num_allies) - alpha * (e_ev / num_enemies)
            if j_prob > best_j_prob + 1e-4 or (
                abs(j_prob - best_j_prob) <= 1e-4 and comp_sc > best_j_comp_score
            ):
                best_j_prob = j_prob
                best_j_bids = cand
                best_j_evs = s_evs
                best_j_comp_score = comp_sc

        if max_recent_enemy_bid <= DENSE_CAP_LIMIT:
            local_cap = max(20, min(DENSE_CAP_LIMIT, max_recent_enemy_bid))
            best_c_bids, best_c_evs = self._optimize_dense_coalition(
                num_allies,
                num_enemies,
                profiles_weights,
                shared_rng,
                local_cap,
            )
            max_idx = max(range(num_allies), key=lambda i: best_c_bids[i])
            if (
                self._upper >= 10**12
                and best_c_bids[max_idx] >= local_cap - 2
                and best_c_bids.count(best_c_bids[max_idx]) == 1
            ):
                best_c_bids[max_idx] = jackpot_bid
                best_c_evs[max_idx] = max(best_c_evs[max_idx], 1e9)
        else:
            comp_candidates: list[list[int]] = []
            for base_v in (best_c_val, conservative_c, tight_c, max(1, best_c_val // 3)):
                if num_allies >= 3:
                    p_val = max(1, base_v - 1) if base_v > 1 else base_v + 1
                    num_p = (num_allies - 1) // 2
                    if (num_allies - 1) % 2 == 1:
                        comp_candidates.append([p_val] * (2 * num_p) + [base_v, jackpot_bid])
                    comp_candidates.append([base_v + i for i in range(num_allies)])
                else:
                    comp_candidates.append([base_v, min(self._upper, base_v + max(1, base_v // 2))])
            comp_candidates.append([comp_solo[i % len(comp_solo)] for i in range(num_allies)])

            best_c_bids = comp_candidates[0]
            best_c_score = -1e30
            best_c_evs = [0.0] * num_allies
            for cand in comp_candidates:
                t_ev, e_ev, s_evs, j_prob = _eval_team_multiset(tuple(cand), profiles_weights)
                has_jp = max(cand) >= threshold
                comp_t = max(0.0, t_ev - float(max(cand)) * j_prob) if has_jp else t_ev
                sc = (comp_t / num_allies) - alpha * (e_ev / num_enemies)
                if sc > best_c_score:
                    best_c_score = sc
                    best_c_bids = cand
                    best_c_evs = s_evs

        max_enemy_score = max(
            (self._cumulative_scores.get(eid, 0.0) for eid in enemies),
            default=0.0,
        )
        min_ally_score = min(
            (self._cumulative_scores.get(aid, 0.0) for aid in allies),
            default=0.0,
        )
        enemy_hit_jackpot = max_enemy_score >= 0.01 * float(jackpot_bid)
        all_allies_have_jackpot = min_ally_score >= 0.01 * float(jackpot_bid)

        use_jackpot = False
        if self._upper >= 10**12:
            if enemy_hit_jackpot or all_allies_have_jackpot:
                use_jackpot = True
            elif len(self._joint_rounds) >= 10 and best_j_prob >= 0.12:
                use_jackpot = True
            elif best_j_prob >= 0.02 and best_j_comp_score >= 0.0:
                use_jackpot = True
            elif (
                len(self._joint_rounds) >= 10
                and best_j_prob >= 3.0 / remaining
                and best_j_comp_score >= 0.0
            ):
                use_jackpot = shared_rng.random() < 0.60

        if use_jackpot:
            boosted_evs = best_j_evs[:]
            max_slot_idx = max(range(num_allies), key=lambda i: best_j_bids[i])
            boosted_evs[max_slot_idx] = max(
                boosted_evs[max_slot_idx],
                float(jackpot_bid) * max(best_j_prob, 1e-6),
            )
            return best_j_bids, boosted_evs

        if max(best_c_bids) >= threshold:
            boosted_c_evs = best_c_evs[:]
            max_slot_idx = max(range(num_allies), key=lambda i: best_c_bids[i])
            boosted_c_evs[max_slot_idx] = max(boosted_c_evs[max_slot_idx], 1e9)
            return best_c_bids, boosted_c_evs
        return best_c_bids, best_c_evs

    def _bid_anonymized(self, round_index: int) -> int:
        if not self._anon_opponent_history:
            return self._opening_bid()

        profiles_weights: list[tuple[tuple[int, ...], float]] = []
        weight = 1.0
        for prof in reversed(self._anon_opponent_history[-HISTORY_WINDOW:]):
            profiles_weights.append((prof, weight))
            weight *= 0.90

        if self._use_dense:
            return self._select_solo_dense(profiles_weights, round_index)
        return self._select_solo_sparse(profiles_weights, round_index, [])

    def _bid_bandit(self, round_index: int) -> int:
        if self._use_dense:
            return self._bid_dense_bandit(round_index)
        return self._bid_sparse_bandit(round_index)

    def _bid_dense_bandit(self, round_index: int) -> int:
        if round_index < 2:
            if self._known_n == 2:
                return self.rng.randint(1, self._upper)
            return _weighted_choice(self.rng, list(range(1, self._upper + 1)), self._gto_probs)

        evs = [
            float(k + 1) * (self._dense_w_num[k] / self._dense_w_den[k])
            for k in range(self._upper)
        ]
        max_ev = max(evs)
        temp = max(0.32 * max_ev, 0.45)
        if self._known_n == 2:
            raw = [math.exp(max(-20.0, (evs[k] - max_ev) / temp)) for k in range(self._upper)]
            total_raw = sum(raw)
            probs = [x / total_raw for x in raw]
        else:
            floor_p = 0.05 / self._upper
            raw = [
                (self._gto_probs[k] + floor_p) * math.exp(max(-20.0, (evs[k] - max_ev) / temp))
                for k in range(self._upper)
            ]
            total_raw = sum(raw)
            bandit_p = [x / total_raw for x in raw]
            gto_w = 0.15
            probs = [
                (1.0 - gto_w) * bandit_p[k] + gto_w * self._gto_probs[k]
                for k in range(self._upper)
            ]
        return _weighted_choice(self.rng, list(range(1, self._upper + 1)), probs)

    def _bid_sparse_bandit(self, round_index: int) -> int:
        num_arms = len(self._sparse_arms)
        jp_idx = num_arms - 1 if self._allow_jp_bandit else -1
        max_comp = jp_idx - 1 if self._allow_jp_bandit else num_arms - 1
        remaining = max(1, self.config.num_rounds - round_index)

        if self._allow_jp_bandit and self._jackpot_won:
            self._last_arm = jp_idx
            lo, hi = self._sparse_arms[jp_idx]
            return _sample_from_arm(self.rng, lo, hi, is_jackpot=True)

        if self._allow_jp_bandit and (
            round_index == self._first_jp_round
            or (remaining > 10 and self._rounds_since_jp >= 16 and self.rng.random() < 0.05)
        ):
            self._last_arm = jp_idx
            self._rounds_since_jp = 0
            lo, hi = self._sparse_arms[jp_idx]
            return _sample_from_arm(self.rng, lo, hi, is_jackpot=True)

        self._rounds_since_jp += 1

        if self._max_macro_win_bid >= 1000:
            self._last_arm = max(0, min(max_comp, self._highest_won_arm))
            if self._min_macro_loss_above is None:
                if self.rng.random() < 0.45:
                    factor = 10.0 ** min(16, self._macro_climb_step)
                    return _scale_int(self._max_macro_win_bid, factor, self._upper)
                lo_e = _scale_int(self._max_macro_win_bid, 0.70, self._upper)
                return _sample_log_range(self.rng, lo_e, self._max_macro_win_bid)

            hi_b = self._min_macro_loss_above
            lo_b = self._max_macro_win_bid
            if hi_b > lo_b + max(1, lo_b // 5) and self.rng.random() < 0.35:
                mid = _sample_log_range(self.rng, lo_b, hi_b)
                return max(lo_b + 1, min(hi_b - 1, mid))
            lo_e = _scale_int(lo_b, 0.75, self._upper)
            return _sample_log_range(self.rng, lo_e, lo_b)

        frontier_hi = min(max_comp, max(8, self._highest_won_arm + 1))
        if self._highest_won_arm >= 6 and self._highest_won_arm + 1 <= max_comp:
            next_arm = self._highest_won_arm + 1
            top_w = self._arm_w_num[self._highest_won_arm] / self._arm_w_den[self._highest_won_arm]
            next_untested = (not self._arm_ever_won[next_arm]) and (self._arm_w_den[next_arm] < 3.6)
            if top_w > 0.45 and next_untested and self.rng.random() < 0.35:
                self._last_arm = next_arm
                lo, hi = self._sparse_arms[next_arm]
                return _sample_from_arm(self.rng, lo, hi, is_jackpot=False)

        evs: list[float] = []
        for idx in range(frontier_hi + 1):
            lo, hi = self._sparse_arms[idx]
            rep = math.sqrt(float(lo) * float(hi))
            w_est = self._arm_w_num[idx] / self._arm_w_den[idx]
            if not self._arm_ever_won[idx] and idx > max(8, self._highest_won_arm):
                ev = w_est * min(rep, 120.0)
            else:
                ev = w_est * rep
            evs.append(ev)

        max_ev = max(evs)
        temp = max(0.32 * max_ev, 0.5)
        raw = [math.exp(max(-20.0, (e - max_ev) / temp)) for e in evs]
        chosen = _weighted_choice(self.rng, list(range(frontier_hi + 1)), raw)
        self._last_arm = chosen
        lo, hi = self._sparse_arms[chosen]
        return _sample_from_arm(self.rng, lo, hi, is_jackpot=False)

    def on_round_end(self, result: RoundResult) -> None:
        new_score = result.cumulative_scores.get(self.player_id, self._last_score)
        won_round = new_score > self._last_score
        self._last_score = new_score

        if result.winning_bid is not None:
            w_int = int(result.winning_bid)
            self._last_winning_bid = w_int
            self._winning_bids_history.append(w_int)

        self._pred_win_ema = 0.85 * self._pred_win_ema + 0.15 * self._last_pred_win
        self._actual_win_ema = 0.85 * self._actual_win_ema + 0.15 * (1.0 if won_round else 0.0)

        if self._visibility == HistoryVisibility.FULL:
            self._update_full_history(result)
        elif self._visibility == HistoryVisibility.ANONYMIZED:
            self._update_anonymized_history(result)
        else:
            self._update_bandit(won_round)

    def _update_full_history(self, result: RoundResult) -> None:
        for pid, score in result.cumulative_scores.items():
            self._cumulative_scores[pid] = score

        valid_bids: dict[int, int] = {}
        for pid, raw_val in result.bids.items():
            if raw_val is not None:
                int_val = int(raw_val)
                valid_bids[pid] = int_val
                hist = self._all_bid_history.setdefault(pid, [])
                hist.append(int_val)
                if len(hist) > HISTORY_WINDOW + 20:
                    del hist[:20]

        if not self._all_pids and result.bids:
            self._all_pids = sorted(result.bids.keys())
            if self._known_n is None:
                self._known_n = len(self._all_pids)

        if valid_bids:
            self._joint_rounds.append(valid_bids)
            if len(self._joint_rounds) > HISTORY_WINDOW + 20:
                del self._joint_rounds[:20]

        if not self._allow_signaling:
            return

        if result.round_index == 0:
            for pid, bid_val in valid_bids.items():
                if pid == self.player_id:
                    continue
                if bid_val == self._handshake_bid(pid, 0):
                    if self._is_unbounded:
                        self._verified_allies.add(pid)
                    else:
                        self._candidate_allies.add(pid)
            if self._is_unbounded and self._verified_allies:
                self._coalition_active = True
            return

        if (
            result.round_index == 1
            and not self._is_unbounded
            and not self._coalition_active
            and self._candidate_allies
        ):
            for pid in list(self._candidate_allies):
                if valid_bids.get(pid) == self._handshake_bid(pid, 1):
                    self._verified_allies.add(pid)
            self._candidate_allies.clear()
            if self._verified_allies:
                self._coalition_active = True
            return

        if self._coalition_active and self._expected_ally_bids:
            deviators = []
            for pid in self._verified_allies:
                expected = self._expected_ally_bids.get(pid)
                actual = valid_bids.get(pid)
                if expected is not None and actual != expected:
                    deviators.append(pid)
            for pid in deviators:
                self._verified_allies.discard(pid)
            if not self._verified_allies:
                self._coalition_active = False

    def _update_anonymized_history(self, result: RoundResult) -> None:
        bids = [int(v) for v in result.anonymous_bids]
        removed = False
        opp_bids: list[int] = []
        for val in bids:
            if not removed and val == self._last_bid:
                removed = True
                continue
            opp_bids.append(val)
        if opp_bids:
            self._anon_opponent_history.append(tuple(opp_bids))
            if len(self._anon_opponent_history) > HISTORY_WINDOW + 20:
                del self._anon_opponent_history[:20]

    def _update_bandit(self, won_round: bool) -> None:
        won_val = 1.0 if won_round else 0.0
        if self._use_dense:
            decay = 0.985
            for k in range(self._upper):
                p_n = self._dense_prior_n[k]
                p_w = self._gto_win_probs[k]
                self._dense_w_num[k] = decay * self._dense_w_num[k] + (1.0 - decay) * p_n * p_w
                self._dense_w_den[k] = decay * self._dense_w_den[k] + (1.0 - decay) * p_n
            center = self._last_bid - 1
            bw = max(1.5, 0.15 * self._last_bid)
            lo = max(0, int(center - 3.0 * bw))
            hi = min(self._upper - 1, int(center + 3.0 * bw))
            for k in range(lo, hi + 1):
                dist = (k - center) / bw
                wt = math.exp(-0.5 * dist * dist)
                self._dense_w_num[k] += wt * won_val
                self._dense_w_den[k] += wt
            return

        num_arms = len(self._sparse_arms)
        jp_idx = num_arms - 1 if self._allow_jp_bandit else -1
        max_comp = jp_idx - 1 if self._allow_jp_bandit else num_arms - 1

        decay = 0.985
        for idx in range(num_arms):
            self._arm_w_num[idx] *= decay
            self._arm_w_den[idx] *= decay

        arm = self._last_arm
        self._arm_w_num[arm] += won_val
        self._arm_w_den[arm] += 1.0
        if arm != jp_idx:
            if arm > 0:
                self._arm_w_num[arm - 1] += 0.25 * won_val
                self._arm_w_den[arm - 1] += 0.25
            if arm + 1 <= max_comp:
                self._arm_w_num[arm + 1] += 0.25 * won_val
                self._arm_w_den[arm + 1] += 0.25

        if won_round:
            self._arm_ever_won[arm] = True
            if self._allow_jp_bandit and arm == jp_idx:
                self._jackpot_won = True
            else:
                if arm > self._highest_won_arm:
                    self._highest_won_arm = arm
                if self._last_bid >= 1000 and self._last_bid > self._max_macro_win_bid:
                    self._max_macro_win_bid = self._last_bid
                    self._macro_climb_step = min(16, self._macro_climb_step * 2)
                    if (
                        self._min_macro_loss_above is not None
                        and self._min_macro_loss_above <= self._max_macro_win_bid
                    ):
                        self._min_macro_loss_above = None
        else:
            if (
                arm != jp_idx
                and self._max_macro_win_bid >= 1000
                and self._last_bid > self._max_macro_win_bid
            ):
                if self._min_macro_loss_above is None or self._last_bid < self._min_macro_loss_above:
                    self._min_macro_loss_above = self._last_bid
