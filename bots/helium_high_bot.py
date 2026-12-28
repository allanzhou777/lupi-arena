from __future__ import annotations

import math
from collections import Counter, deque

from lupi_arena.base import BaseBot
from lupi_arena.types import (
    MAX_FINITE_INT_BID,
    GameConfig,
    HistoryVisibility,
    RoundResult,
)

_N_HYPS: tuple[int, ...] = (2, 3, 5, 10, 20)
_EXP_RATES: tuple[float, ...] = (
    0.012,
    0.020,
    0.030,
    0.045,
    0.065,
    0.095,
    0.140,
    0.200,
    0.300,
)
_UNBOUNDED_PROBE_ARMS: tuple[tuple[int, int], ...] = (
    (10**3, 10**4),
    (10**6, 10**8),
    (10**20, 10**24),
    (10**50, 10**54),
    (10**75, 10**79),
    (10**110, 10**114),
    (10**145, 10**149),
    (MAX_FINITE_INT_BID - 10**142, MAX_FINITE_INT_BID),
)
_MASK64 = 0xFFFFFFFFFFFFFFFF


def _splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def _handshake_tag(pid: int, round_index: int, upper: int) -> int:
    tag_max = min(upper, 80)
    span = tag_max - 1
    if span <= 1:
        return 1
    h0 = _splitmix64(pid * 0xD6E8FEB86659FD93 + 0x1337BEEF)
    t0 = 2 + (h0 % span)
    if round_index == 0:
        return int(t0)
    h1 = _splitmix64(pid * 0xA0761D6478BD642F + 0xCAFEBABE)
    t1 = 2 + (h1 % span)
    if t1 == t0:
        t1 = 2 + ((t1 - 2 + 1) % span)
    return int(t1)


def _compute_win_probs(
    p: list[float],
    n_opp: int,
    fall: list[float],
    inv_fact: list[float],
    max_m: int = 8,
) -> list[float]:
    m_size = len(p)
    surv = [0.0] * m_size
    acc = 0.0
    for k in range(m_size - 1, -1, -1):
        surv[k] = acc
        acc += p[k]

    egf = [0.0] * (n_opp + 1)
    egf[0] = 1.0
    win_p = [0.0] * m_size
    for k in range(m_size):
        sk = surv[k]
        sk_pow = 1.0
        w = 0.0
        for r in range(n_opp, -1, -1):
            w += fall[r] * egf[r] * sk_pow
            sk_pow *= sk
        win_p[k] = w

        pk = p[k]
        if pk > 1e-9:
            m_lim = n_opp if pk >= 0.35 else min(n_opp, max_m)
            pk_pows = [1.0] * (m_lim + 1)
            for m in range(1, m_lim + 1):
                pk_pows[m] = pk_pows[m - 1] * pk
            for r in range(n_opp, 1, -1):
                s = egf[r]
                top = r if r < m_lim else m_lim
                for m in range(2, top + 1):
                    s += egf[r - m] * pk_pows[m] * inv_fact[m]
                egf[r] = s
    return win_p


def _compute_sparse_win_probs(
    sorted_vals: list[int],
    probs: list[float],
    n_opp: int,
    fall: list[float],
    inv_fact: list[float],
    upper: int,
    max_m: int = 8,
) -> tuple[list[int], list[float], float]:
    n_vals = len(sorted_vals)
    surv_after = [0.0] * n_vals
    acc = 0.0
    for i in range(n_vals - 1, -1, -1):
        surv_after[i] = acc
        acc += probs[i]

    egf = [0.0] * (n_opp + 1)
    egf[0] = 1.0

    cand_vals: list[int] = []
    cand_w: list[float] = []

    def _eval_at_surv(s_val: float) -> float:
        sp = 1.0
        total = 0.0
        for r in range(n_opp, -1, -1):
            total += fall[r] * egf[r] * sp
            sp *= s_val
        return total

    prev_val = 0
    for i in range(n_vals):
        v = sorted_vals[i]
        if v - 1 > prev_val and v - 1 >= 1:
            s_before = surv_after[i] + probs[i]
            cand_vals.append(v - 1)
            cand_w.append(_eval_at_surv(s_before))

        cand_vals.append(v)
        cand_w.append(_eval_at_surv(surv_after[i]))

        pv = probs[i]
        if pv > 1e-9:
            m_lim = n_opp if pv >= 0.35 else min(n_opp, max_m)
            pv_pows = [1.0] * (m_lim + 1)
            for m in range(1, m_lim + 1):
                pv_pows[m] = pv_pows[m - 1] * pv
            for r in range(n_opp, 1, -1):
                s = egf[r]
                top = r if r < m_lim else m_lim
                for m in range(2, top + 1):
                    s += egf[r - m] * pv_pows[m] * inv_fact[m]
                egf[r] = s
        prev_val = v

    all_collide = fall[n_opp] * egf[n_opp]
    if prev_val < upper:
        cand_vals.append(upper)
        cand_w.append(all_collide)

    return cand_vals, cand_w, all_collide


def _factorial_tables(n_opp: int) -> tuple[list[float], list[float]]:
    fact = [1.0] * (n_opp + 1)
    for i in range(1, n_opp + 1):
        fact[i] = fact[i - 1] * i
    inv_fact = [1.0 / f for f in fact]
    fall = [fact[n_opp] / fact[n_opp - r] for r in range(n_opp + 1)]
    return fall, inv_fact


def _analytic_prior(n_players: int, m_size: int) -> list[float]:
    if n_players <= 2:
        p = [0.0] * m_size
        p[0] = 1.0
        return p
    if n_players == 3:
        v_est = max(1.0, math.sqrt(m_size / 8.0))
        k_min = max(1, min(m_size, int(math.floor(v_est))))
        raw = [0.0] * m_size
        for k in range(k_min, m_size + 1):
            raw[k - 1] = 1.0 / (k**1.5)
        raw[-1] += 0.02 * sum(raw)
        z = sum(raw)
        return [x / z for x in raw]
    alpha = 1.0 + 1.0 / max(1.0, n_players - 1.0)
    k_min = 2 if (n_players <= 6 and m_size >= 25) else 1
    raw = [0.0] * m_size
    for k in range(k_min, m_size + 1):
        raw[k - 1] = 1.0 / ((k + 1.0) ** alpha)
    z = sum(raw)
    return [x / z for x in raw]


def _solve_symmetric_ne(
    n_players: int,
    m_size: int,
    budget_ops: int = 1_200_000,
) -> tuple[list[float], list[float]]:
    if m_size <= 1:
        return [1.0], [1.0]
    if n_players <= 2:
        eq = [0.0] * m_size
        eq[0] = 1.0
        win_p = [0.0] * m_size
        return eq, win_p

    n_opp = n_players - 1
    fall, inv_fact = _factorial_tables(n_opp)
    p = _analytic_prior(n_players, m_size)
    iters = max(25, min(200, int(budget_ops / max(1, n_players * n_players * m_size))))

    regret = [0.0] * m_size
    avg_p = [0.0] * m_size
    for t in range(1, iters + 1):
        win_p = _compute_win_probs(p, n_opp, fall, inv_fact)
        ev = [(k + 1) * win_p[k] for k in range(m_size)]
        avg_ev = 0.0
        for k in range(m_size):
            avg_ev += p[k] * ev[k]
        w_t = float(t)
        pos_sum = 0.0
        for k in range(m_size):
            r = regret[k] + (ev[k] - avg_ev)
            if r < 0.0:
                r = 0.0
            regret[k] = r
            pos_sum += r
            avg_p[k] += w_t * p[k]
        if pos_sum > 1e-15:
            inv_s = 1.0 / pos_sum
            p = [r * inv_s for r in regret]
        else:
            p = _analytic_prior(n_players, m_size)

    z = sum(avg_p)
    eq = [x / z for x in avg_p]
    win_eq = _compute_win_probs(eq, n_opp, fall, inv_fact)
    return eq, win_eq


def _ev_score(val: int, win_prob: float, use_log: bool) -> float:
    if win_prob <= 0.0 or val <= 0:
        return -1e300 if use_log else 0.0
    if use_log:
        return math.log(float(val)) + math.log(win_prob)
    return float(val) * win_prob


class HeliumHighBot(BaseBot):
    family_name = "helium_high"

    def __init__(self, player_id: int, config: GameConfig, seed: int) -> None:
        super().__init__(player_id, config, seed)
        self.unbounded = config.max_value is None
        self.upper = int(config.max_value) if config.max_value is not None else MAX_FINITE_INT_BID
        self.history_vis = config.history_visibility
        self.known_n: int | None = config.num_players
        self.allow_signaling = bool(config.allow_signaling)

        self.ne_cache: dict[int, tuple[list[float], list[float]]] = {}
        self.dense_cap = 200
        self.use_dense_ne = (not self.unbounded) and (2 <= self.upper <= self.dense_cap)

        if self.use_dense_ne:
            if self.known_n is not None:
                budget = 1_400_000
                self.ne_cache[self.known_n] = _solve_symmetric_ne(
                    self.known_n, self.upper, budget_ops=budget
                )
            else:
                budget = 350_000
                for nh in _N_HYPS:
                    self.ne_cache[nh] = _solve_symmetric_ne(nh, self.upper, budget_ops=budget)

        self.prev_score = 0.0
        self.last_bid = 1
        self.last_pred_ev = 0.0
        self.rounds_seen = 0
        self.recent_scores: deque[float] = deque(maxlen=25)
        self.recent_pred_evs: deque[float] = deque(maxlen=25)
        self.recent_wins: deque[int] = deque(maxlen=25)
        self.banked_huge = False

        self.replay_window = 60
        self.replay_records: deque[tuple[dict[int, int], int, Counter[int]]] = deque(
            maxlen=self.replay_window
        )
        self.opp_hist_per_pid: dict[int, deque[int]] = {}
        self.opp_counts_all: Counter[int] = Counter()
        self.opp_collide_ema = 0.0
        self.opp_collide_count = 0
        self.opp_all_seen_rounds = 0
        self.opp_high_bids_seen: deque[int] = deque(maxlen=30)
        self.opp_small_only_rounds = 0
        self.last_round_digest = 0

        self.coalition_enabled = (
            self.allow_signaling
            and self.history_vis == HistoryVisibility.FULL
            and self.upper >= 10
            and (self.known_n is None or self.known_n >= 3)
        )
        self.handshake_done = False
        self.cand_teammates: set[int] = set()
        self.coalition_ids: set[int] = set()
        self.blacklisted_ids: set[int] = set()
        self.expected_coalition_bids: dict[int, int] = {}
        self.det_snipe_cooldown = 0
        self.det_snipe_active = False

        self.bandit_hyps: list[tuple[str, list[float], list[float], int]] = []
        self.bandit_post: list[float] = []
        self.n_post: dict[int, float] = {nh: 1.0 / len(_N_HYPS) for nh in _N_HYPS}
        self._init_none_hypotheses()

        self.probe_arms: list[tuple[int, int]] = list(_UNBOUNDED_PROBE_ARMS)
        self.probe_wins: list[float] = [0.0] * len(self.probe_arms)
        self.probe_trials: list[float] = [0.0] * len(self.probe_arms)
        self.last_probe_idx: int = -1
        self.high_probed_once = False
        self.high_won = False
        self.winning_probe_idx: int = -1

    def _init_none_hypotheses(self) -> None:
        m = self.upper if self.use_dense_ne else 130
        if m < 2:
            return
        hyps: list[tuple[str, list[float], list[float], int]] = []
        priors: list[float] = []

        if self.use_dense_ne:
            ne_ns = [self.known_n] if self.known_n is not None else list(_N_HYPS)
            ne_share = 0.35 if self.known_n != 2 else 0.15
            for nh in ne_ns:
                if nh in self.ne_cache and nh >= 3:
                    eq, win_p = self.ne_cache[nh]
                    best_k = max(range(m), key=lambda k: (k + 1) * win_p[k]) + 1
                    hyps.append(("ne", eq, win_p, best_k))
                    priors.append(ne_share / max(1, len(ne_ns)))
        elif self.unbounded and self.known_n != 2:
            if self.history_vis == HistoryVisibility.NONE:
                n_ref = self.known_n if (self.known_n is not None and self.known_n >= 3) else 5
                eq_sub, win_sub = _solve_symmetric_ne(n_ref, 100, budget_ops=600_000)
                pad = max(0, m - len(eq_sub))
                eq_ref = eq_sub + [0.0] * pad
                win_ref = win_sub + [win_sub[-1]] * pad
                best_k = max(range(m), key=lambda k: (k + 1) * win_ref[k]) + 1
                hyps.append(("ne", eq_ref, win_ref, best_k))
                priors.append(0.35)

        exp_share = 0.55 if self.known_n != 2 else 0.85
        for lam in _EXP_RATES:
            win_p = [math.exp(-lam * (k + 1)) for k in range(m)]
            best_k = max(range(m), key=lambda k: (k + 1) * win_p[k]) + 1
            if best_k < 1:
                best_k = 1
            hyps.append(("exp", [], win_p, best_k))
            priors.append(exp_share / len(_EXP_RATES))

        if (not self.unbounded) and self.known_n != 2 and m >= 4:
            c2 = [0.02 if k == 0 else 0.96 for k in range(m)]
            hyps.append(("collide", [], c2, m))
            priors.append(0.05)

            mid = m // 2
            cm = [0.85 if k + 1 < mid else (0.02 if k + 1 == mid else 0.96) for k in range(m)]
            hyps.append(("collide", [], cm, m))
            priors.append(0.05)

        if self.unbounded:
            if self.history_vis != HistoryVisibility.NONE:
                return

        if not hyps:
            return
        z = sum(priors)
        self.bandit_hyps = hyps
        self.bandit_post = [p / z for p in priors]

    def _sample_from_hypothesis(self, idx: int) -> int:
        kind, eq, win_p, best_k = self.bandit_hyps[idx]
        m = len(win_p)
        if kind == "ne" and eq:
            return self._sample_discrete(eq)
        if kind == "collide":
            lo = max(1, m - 3)
            return self.rng.randint(lo, m)
        if best_k <= 10 and self.known_n != 2 and self.rng.random() < 0.30:
            for h_kind, h_eq, _, _ in self.bandit_hyps:
                if h_kind == "ne" and h_eq:
                    return self._sample_discrete(h_eq)
        spread = max(1, min(4, best_k // 6))
        lo = max(1, best_k - spread)
        hi = min(m, best_k + spread)
        weights = [max(1e-9, k * win_p[k - 1]) for k in range(lo, hi + 1)]
        mx = max(weights)
        logits = [math.exp(max(-20.0, (w - mx) / max(1e-6, 0.15 * mx))) for w in weights]
        z = sum(logits)
        probs = [x / z for x in logits]
        return self._sample_discrete(probs, offset=lo)

    def _current_prior_win_probs(self) -> list[float]:
        if self.known_n is not None and self.known_n in self.ne_cache:
            return self.ne_cache[self.known_n][1]
        m = self.upper
        out = [0.0] * m
        for nh, prob_n in self.n_post.items():
            if nh not in self.ne_cache:
                continue
            w = self.ne_cache[nh][1]
            for k in range(m):
                out[k] += prob_n * w[k]
        return out

    def _current_prior_dist(self) -> list[float]:
        if self.known_n is not None and self.known_n in self.ne_cache:
            return self.ne_cache[self.known_n][0]
        m = self.upper
        out = [0.0] * m
        for nh, prob_n in self.n_post.items():
            if nh not in self.ne_cache:
                continue
            eq = self.ne_cache[nh][0]
            for k in range(m):
                out[k] += prob_n * eq[k]
        z = sum(out)
        if z <= 0.0:
            return [1.0 / m] * m
        return [x / z for x in out]

    def _sample_discrete(self, probs: list[float], offset: int = 1) -> int:
        r = self.rng.random()
        acc = 0.0
        for i, p in enumerate(probs):
            acc += p
            if r <= acc:
                return offset + i
        return offset + len(probs) - 1

    def _sample_analytic_large(self, n_players: int) -> int:
        u = max(1e-12, self.rng.random())
        if n_players <= 2:
            return 1
        if n_players == 3:
            v_est = max(1.0, math.sqrt(self.upper / 8.0))
            if self.rng.random() < 0.02:
                return self.upper
            bid_f = v_est / (u * u)
            if bid_f >= self.upper:
                return self.upper
            return max(1, int(bid_f))
        k_min = 2 if self.upper >= 25 else 1
        if self.rng.random() < 0.01:
            return self.upper
        exp = max(0.35, 1.0 / (n_players - 1))
        bid_f = k_min / (u**exp)
        if bid_f >= self.upper:
            return self.upper
        return max(1, int(bid_f))

    def _clamp(self, value: int) -> int:
        if isinstance(value, bool):
            return 1
        iv = int(value)
        if iv < 1:
            return 1
        if iv > self.upper:
            return self.upper
        return iv

    def _shared_rng_unit(self, salt: int, team_sorted: list[int], round_index: int) -> float:
        seed_val = (round_index + 1) * 0x9E3779B97F4A7C15
        seed_val ^= self.last_round_digest * 0xBF58476D1CE4E5B9
        for pid in team_sorted:
            seed_val = _splitmix64(seed_val ^ (pid + salt))
        return (_splitmix64(seed_val ^ salt) & 0x1FFFFFFFFFFFFF) / float(1 << 53)

    def _deterministic_opponent_modes(self, opp_ids: list[int]) -> dict[int, int] | None:
        if self.det_snipe_cooldown > 0 or len(self.replay_records) < 4:
            return None
        modes: dict[int, int] = {}
        for pid in opp_ids:
            hist = self.opp_hist_per_pid.get(pid)
            if hist is None or len(hist) < 4:
                return None
            tail = list(hist)[-4:]
            first = tail[0]
            if any(x != first for x in tail):
                return None
            modes[pid] = first
        return modes

    def _plan_majority_coalition(
        self,
        round_index: int,
        team_sorted: list[int],
        opp_ids: list[int],
    ) -> list[int]:
        k_size = len(team_sorted)
        n_opp = len(opp_ids)
        upper = self.upper

        self.det_snipe_active = False
        if n_opp == 0:
            roles = [1] * (k_size - 1) + [upper]
            return roles

        det_modes = self._deterministic_opponent_modes(opp_ids)
        if det_modes is not None:
            mode_counts = Counter(det_modes.values())
            unique_modes = sorted(v for v, c in mode_counts.items() if c == 1)
            dup_modes = sorted(v for v, c in mode_counts.items() if c >= 2)
            if not unique_modes:
                anchor = dup_modes[0] if dup_modes else 1
                self.det_snipe_active = True
                return [anchor] * (k_size - 1) + [upper]
            if len(unique_modes) <= k_size - 1:
                spare = k_size - 1 - len(unique_modes)
                if spare == 0:
                    self.det_snipe_active = True
                    return unique_modes + [upper]
                if spare >= 2:
                    self.det_snipe_active = True
                    return unique_modes + [1] * spare + [upper]
                if spare == 1:
                    self.det_snipe_active = True
                    return unique_modes + [unique_modes[0]] + [upper]

        if n_opp == 1:
            if k_size == 2:
                return [1, upper]
            if k_size == 3:
                return [1, 2, upper]
            oid = opp_ids[0]
            ohist = self.opp_hist_per_pid.get(oid, deque())
            recent = list(ohist)[-25:]
            c1 = recent.count(1)
            c2 = recent.count(2)
            if c1 > c2:
                return [1] + [2] * (k_size - 2) + [upper]
            return [2] + [1] * (k_size - 2) + [upper]

        return list(range(1, k_size)) + [upper]

    def _replay_ev_for_bids(
        self,
        candidates: list[int],
        opp_filter: set[int] | None,
        decay: float = 0.94,
    ) -> tuple[list[float], float]:
        n_c = len(candidates)
        win_w = [0.0] * n_c
        total_w = 0.0
        all_coll_w = 0.0
        recs = list(self.replay_records)
        weight = 1.0
        for idx in range(len(recs) - 1, -1, -1):
            all_bids_map, _, _ = recs[idx]
            if opp_filter is not None:
                counts: Counter[int] = Counter()
                for pid, b in all_bids_map.items():
                    if pid in opp_filter:
                        counts[b] += 1
                uniq = [b for b, c in counts.items() if c == 1]
                min_u = min(uniq) if uniq else self.upper + 1
            else:
                _, min_u, counts = recs[idx]

            total_w += weight
            if min_u > self.upper:
                all_coll_w += weight
            for ci, b in enumerate(candidates):
                if b < min_u and counts.get(b, 0) == 0:
                    win_w[ci] += weight
            weight *= decay

        if total_w <= 0.0:
            return [0.0] * n_c, 0.0
        inv = 1.0 / total_w
        return [w * inv for w in win_w], all_coll_w * inv

    def _marginal_sparse_model(
        self,
        opp_filter: set[int],
        decay: float = 0.96,
    ) -> tuple[list[int], list[float], float, int]:
        weights: dict[int, float] = {}
        recs = list(self.replay_records)
        w = 1.0
        n_opp = len(opp_filter)
        for idx in range(len(recs) - 1, -1, -1):
            bmap = recs[idx][0]
            for pid, b in bmap.items():
                if pid in opp_filter:
                    weights[b] = weights.get(b, 0.0) + w
            w *= decay

        total = sum(weights.values())
        if total <= 0.0 or n_opp <= 0:
            return [], [], 0.0, max(1, n_opp)

        if len(weights) > 64:
            top_items = sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))[:64]
            weights = dict(top_items)
            total = sum(weights.values())

        sorted_vals = sorted(weights.keys())
        probs = [weights[v] / total for v in sorted_vals]
        fall, inv_fact = _factorial_tables(n_opp)
        c_vals, c_w, all_coll = _compute_sparse_win_probs(
            sorted_vals, probs, n_opp, fall, inv_fact, self.upper
        )
        return c_vals, c_w, all_coll, n_opp

    def _plan_minority_coalition(
        self,
        round_index: int,
        team_sorted: list[int],
        opp_ids: list[int],
    ) -> list[int]:
        k_size = len(team_sorted)
        opp_set = set(opp_ids)
        det_modes = self._deterministic_opponent_modes(opp_ids)
        if det_modes is not None:
            mode_counts = Counter(det_modes.values())
            uniq_modes = [v for v, c in mode_counts.items() if c == 1]
            if not uniq_modes:
                if k_size == 2:
                    return [2, self.upper]
                return [1] * (k_size - 1) + [self.upper]

        c_vals, c_w, all_coll, _ = self._marginal_sparse_model(opp_set, decay=0.95)
        if self.use_dense_ne:
            candidates = list(range(1, self.upper + 1))
        else:
            cand_set = set(c_vals)
            for b in range(1, min(self.upper, 45) + 1):
                cand_set.add(b)
            cand_set.add(self.upper)
            candidates = sorted(cand_set)

        rep_w, rep_coll = self._replay_ev_for_bids(candidates, opp_set, decay=0.93)
        marg_map = dict(zip(c_vals, c_w, strict=False))

        use_log = self.unbounded
        best_scores: list[tuple[float, int]] = []
        p_coll_est = 0.5 * rep_coll + 0.5 * all_coll
        allow_high_lotto = (not self.unbounded) or (p_coll_est >= 0.05) or (
            round_index % 15 == 0 and p_coll_est >= 0.0005
        )
        for ci, b in enumerate(candidates):
            if self.unbounded and b == self.upper and not allow_high_lotto and rep_w[ci] < 0.05:
                continue
            wm = marg_map.get(b, 0.0)
            wr = rep_w[ci]
            wb = 0.55 * wm + 0.45 * wr if wm > 0.0 else wr
            sc = _ev_score(b, wb, use_log)
            best_scores.append((sc, b))

        if not best_scores:
            return [min(self.upper, i + 1) for i in range(k_size)]

        best_scores.sort(key=lambda pair: (-pair[0], pair[1]))
        top_n = min(len(best_scores), 3 if self.rounds_seen < 25 else 2)
        u = self._shared_rng_unit(17, team_sorted, round_index)
        idx = int(u * top_n)
        if idx >= top_n:
            idx = top_n - 1
        primary = best_scores[idx][1]

        roles = [primary]
        used = {primary}
        cur = primary
        for _ in range(1, k_size):
            nxt = cur + 1
            while nxt in used and nxt < self.upper:
                nxt += 1
            if nxt > self.upper or nxt in used:
                nxt = primary
                for cand in range(1, self.upper + 1):
                    if cand not in used:
                        nxt = cand
                        break
            roles.append(nxt)
            used.add(nxt)
            cur = nxt
        return roles

    def _plan_coalition_bids(self, round_index: int) -> dict[int, int]:
        team_sorted = sorted(self.coalition_ids)
        last_bids = self.replay_records[-1][0] if self.replay_records else {}
        all_pids = sorted(last_bids.keys()) if last_bids else team_sorted
        opp_ids = [pid for pid in all_pids if pid not in self.coalition_ids]

        k_size = len(team_sorted)
        if k_size > len(opp_ids):
            roles = self._plan_majority_coalition(round_index, team_sorted, opp_ids)
        else:
            roles = self._plan_minority_coalition(round_index, team_sorted, opp_ids)

        shift = round_index % k_size
        mapping: dict[int, int] = {}
        for i, pid in enumerate(team_sorted):
            mapping[pid] = self._clamp(roles[(i + shift) % k_size])
        return mapping

    def _is_being_countered(self) -> bool:
        if len(self.recent_pred_evs) < 10:
            return False
        avg_pred = sum(self.recent_pred_evs) / len(self.recent_pred_evs)
        avg_real = sum(self.recent_scores) / len(self.recent_scores)
        if avg_pred <= 0.5:
            return False
        return avg_real < 0.52 * avg_pred

    def _choose_full_history_bid(self, round_index: int) -> int:
        if not self.replay_records:
            if self.use_dense_ne:
                return self._sample_discrete(self._current_prior_dist())
            return self._sample_analytic_large(self.known_n or 5)

        all_pids = set(self.replay_records[-1][0].keys())
        opp_set = {pid for pid in all_pids if pid != self.player_id}
        n_opp = len(opp_set)
        n_total = n_opp + 1
        if self.known_n is None:
            self.known_n = n_total

        if n_total == 2:
            return self._choose_full_n2_bid(opp_set)

        if self.unbounded:
            return self._choose_full_unbounded_bid(round_index, opp_set, n_total)

        return self._choose_full_capped_bid(round_index, opp_set, n_total)

    def _choose_full_n2_bid(self, opp_set: set[int]) -> int:
        opp_pid = next(iter(opp_set))
        hist = list(self.opp_hist_per_pid.get(opp_pid, deque()))
        if not hist:
            return 1

        if all(b == 1 for b in hist[-6:]):
            self.last_pred_ev = 0.0
            return 1

        if len(hist) >= 3 and len(set(hist[-4:])) == 1:
            fixed_b = hist[-1]
            if fixed_b == 1:
                self.last_pred_ev = 0.0
                return 1
            self.last_pred_ev = float(fixed_b - 1)
            return self._clamp(fixed_b - 1)

        weights: dict[int, float] = {}
        w = 1.0
        for b in reversed(hist[-50:]):
            weights[b] = weights.get(b, 0.0) + w
            w *= 0.92
        total_w = sum(weights.values())
        sorted_b = sorted(weights.keys())
        probs = [weights[b] / total_w for b in sorted_b]

        cand_set: set[int] = {1}
        for b in sorted_b:
            if b > 1:
                cand_set.add(b - 1)
            cand_set.add(b)
        if not self.unbounded:
            cand_set.add(min(self.upper, max(1, sorted_b[-1] // 2)))

        best_bid = 1
        best_score = -1e300
        best_ev_me = 0.0
        scored: list[tuple[float, int, float]] = []

        for c in sorted(cand_set):
            p_gt = 0.0
            exp_opp = 0.0
            for b, pb in zip(sorted_b, probs, strict=True):
                if b > c:
                    p_gt += pb
                elif b < c:
                    exp_opp += pb * float(b)
            ev_me = float(c) * p_gt
            score = ev_me - 0.35 * exp_opp
            scored.append((score, c, ev_me))
            if score > best_score:
                best_score = score
                best_bid = c
                best_ev_me = ev_me

        if self._is_being_countered() and len(scored) >= 2:
            if self.rng.random() < 0.35:
                if self.unbounded:
                    chosen = max(1, best_bid - self.rng.randint(1, max(1, best_bid // 4)))
                    self.last_pred_ev = best_ev_me * 0.5
                    return self._clamp(chosen)
                return 1 if self.rng.random() < 0.4 else self._clamp(max(1, best_bid - self.rng.randint(1, 3)))

        if self.unbounded and best_bid == 1 and max(hist[-6:]) > 1:
            return self._clamp(max(1, hist[-1] - 1))

        self.last_pred_ev = best_ev_me
        return self._clamp(best_bid)

    def _choose_full_capped_bid(
        self,
        round_index: int,
        opp_set: set[int],
        n_total: int,
    ) -> int:
        if n_total not in self.ne_cache and self.use_dense_ne:
            self.ne_cache[n_total] = _solve_symmetric_ne(n_total, self.upper, budget_ops=350_000)

        m = self.upper
        if self.use_dense_ne:
            candidates = list(range(1, m + 1))
        else:
            c_vals_tmp, _, _, _ = self._marginal_sparse_model(opp_set, decay=0.96)
            cand_set = set(c_vals_tmp)
            for b in range(1, min(m, 50) + 1):
                cand_set.add(b)
            cand_set.add(m)
            candidates = sorted(cand_set)

        c_vals, c_w, _, _ = self._marginal_sparse_model(opp_set, decay=0.96)
        marg_map = dict(zip(c_vals, c_w, strict=False))
        rep_w, _ = self._replay_ev_for_bids(candidates, opp_set, decay=0.94)

        if self.use_dense_ne:
            ne_eq, ne_w = self.ne_cache[n_total]
        else:
            ne_eq = []
            ne_w = []

        t_seen = len(self.replay_records)
        w_prior = max(0.05, 6.0 / (t_seen + 6.0))
        countered = self._is_being_countered()
        if countered:
            w_prior = max(w_prior, 0.35)

        det_het = False
        if t_seen >= 6:
            fixed_count = 0
            for pid in opp_set:
                h = self.opp_hist_per_pid.get(pid)
                if h and len(h) >= 4 and len(set(list(h)[-4:])) == 1:
                    fixed_count += 1
            if fixed_count >= max(1, len(opp_set) - 1):
                det_het = True

        w_replay = 0.88 if det_het else 0.45
        w_marg = 1.0 - w_replay

        ev_list: list[float] = []
        best_idx = 0
        best_ev = -1.0
        for ci, b in enumerate(candidates):
            wm = marg_map.get(b, 0.0)
            wr = rep_w[ci]
            w_emp = w_marg * wm + w_replay * wr
            if self.use_dense_ne:
                wp = w_prior * ne_w[b - 1] + (1.0 - w_prior) * w_emp
            else:
                wp = w_emp
            ev = float(b) * wp
            ev_list.append(ev)
            if ev > best_ev:
                best_ev = ev
                best_idx = ci

        if det_het and best_ev > 0.0:
            self.last_pred_ev = best_ev
            return self._clamp(candidates[best_idx])

        if countered and self.use_dense_ne and self.rng.random() < 0.38:
            b = self._sample_discrete(ne_eq)
            self.last_pred_ev = float(b) * ne_w[b - 1]
            return self._clamp(b)

        temp_scale = 0.28 if countered else 0.08
        if best_ev <= 1e-12:
            if self.use_dense_ne:
                return self._sample_discrete(ne_eq)
            return self._sample_analytic_large(n_total)

        denom = max(1e-6, best_ev * temp_scale)
        logits = [math.exp(max(-40.0, (e - best_ev) / denom)) for e in ev_list]
        z = sum(logits)
        probs = [x / z for x in logits]
        chosen = candidates[self._sample_discrete(probs, offset=0)]
        self.last_pred_ev = ev_list[candidates.index(chosen)]
        return self._clamp(chosen)

    def _choose_full_unbounded_bid(
        self,
        round_index: int,
        opp_set: set[int],
        n_total: int,
    ) -> int:
        c_vals, c_w, all_coll_marg, _ = self._marginal_sparse_model(opp_set, decay=0.95)
        rep_w_all_vals = sorted(set(c_vals) | set(range(1, 45)) | {self.upper})
        rep_w, rep_coll = self._replay_ev_for_bids(rep_w_all_vals, opp_set, decay=0.93)
        rep_map = dict(zip(rep_w_all_vals, rep_w, strict=False))
        marg_map = dict(zip(c_vals, c_w, strict=False))

        p_coll_est = max(rep_coll, all_coll_marg)
        if self.opp_high_bids_seen:
            min_high = min(self.opp_high_bids_seen)
            high_target = max(1, min_high - 1)
            high_jitter = max(1, min_high // 1000)
        else:
            high_target = self.upper
            high_jitter = 10**142

        high_bid_detected = len(self.opp_high_bids_seen) > 0
        if p_coll_est >= 0.05 and not high_bid_detected:
            q_high = 0.90
        elif 0.005 <= p_coll_est < 0.05 and not high_bid_detected:
            q_high = 0.18 if self.banked_huge else 0.55
        elif 0.0001 <= p_coll_est < 0.005 and not high_bid_detected:
            q_high = 0.02 if self.banked_huge else 0.06
        elif self.opp_all_seen_rounds >= 5 and p_coll_est < 0.0001:
            q_high = 0.0
        else:
            q_high = 0.0

        if not high_bid_detected and n_total == 3 and len(self.replay_records) <= 2:
            q_high = 0.65

        if q_high > 0.0 and self.rng.random() < q_high:
            spread = min(high_jitter, max(1, high_target - 1))
            chosen = high_target - self.rng.randint(0, spread)
            self.last_pred_ev = float(chosen) * max(p_coll_est, 1e-4)
            return self._clamp(chosen)

        best_small_bid = 1
        best_small_ev = -1.0
        best_any_bid = 1
        best_any_log_ev = -1e300
        best_any_w = 0.0

        small_cands: list[int] = []
        small_evs: list[float] = []
        for b in rep_w_all_vals:
            wm = marg_map.get(b, 0.0)
            wr = rep_map.get(b, 0.0)
            wb = 0.55 * wm + 0.45 * wr if wm > 0.0 else wr
            if wb <= 0.0:
                continue
            if b < 10**9:
                ev = float(b) * wb
                small_cands.append(b)
                small_evs.append(ev)
                if ev > best_small_ev:
                    best_small_ev = ev
                    best_small_bid = b
            if high_bid_detected or wb >= 0.05:
                lev = _ev_score(b, wb, True)
                if lev > best_any_log_ev:
                    best_any_log_ev = lev
                    best_any_bid = b
                    best_any_w = wb

        if high_bid_detected and best_any_bid >= 10**9 and best_any_w >= 0.05:
            if self._is_being_countered() and self.rng.random() < 0.4:
                step = max(1, best_any_bid // 20)
                chosen = max(1, best_any_bid - self.rng.randint(1, step))
                return self._clamp(chosen)
            self.last_pred_ev = float(best_any_bid) * best_any_w
            return self._clamp(best_any_bid)

        if small_evs and best_small_ev > 0.0:
            countered = self._is_being_countered()
            if countered and self.rng.random() < 0.30:
                denom = max(1e-6, best_small_ev * 0.35)
            else:
                denom = max(1e-6, best_small_ev * 0.10)
            logits = [math.exp(max(-40.0, (e - best_small_ev) / denom)) for e in small_evs]
            z = sum(logits)
            probs = [x / z for x in logits]
            chosen = small_cands[self._sample_discrete(probs, offset=0)]
            self.last_pred_ev = small_evs[small_cands.index(chosen)]
            return self._clamp(chosen)

        return self._clamp(best_small_bid if best_small_ev > 0.0 else max(1, 100 // n_total))

    def _choose_none_capped_bid(self, round_index: int) -> int:
        if not self.use_dense_ne or not self.bandit_hyps:
            n_est = self.known_n or 5
            return self._sample_analytic_large(n_est)

        if self.known_n == 2 and round_index >= 10 and sum(self.recent_wins) == 0:
            return 1

        if round_index < 2 and self.known_n is not None and self.known_n >= 3:
            if self.known_n in self.ne_cache:
                return self._sample_discrete(self.ne_cache[self.known_n][0])

        idx = self._sample_discrete(self.bandit_post, offset=0)
        return self._clamp(self._sample_from_hypothesis(idx))

    def _choose_none_unbounded_bid(self, round_index: int) -> int:
        self.last_probe_idx = -1
        if self.known_n == 2:
            if round_index >= 12 and sum(self.recent_wins) == 0:
                return 1
            if self.bandit_hyps:
                idx = self._sample_discrete(self.bandit_post, offset=0)
                return self._clamp(self._sample_from_hypothesis(idx))
            return self._clamp(self.rng.randint(1, 50))

        if not self.high_probed_once:
            self.high_probed_once = True
            top_idx = len(self.probe_arms) - 1
            self.last_probe_idx = top_idx
            lo, hi = self.probe_arms[top_idx]
            return self._clamp(self.rng.randint(lo, hi))

        if self.high_won and 0 <= self.winning_probe_idx < len(self.probe_arms):
            t_p = self.probe_trials[self.winning_probe_idx]
            w_p = self.probe_wins[self.winning_probe_idx]
            if t_p >= 1.0 and w_p / t_p >= 0.25 and self.rng.random() < 0.90:
                self.last_probe_idx = self.winning_probe_idx
                lo, hi = self.probe_arms[self.winning_probe_idx]
                return self._clamp(self.rng.randint(lo, hi))

        if round_index >= 12 and round_index % 23 == 0:
            hi_idx = self.rng.randint(0, len(self.probe_arms) - 1)
            self.last_probe_idx = hi_idx
            lo, hi = self.probe_arms[hi_idx]
            return self._clamp(self.rng.randint(lo, hi))

        if self.bandit_hyps:
            idx = self._sample_discrete(self.bandit_post, offset=0)
            return self._clamp(self._sample_from_hypothesis(idx))
        return self._clamp(self.rng.randint(1, 30))

    def bid(self, round_index: int) -> int:
        if self.upper <= 1:
            self.last_bid = 1
            return 1

        if self.coalition_enabled and round_index == 0:
            chosen = _handshake_tag(self.player_id, 0, self.upper)
            self.last_bid = self._clamp(chosen)
            return self.last_bid

        if self.coalition_enabled and round_index == 1 and not self.handshake_done:
            chosen = _handshake_tag(self.player_id, 1, self.upper)
            self.last_bid = self._clamp(chosen)
            return self.last_bid

        if self.coalition_ids:
            planned = self._plan_coalition_bids(round_index)
            self.expected_coalition_bids = planned
            chosen = planned.get(self.player_id, 1)
            self.last_bid = self._clamp(chosen)
            return self.last_bid

        if self.history_vis == HistoryVisibility.FULL:
            chosen = self._choose_full_history_bid(round_index)
        elif self.unbounded:
            chosen = self._choose_none_unbounded_bid(round_index)
        else:
            chosen = self._choose_none_capped_bid(round_index)

        self.last_bid = self._clamp(chosen)
        return self.last_bid

    def on_round_end(self, result: RoundResult) -> None:
        self.rounds_seen += 1
        my_score = result.cumulative_scores.get(self.player_id, self.prev_score)
        delta = my_score - self.prev_score
        self.prev_score = my_score
        won = 1 if delta > 0.0 else 0
        if delta >= 1e50:
            self.banked_huge = True

        self.recent_scores.append(delta)
        self.recent_pred_evs.append(self.last_pred_ev)
        self.recent_wins.append(won)

        if self.history_vis == HistoryVisibility.FULL and result.bids:
            self._update_full_history(result)
        else:
            self._update_bandit(won)

    def _update_full_history(self, result: RoundResult) -> None:
        valid_bids: dict[int, int] = {}
        for pid, val in result.bids.items():
            if isinstance(val, int) and not isinstance(val, bool) and val >= 1:
                valid_bids[pid] = val

        if self.known_n is None and result.bids:
            self.known_n = len(result.bids)
            if self.known_n == 2:
                self.coalition_enabled = False
                self.cand_teammates.clear()
                self.coalition_ids.clear()
            elif self.use_dense_ne and self.known_n not in self.ne_cache:
                self.ne_cache[self.known_n] = _solve_symmetric_ne(
                    self.known_n, self.upper, budget_ops=350_000
                )

        if self.det_snipe_cooldown > 0:
            self.det_snipe_cooldown -= 1

        if self.coalition_enabled and result.round_index == 0:
            if len(result.bids) <= 2:
                self.coalition_enabled = False
                self.handshake_done = True
            else:
                self.cand_teammates = {
                    pid
                    for pid, b in valid_bids.items()
                    if pid != self.player_id
                    and b == _handshake_tag(pid, 0, self.upper)
                }
                if not self.cand_teammates:
                    self.handshake_done = True
        elif self.coalition_enabled and result.round_index == 1 and not self.handshake_done:
            confirmed = {
                pid
                for pid in self.cand_teammates
                if valid_bids.get(pid) == _handshake_tag(pid, 1, self.upper)
            }
            self.handshake_done = True
            self.cand_teammates.clear()
            if confirmed:
                self.coalition_ids = confirmed | {self.player_id}
        elif self.coalition_ids and self.expected_coalition_bids:
            defectors: list[int] = []
            for pid in self.coalition_ids:
                if pid == self.player_id:
                    continue
                exp_b = self.expected_coalition_bids.get(pid)
                if exp_b is not None and valid_bids.get(pid) != exp_b:
                    defectors.append(pid)
            for pid in defectors:
                self.coalition_ids.discard(pid)
                self.blacklisted_ids.add(pid)
            if len(self.coalition_ids) <= 1:
                self.coalition_ids.clear()
            if self.det_snipe_active and result.winner_id is not None:
                if result.winner_id not in self.coalition_ids:
                    self.det_snipe_cooldown = 15
            self.expected_coalition_bids = {}

        opp_counts: Counter[int] = Counter()
        digest = 0
        for pid in sorted(valid_bids.keys()):
            b = valid_bids[pid]
            digest = _splitmix64(digest ^ (pid * 31 + b))
            if pid == self.player_id:
                continue
            opp_counts[b] += 1
            self.opp_counts_all[b] += 1
            dq = self.opp_hist_per_pid.get(pid)
            if dq is None:
                dq = deque(maxlen=60)
                self.opp_hist_per_pid[pid] = dq
            dq.append(b)
            if b >= 10**9:
                self.opp_high_bids_seen.append(b)

        self.last_round_digest = digest
        uniq_opp = [b for b, c in opp_counts.items() if c == 1]
        min_u = min(uniq_opp) if uniq_opp else self.upper + 1
        self.replay_records.append((valid_bids, min_u, opp_counts))

        self.opp_all_seen_rounds += 1
        collided = 1.0 if not uniq_opp else 0.0
        self.opp_collide_ema = 0.90 * self.opp_collide_ema + 0.10 * collided
        if not uniq_opp:
            self.opp_collide_count += 1

    def _update_bandit(self, won: int) -> None:
        if self.unbounded and 0 <= self.last_probe_idx < len(self.probe_arms):
            p_idx = self.last_probe_idx
            self.probe_trials[p_idx] += 1.0
            if won:
                self.probe_wins[p_idx] += 1.0
                self.high_won = True
                if self.winning_probe_idx < 0 or p_idx > self.winning_probe_idx:
                    self.winning_probe_idx = p_idx
            self.last_probe_idx = -1
            return

        if not self.bandit_hyps:
            return

        k = self.last_bid - 1
        h_len = len(self.bandit_hyps[0][2])
        if not (0 <= k < h_len):
            return

        new_post: list[float] = []
        for prior, (_, _, win_p, _) in zip(self.bandit_post, self.bandit_hyps, strict=True):
            wk = win_p[k]
            like = wk if won else (1.0 - wk)
            if like < 0.015:
                like = 0.015
            new_post.append(prior * like)
        z = sum(new_post)
        if z > 0.0:
            n_h = len(new_post)
            eps = 0.015
            self.bandit_post = [(1.0 - eps) * (v / z) + eps / n_h for v in new_post]
