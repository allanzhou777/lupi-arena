from __future__ import annotations

import math
from collections import Counter

from lupi_arena.base import BaseBot
from lupi_arena.types import GameConfig, HistoryVisibility, RoundResult

MASK_64 = 0xFFFFFFFFFFFFFFFF
FAMILY_SALT = 0x50A2E7568161
MAX_UNBOUNDED_BID = 10**150
JACKPOT_THRESHOLD = 10**90
SIGNATURE_BASE = 10**100
SNIPE_BASE = 10**120
UNDERCUT_FLOOR = 10**40
LOCK_LOW = 10**6
LOCK_HIGH = 10**9
UTILITY_CEILING = 1000
HANDSHAKE_ROUNDS = 2
HISTORY_WINDOW = 60
JOINT_PROFILES = 24
SYNTHETIC_PROFILES = 48
PROFILE_DRAW_BUDGET = 480
UTILITY_EXPONENT = 0.5
PRIOR_PSEUDOCOUNT = 2.0
SOLO_TEMPERATURE = 0.12
MAX_CANDIDATES = 32
MAX_OPTIMIZED_CLONES = 8
ASSUMED_PLAYERS = 5
MODEL_SUPPORT = 40
EVIDENCE_DISCOUNT = 0.99
MODEL_PSEUDOCOUNT = 3.0
BLIND_TEMPERATURE = 0.12
MASKED_RIVAL_COUNTS = (1, 2, 4, 9, 19)
COVERAGE_THRESHOLD = 0.02
DUEL_BELIEF_THRESHOLD = 0.5
UNIT_PROBE_ROUNDS = 8


def _mix(*values: int) -> int:
    state = FAMILY_SALT
    for value in values:
        state = (state + (value & MASK_64) + 0x9E3779B97F4A7C15) & MASK_64
        state = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & MASK_64
        state = ((state ^ (state >> 27)) * 0x94D049BB133111EB) & MASK_64
        state ^= state >> 31
    return state


def _unique_lowest_odds(weights: list[float], rivals: int) -> tuple[list[float], float]:
    choose = [[math.comb(a, b) for b in range(a + 1)] for a in range(rivals + 1)]
    placed = [1.0] + [0.0] * rivals
    remaining = 1.0
    odds = []
    for weight in weights:
        remaining = max(0.0, remaining - weight)
        above = [remaining ** (rivals - k) for k in range(rivals + 1)]
        odds.append(sum(choose[rivals][k] * placed[k] * above[k] for k in range(rivals + 1)))
        powers = [weight**j for j in range(rivals + 1)]
        placed = [
            placed[k] + sum(choose[k][j] * powers[j] * placed[k - j] for j in range(2, k + 1))
            for k in range(rivals + 1)
        ]
    return odds, min(1.0, placed[rivals])


def _field_shapes(rivals: int, support: int) -> list[list[float]]:
    def normalized(raw: list[float]) -> list[float]:
        total = sum(raw)
        return [0.97 * value / total + 0.03 / support for value in raw]

    def geometric(mean: float) -> list[float]:
        ratio = mean / (mean + 1.0)
        return normalized([ratio**i for i in range(support)])

    def flat(width: int) -> list[float]:
        return normalized([1.0 if i < width else 0.0 for i in range(support)])

    narrow = min(support, rivals + 2)
    heavy = [0.65 * (i < narrow) / narrow + 0.35 / ((i + 1) * 4.5) for i in range(support)]
    return [
        flat(1),
        geometric(0.15 * rivals),
        geometric(0.35 * rivals + 0.5),
        geometric(0.7 * rivals + 1.0),
        geometric(1.5 * rivals + 2.0),
        flat(narrow),
        flat(support),
        normalized(heavy),
    ]


class _FieldModel:
    def __init__(self, rival_counts: tuple[int, ...], cap: int | None) -> None:
        support = MODEL_SUPPORT if cap is None else min(cap, MODEL_SUPPORT)
        self.rival_counts = rival_counts
        self.arms = list(range(1, support + 1))
        if cap is not None and cap > support:
            self.arms.append(cap)
        self.odds: list[list[float]] = []
        self.openness: list[float] = []
        for rivals in rival_counts:
            for shape in _field_shapes(rivals, support):
                odds, open_odds = _unique_lowest_odds(shape, rivals)
                if len(self.arms) > support:
                    odds.append(open_odds)
                self.odds.append(odds)
                self.openness.append(open_odds)
        self.evidence = [0.0] * len(self.odds)
        self.wins = [0.0] * len(self.arms)
        self.tries = [0.0] * len(self.arms)

    def beliefs(self) -> list[float]:
        top = max(self.evidence)
        weights = [math.exp(value - top) for value in self.evidence]
        total = sum(weights)
        return [weight / total for weight in weights]

    def record(self, value: int, won: bool) -> None:
        if value not in self.arms:
            return
        index = self.arms.index(value)
        for h, odds in enumerate(self.odds):
            chance = min(0.995, max(0.005, odds[index]))
            self.evidence[h] = self.evidence[h] * EVIDENCE_DISCOUNT + math.log(
                chance if won else 1.0 - chance
            )
        self.wins = [count * EVIDENCE_DISCOUNT for count in self.wins]
        self.tries = [count * EVIDENCE_DISCOUNT for count in self.tries]
        self.wins[index] += won
        self.tries[index] += 1.0

    def values(self) -> list[float]:
        beliefs = self.beliefs()
        results = []
        for i, arm in enumerate(self.arms):
            prior = sum(b * odds[i] for b, odds in zip(beliefs, self.odds, strict=True))
            chance = (MODEL_PSEUDOCOUNT * prior + self.wins[i]) / (
                MODEL_PSEUDOCOUNT + self.tries[i]
            )
            results.append(chance * min(arm, UTILITY_CEILING) ** UTILITY_EXPONENT)
        return results

    def duel_belief(self) -> float:
        beliefs = self.beliefs()
        return sum(beliefs[: len(beliefs) // len(self.rival_counts)])

    def open_odds(self) -> float:
        return sum(b * o for b, o in zip(self.beliefs(), self.openness, strict=True))


class _Profile:
    __slots__ = ("counts", "family", "uniques")

    def __init__(self, bids: list[int]) -> None:
        counts: dict[int, int] = {}
        for value in bids:
            counts[value] = counts.get(value, 0) + 1
        self.counts = counts
        self.uniques = sorted(value for value, count in counts.items() if count == 1)
        self.family: set[int] = set()

    def add(self, value: int) -> None:
        count = self.counts.get(value, 0)
        self.counts[value] = count + 1
        if count == 0:
            self.family.add(value)
            self.uniques.append(value)
            self.uniques.sort()
        elif count == 1:
            self.family.discard(value)
            self.uniques.remove(value)


class Sonnet56HighBot(BaseBot):
    family_name = "sonnet_5_6_high"

    def __init__(self, player_id: int, config: GameConfig, seed: int) -> None:
        super().__init__(player_id, config, seed)
        self.cap = int(config.max_value) if config.max_value is not None else None
        self.players = config.num_players
        self.full_history = config.history_visibility == HistoryVisibility.FULL
        self.history: list[dict[int, int]] = []
        self.scores: dict[int, float] = {}
        self.own_score = 0.0
        self.clones: set[int] = {player_id}
        self.plan: dict[int, int] = {}
        self.signature_rounds: list[int] = []
        self.last_bid = 1
        self.unit_wins = 0
        self.field: _FieldModel | None = None
        if not self.full_history and self.players != 2:
            counts = MASKED_RIVAL_COUNTS if self.players is None else (self.players - 1,)
            self.field = _FieldModel(counts, self.cap)

    def bid(self, round_index: int) -> int:
        self.plan = {}
        if self.players == 2:
            choice = self._duel_bid()
        elif self.full_history:
            choice = self._observed_bid(round_index)
        else:
            choice = self._blind_bid(round_index)
        self.last_bid = self._clamp(choice)
        return self.last_bid

    def on_round_end(self, result: RoundResult) -> None:
        new_score = float(result.cumulative_scores.get(self.player_id, self.own_score))
        gained = new_score - self.own_score
        self.own_score = new_score
        if self.full_history:
            self._record_round(result)
        elif self.field is not None:
            self.unit_wins += self.last_bid == 1 and gained > 0
            self.field.record(self.last_bid, gained > 0)

    def _record_round(self, result: RoundResult) -> None:
        bids = {pid: int(value) for pid, value in result.bids.items() if value is not None}
        self.history.append(bids)
        self.scores = {pid: float(score) for pid, score in result.cumulative_scores.items()}
        if self.players is None:
            self.players = len(result.bids)
        for pid, expected in self.plan.items():
            if pid != self.player_id and bids.get(pid) != expected:
                self.clones.discard(pid)
        handshake_done = len(self.signature_rounds) == HANDSHAKE_ROUNDS
        if handshake_done and self.signature_rounds[-1] == result.round_index:
            self._identify_clones()

    def _identify_clones(self) -> None:
        candidates = set(self.scores)
        for round_index in self.signature_rounds:
            bids = self.history[round_index]
            candidates = {
                pid for pid in candidates if bids.get(pid) == self._signature(pid, round_index)
            }
        self.clones = candidates | {self.player_id}

    def _clamp(self, value: int) -> int:
        upper = self.cap if self.cap is not None else MAX_UNBOUNDED_BID
        return max(1, min(upper, int(value)))

    def _signature(self, player_id: int, round_index: int) -> int:
        token = _mix(player_id, round_index)
        if self.cap is None:
            return SIGNATURE_BASE + token % 10**18
        low = self.cap // 2 + 1
        return low + token % (self.cap - low + 1)

    def _can_signal(self) -> bool:
        return self.config.allow_signaling and (self.cap is None or self.cap >= 8)

    def _duel_bid(self) -> int:
        if not self.full_history or not self.history:
            return 1
        rivals = [pid for pid in self.scores if pid != self.player_id]
        if not rivals:
            return 1
        rival = rivals[0]
        lead = int(self.scores.get(self.player_id, 0.0) - self.scores.get(rival, 0.0))
        if lead <= 1:
            return 1
        recent = [bids[rival] for bids in self.history[-HISTORY_WINDOW:] if rival in bids]
        if not recent:
            return 1
        ceiling = lead if self.cap is None else min(lead, self.cap)
        options = {1}
        for value in recent[-12:] + [min(recent)]:
            options.add(max(1, min(ceiling, value - 1)))

        def margin(value: int) -> float:
            total = 0.0
            for index, other in enumerate(recent):
                weight = 1.0 + index / len(recent)
                if value < other:
                    total += weight * min(value, UTILITY_CEILING)
                elif other < value:
                    total -= weight * min(other, UTILITY_CEILING)
            total -= (min(value, UTILITY_CEILING) if value > 1 else 0) * 2.0
            return total

        return max(sorted(options), key=margin)

    def _observed_bid(self, round_index: int) -> int:
        masked_opening = self.config.num_players is None
        if masked_opening and round_index == 0:
            return 1
        if self._can_signal() and len(self.signature_rounds) < HANDSHAKE_ROUNDS:
            self.signature_rounds.append(round_index)
            return self._signature(self.player_id, round_index)
        if not self.history:
            return self._opening_bid()
        clones = sorted(pid for pid in self.clones if pid in self.scores)
        if len(clones) > 1:
            return self._team_bid(round_index, clones)
        return self._solo_bid()

    def _opening_bid(self) -> int:
        players = self.players or ASSUMED_PLAYERS
        if self.cap is None:
            return SNIPE_BASE + self.rng.randrange(SNIPE_BASE)
        return self._prior_draw(players)

    def _prior_draw(self, players: int) -> int:
        roll = self.rng.random()
        if roll < 0.75:
            value = 1 + int(self.rng.expovariate(1.0 / (0.3 * players + 1.0)))
        else:
            ceiling = self.cap if self.cap is not None else 100
            value = int(math.exp(self.rng.random() * math.log(ceiling + 1.0)))
        return self._clamp(value)

    def _profiles(self, rivals: list[int]) -> list[_Profile]:
        players = self.players or ASSUMED_PLAYERS
        recent = self.history[-HISTORY_WINDOW:]
        pools = [[bids[pid] for bids in recent if pid in bids] for pid in rivals]
        profiles = [
            _Profile([bids[pid] for pid in rivals if pid in bids])
            for bids in self.history[-JOINT_PROFILES:]
        ]
        uniform = self.rng.random
        synthetic = min(SYNTHETIC_PROFILES, PROFILE_DRAW_BUDGET // max(1, len(rivals)) + 8)
        for _ in range(synthetic):
            draw = []
            for pool in pools:
                size = len(pool)
                if uniform() * (size + PRIOR_PSEUDOCOUNT) < size:
                    draw.append(pool[int(uniform() * size)])
                else:
                    draw.append(self._prior_draw(players))
            profiles.append(_Profile(draw))
        return profiles

    def _candidates(self, profiles: list[_Profile]) -> list[int]:
        players = self.players or ASSUMED_PLAYERS
        ceiling = self.cap if self.cap is not None else MAX_UNBOUNDED_BID
        low_limit = min(ceiling, players + 6)
        chosen = set(range(1, low_limit + 1))
        edges: Counter[int] = Counter()
        for profile in profiles:
            if profile.uniques:
                first = profile.uniques[0]
                below = first - 1
                while below > 0 and below in profile.counts:
                    below -= 1
                if below > low_limit:
                    edges[below] += 1
                if first > low_limit:
                    edges[first] += 1
        room = MAX_CANDIDATES - len(chosen) - 1
        for value, _ in edges.most_common(max(0, room)):
            chosen.add(value)
        if self.cap is not None:
            chosen.update((self.cap, max(1, self.cap // 2)))
        return sorted(chosen)

    def _values(
        self,
        profiles: list[_Profile],
        candidates: list[int],
        family_size: int,
        rival_count: int,
    ) -> list[float]:
        gain_weight = 1.0 / family_size
        loss_weight = 1.0 / max(1, rival_count)
        states = []
        for profile in profiles:
            uniques = profile.uniques
            first = uniques[0] if uniques else 0
            second = uniques[1] if len(uniques) > 1 else 0
            states.append(
                (
                    profile.counts,
                    first,
                    self._payoff(first, first in profile.family, gain_weight, loss_weight),
                    self._payoff(second, second in profile.family, gain_weight, loss_weight),
                )
            )
        totals = []
        for value in candidates:
            own = min(value, UTILITY_CEILING) ** UTILITY_EXPONENT * gain_weight
            total = 0.0
            for counts, first, held, promoted in states:
                if value not in counts:
                    total += own if not first or value < first else held
                elif value == first and counts[value] == 1:
                    total += promoted
                else:
                    total += held
            totals.append(total / len(states))
        return totals

    def _payoff(self, winner: int, ours: bool, gain_weight: float, loss_weight: float) -> float:
        amount = min(winner, UTILITY_CEILING) ** UTILITY_EXPONENT
        return amount * gain_weight if ours else -amount * loss_weight

    def _solo_bid(self) -> int:
        rivals = sorted(pid for pid in self.scores if pid != self.player_id)
        if not rivals:
            return 1
        profiles = self._profiles(rivals)
        if self.cap is None:
            jackpot_bid = self._jackpot_policy(rivals, profiles)
            if jackpot_bid is not None:
                return jackpot_bid
        candidates = self._candidates(profiles)
        values = self._values(profiles, candidates, 1, len(rivals))
        best = max(values)
        spread = best - min(values)
        if spread <= 0:
            return self._prior_draw(self.players or ASSUMED_PLAYERS)
        temperature = SOLO_TEMPERATURE * max(abs(best), 0.05)
        weights = [math.exp(max(-30.0, (value - best) / temperature)) for value in values]
        return self.rng.choices(candidates, weights=weights)[0]

    def _locked(self, family: set[int]) -> bool:
        ours = max((self.scores.get(pid, 0.0) for pid in family), default=0.0)
        theirs = max(
            (score for pid, score in self.scores.items() if pid not in family), default=0.0
        )
        return ours >= JACKPOT_THRESHOLD and ours > theirs

    def _lock_value(self) -> int:
        return self.rng.randrange(LOCK_LOW, LOCK_HIGH)

    def _snipe_value(self, rivals: list[int]) -> int:
        leader = max((self.scores.get(pid, 0.0) for pid in rivals), default=0.0)
        if leader >= JACKPOT_THRESHOLD:
            target = int(leader) * 4
            return min(MAX_UNBOUNDED_BID, target + self.rng.randrange(max(1, target // 4)))
        rival_snipes = [
            bids[pid]
            for bids in self.history[-HISTORY_WINDOW:]
            for pid in rivals
            if bids.get(pid, 0) >= UNDERCUT_FLOOR
        ]
        if rival_snipes:
            anchor = max(UNDERCUT_FLOOR, min(rival_snipes) // 2)
            return anchor - self.rng.randrange(max(1, anchor // 4))
        return SNIPE_BASE + self.rng.randrange(SNIPE_BASE)

    def _jackpot_policy(self, rivals: list[int], profiles: list[_Profile]) -> int | None:
        if self._locked({self.player_id}):
            return self._lock_value()
        covered = sum(
            1
            for profile in profiles
            if not profile.uniques
            or (len(profile.uniques) == 1 and profile.uniques[0] < UNDERCUT_FLOOR)
        )
        openness = covered / len(profiles)
        rate = min(0.6, 0.15 + 2.0 * openness) if openness > COVERAGE_THRESHOLD else 0.05
        if self.rng.random() < rate:
            return self._snipe_value(rivals)
        return None

    def _team_bid(self, round_index: int, clones: list[int]) -> int:
        self.rng.seed(_mix(round_index, *clones))
        bids = self._team_plan(clones)
        order = list(clones)
        self.rng.shuffle(order)
        self.plan = {pid: self._clamp(value) for pid, value in zip(order, bids, strict=True)}
        choice = self.plan[self.player_id]
        self.rng.seed(_mix(self.seed, round_index))
        return choice

    def _team_plan(self, clones: list[int]) -> list[int]:
        size = len(clones)
        rivals = sorted(pid for pid in self.scores if pid not in self.clones)
        if not rivals:
            top = self.cap if self.cap is not None else SNIPE_BASE + self.rng.randrange(SNIPE_BASE)
            return [top] + [1] * (size - 1)
        profiles = self._profiles(rivals)
        bids: list[int] = []
        if self.cap is None:
            if self._locked(set(self.clones)):
                return [self._lock_value() for _ in range(size)]
            if self._coverage(profiles, size - 1) >= COVERAGE_THRESHOLD:
                self._commit(profiles, bids, self._snipe_value(rivals))
        candidates = self._candidates(profiles)
        while len(bids) < min(size, MAX_OPTIMIZED_CLONES):
            values = self._values(profiles, candidates, size, len(rivals))
            best = max(values)
            slack = 0.03 * abs(best) + 1e-9
            pool = [c for c, v in zip(candidates, values, strict=True) if v >= best - slack]
            self._commit(profiles, bids, self.rng.choice(pool))
        while len(bids) < size:
            bids.append(self.cap if self.cap is not None else self._snipe_value(rivals))
        return bids

    def _commit(self, profiles: list[_Profile], bids: list[int], value: int) -> None:
        bids.append(value)
        for profile in profiles:
            profile.add(value)

    def _coverage(self, profiles: list[_Profile], blockers: int) -> float:
        frequency: Counter[int] = Counter()
        for profile in profiles:
            frequency.update(value for value in profile.uniques if value < UNDERCUT_FLOOR)
        blocked = {value for value, _ in frequency.most_common(blockers)}
        covered = sum(1 for profile in profiles if blocked.issuperset(profile.uniques))
        return covered / len(profiles)

    def _blind_bid(self, round_index: int) -> int:
        field = self.field
        if field is None:
            return 1
        if self.players is None and self._looks_like_duel(field, round_index):
            return 1
        if self.cap is None:
            if self.own_score >= JACKPOT_THRESHOLD:
                return self._lock_value()
            openness = field.open_odds()
            if self.rng.random() < min(0.4, max(0.08, 1.5 * openness)):
                return SNIPE_BASE + self.rng.randrange(SNIPE_BASE)
        values = field.values()
        best = max(values)
        temperature = BLIND_TEMPERATURE * max(best, 0.05)
        weights = [math.exp(max(-30.0, (value - best) / temperature)) for value in values]
        return self.rng.choices(field.arms, weights=weights)[0]

    def _looks_like_duel(self, field: _FieldModel, round_index: int) -> bool:
        if round_index >= UNIT_PROBE_ROUNDS and not self.unit_wins:
            return False
        return field.duel_belief() > DUEL_BELIEF_THRESHOLD
