from collections import Counter, deque
from math import log2

from lupi_arena.base import BaseBot
from lupi_arena.types import GameConfig, HistoryVisibility, RoundResult


class AstraHighBot(BaseBot):
    family_name = "astra_high"

    def __init__(self, player_id: int, config: GameConfig, seed: int) -> None:
        super().__init__(player_id, config, seed)
        self.limit = int(config.max_value) if config.max_value is not None else 10**150
        self.players = config.num_players
        self.team = [player_id]
        self.assignment: dict[int, int] = {}
        self.history: deque[Counter[int]] = deque(maxlen=48)
        self.signal_round = 0 if self.players is not None else 1
        self.score = 0.0
        self.last = 1
        self.duel_target = 1
        self.arm = 1
        grid = (1, 2, 3, 4, 5, 6, 7, 8, 10, 13, 17, 22, 29, 38, 50, 66)
        self.arms = [x for x in grid if x <= 4 * self.limit // 5] + [self.limit]
        self.wins = dict.fromkeys(self.arms, 0.0)
        self.losses = dict.fromkeys(self.arms, 0.0)

    def bid(self, round_index: int) -> int:
        if self.limit == 1:
            return 1
        if self.config.history_visibility == HistoryVisibility.FULL:
            return self._informed_bid(round_index)
        self.last = self._blind_bid(round_index)
        return self.last

    def _blind_bid(self, round_index: int) -> int:
        """Sample win probabilities from discounted beta posteriors."""
        if self.players == 2:
            return self.duel_target
        if round_index == 0 and self.players is None:
            return 1

        players = self.players or 5
        best = -1.0
        for value in self.arms:
            if value == self.limit and value > 12:
                prior = 0.06 if players == 3 else 0.025
                strength = 12
                reward = min(value, 240)
            else:
                prior = 0.55 / value
                strength = 6
                reward = value
            probability = self.rng.betavariate(
                prior * strength + self.wins[value], (1 - prior) * strength + self.losses[value]
            )
            estimate = reward * probability
            if estimate > best:
                best = estimate
                self.arm = value

        if self.arm == self.limit and self.limit > 12:
            return self.limit - self.rng.randrange(1, self.limit // 5 + 1)
        spread = self.arm // 8
        return min(self.limit, self.arm + self.rng.randint(-spread, spread))

    def _record_outcome(self, result: RoundResult) -> None:
        score = result.cumulative_scores[self.player_id]
        if self.score + self.last == self.score:
            self.score = score
            return
        won = score > self.score
        self.score = score
        if self.players == 2:
            if won:
                self.duel_target = min(self.limit, self.last + max(1, self.last // 4))
            else:
                self.duel_target = max(1, self.last // 2)
            return
        for value in self.arms:
            self.wins[value] *= 0.99
            self.losses[value] *= 0.99
            if won and value < self.arm:
                self.wins[value] += 0.35
            elif not won and value > self.arm:
                self.losses[value] += 0.2
        if won:
            self.wins[self.arm] += 1
        else:
            self.losses[self.arm] += 1

    def _signaling(self, round_index: int) -> bool:
        return (
            self.config.allow_signaling
            and self.players is not None
            and self.players > 2
            and self.limit >= 12
            and round_index == self.signal_round
            and self.config.num_rounds > round_index + 2
        )

    def _signal(self, player_id: int) -> int:
        return self.limit - (17 * player_id + 7) % (self.limit // 3)

    def on_round_end(self, result: RoundResult) -> None:
        if self.limit == 1:
            return
        if self.config.history_visibility != HistoryVisibility.FULL:
            self._record_outcome(result)
            return

        self.players = len(result.bids)
        if self._signaling(result.round_index):
            self.team = [
                pid
                for pid, bid in result.bids.items()
                if pid == self.player_id or bid == self._signal(pid)
            ]
            self.history.clear()
        elif len(self.team) > 1:
            self.team = [
                pid
                for pid in self.team
                if pid == self.player_id or result.bids[pid] == self.assignment[pid]
            ]
        self.team.sort(key=lambda pid: (result.cumulative_scores[pid], pid))
        self.history.append(
            Counter(
                int(bid)
                for pid, bid in result.bids.items()
                if pid not in self.team and bid is not None
            )
        )

    def _informed_bid(self, round_index: int) -> int:
        if self._signaling(round_index):
            return self._signal(self.player_id)
        if not self.history:
            return 1
        if self.players == 2 and 1 in self.history[-1]:
            return 1
        samples = list(self.history)
        if len(self.team) == 1 and len(samples) > 8:
            samples = self.rng.choices(samples, k=24) + samples[-6:]
        else:
            samples += samples[-6:]
        plan = self._best_plan(samples)
        if len(plan) == 1:
            return plan[0]
        self.assignment = dict(zip(self.team, plan, strict=True))
        return self.assignment[self.player_id]

    def _utility(self, value: int) -> float:
        if value <= 100:
            return float(value)
        return min(value, 100 + log2(value / 100) + 200 * (value / self.limit))

    def _replay_masks(self, samples: list[Counter[int]]) -> tuple[dict[int, int], dict[int, int]]:
        """Keep one bit per replay up to the first singleton the team cannot cover."""
        occupied: dict[int, int] = {}
        unique: dict[int, int] = {}
        for index, counts in enumerate(samples):
            bit = 1 << index
            singles = 0
            for value in sorted(counts):
                occupied[value] = occupied.get(value, 0) | bit
                if counts[value] == 1:
                    unique[value] = unique.get(value, 0) | bit
                    singles += 1
                    if singles > len(self.team):
                        break
        return occupied, unique

    def _best_plan(self, samples: list[Counter[int]]) -> tuple[int, ...]:
        """Scan bids in ascending order, retaining the most promising partial plans."""
        seats = len(self.team)
        occupied, unique = self._replay_masks(samples)
        candidates = {1, self.limit, self.limit - 1}
        candidates.update(occupied)
        candidates.update(x - 1 for x in occupied if x > 1)
        penalty = min(2.0, seats / max(1, (self.players or 1) - seats))
        alive = (1 << len(samples)) - 1
        states = {(alive, seats): (0.0, ())}
        best = float("-inf")
        choice = (1,) * seats
        for value in sorted(candidates):
            price = self._utility(value)
            present = occupied.get(value, 0)
            single = unique.get(value, 0)
            next_states = {}
            for (live, free), (score, plan) in states.items():
                lost = live & single
                empty = live & ~present
                options = []
                if value < self.limit or free == 0:
                    options.append((0, live ^ lost, score - price * penalty * lost.bit_count()))
                if free and (empty or lost or value == self.limit):
                    options.append((1, live ^ empty, score + price * empty.bit_count()))
                if free >= 3 and (value == 1 or (lost and empty)):
                    options.append((2, live, score))
                if value == self.limit and free >= 2:
                    options.append((free, live, score))
                for used, remaining, total in options:
                    bids = plan + (value,) * used
                    left = free - used
                    if not remaining or value == self.limit:
                        if value == self.limit and left:
                            if len(set(bids)) == len(bids):
                                continue
                            filler = next(x for x in bids if bids.count(x) >= 2)
                        else:
                            filler = self.limit
                        if total > best:
                            best = total
                            choice = bids + (filler,) * left
                        continue
                    key = remaining, left
                    if key not in next_states or total > next_states[key][0]:
                        next_states[key] = total, bids
            if len(next_states) > 16:

                def priority(item, price=price):
                    (live, free), (score, _) = item
                    return score + live.bit_count() * min(price + free, 12) * bool(free)

                states = dict(sorted(next_states.items(), key=priority, reverse=True)[:16])
            else:
                states = next_states
            if not states:
                break
        return self._prioritize(choice, alive, occupied, unique)

    def _prioritize(
        self,
        plan: tuple[int, ...],
        live: int,
        occupied: dict[int, int],
        unique: dict[int, int],
    ) -> tuple[int, ...]:
        """Give bids with the largest replayed earnings to the lowest-scoring seats."""
        if len(plan) == 1:
            return plan
        counts = Counter(plan)
        earnings = dict.fromkeys(plan, 0)
        for value in sorted(unique.keys() | counts.keys()):
            if value not in counts:
                live &= ~unique[value]
            elif counts[value] == 1:
                wins = live & ~occupied.get(value, 0)
                earnings[value] = value * wins.bit_count()
                live ^= wins
            if not live:
                break
        return tuple(sorted(plan, key=earnings.get, reverse=True))
