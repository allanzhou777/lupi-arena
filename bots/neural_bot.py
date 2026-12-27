from __future__ import annotations

import math
from dataclasses import dataclass

from lupi_arena.base import BaseBot
from lupi_arena.types import GameConfig, GameMode, RoundResult


@dataclass
class MLPWeights:
    w1: list[list[float]]
    b1: list[float]
    w2: list[list[float]]
    b2: list[float]

    def clone(self) -> MLPWeights:
        return MLPWeights(
            w1=[row[:] for row in self.w1],
            b1=self.b1[:],
            w2=[row[:] for row in self.w2],
            b2=self.b2[:],
        )


class OnlineNeuralBot(BaseBot):
    family_name = "baseline_neural"

    INPUT_DIM = 8
    HIDDEN_DIM = 16
    NUM_ACTIONS = 14

    def __init__(
        self,
        player_id: int,
        config: GameConfig,
        seed: int,
        initial_weights: MLPWeights | None = None,
        learning_rate: float = 0.04,
        entropy_coef: float = 0.02,
    ) -> None:
        super().__init__(player_id, config, seed)
        self._lr = learning_rate
        self._entropy_coef = entropy_coef
        self._est_n = config.num_players if config.num_players is not None else 5
        self._unbounded_ceiling = 100.0
        self.weights = initial_weights.clone() if initial_weights is not None else self._init_weights()

        self._reward_baseline = 0.0
        self._last_features: list[float] | None = None
        self._last_hidden: list[float] | None = None
        self._last_probs: list[float] | None = None
        self._last_action_idx: int | None = None
        self._last_own_score = 0.0
        self._recent_wins: list[float] = []
        self._recent_winning_bids: list[float] = []
        self._recent_collision_rate: list[float] = []

    def _init_weights(self) -> MLPWeights:
        scale1 = math.sqrt(2.0 / (self.INPUT_DIM + self.HIDDEN_DIM))
        scale2 = math.sqrt(2.0 / (self.HIDDEN_DIM + self.NUM_ACTIONS))
        w1 = [
            [self.rng.gauss(0.0, scale1) for _ in range(self.INPUT_DIM)]
            for _ in range(self.HIDDEN_DIM)
        ]
        b1 = [0.0] * self.HIDDEN_DIM
        w2 = [
            [self.rng.gauss(0.0, scale2) for _ in range(self.HIDDEN_DIM)]
            for _ in range(self.NUM_ACTIONS)
        ]
        b2 = [0.35 - 0.05 * i for i in range(self.NUM_ACTIONS)]
        b2[-1] = 0.15
        return MLPWeights(w1=w1, b1=b1, w2=w2, b2=b2)

    def _effective_cap(self) -> float:
        return (
            float(self.config.max_value)
            if self.config.max_value is not None
            else self._unbounded_ceiling
        )

    def _action_to_bid(self, action_idx: int) -> int | float:
        cap = self._effective_cap()
        if self.config.mode == GameMode.INTEGER:
            max_int = max(1, int(cap))
            if action_idx < 9:
                return min(max_int, action_idx + 1)
            frac = (action_idx - 8) / (self.NUM_ACTIONS - 9)
            val = round(9.0 * ((max(10.0, float(max_int)) / 9.0) ** frac))
            return max(1, min(max_int, int(val)))

        tiny = (
            self.config.float_quantization
            if self.config.float_quantization is not None
            else math.nextafter(0.0, 1.0)
        )
        if action_idx == 0:
            return tiny
        if action_idx == self.NUM_ACTIONS - 1:
            return cap
        frac = action_idx / (self.NUM_ACTIONS - 1)
        log_lo = math.log(max(1e-6, tiny))
        log_hi = math.log(max(1e-5, cap))
        val = math.exp(log_lo + frac * (log_hi - log_lo))
        if self.config.float_quantization is None:
            val *= self.rng.uniform(0.97, 1.03)
        return max(tiny, min(cap, val))

    def _extract_features(self, round_index: int) -> list[float]:
        cap = max(1.0, self._effective_cap())
        progress = round_index / max(1, self.config.num_rounds)
        win_rate = sum(self._recent_wins) / max(1, len(self._recent_wins))
        mean_wb = (
            sum(self._recent_winning_bids) / max(1, len(self._recent_winning_bids))
            if self._recent_winning_bids
            else 1.0
        )
        last_wb = self._recent_winning_bids[-1] if self._recent_winning_bids else 1.0
        coll_rate = (
            sum(self._recent_collision_rate) / max(1, len(self._recent_collision_rate))
            if self._recent_collision_rate
            else 0.3
        )
        return [
            progress,
            math.log1p(self._est_n) / 3.5,
            win_rate,
            math.log1p(max(0.0, mean_wb)) / math.log1p(cap),
            math.log1p(max(0.0, last_wb)) / math.log1p(cap),
            coll_rate,
            1.0 if self.config.mode == GameMode.FLOAT else 0.0,
            (self._last_action_idx / (self.NUM_ACTIONS - 1))
            if self._last_action_idx is not None
            else 0.5,
        ]

    def _forward(self, x: list[float]) -> tuple[list[float], list[float]]:
        h = [
            math.tanh(
                self.weights.b1[j]
                + sum(self.weights.w1[j][i] * x[i] for i in range(self.INPUT_DIM))
            )
            for j in range(self.HIDDEN_DIM)
        ]
        logits = [
            self.weights.b2[k]
            + sum(self.weights.w2[k][j] * h[j] for j in range(self.HIDDEN_DIM))
            for k in range(self.NUM_ACTIONS)
        ]
        m = max(logits)
        exps = [math.exp(z - m) for z in logits]
        s = sum(exps)
        probs = [e / s for e in exps]
        return h, probs

    def bid(self, round_index: int) -> int | float:
        x = self._extract_features(round_index)
        h, probs = self._forward(x)

        r = self.rng.random()
        acc = 0.0
        chosen_idx = self.NUM_ACTIONS - 1
        for idx, p in enumerate(probs):
            acc += p
            if r <= acc:
                chosen_idx = idx
                break

        self._last_features = x
        self._last_hidden = h
        self._last_probs = probs
        self._last_action_idx = chosen_idx
        return self._action_to_bid(chosen_idx)

    def _update_policy(self, reward: float) -> None:
        if (
            self._last_features is None
            or self._last_hidden is None
            or self._last_probs is None
            or self._last_action_idx is None
        ):
            return

        cap = max(1.0, self._effective_cap())
        scaled_reward = math.log1p(max(0.0, reward)) / math.log1p(cap)
        advantage = scaled_reward - self._reward_baseline
        self._reward_baseline = 0.9 * self._reward_baseline + 0.1 * scaled_reward

        x = self._last_features
        h = self._last_hidden
        probs = self._last_probs
        a = self._last_action_idx

        entropy = -sum(p * math.log(max(1e-12, p)) for p in probs)
        dlogits = [0.0] * self.NUM_ACTIONS
        for k in range(self.NUM_ACTIONS):
            pg_grad = ((1.0 if k == a else 0.0) - probs[k]) * advantage
            ent_grad = -self._entropy_coef * probs[k] * (math.log(max(1e-12, probs[k])) + entropy)
            dlogits[k] = max(-1.0, min(1.0, pg_grad + ent_grad))

        dh = [0.0] * self.HIDDEN_DIM
        for k in range(self.NUM_ACTIONS):
            g = dlogits[k]
            self.weights.b2[k] += self._lr * g
            for j in range(self.HIDDEN_DIM):
                dh[j] += g * self.weights.w2[k][j]
                self.weights.w2[k][j] += self._lr * g * h[j]

        for j in range(self.HIDDEN_DIM):
            dtanh = dh[j] * (1.0 - h[j] * h[j])
            self.weights.b1[j] += self._lr * dtanh
            for i in range(self.INPUT_DIM):
                self.weights.w1[j][i] += self._lr * dtanh * x[i]

    def on_round_end(self, result: RoundResult) -> None:
        new_score = result.cumulative_scores.get(self.player_id, self._last_own_score)
        round_reward = max(0.0, new_score - self._last_own_score)
        self._last_own_score = new_score

        self._recent_wins.append(1.0 if round_reward > 0 else 0.0)
        if len(self._recent_wins) > 25:
            self._recent_wins.pop(0)

        if result.winning_bid is not None:
            wb = float(result.winning_bid)
            self._recent_winning_bids.append(wb)
            if len(self._recent_winning_bids) > 25:
                self._recent_winning_bids.pop(0)
            if self.config.max_value is None and wb > 0:
                self._unbounded_ceiling = max(self._unbounded_ceiling, min(1e6, wb * 1.5))

        if result.bids:
            self._est_n = len(result.bids)
        elif result.anonymous_bids:
            self._est_n = len(result.anonymous_bids)

        if result.anonymous_bids:
            n_total = len(result.anonymous_bids)
            n_unique = len(set(result.anonymous_bids))
            coll_frac = 1.0 - (n_unique / max(1, n_total))
            self._recent_collision_rate.append(coll_frac)
            if len(self._recent_collision_rate) > 25:
                self._recent_collision_rate.pop(0)

        self._update_policy(round_reward)


def _make_trained_seat_cls(
    shared_weights: MLPWeights,
    collector: list[OnlineNeuralBot],
) -> type[OnlineNeuralBot]:
    class _TrainedSeat(OnlineNeuralBot):
        family_name = "baseline_neural_train"

        def __init__(self, player_id: int, config: GameConfig, seed: int) -> None:
            super().__init__(
                player_id=player_id,
                config=config,
                seed=seed,
                initial_weights=shared_weights,
            )
            collector.append(self)

    return _TrainedSeat


def train_self_play(
    config: GameConfig,
    episodes: int = 30,
    seed: int = 0,
) -> MLPWeights:
    from lupi_arena.engine import run_match

    if config.num_players is None:
        raise ValueError("train_self_play requires config.num_players to be set")

    base_bot = OnlineNeuralBot(player_id=0, config=config.for_bot_view(), seed=seed)
    shared = base_bot.weights

    for ep in range(episodes):
        trained_instances: list[OnlineNeuralBot] = []
        seat_cls = _make_trained_seat_cls(shared, trained_instances)
        seats = [("train", seat_cls)] * config.num_players
        res = run_match(seats, config, seed=seed + ep)
        best_pid = max(res.final_scores, key=lambda pid: res.final_scores[pid])
        best_bot = next(b for b in trained_instances if b.player_id == best_pid)
        shared = best_bot.weights.clone()

    return shared
