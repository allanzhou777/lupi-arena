from __future__ import annotations

import random
from abc import ABC, abstractmethod

from lupi_arena.types import GameConfig, RoundResult


class BaseBot(ABC):
    family_name: str = "unnamed"

    def __init__(self, player_id: int, config: GameConfig, seed: int) -> None:
        self.player_id = player_id
        self.config = config
        self.seed = seed
        self.rng = random.Random(seed)

    @abstractmethod
    def bid(self, round_index: int) -> int | float:
        pass

    def on_round_end(self, result: RoundResult) -> None:
        pass
