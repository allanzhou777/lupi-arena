from __future__ import annotations

import math

from lupi_arena.base import BaseBot
from lupi_arena.types import GameMode


class MinValueBot(BaseBot):
    family_name = "baseline_min"

    def bid(self, round_index: int) -> int | float:
        if self.config.mode == GameMode.INTEGER:
            return 1
        if self.config.float_quantization is not None:
            return self.config.float_quantization
        return math.nextafter(0.0, 1.0)


class FixedMidBot(BaseBot):
    family_name = "baseline_mid"

    def bid(self, round_index: int) -> int | float:
        cap = self.config.max_value if self.config.max_value is not None else 100.0
        if self.config.mode == GameMode.INTEGER:
            return max(1, int(cap) // 2)
        return cap / 2.0


class UniformRandomBot(BaseBot):
    family_name = "baseline_uniform"

    def bid(self, round_index: int) -> int | float:
        cap = self.config.max_value if self.config.max_value is not None else 100.0
        if self.config.mode == GameMode.INTEGER:
            return self.rng.randint(1, int(cap))
        val = self.rng.uniform(0.0, cap)
        return val if val > 0.0 else math.nextafter(0.0, 1.0)
