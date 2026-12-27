from __future__ import annotations

from lupi_arena.base import BaseBot


class MinValueBot(BaseBot):
    family_name = "baseline_min"

    def bid(self, round_index: int) -> int:
        return 1


class FixedMidBot(BaseBot):
    family_name = "baseline_mid"

    def bid(self, round_index: int) -> int:
        cap = int(self.config.max_value) if self.config.max_value is not None else 100
        return max(1, cap // 2)


class UniformRandomBot(BaseBot):
    family_name = "baseline_uniform"

    def bid(self, round_index: int) -> int:
        cap = int(self.config.max_value) if self.config.max_value is not None else 100
        return self.rng.randint(1, cap)
