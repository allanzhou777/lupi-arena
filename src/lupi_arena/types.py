from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from types import MappingProxyType

MAX_FINITE_BID: float = 1e150
MAX_FINITE_INT_BID: int = 10**150


class GameMode(str, Enum):
    INTEGER = "integer"
    FLOAT = "float"


class HistoryVisibility(str, Enum):
    FULL = "full"
    ANONYMIZED = "anonymized"
    WINNER_ONLY = "winner_only"
    NONE = "none"


@dataclass(frozen=True)
class GameConfig:
    mode: GameMode
    num_players: int | None
    num_rounds: int = 200
    max_value: float | None = 100.0
    float_quantization: float | None = None
    init_timeout_ms: float = 250.0
    round_timeout_ms: float = 25.0
    hide_num_players: bool = False
    history_visibility: HistoryVisibility = HistoryVisibility.FULL
    allow_signaling: bool = True

    def __post_init__(self) -> None:
        if self.num_players is not None and self.num_players < 2:
            raise ValueError(f"num_players must be >= 2, got {self.num_players}")
        if self.num_rounds < 1:
            raise ValueError(f"num_rounds must be >= 1, got {self.num_rounds}")
        if self.init_timeout_ms <= 0:
            raise ValueError(f"init_timeout_ms must be > 0, got {self.init_timeout_ms}")
        if self.round_timeout_ms <= 0:
            raise ValueError(f"round_timeout_ms must be > 0, got {self.round_timeout_ms}")
        if self.max_value is not None:
            if self.max_value <= 0 or self.max_value > MAX_FINITE_BID:
                raise ValueError(
                    f"max_value must be in (0, {MAX_FINITE_BID:g}], got {self.max_value}"
                )
            if self.mode == GameMode.INTEGER and (
                self.max_value < 1 or float(self.max_value) != int(self.max_value)
            ):
                raise ValueError(
                    f"INTEGER mode requires an integer max_value >= 1, got {self.max_value}"
                )
        if self.float_quantization is not None and self.float_quantization <= 0:
            raise ValueError(
                f"float_quantization must be > 0 when set, got {self.float_quantization}"
            )

    def for_bot_view(self) -> GameConfig:
        if self.hide_num_players:
            return replace(self, num_players=None)
        return self

    @property
    def variant_label(self) -> str:
        cap = f"cap={self.max_value:g}" if self.max_value is not None else "unbounded"
        n_vis = "maskedN" if self.hide_num_players else f"N={self.num_players}"
        return f"{self.mode.value}|{cap}|{n_vis}|hist={self.history_visibility.value}"


@dataclass(frozen=True)
class RoundResult:
    round_index: int
    bids: Mapping[int, int | float | None]
    anonymous_bids: tuple[int | float, ...]
    winner_id: int | None
    winning_bid: int | float | None
    points_awarded: float
    cumulative_scores: Mapping[int, float]
    forfeits: Mapping[int, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "bids", MappingProxyType(dict(self.bids)))
        object.__setattr__(self, "anonymous_bids", tuple(self.anonymous_bids))
        object.__setattr__(
            self, "cumulative_scores", MappingProxyType(dict(self.cumulative_scores))
        )
        object.__setattr__(self, "forfeits", MappingProxyType(dict(self.forfeits)))


@dataclass(frozen=True)
class MatchResult:
    config: GameConfig
    seat_families: Mapping[int, str]
    final_scores: Mapping[int, float]
    round_wins: Mapping[int, int]
    forfeit_counts: Mapping[int, int]
    hook_errors: Mapping[int, int]
    init_errors: Mapping[int, str]
    rounds: tuple[RoundResult, ...]
    seed: int
