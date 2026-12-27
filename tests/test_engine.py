from __future__ import annotations

import math
from typing import ClassVar

import pytest

from bots.baselines import FixedMidBot, MinValueBot, UniformRandomBot
from lupi_arena.base import BaseBot
from lupi_arena.engine import OPAQUE_ID_MAX, OPAQUE_ID_MIN, run_match, score_round, validate_bid
from lupi_arena.types import (
    MAX_FINITE_BID,
    MAX_FINITE_INT_BID,
    GameConfig,
    GameMode,
    HistoryVisibility,
    RoundResult,
)
from lupi_arena.validator import check_source_file, validate_bot_class


def make_fixed_bot(value: object, name: str = "fixed") -> type[BaseBot]:
    class _Bot(BaseBot):
        family_name = name

        def bid(self, round_index: int):
            return value

    return _Bot


def test_score_round_examples() -> None:
    cfg = GameConfig(mode=GameMode.INTEGER, num_players=5, max_value=100)
    winner, bid, pts = score_round({0: 1, 1: 2, 2: 2, 3: 5, 4: 100}, cfg)
    assert (winner, bid, pts) == (0, 1, 1.0)

    winner, bid, pts = score_round({0: 1, 1: 1, 2: 3, 3: 3, 4: 100}, cfg)
    assert (winner, bid, pts) == (4, 100, 100.0)

    winner, bid, pts = score_round({0: 1, 1: 1, 2: 2, 3: 2}, cfg)
    assert (winner, bid, pts) == (None, None, 0.0)


def test_validate_bid_capped_and_unbounded() -> None:
    int_cfg = GameConfig(mode=GameMode.INTEGER, num_players=3, max_value=10)
    assert validate_bid(1, int_cfg) == (1, None)
    assert validate_bid(10, int_cfg) == (10, None)
    assert validate_bid(0, int_cfg)[0] is None
    assert validate_bid(11, int_cfg)[0] is None
    assert validate_bid(1.5, int_cfg)[0] is None
    assert validate_bid(True, int_cfg)[0] is None

    unbounded_int = GameConfig(mode=GameMode.INTEGER, num_players=3, max_value=None)
    assert validate_bid(MAX_FINITE_INT_BID, unbounded_int) == (MAX_FINITE_INT_BID, None)
    assert validate_bid(MAX_FINITE_INT_BID + 1, unbounded_int)[0] is None
    assert validate_bid(0, unbounded_int)[0] is None

    flt_cfg = GameConfig(mode=GameMode.FLOAT, num_players=3, max_value=10.0)
    tiny = math.nextafter(0.0, 1.0)
    assert validate_bid(tiny, flt_cfg) == (tiny, None)
    assert validate_bid(10.0, flt_cfg) == (10.0, None)
    assert validate_bid(0.0, flt_cfg)[0] is None
    assert validate_bid(-1.0, flt_cfg)[0] is None
    assert validate_bid(float("nan"), flt_cfg)[0] is None
    assert validate_bid(float("inf"), flt_cfg)[0] is None
    assert validate_bid(True, flt_cfg)[0] is None

    unbounded_flt = GameConfig(mode=GameMode.FLOAT, num_players=3, max_value=None)
    assert validate_bid(MAX_FINITE_BID, unbounded_flt) == (MAX_FINITE_BID, None)
    assert validate_bid(MAX_FINITE_BID * 10.0, unbounded_flt)[0] is None
    assert validate_bid(float("inf"), unbounded_flt)[0] is None


def test_float_quantization_collision() -> None:
    cfg = GameConfig(mode=GameMode.FLOAT, num_players=3, max_value=10.0, float_quantization=0.01)
    v1, e1 = validate_bid(1.004, cfg)
    v2, e2 = validate_bid(1.001, cfg)
    v3, e3 = validate_bid(5.0, cfg)
    assert e1 is None and e2 is None and e3 is None
    assert v1 is not None and v2 is not None and v3 is not None
    winner, _, pts = score_round({0: v1, 1: v2, 2: v3}, cfg)
    assert winner == 2
    assert pts == pytest.approx(5.0)


def test_hide_num_players_uses_opaque_ids_and_respects_visibility() -> None:
    observed_configs: list[GameConfig] = []
    observed_ids: list[int] = []
    observed_results: list[RoundResult] = []

    class SpyBot(BaseBot):
        family_name = "spy"

        def __init__(self, player_id: int, config: GameConfig, seed: int) -> None:
            super().__init__(player_id, config, seed)
            observed_configs.append(config)
            observed_ids.append(player_id)

        def bid(self, round_index: int) -> int:
            return (self.player_id % 9) + 1

        def on_round_end(self, result: RoundResult) -> None:
            if self.player_id == observed_ids[0]:
                observed_results.append(result)

    for vis in HistoryVisibility:
        observed_configs.clear()
        observed_ids.clear()
        observed_results.clear()
        cfg = GameConfig(
            mode=GameMode.INTEGER,
            num_players=3,
            num_rounds=2,
            max_value=10,
            hide_num_players=True,
            history_visibility=vis,
        )
        run_match([("spy", SpyBot)] * 3, cfg, seed=7, shuffle_seats=False)
        assert all(c.num_players is None for c in observed_configs)
        assert all(OPAQUE_ID_MIN <= pid <= OPAQUE_ID_MAX for pid in observed_ids)
        assert len(set(observed_ids)) == 3

        r0 = observed_results[0]
        if vis == HistoryVisibility.FULL:
            assert len(r0.bids) == 3
            assert len(r0.anonymous_bids) == 3
        elif vis == HistoryVisibility.ANONYMIZED:
            assert r0.bids == {}
            assert len(r0.anonymous_bids) == 3
        elif vis == HistoryVisibility.WINNER_ONLY:
            assert r0.bids == {}
            assert r0.anonymous_bids == ()
            assert list(r0.cumulative_scores.keys()) == [observed_ids[0]]
        elif vis == HistoryVisibility.NONE:
            assert r0.bids == {}
            assert r0.anonymous_bids == ()
            assert r0.winning_bid is None
            assert r0.points_awarded == 0.0
            assert list(r0.cumulative_scores.keys()) == [observed_ids[0]]


def test_run_match_cartel_lockout() -> None:
    cfg = GameConfig(mode=GameMode.INTEGER, num_players=5, num_rounds=10, max_value=100)
    seats = [
        ("coalition", make_fixed_bot(1, "coalition")),
        ("coalition", make_fixed_bot(2, "coalition")),
        ("coalition", make_fixed_bot(100, "coalition")),
        ("outsider", make_fixed_bot(1, "outsider")),
        ("outsider", make_fixed_bot(2, "outsider")),
    ]
    res = run_match(seats, cfg, seed=123, shuffle_seats=False)
    assert res.final_scores[2] == 1000.0
    assert res.final_scores[3] == 0.0
    assert res.final_scores[4] == 0.0


def test_init_error_and_hook_error_tracking() -> None:
    class BrokenInitBot(BaseBot):
        family_name = "bad_init"

        def __init__(self, player_id: int, config: GameConfig, seed: int) -> None:
            super().__init__(player_id, config, seed)
            raise RuntimeError("init boom")

        def bid(self, round_index: int) -> int:
            return 1

    class BadHookBot(BaseBot):
        family_name = "bad_hook"

        def bid(self, round_index: int) -> int:
            return 2

        def on_round_end(self, result: RoundResult) -> None:
            raise ValueError("broken hook")

    cfg = GameConfig(mode=GameMode.INTEGER, num_players=2, num_rounds=3, max_value=10)
    res = run_match(
        [("bad_init", BrokenInitBot), ("bad_hook", BadHookBot)],
        cfg,
        seed=0,
        shuffle_seats=False,
    )
    assert 0 in res.init_errors
    assert res.forfeit_counts[0] == 3
    assert res.hook_errors[1] == 3
    assert res.final_scores[1] == 6.0


def test_hard_timeout_terminates_infinite_loop() -> None:
    class HangBot(BaseBot):
        family_name = "hang"

        def bid(self, round_index: int) -> int:
            while True:
                pass

    cfg = GameConfig(
        mode=GameMode.INTEGER,
        num_players=2,
        num_rounds=1,
        max_value=10,
        round_timeout_ms=10.0,
    )
    res = run_match(
        [("hang", HangBot), ("ok", make_fixed_bot(5, "ok"))],
        cfg,
        seed=0,
        shuffle_seats=False,
    )
    assert res.forfeit_counts[0] == 1
    assert res.final_scores[1] == 5.0


def test_validator_catches_shared_class_state() -> None:
    class CheatingBot(BaseBot):
        family_name = "cheater"
        shared_log: ClassVar[list[int]] = []

        def bid(self, round_index: int) -> int:
            self.shared_log.append(self.player_id)
            return 1

    report = validate_bot_class(CheatingBot, num_players=3, num_rounds=5, check_source=False)
    assert not report.passed
    assert any("class-level" in msg for msg in report.failures)


def test_ast_checker_catches_forbidden_imports_and_builtins(tmp_path) -> None:
    bad_file = tmp_path / "bad_bot.py"
    bad_file.write_text(
        "import os\nimport random\nfrom lupi_arena.base import BaseBot\n"
        "class BadBot(BaseBot):\n"
        "    family_name = 'bad'\n"
        "    def bid(self, round_index: int) -> int:\n"
        "        open('x')\n"
        "        return random.randint(1, 5)\n",
        encoding="utf-8",
    )
    violations = check_source_file(bad_file)
    assert any("os" in v for v in violations)
    assert any("open" in v for v in violations)
    assert any("random.randint" in v for v in violations)


def test_all_shipped_baselines_pass_validator() -> None:
    for bot_cls in (MinValueBot, FixedMidBot, UniformRandomBot):
        report = validate_bot_class(bot_cls, num_players=5, num_rounds=10)
        assert report.passed, f"{bot_cls.__name__} failed: {report.failures}"
