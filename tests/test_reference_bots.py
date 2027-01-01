from __future__ import annotations

from bots.baselines import UniformRandomBot
from bots.reference_bots import REFERENCE_BOT_CLASSES
from lupi_arena.engine import run_match
from lupi_arena.types import GameConfig, GameMode, HistoryVisibility
from lupi_arena.validator import validate_bot_class


def test_all_reference_bots_pass_validator() -> None:
    all_refs = (UniformRandomBot, *REFERENCE_BOT_CLASSES)
    assert len(all_refs) == 8
    seen_names: set[str] = set()
    for bot_cls in all_refs:
        assert bot_cls.family_name not in seen_names
        seen_names.add(bot_cls.family_name)
        report = validate_bot_class(bot_cls, num_players=5, num_rounds=15)
        assert report.passed, f"{bot_cls.__name__} failed: {report.failures}"


def test_reference_bots_play_clean_mixed_10p_match() -> None:
    seats = [
        ("baseline_uniform", UniformRandomBot),
        *((cls.family_name, cls) for cls in REFERENCE_BOT_CLASSES),
    ]
    cfg = GameConfig(
        mode=GameMode.INTEGER,
        num_players=len(seats),
        num_rounds=30,
        max_value=100,
        history_visibility=HistoryVisibility.FULL,
    )
    res = run_match(seats, cfg, seed=123, shuffle_seats=True)
    assert sum(res.forfeit_counts.values()) == 0
    assert sum(res.hook_errors.values()) == 0
    assert not res.init_errors
