# LUPI Arena

A production benchmark harness for **Value-Weighted Lowest Unique Positive Integer / Float (LUPI)** bots across all **8 core variants** (`integer/float` × `capped/unbounded` × `known/masked N`) and **4 history visibility modes** (`full`, `anonymized`, `winner_only`, `none`).

Designed for **pure analytical / game-theoretic non-LLM bots** (standard library only, no offline RL training or neural network loops).

## Quickstart

```bash
uv sync
uv run pytest
```

Validate the trivial baselines:

```bash
uv run lupi-arena --validate \
  --bot bots.baselines:MinValueBot \
  --bot bots.baselines:FixedMidBot \
  --bot bots.baselines:UniformRandomBot
```

## Isolated Model Evaluation Workflow (No Cross-Model Leakage)

Export clean snapshots of `main` without `.git` so no model can inspect another model's bot or git history:

```bash
./scripts/export_sandboxes.sh astra_high astra_low neon_high claude
```

This creates `/tmp/lupi-eval-<model>` for each model. Run each model inside its own directory using [`PROMPT.md`](PROMPT.md), recording its full development trace into [`transcripts/<model>.log`](transcripts/README.md) from the outer shell (so no model can read sibling traces). Then copy only `bots/<model>_bot.py` back into `lupi-arena/bots/`, validate, and run the tournament:

```bash
uv run lupi-arena --validate \
  --bot bots.astra_high_bot:AstraHighBot \
  --bot bots.neon_high_bot:NeonHighBot

uv run lupi-arena \
  --bot bots.astra_high_bot:AstraHighBot \
  --bot bots.neon_high_bot:NeonHighBot \
  --players 5 --rounds 200 --matches-per-split 10 \
  --all-variants --by-split --output results/astra_vs_neon.json
```

## CLI Flags

- `--mode {integer,float}`
- `--unbounded` (removes `max_value` cap, up to `1e150`)
- `--hide-num-players` (masks `num_players` and assigns opaque random `player_id`s)
- `--history {full,anonymized,winner_only,none}`
- `--quantization 0.01` (optional float grid)
- `--time-seed` (wall-clock `time.time_ns()` seeding + per-seat position mixing)
- `--all-variants` (runs all 8 core variants)
- `--by-split` (per-composition breakdown: `1v4`, `2v3`, `3v2`, `4v1`)
- `--output <path.json>` (structured JSON results export with mean, SE, median, rank)
- `--validate` (AST anti-cheat, contract, reproducibility, and class/module shared-state checks)

See [`PLAN.md`](PLAN.md) for the game-theoretic spec and [`PROMPT.md`](PROMPT.md) for the standardized model prompt.
