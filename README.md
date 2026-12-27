# LUPI Arena

A Python benchmark harness for **Value-Weighted Lowest Unique Positive Integer / Float (LUPI)** bots across all **8 core variants** (`integer/float` × `capped/unbounded` × `known/masked N`) and **4 history visibility modes** (`full`, `anonymized`, `winner_only`, `none`).

All bots must be **non-LLM** at runtime (pure Python algorithmic, game-theoretic, or lightweight RL/bandit approaches — no LLM API calls or network access).

## Quickstart

```bash
uv sync
uv run pytest
```

## 1. Self-Play Check (5 Clones of a Single Baseline, Wall-Clock Seeded)

```bash
uv run lupi-arena \
  --bot bots.deterministic_bot:DeterministicAdaptiveBot \
  --players 5 --rounds 200 --matches-per-split 5 --time-seed
```

## 2. Deterministic vs. Online Neural Baseline Across All 8 Variants

```bash
uv run lupi-arena \
  --bot bots.deterministic_bot:DeterministicAdaptiveBot \
  --bot bots.neural_bot:OnlineNeuralBot \
  --players 5 --rounds 150 --matches-per-split 5 --all-variants
```

## 3. Isolated Model Evaluation Workflow (No Cross-Model Leakage)

Export clean copies of `main` without `.git` so no model can inspect another model's bot or git history:

```bash
./scripts/export_sandboxes.sh astra_high astra_low neon_high claude
```

This creates `/tmp/lupi-eval-<model>` for each model. Run each model inside its own directory using [`PROMPT.md`](PROMPT.md), then copy only `bots/<model>_bot.py` back into `lupi-arena/bots/`, validate, and run the tournament:

```bash
uv run lupi-arena --validate \
  --bot bots.astra_high_bot:AstraHighBot \
  --bot bots.neon_high_bot:NeonHighBot

uv run lupi-arena \
  --bot bots.astra_high_bot:AstraHighBot \
  --bot bots.neon_high_bot:NeonHighBot \
  --players 5 --rounds 200 --matches-per-split 10 --all-variants --by-split
```

## CLI Flags

- `--mode {integer,float}`
- `--unbounded` (removes `max_value` cap, up to `1e150`)
- `--hide-num-players` (masks `num_players` from bots)
- `--history {full,anonymized,winner_only,none}`
- `--quantization 0.01` (optional float grid)
- `--time-seed` (wall-clock `time.time_ns()` seeding + per-seat position mixing)
- `--all-variants` (runs all 8 core variants)
- `--by-split` (per-composition breakdown: `1v4`, `2v3`, `3v2`, `4v1`)
- `--validate` (contract, reproducibility, and shared-state isolation check)

See [`PLAN.md`](PLAN.md) for the game-theoretic specification and [`PROMPT.md`](PROMPT.md) for the standardized authoring prompt.
