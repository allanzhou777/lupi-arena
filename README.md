# LUPI Arena

A Python benchmark harness for **Value-Weighted Lowest Unique Positive Integer / Float (LUPI)** bots across all **8 core variants** (`integer/float` × `capped/unbounded` × `known/masked N`) and **4 history visibility modes** (`full`, `anonymized`, `winner_only`, `none`).

## Quickstart

```bash
uv sync
uv run pytest
```

## 1. Self-Play Check (1 Neon vs. 4 Neon Clones, wall-clock seeded)

```bash
uv run lupi-arena \
  --bot bots.deterministic_bot:DeterministicAdaptiveBot \
  --players 5 --rounds 200 --matches-per-split 5 --time-seed
```

## 2. Deterministic vs. Online Neural Bot Across All 8 Variants

```bash
uv run lupi-arena \
  --bot bots.deterministic_bot:DeterministicAdaptiveBot \
  --bot bots.neural_bot:OnlineNeuralBot \
  --players 5 --rounds 150 --matches-per-split 5 --all-variants
```

## 3. Custom Variant Flags

- `--mode {integer,float}`
- `--unbounded` (removes `max_value` cap)
- `--hide-num-players` (masks `num_players` from bots)
- `--history {full,anonymized,winner_only,none}`
- `--quantization 0.01` (optional float grid)
- `--time-seed` (wall-clock `time.time_ns()` seeding + per-seat position mixing)
- `--by-split` (per-composition breakdown: `1v4`, `2v3`, `3v2`, `4v1`)

See [PLAN.md](PLAN.md) for game-theoretic analysis and the standardized prompt for Codex, Neon, and Claude.
