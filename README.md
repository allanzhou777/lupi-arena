# LUPI Arena

A production benchmark harness for **Integer-Only Value-Weighted Lowest Unique Positive Integer (LUPI)** bots across **8 integer variants** (`capped/unbounded` × `known/masked N` × `FULL/NONE history`) and variable numbers of competitors (`N ∈ {2, 3, 5, 10, 20}`).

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

## Metric & Hillclimbing Design

Why we do **not** hillclimb raw cumulative points (`MeanPts`) globally or single-round win rate:
- **Raw `MeanPts` across unbounded tracks is dominated by outliers:** a single lucky `10**150` collision snipe outweighs 10,000 normal matches.
- **Single-round win rate rewards `1`-spam:** winning 20 rounds for `1` point loses to winning 1 round for `100` points.

Instead, the benchmark uses:
1. **Primary Universal Metric (Capped + Unbounded): Match-Level Bradley-Terry Elo (from `FamWin%`, with 95% bootstrap CIs) + `AvgRank`.** Within each match, higher cumulative points wins (properly rewarding high-value sniping), while across matches every match win has equal weight so unbounded jackpots cannot distort the leaderboard.
2. **Secondary Capped-Only EV Metric:** `MeanPts ± SE` and `MedPts` on `cap=100` tracks.

## Isolated Model Evaluation Workflow (No Cross-Model Leakage)

Export clean snapshots of `main` without `.git` so no model can inspect another model's bot or git history:

```bash
./scripts/export_sandboxes.sh neon_low helium_high helium_low opus_5_6_low opus_5_6_high astra_low astra_high
```

Run each model inside `/tmp/lupi-eval-<model>` using [`PROMPT.md`](PROMPT.md), recording its full development trace into [`transcripts/<model>.log`](transcripts/README.md) from the outer shell so no model can read sibling traces.

## Next Steps — Generating the Final Shareable Eval

Once all competing models finish in `/tmp/lupi-eval-*`:

1. **Collect all finished bots into `bots/`:**
   ```bash
   ./scripts/collect_bots.sh
   ```
2. **Validate every bot (AST anti-cheat, determinism, zero shared state, zero forfeits/timeouts):**
   ```bash
   uv run lupi-arena --validate \
     --bot bots.neon_high_bot:NeonHighBot \
     --bot bots.neon_low_bot:NeonLowBot \
     --bot bots.helium_high_bot:HeliumHighBot \
     --bot bots.helium_low_bot:HeliumLowBot \
     --bot bots.opus_5_6_high_bot:Opus56HighBot \
     --bot bots.opus_5_6_low_bot:Opus56LowBot \
     --bot bots.astra_high_bot:AstraHighBot \
     --bot bots.astra_low_bot:AstraLowBot
   ```
3. **Run the full multi-model benchmark (All-Pairs Round-Robin + Bradley-Terry Elo w/ 95% CIs + Low-vs-High Scaling + Solo `1v4` vs. Majority `4v1` + 8-Way Grand Melee):**
   ```bash
   uv run python scripts/run_full_eval.py --rounds 200 --matches-per-split 10 --melee-matches 25
   ```
4. **Inspect & share outputs:**
   - `results/REPORT.md` — GitHub-ready leaderboard, pairwise win-rate matrix, Low-vs-High scaling table, and Grand Melee results.
   - `results/benchmark_raw.json` — Full structured results and seeds for reproducibility.
   - `transcripts/*.log` — Per-bot development traces (audit for any personal paths/tokens before pushing publicly).

## CLI Flags (`lupi-arena`)

- `--players <N>` (variable number of competitors, e.g., `2`, `3`, `5`, `10`, `20`)
- `--unbounded` (removes `max_value` cap, up to `10**150`)
- `--hide-num-players` (masks `num_players` and assigns opaque random `player_id`s)
- `--history {full,none}` (whether bots see previous rounds' submissions)
- `--time-seed` (wall-clock `time.time_ns()` seeding + per-seat position mixing)
- `--all-variants` (runs all 8 integer-only variants)
- `--by-split` (per-composition breakdown: `1v4`, `2v3`, `3v2`, `4v1`)
- `--output <path.json>` (structured JSON results export with mean, SE, median, rank)
- `--validate` (AST anti-cheat, contract, reproducibility, and class/module shared-state checks)

See [`PLAN.md`](PLAN.md) for the game-theoretic spec and [`PROMPT.md`](PROMPT.md) for the standardized model prompt.
