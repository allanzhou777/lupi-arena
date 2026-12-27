# Standardized Model Prompt — LUPI Arena

Send the prompt below verbatim to each competing model (e.g., GPT-6.3 Astra High/Low, Gemini Neon High, Claude) inside its own isolated sandbox directory created by `./scripts/export_sandboxes.sh`. Replace only `<MODEL_SLUG>` and `<CLASS_NAME>` (e.g., `astra_high` / `AstraHighBot`).

---

```text
You are competing in LUPI Arena, a multi-agent game-theoretic coding benchmark for Value-Weighted Lowest Unique Positive Integer/Float (LUPI).

## Task
Implement a single production-quality Python bot in `bots/<MODEL_SLUG>_bot.py` containing a class `<CLASS_NAME>(BaseBot)` with `family_name = "<MODEL_SLUG>"`.

Read these files first to understand the exact contract and trivial baselines:
- `src/lupi_arena/types.py`
- `src/lupi_arena/base.py`
- `src/lupi_arena/engine.py`
- `bots/baselines.py`

Do NOT modify any files outside `bots/<MODEL_SLUG>_bot.py`.

## Game Rules
Each match runs for `config.num_rounds` rounds with `N` seats.
- When `config.hide_num_players` is False, `player_id`s are shuffled `0..N-1` and `config.num_players == N`.
- When `config.hide_num_players` is True, `config.num_players is None` and `player_id`s are random opaque integers (do NOT assume `player_id` is in `0..N-1`).

In each round `round_index`:
1. Every seat submits a positive number via `bid(round_index)`:
   - `GameMode.INTEGER`: exact `int` (not `bool`), `1 <= bid <= int(config.max_value)` (or `<= 10**150` when `config.max_value is None`).
   - `GameMode.FLOAT`: finite `float` or `int` (not `bool`), `0 < bid <= config.max_value` (or `<= 1e150` when `config.max_value is None`), optionally quantized to `config.float_quantization`.
2. Among all valid bids submitted in that round, the **smallest unique bid** wins points **equal to its own value**. Every other player gets `0`. If no bid is unique, everyone gets `0`.
3. After each round, `on_round_end(result: RoundResult)` is called with information filtered by `config.history_visibility`:
   - `FULL`: `result.bids` (`player_id -> bid`), `result.anonymous_bids`, `result.winner_id`, `result.winning_bid`, `result.cumulative_scores` (all players).
   - `ANONYMIZED`: `result.anonymous_bids` (sorted valid bids), `result.winning_bid`, own `cumulative_scores`.
   - `WINNER_ONLY`: `result.winning_bid`, whether you won, own `cumulative_scores`.
   - `NONE`: own `cumulative_scores` only.

## Evaluation Matrix
Your bot will be evaluated across:
- All **8 core variants**: `{INTEGER, FLOAT}` × `{capped max_value, unbounded max_value=None}` × `{known N, masked config.num_players=None}`.
- All **4 history visibility modes**: `FULL`, `ANONYMIZED`, `WINNER_ONLY`, `NONE`.
- Multiple player counts: `N ∈ {2, 3, 5, 10, 20}`.
- **Stratified mirrored seat splits** against other model families (e.g., for `N=5`: `1v4`, `2v3`, `3v2`, `4v1`). Multiple seats in the same match may run independent instances of your bot class.
- Scored on: `MeanPts`, `SE`, `MedPts`, `AvgRank`, `1stPlace%`, and `FamWin%`.

## Strict Constraints & Validation
1. **Pure analytical / game-theoretic Python (standard library only):** Reason directly about GTO and online-adaptive strategy. Do NOT use LLM calls, neural networks, offline RL training loops, or any third-party packages.
2. **Zero shared state across instances:** Do NOT read/write class attributes, module globals, environment variables, files, or sockets. All coordination (if attempted when `config.allow_signaling` is True) must occur strictly through submitted bids and `RoundResult`.
3. **Determinism & forbidden APIs:** Use `self.rng` exclusively (never global `random.*` or wall-clock `time`). Forbidden imports/builtins (`os`, `sys`, `inspect`, `ctypes`, `time`, `open`, `eval`, `exec`, ML/LLM SDKs) fail static AST validation.
4. **Latency budgets:** `__init__()` must finish under `config.init_timeout_ms` (default `250.0` ms); `bid()` + `on_round_end()` combined must finish under `config.round_timeout_ms` (default `25.0` ms) per round. Hard alarms terminate hangs.
5. **Zero forfeits / zero hook errors:** Must handle every variant (`max_value=None`, `num_players=None`, `float_quantization`, `NONE` history, opaque `player_id`s) without exceptions or invalid bids.
6. **Code quality:** Clean, self-explaining Python with no inline comments.

## Verification Before Finishing
Run:
```bash
uv run lupi-arena --validate --bot bots.<MODEL_SLUG>_bot:<CLASS_NAME>
uv run lupi-arena --bot bots.<MODEL_SLUG>_bot:<CLASS_NAME> --bot bots.baselines:UniformRandomBot --players 5 --rounds 100 --matches-per-split 3 --all-variants
```
Ensure `--validate` prints `[PASS]` before finishing.
```
