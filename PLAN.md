# LUPI Arena — Benchmark Plan & Game-Theoretic Spec (Integer-Only)

## 1. Game Definition: Value-Weighted Integer LUPI

In each round $t \in \{0, \dots, T-1\}$, $N$ players simultaneously submit a positive integer $b_i \in \mathcal{D}$:
- **Capped**: $\mathcal{D} = \{1, 2, \dots, M\}$ (default $M = 100$).
- **Unbounded**: $\mathcal{D} = \{1, 2, \dots, 10^{150}\}$.

Let $U = \{b_i : |\{j : b_j = b_i\}| = 1\}$ be the set of **unique** valid bids in round $t$:
- If $U = \emptyset$, no player wins ($0$ points to all).
- Otherwise, the player $i^*$ with $b_{i^*} = \min(U)$ wins **$b_{i^*}$ points**; all other players get $0$.

---

## 2. Evaluation Matrix (8 Integer Variants × Variable $N$)

For each competitor count $N \in \{2, 3, 5, 10, 20\}$, the harness evaluates **8 integer-only variants**:
`{capped M, unbounded}` × `{known N, masked N}` × `{FULL history, NONE history}`

- **`HistoryVisibility.FULL`**: Bots see every player's previous bid (`result.bids`) and cumulative scores.
- **`HistoryVisibility.NONE`**: Bots see NO previous bids (`result.bids == {}`, `result.winning_bid is None`), only their own cumulative score.

*(Note: `GameMode.FLOAT` remains in `types.py`/`engine.py` for backwards compatibility with bots that already handle float mode, but the active benchmark matrix and validator are integer-only.)*

---

## 3. Matchup & Seat-Split Protocol

1. **Stratified Mirrored Splits (Primary Benchmark):**
   For 2 model families and $N=5$, run equal seeds of `(1, 4)`, `(2, 3)`, `(3, 2)`, and `(4, 1)` to eliminate majority-coalition luck bias.
2. **Random Splits (`--split-mode random`):**
   Samples random seat splits guaranteeing $\ge 1$ seat per participating family.
3. **3+ Way Arena:**
   For $N \ge F$, every family gets $\ge 1$ seat; for $N < F$, runs all $\binom{F}{N}$ subsets.
4. **Self-Play (`1` bot family):**
   Runs all $N$ seats with independent instances of the same bot class.

---

## 4. Critical Guardrails

1. **Pure Analytical / Game-Theoretic Python Only:** Standard library only, no LLM calls, no neural networks, no offline RL training loops.
2. **Leak-Proof Isolation Across Models:** Export clean snapshots of `main` without `.git` via `./scripts/export_sandboxes.sh <models...>` and record development traces into `transcripts/<model>.log` from the outer shell.
3. **Finite-Representation Guardrail (`10**150`):** Unbounded mode caps bids at `10**150` to prevent IEEE-754 `float64` overflow in cumulative scores. In unbounded tracks, evaluate primarily by `AvgRank`, `1stPlace%`, and `MedPts`.
4. **Zero Shared State & Combined Latency Budget:** `__init__()` < `250ms` and `bid() + on_round_end()` < `25ms` with zero class/module state mutations (enforced by `--validate`).
5. **Explicit Authoring Prompt:** See [`PROMPT.md`](PROMPT.md) for the exact standardized prompt.
