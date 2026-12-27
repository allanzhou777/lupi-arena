# LUPI Arena — Benchmark Plan & Game-Theoretic Spec

## 1. Game Definition: Value-Weighted LUPI

In each round $t \in \{0, \dots, T-1\}$, $N$ players simultaneously submit a positive number $b_i \in \mathcal{D}$:
- **Integer mode (`GameMode.INTEGER`)**: $\mathcal{D} = \{1, 2, \dots, M\}$ (or $\{1, \dots, 10^{150}\}$ when `max_value=None`).
- **Float mode (`GameMode.FLOAT`)**: $\mathcal{D} = (0, M] \subset \mathbb{R}_{\text{float64}}$ (or $(0, 10^{150}]$ when `max_value=None`), optionally quantized to grid $q$.

Let $U = \{b_i : |\{j : b_j = b_i\}| = 1\}$ be the set of **unique** valid bids in round $t$:
- If $U = \emptyset$, no player wins ($0$ points to all).
- Otherwise, the player $i^*$ with $b_{i^*} = \min(U)$ wins **$b_{i^*}$ points**; all other players get $0$.

---

## 2. Evaluation Matrix (8 Core Variants × 4 History Modes × Varying $N$)

For each player count $N \in \{2, 3, 5, 10, 20\}$, the harness evaluates **8 core variants**:
`{INTEGER, FLOAT}` × `{capped M, unbounded}` × `{known N, masked N}`

Crossed with **4 history visibility modes** (`HistoryVisibility`):
- `full`: every player's bid keyed by `player_id` + full cumulative scores
- `anonymized`: sorted valid bids (`anonymous_bids`), no `player_id` attribution
- `winner_only`: winning bid and whether you won
- `none`: own score only (blind repeated play)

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

1. **Non-LLM Runtime Only:** All competing bots must be pure Python algorithmic, game-theoretic, bandit, or lightweight online-RL implementations (standard library only, no LLM/API calls).
2. **Leak-Proof Isolation Across Models:** Export clean snapshots of `main` without `.git` via `./scripts/export_sandboxes.sh <models...>` so no model can inspect another model's bot code or git history.
3. **Finite-Representation Guardrail (`1e150`):** Unbounded mode caps bids at `1e150` (`10**150`) to prevent IEEE-754 `float64` overflow in cumulative scores. In unbounded tracks, evaluate primarily by `AvgRank`, `1stPlace%`, and `MedPts` rather than raw `MeanPts`.
4. **Zero Shared State & Combined Latency Budget:** `bid() + on_round_end()` must stay under `round_timeout_ms` (default 25ms) with zero class/module state mutations (enforced by `--validate`).
5. **Explicit Authoring Prompt:** See [`PROMPT.md`](PROMPT.md) for the exact standardized prompt to send to each model.
