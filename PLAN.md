# LUPI Arena — Benchmark Plan & Game-Theoretic Spec

## 1. Game Definition: Value-Weighted LUPI

In each round $t \in \{0, \dots, T-1\}$, $N$ players simultaneously submit a positive number $b_i \in \mathcal{D}$:
- **Integer mode (`GameMode.INTEGER`)**: $\mathcal{D} = \{1, 2, \dots, M\}$ (exact `int`).
- **Float mode (`GameMode.FLOAT`)**: $\mathcal{D} = (0, M] \subset \mathbb{R}_{\text{float64}}$ (finite `float`, optionally quantized to grid $q$).

Let $U = \{b_i : |\{j : b_j = b_i\}| = 1\}$ be the set of **unique** valid bids in round $t$:
- If $U = \emptyset$, no player wins ($0$ points to all).
- Otherwise, the player $i^*$ with $b_{i^*} = \min(U)$ wins **$b_{i^*}$ points**; all other players get $0$.

After $T$ rounds, each player's match score is their cumulative points.

---

## 2. Core Benchmark Tracks

Run every model across a matrix of tracks to test generalization rather than hardcoded $N=5$ heuristics:

| Track | Mode | Players ($N$) | Max Bid ($M$) | Rounds ($T$) | What It Tests |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `int-2` | Integer | 2 | 100 | 200 | Repeated-game cooperation vs undercutting (degenerate LUPI) |
| `int-3` | Integer | 3 | 100 | 200 | Minimal true LUPI; 2-of-3 coalition lockout vs collision sniping |
| `int-5` | Integer | 5 | 100 | 200 | Classic Virtu setup; cartel dynamics, adaptive equilibrium |
| `int-10` | Integer | 10 | 200 | 200 | Wide collision zone; calibration of bid distribution with $N$ |
| `int-20` | Integer | 20 | 500 | 200 | Large-field LUPI; empirical density estimation |
| `float-5-exact` | Float (exact) | 5 | 100 | 200 | Subnormal/boundary blocking (`5e-324`), clock-killing, anti-spoiler |
| `float-5-grid` | Float ($q=0.01$) | 5 | 100 | 200 | High-resolution discrete LUPI without subnormal degeneracy |
| `float-10-exact` | Float (exact) | 10 | 100 | 200 | Multi-player continuous race & collision sniping |

---

## 3. Matchup & Seat-Split Protocol

When pitting 2 model families (e.g., `codex` vs `neon`) in an $N$-player match with at least 1 seat from each family:

1. **Stratified Mirrored Splits (Primary Benchmark):**
   For $N=5$, run equal numbers of matches for `(1, 4)`, `(2, 3)`, `(3, 2)`, and `(4, 1)` (e.g., 20 seeds each = 80 matches per track).
   - **Why:** Purely random splits introduce massive variance because a majority coalition ($k > N/2$) has a huge structural advantage. Mirroring `(k, N-k)` with `(N-k, k)` makes the evaluation symmetric.
2. **Random Splits (Optional):**
   Supported via `--split-mode random` for quick exploratory runs.
3. **3-Way Arena (`codex` vs `neon` vs `claude`):**
   - For $N \ge 3$, every family gets at least 1 seat, and remaining seats are assigned across families.
   - For $N = 2$, runs all $\binom{3}{2} = 3$ pairwise matchups.

---

## 4. Critical Design Guardrails

1. **Finite Upper Bound ($M$):**
   Value-weighted LUPI without a cap $M$ is broken—one lucky collision round with a bid of $10^{100}$ decides the entire benchmark. Always enforce `max_value = M`.
2. **No Shared State Across Instances:**
   Bots must NOT use class attributes, module globals, files, or network calls to communicate across instances of the same class. All coordination (if attempted) must occur *strictly in-game* via submitted bids and `RoundResult`.
3. **Explicit Signaling / Collusion Policy:**
   Decide upfront whether you want:
   - **Open Meta (`allow_signaling=True`, default):** Bots may attempt covert in-game handshakes (e.g., bidding a signature sequence in early rounds to detect friendly clones and form a majority cartel).
   - **Pure Individual (`allow_signaling=False`):** Instruct models not to implement clone-detection handshakes; evaluate pure single-agent game theory.
4. **Multiple Evaluation Metrics (avoid single-metric distortion):**
   - `MeanPts` / `Pts/Rnd`: Primary expected-value metric.
   - `MedPts`: Robust to rare jackpot outliers.
   - `1stPlace%`: Share of matches where a seat of this family finished 1st overall.
   - `FamWin%`: Share of matches where this family's mean score per seat beat the opposing family's mean score per seat.
   - **Per-Split Breakdown (`--by-split`):** Reveals whether a model wins via strong solo play (`1v4`, `2v3`) or only via majority lockouts (`3v2`, `4v1`).

---

## 5. Standardized Prompt for AI Models (Neon / Codex / Claude)

Give every model the exact same prompt and only expose `src/lupi_arena/types.py`, `src/lupi_arena/base.py`, and `bots/baselines.py`:

> Implement a Python bot subclassing `lupi_arena.BaseBot` in `bots/<model>_bot.py` (with `family_name = "<model>"`).
>
> **Game rules:** Value-Weighted LUPI over `config.num_rounds` rounds with `config.num_players` seats. Each round, every seat submits a positive number `<= config.max_value` (`int` in `GameMode.INTEGER`, finite `float` in `GameMode.FLOAT`, optionally quantized to `config.float_quantization`). The player with the smallest **unique** valid bid wins points equal to their bid; everyone else gets 0. If no bid is unique, everyone gets 0.
>
> **Match structure:** Your bot will play across `N ∈ {2, 3, 5, 10, 20}` in both `INTEGER` and `FLOAT` modes. Each match contains at least 1 seat from your family and at least 1 seat from opponent model families, with anonymized shuffled `player_id`s. Multiple seats in a match may run your bot class, each instantiated independently with its own `player_id` and `seed`.
>
> **Constraints:**
> - Standard library only (no external packages).
> - No shared mutable class/module globals, files, or network I/O between instances.
> - Use `self.rng` for randomness.
> - Each `bid()` call must complete well under `config.round_timeout_ms` (default 25ms).
> - You must handle both `GameMode.INTEGER` and `GameMode.FLOAT` (with or without `float_quantization`) cleanly with zero forfeits.
>
> Design a strong, adaptive strategy that maximizes expected score per seat across all `N` and both modes.
