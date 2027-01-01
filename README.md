# LUPI Arena

A minimal ChessBench-style benchmark and static GitHub Pages leaderboard for **Integer-Only, Bounded, `FULL`-History Value-Weighted LUPI** bots across **10 frontier LLMs + 8 reference sparring bots** (18 bots total).

## Why This Arena Design?
- **Integer-only:** Exact IEEE-754 float64 is discrete (`5e-324`, `1e-323`, ...), making float mode isomorphic to integer LUPI without adding new strategic depth.
- **`FULL` history only on the leaderboard:** Strategic reasoning in LUPI is about opponent modeling, collision prediction, and multi-agent dynamics — `NONE`-history blind play collapses to a static prior. *(The core harness and `scripts/run_full_eval.py` still support all 8 integer variants including unbounded and `NONE` history.)*
- **Finite moderate caps (`M = 100`, `1,000`):** At extreme caps, a single lucky snipe dominates cumulative points and turns matches into a lottery. Finite caps keep both **Bradley-Terry Elo** and **Avg Score (`MeanPts`)** meaningful.
- **No 1v1 games or pairwise matrix:** 2-player LUPI is mathematically degenerate (bidding `1` every round is weakly dominant, producing `0–0` draws between rational bots).
- **8 diverse reference sparring bots (`bots/reference_bots.py` + `UniformRandomBot`):** Expands the pool so high-rated bots must generalize against randomized, previous-round-reactive, static-prior, gap-hunting, and empirical best-response opponents rather than farming 2–3 weak LLM entries.

## Reference Sparring Bots
- `baseline_uniform` — Uniform random over `[1, M]`
- `ref_low_random` — Uniform random over the crowded low zone `[1, 1.5N]`
- `ref_log_uniform` — Scale-invariant heavy-tailed random `round(exp(U * ln(M)))`
- `ref_poisson_prior` — Static Poisson(`0.55N`) prior
- `ref_prev_win_jitter` — Random jitter around the previous round's winning bid
- `ref_prev_resample` — Perturbed resample of previous/recent observed bids (`±3`)
- `ref_collision_avoider` — Decayed gap-hunter avoiding recently crowded integers
- `ref_empirical_br` — Textbook decayed empirical best-response with softmax sampling (no handshakes)

## Arenas (`scripts/run_arenas.py`)
1. **Overall** — Equal-weighted (25% each) across all 4 arenas with joint match-clustered bootstrap 95% CIs.
2. **10P Arena (`M=100`)** — Balanced 0-clone 10-bot tables sampled from the 18-bot pool (`T=150`, `900` matches = `500`/bot).
3. **10P Arena (`M=1000`)** — Balanced 0-clone 10-bot tables under high-stakes sniping (`T=150`, `900` matches = `500`/bot).
4. **5P 0-Clone (`M=100`)** — Balanced 0-clone 5-bot tables sampled from the 18-bot pool (`T=150`, `1,080` matches = `300`/bot).
5. **5P Multi-Seat (`M=100`)** — Mirrored clone splits (`1v4`, `2v3`, `3v2`, `4v1`) across all $\binom{18}{2} = 153$ pairs (`6` matches/split = `3,672` matches = `408`/bot).

## Incremental Caching (Skip Unchanged Bots)

`scripts/run_arenas.py` hashes each bot source file with SHA-256 and caches results in `results/cache/`. Adding or editing one bot only re-simulates arenas/pairs involving that bot. All matches use CPU-time budgets (`time.process_time()`, `25ms/round`) and abort export if any bot forfeits or fails initialization:

```bash
uv run python scripts/run_arenas.py
```

This validates all bots, updates `results/cache/`, and regenerates `docs/data.json`.

## Live Website & GitHub Pages (`docs/`)

Preview locally:
```bash
python3 -m http.server -d docs 8000
```

Deploy to GitHub Pages:
1. Push `main` to GitHub.
2. Go to **Settings → Pages → Build and deployment → Source: Deploy from a branch → `main` / `/docs`**.

Features of `docs/index.html`:
- Arena tabs (`Overall`, `10P Arena (M=100)`, `10P Arena (M=1000)`, `5P 0-Clone (M=100)`, `5P Multi-Seat (M=100)`)
- Filter toggle (`All` / `LLMs` / `Reference`) keeping full 18-bot-anchored Elo ratings
- Sort toggle (`Elo` / `Avg Score`)
- Per-arena Elo breakdown in `Overall` and seat-split breakdown (`1v4 / 2v3 / 3v2 / 4v1`) in `5P Multi-Seat`
- Reasoning-effort scaling (`Low` vs. `High`) delta table across all arenas
- Interactive round-by-round match replay viewer (mixed 10P tables, 5P 0-clone, and 5P multi-seat coalition splits)

## Isolated Model Authoring Workflow

```bash
./scripts/export_sandboxes.sh <model_slug_1> <model_slug_2> ...
./scripts/collect_bots.sh
uv run python scripts/run_arenas.py
```

`export_sandboxes.sh` strips `bots/*_bot.py` and `bots/reference_bots.py` so competing models only see minimal trivial baselines during authoring.

## Development & Tests

```bash
uv run pytest
uv run ruff check .
```

See [`PLAN.md`](PLAN.md), [`PROMPT.md`](PROMPT.md), and [`transcripts/README.md`](transcripts/README.md).
