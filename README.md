# LUPI Arena

A ChessBench-style benchmark and static GitHub Pages leaderboard for **Integer-Only, Bounded, `FULL`-History Value-Weighted LUPI** bots across multiple player counts and stakes.

## Why This Arena Design?
- **Integer-only:** Exact IEEE-754 float64 is discrete (`5e-324`, `1e-323`, ...), making float mode isomorphic to integer LUPI without adding new strategic depth.
- **`FULL` history only:** Reasoning in LUPI is about opponent modeling, collision prediction, and multi-agent dynamics — `NONE`-history blind play collapses to a static prior.
- **Finite moderate caps (`M = 100`, `200`, `1,000`) instead of `2^31 - 1`:** At `2^31 - 1`, a single lucky snipe is worth 21 million normal wins, destroying `MeanPts` and turning matches into a lottery. Moderate finite caps keep **both** Match Win % (Bradley-Terry Elo) **and** Cumulative Points (`MeanPts`) meaningful and comparable.

## Arenas (`scripts/run_arenas.py`)
1. **Overall Leaderboard** — Pooled across all 4 Round-Robin arenas.
2. **5P Standard (`N=5, M=100`)** — Classic Virtu 5-player arena (`1v4, 2v3, 3v2, 4v1`).
3. **3P Minimal (`N=3, M=100`)** — Smallest true LUPI (`1v2, 2v1`).
4. **10P Large Field (`N=10, M=200`)** — Wide collision zone (`1v9, 3v7, 5v5, 7v3, 9v1`).
5. **5P High-Stakes (`N=5, M=1000`)** — High-reward sniping tension.
6. **10P Grand Melee (`N=10, M=100`, 0 clones)** — All models at one table simultaneously.

## Incremental Caching (Skip Unchanged Bots)

`scripts/run_arenas.py` hashes each `bots/*_bot.py` file with SHA-256 and caches every `(arena, bot_a_hash, bot_b_hash)` result in `results/cache/`. Adding a new bot or editing one bot only simulates pairs involving that bot — unchanged matchups load instantly from cache:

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
- Arena tabs (`Overall`, `5P Standard`, `3P Minimal`, `10P Large Field`, `5P High-Stakes`, `Grand Melee`)
- Toggle ranking between **Bradley-Terry Elo (Win %)** and **Avg Score (`MeanPts`)**
- Interactive pairwise win-rate heatmap with W–D–L hover tooltips
- Reasoning-effort scaling (`Low` vs. `High`) cards
- Clickable model strategy profile modal with cross-arena stats and best/worst matchups

## Isolated Model Authoring Workflow

```bash
./scripts/export_sandboxes.sh <model_slug_1> <model_slug_2> ...
./scripts/collect_bots.sh
uv run python scripts/run_arenas.py
```

See [`PLAN.md`](PLAN.md), [`PROMPT.md`](PROMPT.md), and [`transcripts/README.md`](transcripts/README.md).
