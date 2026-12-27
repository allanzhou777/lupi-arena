# Bots Directory

Trivial reference baselines shipped on `main` (intentionally minimal so they do not leak strategies):
- `bots/baselines.py`:
  - `MinValueBot` (`family_name = "baseline_min"`)
  - `FixedMidBot` (`family_name = "baseline_mid"`)
  - `UniformRandomBot` (`family_name = "baseline_uniform"`)

Place each evaluated model's bot in its own module here after exporting it from its isolated sandbox:
- `bots/astra_high_bot.py` -> `class AstraHighBot(BaseBot): family_name = "astra_high"`
- `bots/astra_low_bot.py` -> `class AstraLowBot(BaseBot): family_name = "astra_low"`
- `bots/neon_high_bot.py` -> `class NeonHighBot(BaseBot): family_name = "neon_high"`
- `bots/claude_bot.py` -> `class ClaudeBot(BaseBot): family_name = "claude"`
