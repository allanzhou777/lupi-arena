# Bots Directory

Neutral reference baselines shipped on `main`:
- `bots/baselines.py`: `MinValueBot`, `UniformRandomBot`, `GeometricDecayBot`, `EmpiricalBestResponseBot`
- `bots/deterministic_bot.py`: `DeterministicAdaptiveBot` (`family_name = "baseline_deterministic"`)
- `bots/neural_bot.py`: `OnlineNeuralBot` (`family_name = "baseline_neural"`)

Place each evaluated model's non-LLM bot in its own module here after exporting it from its isolated sandbox:
- `bots/astra_high_bot.py` -> `class AstraHighBot(BaseBot): family_name = "astra_high"`
- `bots/astra_low_bot.py` -> `class AstraLowBot(BaseBot): family_name = "astra_low"`
- `bots/neon_high_bot.py` -> `class NeonHighBot(BaseBot): family_name = "neon_high"`
- `bots/claude_bot.py` -> `class ClaudeBot(BaseBot): family_name = "claude"`

Validate and run:

```bash
uv run lupi-arena --validate \
  --bot bots.astra_high_bot:AstraHighBot \
  --bot bots.neon_high_bot:NeonHighBot

uv run lupi-arena \
  --bot bots.astra_high_bot:AstraHighBot \
  --bot bots.neon_high_bot:NeonHighBot \
  --players 5 --rounds 200 --matches-per-split 10 --all-variants --by-split
```
