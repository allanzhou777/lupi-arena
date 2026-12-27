# Bots Directory

Place each AI model's bot in its own module here, subclassing `lupi_arena.BaseBot`:

- `bots/codex_bot.py` -> `class CodexBot(BaseBot): family_name = "codex"`
- `bots/neon_bot.py` -> `class NeonBot(BaseBot): family_name = "neon"`
- `bots/claude_bot.py` -> `class ClaudeBot(BaseBot): family_name = "claude"`

Then run a head-to-head tournament with:

```bash
uv run lupi-arena \
  --bot bots.codex_bot:CodexBot \
  --bot bots.neon_bot:NeonBot \
  --mode integer --players 5 --rounds 200 --by-split
```
