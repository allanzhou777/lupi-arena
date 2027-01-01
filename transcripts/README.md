# Bot Development Transcripts

Store the full development trace for each competing bot here as `<model_slug>.log` (or `.jsonl` / `.md`), recorded from outside each model's isolated sandbox so no model can see another model's trace during development.

Expected files (one per submitted bot):
- `transcripts/neon_high.log`
- `transcripts/neon_low.log`
- `transcripts/helium_high.log`
- `transcripts/helium_low.log`
- `transcripts/opus_5_6_low.log`
- `transcripts/opus_5_6_high.log`
- `transcripts/astra_low.log`
- `transcripts/astra_high.log`

To capture a trace while running an interactive CLI session in an isolated sandbox:

```bash
(cd /tmp/lupi-eval-<model> && script -q "$REPO_ROOT/transcripts/<model>.log" <cli-command>)
```

Note: raw `transcripts/*.log` files are gitignored by default to avoid committing terminal escape sequences or local machine paths.
