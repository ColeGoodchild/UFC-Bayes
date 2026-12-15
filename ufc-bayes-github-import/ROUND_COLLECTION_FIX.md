# Round collection fix

The collector erroneously called the aggregate-statistics parser on the toggled per-round DOM. It now requests only fight metadata from parse_fight and parses/validates both per-round tables independently.

Stop the running collector with Ctrl+C. Copy the two files in ufcstats-round-parser-fix.zip into your existing project, preserving the paths and replacing the old copies:

- scripts/collect_detailed_ufcstats.py
- src/ufc_predictor/data/normalized.py

Resume your previous command, for example:

```powershell
python scripts/collect_detailed_ufcstats.py --browser --start-year 2026
```

Do not delete data/external/official_rounds or data/raw/detailed_html. Saved checkpoints are reused; rejected fights have no completed checkpoint and will be retried, including from cached valid HTML. The existing aggregate parser remains unchanged by default for other workflows. A regression fixture reproduces the reported error and confirms complete paired per-round extraction through the metadata-only path. 22 targeted tests pass.
