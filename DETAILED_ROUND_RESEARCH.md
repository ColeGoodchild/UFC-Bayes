# Detailed UFCStats round research — October 11, 2026

## What changed
Both per-round tables are now supported: knockdowns; significant and total strikes landed/attempted; significant strike percentage; takedowns landed/attempted and percentage; submission attempts; reversals; control seconds; head/body/leg and distance/clinch/ground significant strikes landed/attempted. **TOTAL STR. means all strikes**, not total significant strikes. Source-displayed percentages are kept separately from fractions calculated from counts. Zero attempts produce a missing percentage rather than an invented value.

The exports contain 41,512 fighter-round rows for 2,734 fighters, with round rows for 8,836 fights. Of those, 8,795 have both table breakdowns, 41 have only the basic table, and 430 fighter-round rows lack historical control time. The full history table has 8,915 fights: 79 have no accepted round data, including all 12 fights on the October 10 card. Missing fields stay missing. Coverage and rejection files document these gaps.

**This is not a complete fresh scrape of UFCStats.** Both HTTP requests and a normal browser were attempted; the site returned an unrelated Loading page or 502 gateway errors. No official fight pages were successfully downloaded in this run. The usable fields were recovered from the stored UFCStats-derived mma-ai and Kairo datasets, with source hashes and labels preserved. The primary wide source ends August 8, 2026; older fallback rows do not fill the latest card. Current direct collection failure is recorded in `reports/detailed_ufcstats_collection.json`.

The additional 2,570 source fights supply historical inputs only. We retained the same 6,230 audited decisive target fights rather than quietly changing the training labels or evaluation scope. Supplementary IDs beginning `mirror_` are internal IDs, not official UFCStats fight IDs. Direct checkpoints, when available, take priority after metadata and identity checks. Outcome disagreements are quarantined for review rather than silently replacing audited outcomes.

## Features and chronological comparison
Added 110 A-minus-B historical features: 80 round-specific features across rounds 1–5 and 30 pooled location/position features. They measure output, absorption, accuracy, takedowns/defense, control, knockdowns, submissions, reversals, and available exposure. Five-minute denominator shrinkage and fixed Beta smoothing reduce extreme estimates from scant evidence; formulas are in `feature_dictionary.csv`. Missing control has its own exposure denominator. Rounds 3–5 describe fighters who reached those rounds, not a causal fatigue effect.

Every fight uses **strictly earlier event dates**. Same-day fights cannot update one another's features. Annual training folds use earlier years only; calibration uses prior chronological out-of-fold predictions. October 10 outcomes are excluded from these reconstructed evaluation folds and included only in final research-model fitting. Existing frozen predictions and dashboard recommendations were preserved.

Primary development comparison, 2019–2024, both fighters with at least two prior UFC bouts (1,907 identical fights):

| Model | Accuracy | Log loss | Calibrated log loss |
|---|---:|---:|---:|
| Baseline with recovered historical inputs | 60.78% | 0.655645 | 0.657358 |
| Baseline + pooled head/body/leg and position features | 61.67% | 0.652361 | 0.654533 |
| Baseline + all 110 detailed features | 59.78% | 0.670909 | 0.663780 |
| All detailed features, stronger fixed regularization | 59.62% | 0.667118 | 0.662519 |

The breakdown candidate improves accuracy by 0.89 percentage points and log loss by 0.003284 relative to the same-history baseline. Its event-bootstrap 95% interval for log-loss improvement is **−0.000313 to +0.006826**, including no improvement. These intervals are descriptive and do not adjust for trying several candidates.

On all 2,970 development fights (including rookies), the same-history baseline is 60.00% / 0.663904 and breakdowns are 60.74% / 0.662091. The original audited baseline has log loss 0.660943, better than either on this broader population. Additional features therefore do not establish a universal improvement. Results for 2025–2026 are available but those outcomes were previously inspected and are **not an untouched holdout**.

The new candidate models were fitted and saved as research bundles, not promoted to the dashboard. More round features made the primary development result worse. The modest breakdown improvement needs future frozen predictions before promotion. No new trustworthy betting ROI can be calculated from these stats alone; this experiment does not validate profitability or alter the historical paper ledger. Usable timestamped execution prices and prospective settlements remain necessary.

## Pandas and feature selection
`data/notebook/detailed_rounds/` contains:

- `fighter_rounds_full.csv`: one fighter per fight per round, IDs, readable names, opponent, dates, all counts, sources, and percentages.
- `fight_history_full.csv`: audited target metadata plus supplementary source history.
- `matchup_features.csv`: 6,230 target rows with strictly prior inputs, target, and metadata.
- `feature_columns.json`: explicit approved feature groups; outcome/source metadata is excluded.
- `round_dictionary.csv` and `feature_dictionary.csv`: units, definitions and missingness.
- `coverage.json`, `source_rejections.csv`, `detail_core_disagreements.csv`: provenance and gaps.

Example:

```python
import pandas as pd
rounds = pd.read_csv('data/notebook/detailed_rounds/fighter_rounds_full.csv', parse_dates=['event_date'], low_memory=False)
features = pd.read_csv('data/notebook/detailed_rounds/matchup_features.csv', parse_dates=['event_date'], low_memory=False)
```

Use `notebooks/detailed_round_feature_selection.ipynb` to add/drop prior features and rerun forward comparisons. Never merge the current fight's rounds onto its prediction row. Do not use fighter names, outcomes, final-round duration, or source metadata as predictors. Feature selection consumes development data; freeze the choice before collecting a genuinely new test period.

`reports/detailed_round_research_latest.json` points to the completed comparison directory containing model comparisons, fold dates, all out-of-fold probabilities, protocol/input hashes, and four final joblib bundles. Joblib files contain executable Python serialization; load only trusted project files and use the project dependency versions.

## Resume the full-site collector on your computer
From the project root in PowerShell, with your Python environment active:

```powershell
$env:PYTHONPATH = 'src'
python -m pip install playwright
python -m playwright install chromium
python scripts/collect_detailed_ufcstats.py --browser
```

This uses a normal browser and clicks both Per round controls. It enumerates completed events from 1993 onward, caches each HTML page and completed fight JSON, and waits at least 1.5 seconds between uncached requests. It stops on an unavailable/loading page; incomplete collection exits with an error and saves its progress report. Run the same command again to resume. Review `status`, failures, and enumerated versus completed counts in the report; do not assume completion merely because a process ended. Schema-invalid fights are recorded individually for review. You can try the request-based collector without `--browser`; `--offline` only reuses cached pages.

Once a collection run supplies usable pages, rebuild all exports and the comparison:

```powershell
python scripts/import_detailed_rounds.py
python scripts/finalize_detailed_round_exports.py
python scripts/research_detailed_rounds.py
```

These commands do not consume Odds API credits. The direct collector must finish successful enumeration and resolve rejected/missing fights before we can claim complete UFCStats coverage. Existing collection failure here cannot establish whether your local connection will succeed.

Stored source provenance: [mma-ai](https://github.com/DanMcInerney/mma-ai). Exact stored source files and SHA-256 hashes are recorded in `coverage.json`; direct pages retain URL, collection time, HTML hash, fighter identities and fight metadata in their checkpoints.
