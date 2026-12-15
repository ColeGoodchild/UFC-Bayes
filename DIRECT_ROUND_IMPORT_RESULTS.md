# Direct UFCStats round import — October 11, 2026

This report supersedes the earlier stored-source-only comparisons in `DETAILED_ROUND_RESEARCH.md` and `UFCSTATS_CHROMIUM_AND_FOREST.md`.

The uploaded `ufcstats-round-checkpoints.zip` was CRC-checked; every checkpoint matched its SHA-256 manifest and passed paired fighter/round/count/duration/percentage and strike-partition validation. The attachment was not altered.

## Collection and coverage

- 7,395 valid direct fight checkpoints; 35,712 fighter-round rows; February 5, 2011 through October 10, 2026.
- All 6,345 fights in the audited target-history scope matched direct records, including all 12 October 10 fights. No identity, corner, outcome or finish-metadata disagreements were found.
- Combined accepted direct and older stored history: 8,915 fights, 41,952 fighter-round rows and 2,750 fighters.
- Both round tables are now available for every fight in that combined history. This fills 79 previously missing-round fights and 41 previously basic-only fights.
- 430 older stored rows still lack control time. Those missing values remain missing; both-table coverage does not mean every historical field was recorded.
- The collection was intentionally interrupted: 7,406 fight URLs enumerated, 7,395 checkpointed, 11 remaining in that interrupted enumeration. Earlier events were not all enumerated. **This is not a complete all-site scrape.** The completed pass fully covers the current audited scope; there is no need to collect pre-2011 fights for this rebuild.

`reports/round_checkpoint_upload_audit.json`, `direct_round_import_audit.json`, `direct_source_metadata_review.csv`, `direct_round_stat_revisions.csv` and `direct_large_control_changes.csv` record the audit. 984 previously missing statistic cells in overlapping rows were filled. Most changed known values are control seconds: 95% of those differences are at most two seconds. Six larger control changes occur in one bout, where the older source assigned control to the opposite fighter; the direct checkpoint's fighter-ID-aligned rows take precedence. Full changes are logged rather than silently discarded.

## Rebuild and comparison

The four Python stages behind `rebuild_round_models.ps1` were run in order: import, finalize CSV exports, detailed logistic research and random-forest research. Windows PowerShell itself is not available in this execution environment. Importing 7,395 checkpoints was changed to a single batched frame replacement to avoid copying the entire dataset for every fight. Existing canonical corner order and audited labels are retained, with outcome comparisons based on winner identity rather than corner letters. A regression test covers a swapped source corner order.

The model target set remains the original 6,230 audited decisive fights. Additional historical fights supply prior features. All final research bundles include October 10 in their fitting data; reconstructed validation excludes that card. Annual folds train on earlier years only; probability calibration uses earlier chronological out-of-fold predictions. No current bout's statistics enter its own prediction inputs.

Primary development results, 2019–2024, 1,907 identical fights with both fighters having at least two prior UFC bouts:

| Model | Accuracy | Raw log loss | Prior-fold calibrated log loss |
|---|---:|---:|---:|
| Logistic, same-history baseline | 60.78% | 0.655641 | 0.657348 |
| Logistic + pooled breakdown features | 61.62% | 0.652429 | 0.654594 |
| Logistic + all detailed features | 59.73% | 0.670945 | 0.663793 |
| Random forest, same-history baseline | 60.57% | 0.659687 | 0.655800 |
| Random forest + pooled breakdown features | 61.20% | 0.662024 | 0.655776 |

Pooled breakdowns improve logistic accuracy by 0.84 percentage points and log loss by 0.003212. The descriptive event-bootstrap 95% interval for log-loss improvement is −0.000369 to +0.006757, including no improvement. The forest's accuracy increases while raw log loss worsens; calibrated loss is nearly identical between forest versions. More correct thresholded picks alone do not establish better betting probabilities.

On all 2,970 development fights including rookies, logistic baseline is 60.03% / 0.663863; logistic breakdowns 60.67% / 0.662109; forest baseline 60.13% / 0.663404; forest breakdowns 60.91% / 0.664874. The original audited logistic has lower log loss, 0.660943, on this broader population. Improvement therefore depends on the comparison and population; this experiment is not universal evidence of better probabilities.

Development outcomes were used earlier to choose the pooled feature family. 2025–2026 results were already seen and are not an untouched holdout. Statistics were collected after the events and may include later source revisions. These retrospective results do not demonstrate prospective profitability. The existing dashboard model, frozen predictions, and paper records were preserved; 37 corresponding files matched the previous project archive byte-for-byte. The newly fitted candidates are research bundles, not automatically promoted.

## CSVs and trained models

`data/notebook/detailed_rounds/` contains `fighter_rounds_full.csv` (41,952 × 42), `fight_history_full.csv` (8,915 × 18), `matchup_features.csv` (6,230 × 346), readable names, dictionaries, explicit feature allowlists, missingness and source coverage. IDs join tables; current-fight round rows must never be directly joined as predictors of that same fight.

```python
import pandas as pd
rounds = pd.read_csv('data/notebook/detailed_rounds/fighter_rounds_full.csv', parse_dates=['event_date'], low_memory=False)
features = pd.read_csv('data/notebook/detailed_rounds/matchup_features.csv', parse_dates=['event_date'], low_memory=False)
```

`reports/detailed_round_research_latest.json` and `reports/detailed_forest_research_latest.json` point to the new comparison reports, predictions, input hashes and final model bundles. The feature-selection notebook reads the updated matrix. Model bundles contain `model`, `calibrator` and `feature_columns`; use approved columns only. Load only trusted joblib files.

31 targeted tests passed. Input hashes, paired row uniqueness, coverage, chronological prediction/calibration dates, model probability complementarity and CSV readability were checked.

To reproduce on Windows from this updated project, using the existing Python environment and checkpoints:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\rebuild_round_models.ps1
```

No further scrape, Docker or Odds API credits are needed for this rebuild. Collection reports continue to show `interrupted` because that accurately describes the source pass; model rebuilding succeeds using the valid completed checkpoints.
