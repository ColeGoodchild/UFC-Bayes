# Audit and latest-card update — 2026-10-11

The data audit and chronological revalidation are complete. Repeatable profitability has NOT been demonstrated. Old accuracy and ROI figures based on round-one-as-total statistics are superseded; frozen predictions remain immutable.

## Data and results

6,345 fights have an explicit audit disposition. Statistics were recovered for 6,266: 6,225 linked to external round sources and 41 single-round legacy records accepted under weaker provenance. 4,661 fights had the first-round-counts-as-totals problem. 1,279 control-clock disagreements and one other count disagreement are recorded rather than hidden. Two winner discrepancies were later no-contest corrections; current corrected labels were retained.

79 bouts lack accepted complete statistics (67 earlier bouts plus all 12 October 10 bouts). Their statistics remain missing; outcomes, experience and record history advance, while rate denominators exclude incomplete-stat bouts. Source mirrors are retrospectively revised, not historically timestamp-attested. One Rountree/Roberson takedown-attempt discrepancy is retained under the two-mirror reconstruction and explicitly flagged.

All 12 October 10 results were added: 11 decisive bouts and one draw. New research training includes the 11 decisive rows; the draw remains in raw history. No latest-card outcome enters the reconstructed pre-card evaluation.

## Frozen prospective paper evaluation

Original forecasts: 7/11 correct (63.64%), log loss 0.745505, Brier 0.271791. Both stored price snapshots share those probabilities and are NOT two independent events.

Earliest registered DraftKings strategy: eight selections, seven settled, one void, no pending. Net +3.45 units, settled-stake ROI +49.29%; with the frozen 2% winning-payout stress, +47.44%. At an illustrative $10/unit: $70 settled stakes, $80 initially allocated including the refunded draw, +$34.50 net; $1,000 would become $1,034.50. This dollar conversion is not a newly frozen stake policy. Paper quotes were not verified executable. One event is insufficient, and the model had the statistics defect: retain this legacy cohort separately from any future corrected-model cohort.

## Chronological model diagnostics

Train on earlier calendar years only; evaluate 2019–2026 with 2017–2018 out-of-sample calibration seeds. Each annual calibrator uses only earlier out-of-sample outcomes. No hyperparameter search. Below is the 2019–2024 development comparison where both fighters have two prior observed UFC bouts. Accuracy is a fraction; lower log loss/Brier is better.

```csv
candidate,n,accuracy,log_loss,brier,ece10
baseline_calibrated,1902,0.6077812828601472,0.6574149332099762,0.2326612229344478,0.0477219850605137
baseline_raw,1902,0.6077812828601472,0.6554630189938032,0.2317829377786916,0.0440923581245499
round_history_calibrated,1902,0.6046267087276551,0.658512608515042,0.233144931373151,0.0508303164532888
round_history_raw,1902,0.6046267087276551,0.6558154651353348,0.2319196421387962,0.0474241424337731
```

Round-history signals did not improve this development comparison. Post-hoc calibration did not improve the baseline's proper scoring losses either. The calibrated model is retained for comparison, not selected for deployment. The saved research bundle contains raw baseline and separately accessible calibrator; neither is promoted to dashboard betting recommendations.

## Historical conditional ROI

Primary two-prior population; positive quoted EV, one side per fight, no confidence threshold. Only 1,209 of 2,527 evaluated eligible fights have matched archived paired prices; 1,318 are missing prices. Price coverage ends in 2023. All eligible matched fights were considered, not a 220-fight subset.

```csv
candidate,strategy,bets,net_profit_dollars,roi
baseline_calibrated,flat_10,1171,-271.90000000000003,-0.0232194705380017
baseline_calibrated,fixed_reference_quarter_kelly,1171,-298.0820762175057,-0.0306832852625244
baseline_calibrated,compounded_quarter_kelly,1171,-318.86543523176704,-0.0423220603894446
baseline_raw,flat_10,1164,-158.90000000000006,-0.0136512027491408
baseline_raw,fixed_reference_quarter_kelly,1164,-63.62542090839196,-0.0065482695471798
baseline_raw,compounded_quarter_kelly,1164,-133.40547382835004,-0.0157607086629837
round_history_calibrated,flat_10,1179,-363.4,-0.0308227311280746
round_history_calibrated,fixed_reference_quarter_kelly,1179,-434.29954200928455,-0.0445404356256531
round_history_calibrated,compounded_quarter_kelly,1179,-404.9815276069849,-0.0556597882410619
round_history_raw,flat_10,1166,-54.69999999999996,-0.0046912521440823
round_history_raw,fixed_reference_quarter_kelly,1166,-231.08441010733125,-0.023702203643573
round_history_raw,compounded_quarter_kelly,1166,-265.2591764553366,-0.033016607316944
```

Kelly uses quarter Kelly, $1,000 reference/initial bankroll, 2% per-bet and 5% per-date caps. All primary variants lost money. Baseline raw flat ROI -1.37% has descriptive event-bootstrap 95% interval [-8.31%, +5.59%]; this does not establish profitability or definitively rule out a small edge. Larger accuracy alone is not evidence of betting value.

Archived odds lack verified decision-time availability, same-book pairing and execution. Historical ROI covers decisive fights with prices, not a complete all-fight settlement ledger. All/rookie sensitivities, market benchmarks, missing-price coverage, stake ledgers, drawdown, calibration bins and fold cutoffs are included in the report directory. Outcome-mismatched archived prices are retained and flagged in the primary method; exclusion is only a sensitivity. No such conflicts occurred in the primary covered sample. Payout-stress Kelly results hold original recorded stakes fixed, not a recursively restaked stress simulation. Bootstrap intervals are descriptive; all/rookie and feature comparisons are exploratory. 2025–2026 was previously inspected, so no fresh historical holdout is claimed.

## Files for pandas and feature selection

- `data/notebook/matchup_features.csv`: 6,230 decisive modeling rows, 236 columns; strictly prior-event history, target and metadata.
- `data/notebook/feature_columns.json`: default 27-feature list and explicit feature allowlists. Use symmetric difference features with the supplied symmetric model.
- `data/notebook/feature_dictionary.csv`: roles, definitions and missingness.
- `data/notebook/fights.csv`: all 6,345 outcomes, including draws/NC.
- `data/notebook/fighter_fight_totals.csv`, `fighter_rounds.csv`, `pre_fight_snapshots.csv`, `fight_audit.csv`, `statistic_disagreements.csv`: supporting tables and provenance.
- `notebooks/audited_feature_selection.ipynb`: editable development experiment starter.
- `reports/audit_revalidation_latest.json`: points to diagnostics, CSV betting ledgers and `audited_research_model.joblib`.

Do not use IDs, names, current fight outcomes, method, finish time, or split labels as predictors. Current physical profiles are not historically versioned. Select features on development folds only, and pre-register a new prospective corrected-model cohort before outcomes. Keep the latest card out of any claimed new test.

## Reproduce (PowerShell, project directory)

```powershell
$env:PYTHONPATH = "src"
python scripts/complete_data_audit.py
python scripts/export_notebook_data.py
python scripts/revalidate_audited_model.py
```

The original processed files are preserved for forensic comparison. Use `data/notebook` for corrected research; do not run the old trainer on legacy statistics and assume it is repaired. The latest model is research-only and the dashboard continues to warn against legacy stake recommendations.

Remaining evidence needed: detailed official statistics for the 79 flagged bouts, timestamped executable-price evidence, and a new preregistered prospective evaluation of the corrected model. No cloud spend is justified by these results yet.
