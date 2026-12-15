# Phase 10 — historical holdout and prospective shadow evaluation

## Purpose

Phase 10 adds two separate evaluation paths:

1. **Historical completed-round holdout:** evaluate the frozen 2025+ round-state predictions against the survival-conditioned pre-fight baseline.
2. **Prospective paper shadow:** evaluate only signals actually recorded before event start, with later timestamped quotes and settled outcomes appended to the immutable ledger.

These evidence streams must not be merged. Historical round aggregates are retrospective and do not establish the information available to a live model at the original instant.

## Historical results

Run:

```bash
PYTHONPATH=src python scripts/evaluate_round_state_holdout.py --bootstrap-reps 1000
```

Input: `reports/bayesian_round_state_validation_holdout_predictions.csv`.
Output: `reports/PHASE10_HOLDOUT_EVALUATION.json`.

The 2025+ holdout contains 661, 516, 442, 41, and 38 fight-round rows for rounds 1–5 respectively. The calibrated V1 model log loss was 0.5928, 0.4610, 0.3633, 0.4317, and 0.4312, compared with survival-conditioned baseline log loss 0.6610, 0.6643, 0.6632, 0.6619, and 0.6786. Rounds 4–5 are small and are not reliably calibrated; interpret them cautiously.

The transition-feature V2 variant did not improve on V1 in Rounds 2–5 and remains exploratory. V1 is retained as the candidate. Event-cluster bootstrap intervals quantify uncertainty in log-loss gain versus baseline. These are retrospective metrics, not prospective odds/EV/ROI evidence.

The pooled round rows are not independent because a fight can contribute to multiple rounds. Use per-round results for primary interpretation. The evaluator explicitly labels this dependence.

## Prospective ledger improvements

`ProspectiveLedger.report()` now:

- Counts each signal once even when multiple closing snapshots exist.
- Uses the latest timestamped pre-event quote per signal as the closing proxy.
- Reports selected-side CLV rate and mean CLV in probability points.
- Reports settled win rate, Brier score, and log loss for the selected-side probability.
- Reports flat one-unit net return, ROI, and maximum drawdown as descriptive paper metrics.
- Reports predicted versus observed win rates by edge bucket.

Run:

```bash
PYTHONPATH=src python scripts/report_prospective.py --db data/prospective/prospective.sqlite3
```

Flat one-unit ROI is a diagnostic, not a staking recommendation. It does not model limits, voids, partial fills, correlated exposures, taxes, or execution slippage. A closing quote is a closing proxy only if it was captured from the intended market/book close to event start; the ledger cannot verify provider authenticity by itself.

## Data and integrity rules

- Signals must be frozen before event start and include model version and artifact SHA256.
- Closing quotes must occur after signal creation and before event start.
- Outcomes must be recorded after event start.
- Signal, quote, and outcome tables remain append-only.
- No backfilled historical round aggregates are accepted as prospective signals.
- No historical odds snapshot is re-labelled as an in-play quote.
- No sportsbook or provider network requests are made by these evaluation scripts.

## Acceptance gates before live-money consideration

1. Collect a prospective timestamped shadow sample across multiple events.
2. Verify event/fighter identity mapping and feed corrections against the provider's actual contract and payloads.
3. Demonstrate stable calibration by round and meaningful sample size; monitor Brier/log loss and calibration drift.
4. Demonstrate positive, repeatable CLV using consistently sourced market quotes, with uncertainty intervals.
5. Evaluate returns after realistic execution assumptions and account for multiple testing and event-level dependence.
6. Keep the system paper-only until all gates are independently reviewed.

No result in this phase establishes profitability or authorizes real-money execution.
