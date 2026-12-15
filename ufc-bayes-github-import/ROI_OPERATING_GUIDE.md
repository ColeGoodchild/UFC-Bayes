# Trustworthy ROI: implemented workflow and remaining evidence

## Implemented

- Existing immutable prediction, model, rule and quote locks remain unchanged. Original paper cohort is DraftKings EV>=5%, one unit flat; dashboard filters and retrospective Kelly studies do not silently alter that cohort.
- Score writes now require locked home/away fighter IDs, retain outcomes for the full reported card, reject dropped or conflicting previously recorded outcomes, and hash outcome/settlement evidence and summaries. Independent authentication remains a separate requirement.
- Official UFC cancellation sources are supported without requiring a nonexistent completed-fight page. Cancellations are never inferred from a missing fight. Draws/no-contests/cancellations are void under the paper protocol; actual venue rules require confirmation.
- Audit reports show selection/price coverage, pending/void counts, calibration bins, Brier/log loss/accuracy and a matched market benchmark. Empty results remain null. Whole-cohort drawdown is withheld until the cohort's cards reconcile, avoiding a misleading incomplete equity curve.
- Blank availability/execution checklists preserve selected prices and decision timestamps. Empty limits, fees and availability are unknown, never zero or verified. Actual receipt cash arithmetic is separate, includes fees and void refunds, and never claims source authentication or policy attribution.
- Existing budget-limited Odds API collector retains timestamped paired prices and quota accounting. No paid historical request, live wager or deployment is part of this update.

## Local commands

From the project root with the environment active:

```
python scripts/collect_odds_api.py --help
python scripts/reconcile_results.py --help
python scripts/paper_evaluation.py --help
python scripts/shadow_evaluation.py --help
python scripts/audit_roi_readiness.py
python scripts/receipt_roi.py --help
```

Use the established PYTHONPATH=src configuration (PowerShell: `$env:PYTHONPATH="src"`) if running from source without an editable install. After the event, refresh normalized completed fights, reconcile the locked prediction directory, and feed the identity-bearing results to the paper scorer. The separate shadow scorer requires its own outcome schema. Do not manually infer or invent results. New paper score snapshots retain prior outcomes; corrections require explicit review rather than replacement.

`receipt_roi.py` requires bet_id, provider_event_id, accepted_at, settled_at, stake_dollars, returned_dollars, fees_dollars, status and receipt_reference. Times must include timezone. Gross returned dollars include returned principal; fees are additional charges not already deducted from that gross figure. Pending bets are not inputs to settled cash arithmetic and must remain in the exposure ledger. Receipts do not automatically establish that a trade followed the frozen model policy.

## Evidence still needed

Future outcomes cannot be obtained early. Current eight selections remain pending. Account-specific availability, limits and acceptance cannot be inferred from an odds aggregator. Local hashes detect modification against retained hashes but do not provide independent trusted timestamps. The existing original locks cannot acquire retrospective trusted attestation.

User input that would improve the next implementation: the sportsbook(s) actually accessible, state/country for availability context, whether all evaluation will remain paper-only, and a hypothetical bankroll for a separately registered future staking policy. Existing $1,000 Kelly research assumptions are illustrative and are not authorization to wager. Never share account credentials or API secrets. If actual wagers already exist, optional redacted accepted/settled receipts can support cash accounting; no wager is needed to continue paper evaluation.

For paper-only evaluation, retain a dated sportsbook quote/availability capture at decision time when possible. If fees or limits are unavailable, mark them unknown. A later quote cannot prove earlier availability. A timestamp service or independently retained publication could attest future frozen artifacts, but cannot validate their input accuracy or repair past records.

## Model improvement discipline

Continue the already registered baseline-versus-shrinkage prospective comparison. Existing chronological record, finishing-rate and forest studies remain exploratory; do not reinterpret them as an untouched positive-return test. Calibration and profitability diagnostics populate as independently reconciled outcomes arrive. Additional context or market features require timestamped historical backfill and a separately frozen challenger. No model version changes or extra model searches are justified merely to force a positive historical ROI. The existing 30-card/minimum-sample review criteria remain unchanged; deployment requires reviewed positive-return evidence, not a positive point estimate alone.
