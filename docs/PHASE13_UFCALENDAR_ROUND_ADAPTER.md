# Phase 13 — UFCalendar round adapter

## Verified sample
The uploaded response for fight ID `93366` has `meta.fight_id=93366` and two Round 1 rows. Fighter ID 177 is corner A (Charles Oliveira); fighter ID 111 is corner B (Diego Lopes). Both rows report 58 seconds from the sum of distance, clinch, and ground time.

Each fighter row contains all nine features consumed by the existing 12-feature state adapter: knockdowns, significant strikes landed/attempted, total strikes landed/attempted, takedowns landed/attempted, submission attempts, and control seconds. UFCalendar also returns additional position and strike-location detail that is preserved in the raw JSON artifact but not yet used by the existing model.

## Timestamp limitation
The observed round-stats payload has no source timestamp, revision ID, or per-stat update time. This adapter records a timezone-aware local import timestamp only and omits `source_event_at`. It must not be used to claim live availability or to backfill prospective signals.

## Data-quality gate
The adapter rejects unknown fighter IDs, A/B corner mismatches, duplicate fighter-round rows, missing canonical metrics, inconsistent round aliases, incomplete fight status, non-matching fight IDs, and unequal elapsed durations. It requires both fighters for every included round.

## Validation boundary
This one sample verifies the Round 1 completed-fight response shape. Additional multi-round fights must be sampled before treating the mapping as broadly validated. The current 12-feature model may consume the nine mapped metrics through the existing round-state feature builder, but no retraining or performance claim is made in this phase.
