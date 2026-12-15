# Phase 15 — UFCalendar multi-fight historical schema validation

## Purpose

Validate the completed-round REST schema across a small, deliberately stratified set of fights before expanding historical collection. This is a provider-contract and feature-construction exercise, not model training or a claim about live-state predictive performance.

## Safe execution

The collector is offline by default. Its explicit \`--execute\` mode makes one fight-search request and no more than five \`/fights/{id}/rounds\` requests (six total). It stores raw JSON before validating it. The free-tier key is read only from the local \`UFCALENDAR_API_KEY\` environment variable and must never be committed or pasted into chat.

\`\`\`powershell
$env:PYTHONPATH = "src"
python scripts/collect_ufcalendar_sample.py
python scripts/collect_ufcalendar_sample.py --execute
\`\`\`

The collector looks for these structural strata:

1. Three-round decision.
2. Five-round decision.
3. Finish in round two.
4. Finish in round three.
5. Finish in round four or five.

It chooses at most one distinct fight per stratum from the single search result page. If a stratum is absent, it reports that explicitly rather than silently substituting another fight. The search limit defaults to 50; the request cap is configurable but cannot exceed five round-stat requests.

## Offline revalidation

After raw files are saved, validation can be repeated without using the API:

\`\`\`powershell
python scripts/collect_ufcalendar_sample.py --validate-only
\`\`\`

Raw files are stored in \`data/provider/ufcalendar/phase15_sample/\` along with \`phase15_manifest.json\`. Preserve this directory as an immutable source snapshot; do not edit raw provider responses in place.

## Validation gates

- Fight and fighter identity matches the round endpoint metadata.
- Both fighter rows exist for every round, with consistent A/B corner mapping.
- All nine required metrics exist and are finite/non-negative.
- Fighter elapsed durations agree within each round.
- Round sequence is contiguous from round one.
- Decision fights include the scheduled rounds; finishes include the result round.
- Existing 12-feature round-state builder succeeds for each completed round.

## Interpretation and limitations

A passing sample validates the observed completed-round REST payload and our adapter for those sampled fight types only. It does not establish that every historical event is covered, that every optional statistic is consistently populated, or that the provider offers a live feed. The observed payload lacks per-stat source event timestamps; local \`captured_at\` is not a substitute. Do not use these historical aggregates as timestamp-valid live replay or to make ROI/CLV claims.
