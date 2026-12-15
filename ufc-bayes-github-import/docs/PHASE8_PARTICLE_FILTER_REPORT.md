# Phase 8 completion report — particle posterior

**Status:** implemented; focused validation passed. **Scope:** paper research only.

## Delivered

- `src/ufc_predictor/live/particle_filter.py`: seeded particle posterior over latent pre-fight log-odds, survival-conditioned round evidence, predictive-likelihood importance weights, weighted 90% interval, and ESS.
- `scripts/predict_round_particles.py`: loads the calibrated Bayesian round-state artifact, validates the selected round updater, writes JSON output with `p_a`, `lower_a`, and `upper_a` fields for downstream market comparison.
- `tests/test_round_particle_filter.py`: deterministic behavior, A/B symmetry, interval bounds, ESS, and malformed-input checks.
- `docs/PHASE8_PARTICLE_FILTER.md`: methodology, operating instructions, and explicit limitations.

## Validation

Focused command:

```bash
PYTHONPATH=src pytest -q tests/test_round_particle_filter.py tests/test_bayesian_round_state.py tests/test_bayesian_bradley_terry.py tests/test_market.py tests/test_prospective_ledger.py tests/test_live_stream_replay.py tests/test_mispricing.py
```

Result: **29 passed in 2.67s**.

CLI smoke test against the existing calibrated artifact: passed with a 1,000-particle sample and valid ordered probability interval. This was a software smoke test using zero-valued feature inputs, not a predictive-performance evaluation.

## Statistical and operational caveats

1. The deployed round-state models use cumulative round statistics and are trained separately by round. This implementation therefore recomputes each completed-round snapshot from the frozen pre-fight prior. It does not chain round 1, 2, and 3 snapshots as independent evidence.
2. The particle interval is an approximation conditional on the existing Gaussian evidence model and configured prior-logit spread. It is not yet empirically calibrated for coverage.
3. This is not continuous in-round inference. No event feed has been connected or validated.
4. No external provider calls, credentials, odds API requests, production DB writes, or bet placement occurred.
5. Passing unit tests and the CLI smoke test does not establish prospective ROI, CLV, or improved predictive accuracy.

## Next milestone

Phase 9 should build a strict observation-to-feature adapter from verified provider payloads and a genuine incremental event-likelihood model. Once Sportradar access and a representative sample payload are available, test event identity, source timestamps, availability timestamps, correction handling, fighter-side mapping, round boundaries, and replay determinism before enabling live ingestion. In the meantime, use the existing completed-round snapshot workflow only.
