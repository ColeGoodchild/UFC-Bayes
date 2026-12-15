# Phase 8 — round-state particle posterior

## What this adds

- `RoundStateParticleFilter` propagates a seeded ensemble of plausible pre-fight log-odds through the existing round-specific Bayesian evidence updater.
- The filter evaluates the updater's survival-conditioned prior and class-conditional Gaussian likelihoods for each particle, importance-weights particles by the predictive likelihood, and reports a weighted posterior mean plus a 90% interval and effective sample size.
- `scripts/predict_round_particles.py` loads the calibrated round-state artifact and produces a JSON prediction. Its output includes `p_a`, `lower_a`, and `upper_a`, so it can be combined with the existing market-signal input fields and passed to `scripts/create_research_signal.py`.

## Critical statistical boundary

The existing round-state artifact is trained on **cumulative** round aggregates, separately by round. It is not an incremental observation likelihood model. Therefore this implementation treats each completed-round snapshot as a fresh posterior calculation from the frozen pre-fight prior. Do not feed round 1, round 2, and round 3 cumulative snapshots as independent evidence or chain their outputs; that would double-count evidence. For a later round, rerun the particle calculation with that round's cumulative features and the same original pre-fight prior.

This is a particle-based uncertainty approximation around the existing MAP/Gaussian evidence model, not a fully Bayesian posterior over all model parameters. Its interval reflects the configured prior-logit particle spread and particle reweighting, not empirically calibrated coverage. The default 90% interval is a research diagnostic, not a confidence guarantee.

## Usage

Create a JSON file containing `round_number`, `prior_probability_a`, and every feature listed in the artifact's `state_features` (the 12 fields in `scripts/train_bayesian_round_state.py`). Optional metadata such as `fight_id`, `fighter_a`, `fighter_b`, `created_at`, `event_start`, `entry_book`, `odds_a`, and `odds_b` is preserved where supported.

```bash
PYTHONPATH=src python scripts/predict_round_particles.py \
  --input path/to/completed_round_snapshot.json \
  --particles 20000 --seed 17 \
  --output path/to/particle_prediction.json
```

Merge the resulting probability fields with the required prospective-signal metadata and current two-way decimal odds, then use:

```bash
PYTHONPATH=src python scripts/create_research_signal.py --input path/to/combined_signal.json
```

No network calls, provider polling, bet placement, or production-database writes are performed by these commands.

## Validation

Unit tests cover deterministic seeded output, probability interval ordering, effective sample size bounds, A/B symmetry, and malformed feature rejection. These tests validate implementation behavior, not prospective predictive lift. A chronological prospective comparison is still required before considering any deployment.

## Deferred

- Incremental per-event likelihood model suitable for genuine sequential within-fight updates.
- Provider-specific event normalization and timestamp/correction semantics, pending verified Sportradar access and sample payloads.
- Empirical interval calibration and prospective CLV/ROI evaluation.
