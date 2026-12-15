# October 17, 2026 — frozen logistic / neural comparison

Locked at **11:46:00 a.m. Eastern (15:46:00 UTC), October 17**, before the saved official first-card broadcast start of **5 p.m. Eastern (21:00 UTC)**. Official event: https://www.ufc.com/event/ufc-fight-night-october-17-2026 . The live event page's 13 exact matchups match the archived canonical-ID card; no opponent was silently carried forward across a substitution.

## Existing models, no new training

- Skill-adjusted logistic (`skills_strong_replace_rates`): 64 inputs; development accuracy 61.18%, log loss 0.657074 on 2,970 annual-forward 2019–2024 fights including rookies. This is the established pre-signal logistic improvement over the former pooled model (60.67%, 0.662109 on the same population). The tiny exploratory weight-block gain was not selected after the last experiment.
- Current small neural ensemble (`nn_small_57`): 57 inputs; 32/16 hidden units, dropout 0.25, three seeds (42, 123, 2026); 61.25%, log loss 0.659584 on the same development fights. The wider NN has nearly identical log loss but lower accuracy; the established small model is retained.
- Both were already trained through October 10. Predictions use raw probabilities, with no card-specific calibration or feature selection. Existing model binaries and historical locks were preserved.

## Predictions

Each probability pair is listed in the same order as the fighter names. These are win probabilities, not probabilities of finishing by any particular method.

| Matchup | Logistic: first / second | Neural: first / second |
|---|---:|---:|
| Joaquin Buckley vs Mike Malott | 45.6% / 54.4% | 42.2% / 57.8% |
| Erin Blanchfield vs Jasmine Jasudavicius | 83.2% / 16.8% | 70.6% / 29.4% |
| Kyle Nelson vs Cristian Perez Gonzalez | 63.6% / 36.4% | 56.1% / 43.9% |
| Marc-Andre Barriault vs Kyle Daukaus | 21.4% / 78.6% | 33.3% / 66.7% |
| Louis Jourdain vs Timmy Cuamba | 42.9% / 57.1% | 40.8% / 59.2% |
| Mandel Nallo vs Nate Landwehr | 48.8% / 51.2% | 49.8% / 50.2% |
| Tanner Boser vs Jhonata Diniz | 46.2% / 53.8% | 48.5% / 51.5% |
| Julien Leblanc vs Nick Galanti | 48.0% / 52.0% | 63.9% / 36.1% |
| Javad Mahjoub vs Joel Faglier | 50.0% / 50.0% | 50.0% / 50.0% |
| Katlyn Cerminara vs Mackenzie Stiller | 72.0% / 28.0% | 62.3% / 37.7% |
| Chad Anheliger vs Steven Koslow | 32.7% / 67.3% | 48.3% / 51.7% |
| Melissa Croden vs Chelsea Chandler | 70.3% / 29.7% | 68.3% / 31.7% |
| Cody Chovancek vs SuYoung You | 33.8% / 66.2% | 29.3% / 70.7% |

The neural model favors Leblanc while logistic slightly favors Galanti. Mahjoub/Faglier is exactly even because the applicable inputs provide no separating signal; this is not evidence of equal underlying ability. Rookie labels and unknown measurements remain visible.

## Data and lock audit

The independent audit rebuilt all baseline and skill input columns from the historical data and reproduced both sets of probabilities. Model and input hashes are recorded in the immutable prediction manifest. The same-day timing policy validates the saved official earliest broadcast timestamp; it rejects locks at or after that time, rather than relying on the later main-card start.

Archived odds are inherited from the earlier lock with their original timestamps, and are explicitly not current offers. No new Odds API requests, betting allocations or profitability claims were made. Historical forecasts are not backfilled with new neural predictions.

The dashboard formats each historical fight's recorded method, round and elapsed-round clock. Decision labels are expanded to Unanimous Decision, Split Decision or Majority Decision. KO/TKO remains combined where UFCStats does not distinguish them. Missing fields are unavailable, never placeholder round/time values. These are actual results, not predicted finishing methods.

## Applying the update locally

Stop the local dashboard, extract `ufc-dashboard-ui-update.zip` into the existing project root (the folder containing `src` and `compose.yaml`), and allow replacement of included files. Restart the dashboard and press Ctrl+F5. For Docker, run `docker compose up -d --build` after extraction. The patch contains dashboard code, the frozen comparison and audit scripts; it does not replace data, model files, credentials or database state. Serving frozen probabilities does not require PyTorch in the dashboard image.

## Reproducing later

The included `scripts/lock_model_comparison.py` requires an existing verified pooled reference card and matching unchanged historical source hashes, then rechecks the official card, infers both existing models and independently audits the inputs before importing a new lock. It refuses changed opponents until a new reference card is verified, and refuses cards that have started. It uses the Python training environment with the neural dependencies for generation; the dashboard only reads the frozen output.

To independently re-audit this lock: `python scripts/audit_model_comparison.py` from the project root in the normal training environment.

## Validation

24 targeted API, result, storage, timing, tamper-detection and deployment tests passed, plus DOM behavior checks covering all 13 paired model outputs, disagreement flags, historical winners, dynamic finish clocks and absent historical neural locks. The staging smoke check passed for all five saved snapshots. Screenshot-based browser validation was unavailable.
