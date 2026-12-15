# Dashboard expected value update

Added source-paired EV to the existing FastAPI/Pandas and vanilla-JavaScript dashboard using frozen logistic/neural probabilities and saved decimal sportsbook quotes. A bookmaker selector controls the market line used on the board and in the four-way detail comparison. Positive, negative, zero and unavailable amounts have distinct text/color states. Change **`DASHBOARD_EV_STAKE = 100.0` in `src/ufc_predictor/config.py`** and restart the Python server (or rebuild the Docker image) to change the fixed USD stake in one place. This setting is independent of the paper ledger and its historical stakes.

## Exact calculations and assumptions

`EV = p × stake × (decimal_odds − 1) − (1 − p) × stake` returns net expected profit in dollars, excluding the returned stake from win profit.

| Display in each model view | Probability used | Payout used |
|---|---|---|
| Market EV | That selected bookmaker's saved margin-normalized market probability | That same bookmaker's saved decimal odds |
| Logistic model fair EV | Frozen logistic probability | Logistic fair decimal odds, `1 / p_logistic` |
| Neural model fair EV | Frozen neural probability | Neural fair decimal odds, `1 / p_neural` |

The two Market EV columns share a single market source and therefore match. Model fair EV is **zero by construction** for valid interior probabilities: `p × (1/p) − 1 = 0`. These are the source pairings requested, rather than model probabilities applied to sportsbook payouts. The board's old median market probability and probability-point difference remain separately labelled; the median is never mixed with a particular bookmaker's payout for EV. Source prices are saved snapshots with their original timestamps, not refreshed offers.

The existing dashboard supplies decimal prices and model probabilities. Fair model prices are derived from unrounded probabilities; display rounding is never fed back into the calculation. `to_decimal_odds` additionally supports American odds (`+200 → 3.0`, `−200 → 1.5`) and implied-probability odds (`q → 1/q`) for callers using other formats.

## UI and API

- The board shows each fighter's probability, model fair decimal price, market EV and own-model fair EV in both model columns.
- Details includes a two-fighter, four-EV table: logistic market/fair and neural market/fair, plus source probabilities and prices.
- The board and detail bookmaker selectors stay synchronized. DraftKings is the default if present, then FanDuel, then the first saved bookmaker. A missing selected-book line stays missing; a different book is never substituted silently.
- `GET /api/cards/{card_id}/ev` returns the stake, source descriptions, available bookmaker list and each fighter's model fair values and bookmaker-specific market values. The endpoint reuses the comparison integrity checks and does not load model binaries or perform inference.
- Amounts include a sign and color: green positive, red negative, neutral zero, and `—` with an explanatory tooltip for unavailable values.

## Edge cases

Missing odds, absent lines, missing model locks, invalid/nonfinite inputs, and nonpositive stakes return unavailable values, not NaN/Infinity. One missing price does not suppress the other fighter's valid value. No historical neural prediction is backfilled. Probabilities 0 and 1 are valid with an existing finite quoted payout (`p=0` loses the stake; `p=1` earns the quoted win profit). Their own fair odds are not finite/actionable prices, so own-model EV is unavailable at those boundaries. Values use full saved precision, and numerical zero is normalized to positive `0.0`.

## Files added

- `src/ufc_predictor/evaluation/expected_value.py` — pure conversion, EV, source-value and card-adapter functions.
- `tests/test_expected_value.py` — favorites, underdogs, even-money, conversion, precision, scaling, overflow, missing inputs, boundary probabilities and source pairing.
- `tests/test_ev_api.py` — existing frozen models and quotes, missing lines/models, read-only behavior, and stake configuration.
- `EV_DASHBOARD_CHANGES.md` — this guide and complete change list.

## Files modified

- `src/ufc_predictor/config.py` — the single named EV stake constant.
- `src/ufc_predictor/api/app.py` — read-only EV endpoint using existing model/quote structures.
- `src/ufc_predictor/api/static/app.js` — EV rendering, source odds, bookmaker selection, placeholders and safe null-price formatting.
- `src/ufc_predictor/api/static/index.html` — source selector, stake note, clearer median/selected-book labels and asset cache version.
- `src/ufc_predictor/api/static/style.css` — EV sign/color states and responsive source/table layouts.
- `scripts/smoke_dashboard.py` — deployment checks for EV identities and finite/null amounts.
- `src/ufc_predictor/evaluation/lock_timing.py` — exact-byte hashing followed by explicit UTF-8 decode of saved official HTML.
- `src/ufc_predictor/storage/database.py` — passes saved HTML bytes to the integrity validator, avoiding Windows locale/newline conversion.
- `tests/test_model_comparison.py` — UTF-8/non-ASCII/CRLF evidence regression; modified evidence still fails validation.

The encoding fix addresses the reported Windows startup hash mismatch while retaining exact evidence checks. Frozen prediction files, official HTML, model weights, historical data, paper stakes and settlement ledgers are unchanged.

## Apply and run

Extract `ufc-dashboard-ui-update.zip` into the existing project root (the folder containing `src` and `compose.yaml`), allowing replacement of included code files. This cumulative patch includes the previous comparison UI and frozen October 17 forecasts, so the previous small UI patch is not a prerequisite. Restart the dashboard and hard-refresh with Ctrl+F5.

PowerShell, with your existing environment activated:

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:PYTHONUTF8 = "1"
python -m uvicorn ufc_predictor.api.app:app --host 127.0.0.1 --port 8000
```

For Docker after extraction:

```powershell
docker compose up -d --build
```

Open http://localhost:8000. No new runtime dependencies or Odds API calls are required.

## Validation

67 targeted tests passed, covering EV math/edge cases, EV API, existing API, results, model comparison, data storage and deployment. DOM interaction checks passed for all 104 board EV values and the eight-value detail table, source switching, missing lines, missing model locks, signs/colors and historical winner/finish displays. Screenshot-based browser testing was unavailable.

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m pytest tests/test_expected_value.py tests/test_ev_api.py tests/test_model_comparison.py tests/test_api.py tests/test_deployment.py tests/test_dashboard_results.py tests/test_dashboard_refresh.py tests/test_database.py -q
```
