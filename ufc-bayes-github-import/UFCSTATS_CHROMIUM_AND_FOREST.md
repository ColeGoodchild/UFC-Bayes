# Random forest results and Chromium collection

The forest was retrained with the **27 baseline features plus 30 prior head/body/leg and distance/clinch/ground features**. These were the feature family that helped logistic regression. We did not add the 80 round-number-specific features that worsened that model.

Annual forward folds train on earlier years only, with symmetry augmentation/projection and prior-fold calibration. The forest uses the existing fixed research settings: 300 trees, depth 6, minimum leaf size 10, sqrt feature sampling, seed 42. No parameter search. Both forest candidates were finally fitted on all 6,230 audited decisive target fights; supplementary bouts supply prior history only.

Primary development comparison: 2019–2024, **1,907 matched fights where both fighters have at least two prior UFC bouts**:

| Model | Accuracy | Raw log loss | Prior-fold calibrated log loss |
|---|---:|---:|---:|
| Random forest, baseline | 60.78% | 0.659724 | 0.655840 |
| Random forest + pooled breakdown features | 61.25% | 0.662000 | 0.655788 |
| Logistic + pooled breakdown features | 61.67% | 0.652361 | 0.654533 |

The forest gained 0.47 percentage points of accuracy but its raw log loss worsened. Calibration leaves only a negligible 0.000052 log-loss improvement over the calibrated forest baseline. The raw forest feature-gain event-bootstrap interval is −0.004735 to +0.000196, including no improvement. More accurate thresholded picks do not necessarily mean better probability estimates. The logistic breakdown candidate remains better in this development comparison. Do not promote the forest based on its increased accuracy alone.

Feature selection already used these development outcomes, and 2025–2026 was previously inspected. This is exploratory, not independent proof. The October 10 card is excluded from reconstructed evaluation and included only in final fitting. New models do not overwrite dashboard probabilities, frozen forecasts or the betting ledger. No new profitability claim is supported by this experiment.

`reports/detailed_forest_research_latest.json` points to saved model bundles, input/code hashes, forward-fold dates, prediction CSVs, model comparison CSV and training impurity importances. Importances are biased by correlated features; they are not evidence of predictive gain. The bundles include both raw model and calibrator; calibrated inference is `bundle['calibrator'].predict(bundle['model'].probability(frame[bundle['feature_columns']]))`.

## 1. Use your existing project and Python environment
In PowerShell, open the project root containing `scripts`, `src`, and `data`. For your original location:

```powershell
Set-Location 'C:\Users\coleg\Documents\python_projects\ML\UFC-fight-predictor\ufc-fight-predictor'
```

Use the same Python environment that runs your dashboard. If your environment is `.venv`, activate it with `& .\.venv\Scripts\Activate.ps1`. Install the browser package and Chromium binary:

```powershell
python -m pip install playwright
python -m playwright install chromium
```

Use the updated `collect_detailed_ufcstats.py` from this release. Reuse your existing data folders; do not replace your API keys, odds snapshots, or paper ledgers with an older archive copy. The changed collection/research files are `scripts/collect_detailed_ufcstats.py`, `import_detailed_rounds.py`, `finalize_detailed_round_exports.py`, `research_detailed_forest.py`, `rebuild_round_models.ps1`, and `package_round_checkpoints.py`; the prior `research_detailed_rounds.py` remains required.

## 2. Collect the recent missing stats first

```powershell
python scripts/collect_detailed_ufcstats.py --browser --start-year 2026
```

A visible Chromium window opens. Leave it open. The script reads the completed-event index, visits each selected event, opens each fight and clicks **both Per round controls**. Each fight page supplies both fighters, so there is no need to visit every fighter profile for round stats. It saves all supported counts, rounded percentages and control seconds, with source URL/time/hash, before moving on. Page requests wait at least 1.5 seconds apart.

This first pass prioritizes the recent gap, including the October 10 card **if UFCStats has published usable pages for it**. Terminal messages show event date/name, saved fight filename, fighter-round row count, and new/cached totals. Completed fights are checkpointed individually in `data/external/official_rounds/`. Raw HTML is cached in `data/raw/detailed_html/`.

If you need to stop, press **Ctrl+C once**. Completed checkpoints remain. Run the exact same command to resume; completed validated fights are skipped. Do not press Ctrl+C to try to unstick a slow page: the script gives the browser a bounded loading window and reports the failure. If it returns Loading, a gateway error or a network timeout, open the site normally and retry after it becomes accessible. A slower valid page can be allowed more time:

```powershell
python scripts/collect_detailed_ufcstats.py --browser --start-year 2026 --browser-timeout 180
```

A larger timeout cannot fix an unavailable site. The current environment still receives an unrelated Loading page over HTTP and 502 over HTTPS. The live end-to-end crawl therefore could not be verified here; cached-flow, resume, failure and parser tests were verified locally.

## 3. Continue through the entire historical site
Once the recent pass works, run:

```powershell
python scripts/collect_detailed_ufcstats.py --browser
```

Default scope is all completed events since 1993. This reuses the completed recent checkpoints. Expect an hours-long first historical pass, depending on site response speed and fight count. Future listings are excluded. Event listings are refreshed on each online run so new cards are not hidden by an old index cache. Some older pages legitimately omit fields such as control; collection cannot invent statistics the source never recorded.

Check the collection report:

```powershell
Get-Content reports/detailed_ufcstats_collection.json
```

`status: completed_selected_scope` means the selected scope was enumerated with no rejections. `all_site_collection_complete: true` additionally requires the default full-year scope and all enumerated fights checkpointed. `limited_run`, `interrupted`, `incomplete`, or `completed_with_rejections` is not full-site completion. Failures identify pages/validation problems needing review. A cached checkpoint proves what was collected at its recorded timestamp, not that the source can never revise it; retain original checkpoints when reviewing later corrections.

## 4. Import the collected data and retrain both models
You can import a partial recent run immediately; full-site completion is not required to use valid new checkpoints:

```powershell
$env:PYTHONPATH = 'src'
python scripts/import_detailed_rounds.py
python scripts/finalize_detailed_round_exports.py
python scripts/research_detailed_rounds.py
python scripts/research_detailed_forest.py
```

Stop if any command reports an error. Direct checkpoints take precedence after identity, finish metadata and count validation. Ambiguous/conflicting records are reported for review. The existing audited outcomes are retained; direct/source outcome disagreements are not silently changed. Rebuilding calculates prior-event features only and retrains research candidates. Current-fight stats never become their own prediction inputs. CSV exports remain in `data/notebook/detailed_rounds/`.

Or use the one-command PowerShell helper for these four stages:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\rebuild_round_models.ps1
```

To collect and then run all four stages in one command:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\rebuild_round_models.ps1 -Collect -StartYear 2026
```

The helper stops after a failed collection/rebuild. Running it without `-Collect` imports whatever valid checkpoints you already have. If your virtual environment is not active, supply `-PythonPath '.\.venv\Scripts\python.exe'` (or the path to your actual environment's Python). No Docker or Odds API key is required for this workflow; it uses no Odds API credits.

## 5. Verify or share the result
After rebuilding:

```powershell
Get-Content data/notebook/detailed_rounds/coverage.json
Get-Content reports/detailed_forest_research_latest.json
```

Check `direct_downloaded_fights`, `missing_enumerated_direct_fights`, `full_site_collection_complete`, source rejections, and core disagreements. The imported full-site flag requires both successful full enumeration and all those URLs present in accepted direct round data. This flag is independent from completeness of individual optional historical statistics. The detailed feature matrix retains the original audited target fights; newly collected bouts outside that label set supply history, not unreviewed new training outcomes.

To send me the collected checkpoints for an independent audit/retraining:

```powershell
python scripts/package_round_checkpoints.py
```

This creates `ufcstats-round-checkpoints.zip` in the project root, containing completed fight JSONs, collection report and SHA-256 manifest. Upload that ZIP here. It excludes API keys, browser profiles and unrelated project data. Those local checkpoints are the exact data I need to finish the fresh-source audit in this environment.
