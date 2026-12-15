"""Train/evaluate the Bayesian Bradley-Terry pre-fight model.

Uses the corrected 6,219-row matchup dataset and an age feature joined by
fight_id from the notebook export. Annual walk-forward validation covers
2019-2024. The 2025+ period is deliberately not scored in this experiment.
A final artifact is then fit on all available historical rows for prospective
use; its post-2024 fit is not evaluated here.
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline

from ufc_predictor.config import ROOT, PROCESSED_DIR, REPORT_DIR, MODEL_DIR
from ufc_predictor.models.bayesian_bradley_terry import BayesianBradleyTerry, FeatureTransform


BASE_FEATURES = [
    "diff_pre_observed_fights", "diff_pre_decisive_fights", "diff_pre_wins",
    "diff_pre_losses", "diff_pre_draws", "diff_pre_no_contests",
    "diff_pre_win_rate", "diff_pre_recent3_win_rate", "diff_pre_layoff_days",
    "diff_pre_fights_last365", "diff_pre_stat_fights", "diff_pre_minutes",
    "diff_pre_no_history", "diff_pre_elo", "diff_pre_finish_win_rate",
    "diff_pre_sig_str_per_min", "diff_pre_sig_absorbed_per_min",
    "diff_pre_sig_accuracy", "diff_pre_sig_defense", "diff_pre_td_per15",
    "diff_pre_td_attempts_per15", "diff_pre_td_accuracy", "diff_pre_td_defense",
    "diff_pre_sub_attempts_per15", "diff_pre_knockdowns_per15",
    "diff_pre_control_fraction", "diff_age",
]


def load_dataset():
    base = pd.read_csv(PROCESSED_DIR / "matchup_dataset.csv", low_memory=False)
    ages = pd.read_csv(ROOT / "data/notebook/matchup_features.csv",
                       usecols=["fight_id", "event_date", "target", "diff_age"])
    joined = base.merge(ages[["fight_id", "diff_age"]], on="fight_id", how="left", validate="one_to_one")
    if len(joined) != len(base):
        raise ValueError("Age join changed matchup row count")
    if joined.diff_age.isna().sum() > 1:
        raise ValueError("Unexpected missing age coverage; inspect source join")
    if not set(BASE_FEATURES).issubset(joined.columns):
        raise ValueError("Required baseline features missing from matchup dataset")
    joined["event_date"] = pd.to_datetime(joined.event_date)
    if joined.fight_id.duplicated().any():
        raise ValueError("Duplicate fight_id in model dataset")
    if (joined.fighter_a_id == joined.fighter_b_id).any():
        raise ValueError("Invalid self-matchup in dataset")
    return joined.sort_values(["event_date", "fight_id"]).reset_index(drop=True)


def metrics(y, p):
    p = np.clip(np.asarray(p, dtype=float), 1e-8, 1-1e-8)
    y = np.asarray(y, dtype=int)
    return {"n": int(len(y)), "accuracy": float(accuracy_score(y, p >= 0.5)),
            "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "brier": float(brier_score_loss(y, p)),
            "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None}


def main():
    data = load_dataset()
    folds, prediction_frames = [], []
    for year in range(2019, 2025):
        train = data[data.event_date < pd.Timestamp(year, 1, 1)].copy()
        test = data[(data.event_date >= pd.Timestamp(year, 1, 1)) &
                    (data.event_date < pd.Timestamp(year+1, 1, 1))].copy()
        if train.empty or test.empty:
            continue
        if train.event_date.max() >= test.event_date.min():
            raise AssertionError("Temporal leakage detected")

        bayes = BayesianBradleyTerry(BASE_FEATURES, fighter_ability_prior_sd=0.10).fit(train)
        bp = bayes.predict_posterior(test)
        bayes_metrics = metrics(test.target, bp.probability_a)
        folds.append({"model": "bayesian_bradley_terry", "year": year,
                      "n_train": len(train), **bayes_metrics,
                      "fighter_sigma": bayes.sigma_,
                      "mean_posterior_logit_sd": float(bp.posterior_logit_sd.mean()),
                      "unseen_fighter_rate": float(1.0 - (bp.fighter_a_seen & bp.fighter_b_seen).mean()),
                      "optimizer_success": bayes.optimization_["success"],
                      "optimizer_iterations": bayes.optimization_["iterations"]})

        # Same feature set, conventional pairwise logistic comparator; no intercept
        # preserves the same A/B orientation symmetry as the Bayesian model.
        pair_transform = FeatureTransform.fit(train, BASE_FEATURES)
        X_train = pair_transform.transform(train)
        X_test = pair_transform.transform(test)
        logistic = LogisticRegression(fit_intercept=False, C=1.0, max_iter=5000)
        logistic.fit(X_train, train.target)
        lp = logistic.predict_proba(X_test)[:, 1]
        folds.append({"model": "pairwise_logistic_same_features", "year": year,
                      "n_train": len(train), **metrics(test.target, lp)})

        frame = test[["fight_id", "event_id", "event_date", "fighter_a_id", "fighter_b_id", "target"]].copy()
        frame["year"] = year
        frame["bayesian_probability_a"] = bp.probability_a.to_numpy()
        frame["bayesian_probability_a_low"] = bp.probability_a_approx_95_low.to_numpy()
        frame["bayesian_probability_a_high"] = bp.probability_a_approx_95_high.to_numpy()
        frame["bayesian_logit_sd"] = bp.posterior_logit_sd.to_numpy()
        frame["logistic_probability_a"] = lp
        prediction_frames.append(frame)
        print(f"{year}: train={len(train):,}, test={len(test):,}, "
              f"Bayes LL={bayes_metrics['log_loss']:.4f}, "
              f"Logistic LL={metrics(test.target, lp)['log_loss']:.4f}, "
              f"sigma={bayes.sigma_:.3f}, optimizer={bayes.optimization_['success']}", flush=True)

    fold_frame = pd.DataFrame(folds)
    pred_frame = pd.concat(prediction_frames, ignore_index=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    fold_frame.to_csv(REPORT_DIR / "bayesian_bradley_terry_folds.csv", index=False)
    pred_frame.to_csv(REPORT_DIR / "bayesian_bradley_terry_predictions.csv", index=False)

    summary_rows = []
    for col, model_name in [("bayesian_probability_a", "bayesian_bradley_terry"),
                            ("logistic_probability_a", "pairwise_logistic_same_features")]:
        summary_rows.append({"model": model_name, **metrics(pred_frame.target, pred_frame[col])})
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(REPORT_DIR / "bayesian_bradley_terry_summary.csv", index=False)

    # Paired event-cluster bootstrap; resample events rather than individual bouts.
    work = pred_frame.copy()
    y = work.target.to_numpy(dtype=int)
    p_b = np.clip(work.bayesian_probability_a.to_numpy(), 1e-8, 1-1e-8)
    p_l = np.clip(work.logistic_probability_a.to_numpy(), 1e-8, 1-1e-8)
    loss_b = -(y*np.log(p_b) + (1-y)*np.log(1-p_b))
    loss_l = -(y*np.log(p_l) + (1-y)*np.log(1-p_l))
    brier_b, brier_l = (p_b-y)**2, (p_l-y)**2
    correct_b, correct_l = (p_b >= .5) == y, (p_l >= .5) == y
    event_ids = work.event_id.astype(str).unique()
    groups = {event: np.flatnonzero(work.event_id.astype(str).to_numpy() == event) for event in event_ids}
    rng = np.random.default_rng(42)
    boot = []
    for _ in range(2000):
        selected = rng.choice(event_ids, size=len(event_ids), replace=True)
        idx = np.concatenate([groups[event] for event in selected])
        boot.append({"log_loss_gain_bayes_minus_logistic": float(np.mean(loss_l[idx]-loss_b[idx])),
                     "brier_gain_bayes_minus_logistic": float(np.mean(brier_l[idx]-brier_b[idx])),
                     "accuracy_gain_bayes_minus_logistic": float(np.mean(correct_b[idx])-np.mean(correct_l[idx]))})
    boot_frame = pd.DataFrame(boot)
    ci = {col: [float(boot_frame[col].quantile(.025)), float(boot_frame[col].quantile(.975))]
          for col in boot_frame.columns}
    (REPORT_DIR / "bayesian_bradley_terry_bootstrap.json").write_text(json.dumps({
        "bootstrap_unit": "event", "replicates": 2000, "seed": 42,
        "positive_values_favor_bayesian_model": True, "confidence_intervals_95": ci
    }, indent=2))

    # Calibration bins on the pooled walk-forward predictions.
    calibration = []
    for model_name, col in [("bayesian_bradley_terry", "bayesian_probability_a"),
                            ("pairwise_logistic_same_features", "logistic_probability_a")]:
        bins = pd.cut(work[col], bins=np.linspace(0, 1, 11), include_lowest=True)
        for interval, group in work.groupby(bins, observed=False):
            if len(group):
                calibration.append({"model": model_name, "bin": str(interval), "n": len(group),
                                    "mean_probability": float(group[col].mean()),
                                    "observed_win_rate": float(group.target.mean())})
    pd.DataFrame(calibration).to_csv(REPORT_DIR / "bayesian_bradley_terry_calibration.csv", index=False)

    # Fit deployable pre-fight model on all historical data through the archive cutoff.
    final_model = BayesianBradleyTerry(BASE_FEATURES, fighter_ability_prior_sd=0.10).fit(data)
    model_path = MODEL_DIR / "bayesian_bradley_terry.joblib"
    joblib.dump(final_model, model_path)
    sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    metadata = final_model.summary()
    coefficient_frame = pd.DataFrame({
        "feature": BASE_FEATURES,
        "posterior_mean": final_model.beta_,
        "approx_posterior_sd": np.sqrt(final_model.beta_variances_),
    })
    coefficient_frame["approx_95_low"] = coefficient_frame.posterior_mean - 1.959963984540054*coefficient_frame.approx_posterior_sd
    coefficient_frame["approx_95_high"] = coefficient_frame.posterior_mean + 1.959963984540054*coefficient_frame.approx_posterior_sd
    coefficient_frame["odds_ratio_per_rms_unit"] = np.exp(coefficient_frame.posterior_mean)
    coefficient_frame.to_csv(REPORT_DIR / "bayesian_bradley_terry_coefficients.csv", index=False)
    metadata.update({"training_start": str(data.event_date.min().date()),
                     "training_end": str(data.event_date.max().date()),
                     "training_dataset": "data/processed/matchup_dataset.csv + diff_age joined by fight_id",
                     "training_dataset_rows": len(data), "validation_years": list(range(2019, 2025)),
                     "validation_rows": len(pred_frame),
                     "validation_holdout_policy": "2025+ deliberately not scored in this experiment; final artifact uses all archive rows for prospective prediction",
                     "development_comparison": "Same 27 signed-difference features, pairwise logistic comparator has no intercept; 2019-2024 annual walk-forward",
                     "event_bootstrap_95ci": ci,
                     "feature_columns": BASE_FEATURES,
                     "model_sha256": sha,
                     "model_artifact": str(model_path.relative_to(ROOT))})
    (REPORT_DIR / "bayesian_bradley_terry_model.json").write_text(json.dumps(metadata, indent=2))
    print("\nWALK-FORWARD SUMMARY")
    print(summary.to_string(index=False))
    print("\nPAIRED EVENT BOOTSTRAP 95% CI (positive favors Bayesian)")
    print(json.dumps(ci, indent=2))
    print("\nSaved", model_path)
    print("Model SHA256", sha)
    print("Final model training rows", len(data), "through", data.event_date.max().date())


if __name__ == "__main__":
    main()
