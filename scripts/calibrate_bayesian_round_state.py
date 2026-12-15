"""Attach symmetry-preserving OOF calibration to the Phase 2 model artifact."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from ufc_predictor.config import REPORT_DIR, MODEL_DIR


def main():
    oof = pd.read_csv(REPORT_DIR / "bayesian_round_state_predictions.csv")
    artifact_path = MODEL_DIR / "bayesian_round_state.joblib"
    artifact = joblib.load(artifact_path)
    calibration = {}
    for round_number, updater in artifact["round_updaters"].items():
        group = oof[oof["round"] == int(round_number)]
        # Rounds 4/5 have too few OOF examples for a dependable calibrator.
        if int(round_number) > 3 or len(group) < 300:
            updater.calibration_slope_ = None
            continue
        z = logit(np.clip(group.updated_probability_a.to_numpy(float), 1e-7, 1-1e-7))
        y = group.target.to_numpy(int)
        # Include the exact mirrored sample and disallow an intercept to retain
        # P(A | x) = 1 - P(B | -x) exactly.
        z_mirrored = np.concatenate([z, -z])
        y_mirrored = np.concatenate([y, 1-y])
        calibrator = LogisticRegression(C=1e6, fit_intercept=False, solver="lbfgs")
        calibrator.fit(z_mirrored.reshape(-1, 1), y_mirrored)
        updater.calibration_slope_ = float(calibrator.coef_[0, 0])
        updater.calibration_oof_n_ = int(len(group))
        updater.calibration_method_ = "zero_intercept_platt_mirrored_oof"
        calibration[str(round_number)] = {
            "slope": float(calibrator.coef_[0, 0]),
            "oof_rows": int(len(group)),
            "mirrored_rows": int(2*len(group)),
            "intercept": 0.0,
            "method": "zero_intercept_platt_mirrored_oof",
        }
    calibrated_path = MODEL_DIR / "bayesian_round_state_calibrated.joblib"
    artifact["calibration"] = calibration
    artifact["calibration_policy"] = "Rounds 1-3 calibrated using mirrored annual walk-forward OOF predictions; rounds 4-5 remain uncalibrated due sparse OOF sample."
    joblib.dump(artifact, calibrated_path)
    metadata = {k:v for k,v in artifact.items() if k != "round_updaters"}
    metadata["source_model_sha256"] = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    metadata["calibrated_model_sha256"] = hashlib.sha256(calibrated_path.read_bytes()).hexdigest()
    (REPORT_DIR / "bayesian_round_state_calibration.json").write_text(json.dumps(metadata, indent=2, default=str))
    print(json.dumps(metadata, indent=2, default=str))
    print("Saved", calibrated_path)

if __name__ == "__main__": main()
