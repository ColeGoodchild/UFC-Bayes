"""Hierarchical Bayesian Bradley-Terry model with a diagonal Laplace approximation.

The likelihood is pairwise and orientation-invariant:
    logit P(A beats B) = u_A - u_B + x_(A-B) @ beta

Fighter effects have a shared Gaussian population prior. The population scale
is estimated jointly (MAP) with a weakly informative log-normal prior. The
posterior is approximated locally with a diagonal Laplace approximation for
fast live prediction. This is an approximate Bayesian model, not MCMC.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from numpy.polynomial.hermite import hermgauss


@dataclass
class FeatureTransform:
    columns: list[str]
    medians: dict[str, float]
    means: dict[str, float]
    scales: dict[str, float]

    @classmethod
    def fit(cls, frame: pd.DataFrame, columns: Iterable[str]) -> "FeatureTransform":
        columns = list(columns)
        medians, means, scales = {}, {}, {}
        for col in columns:
            # Pairwise differences must remain odd under A/B reversal. Impute
            # missing differences to neutral zero and scale without centering.
            values = pd.to_numeric(frame[col], errors="coerce")
            filled = values.fillna(0.0).to_numpy(dtype=float)
            rms = float(np.sqrt(np.mean(filled*filled)))
            if not np.isfinite(rms) or rms < 1e-8:
                rms = 1.0
            medians[col], means[col], scales[col] = 0.0, 0.0, rms
        return cls(columns, medians, means, scales)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        arrays = []
        for col in self.columns:
            values = pd.to_numeric(frame[col], errors="coerce").fillna(self.medians[col]).to_numpy(dtype=float)
            arrays.append((values - self.means[col]) / self.scales[col])
        if not arrays:
            return np.zeros((len(frame), 0), dtype=float)
        return np.column_stack(arrays)


class BayesianBradleyTerry:
    """Pairwise Bayesian model with partially pooled fighter abilities.

    Posterior uncertainty uses a diagonal Hessian approximation. Parameter
    correlations are omitted; reported intervals are therefore approximate
    and should not be interpreted as exact MCMC credible intervals.
    """

    def __init__(self, feature_columns: Iterable[str], beta_prior_sd: float = 0.75,
                 fighter_ability_prior_sd: float = 0.35, max_iter: int = 2500):
        self.feature_columns = list(feature_columns)
        if not self.feature_columns or any(not c.startswith("diff_") for c in self.feature_columns):
            raise ValueError("All model features must be signed A-minus-B differences")
        self.beta_prior_sd = float(beta_prior_sd)
        self.fighter_ability_prior_sd = float(fighter_ability_prior_sd)
        self.max_iter = int(max_iter)
        self.fitted_ = False

    def fit(self, frame: pd.DataFrame, target_col: str = "target",
            fighter_a_col: str = "fighter_a_id", fighter_b_col: str = "fighter_b_id"):
        required = [target_col, fighter_a_col, fighter_b_col, *self.feature_columns]
        missing = [c for c in required if c not in frame]
        if missing:
            raise ValueError(f"Missing model columns: {missing}")
        data = frame.dropna(subset=[target_col, fighter_a_col, fighter_b_col]).copy()
        if data.empty:
            raise ValueError("No complete fighter-pair rows")
        if not set(pd.unique(data[target_col])).issubset({0, 1}):
            raise ValueError("Target must contain only 0/1 decisive outcomes")
        if (data[fighter_a_col] == data[fighter_b_col]).any():
            raise ValueError("A fight cannot contain the same fighter twice")

        self.fighter_a_col_, self.fighter_b_col_ = fighter_a_col, fighter_b_col
        self.fighter_ids_ = sorted(set(data[fighter_a_col].astype(str)) | set(data[fighter_b_col].astype(str)))
        self.fighter_index_ = {fighter: i for i, fighter in enumerate(self.fighter_ids_)}
        ia = data[fighter_a_col].astype(str).map(self.fighter_index_).to_numpy(dtype=int)
        ib = data[fighter_b_col].astype(str).map(self.fighter_index_).to_numpy(dtype=int)
        y = data[target_col].to_numpy(dtype=float)
        self.transform_ = FeatureTransform.fit(data, self.feature_columns)
        X = self.transform_.transform(data)

        n_fighters, n_features = len(self.fighter_ids_), X.shape[1]
        beta_precision = 1.0 / self.beta_prior_sd**2
        sigma = self.fighter_ability_prior_sd
        if sigma <= 0:
            raise ValueError("fighter_ability_prior_sd must be positive")

        def objective(params):
            # Non-centered Gaussian hierarchy: z_f ~ N(0,1),
            # u_f = fixed_population_sd * z_f. The prior scale is fixed for
            # this first experiment and will be sensitivity-tested.
            z = params[:n_fighters]
            beta = params[n_fighters:n_fighters+n_features]
            z_diff = z[ia] - z[ib]
            eta = sigma * z_diff + X @ beta
            nll = np.logaddexp(0.0, eta).sum() - np.dot(y, eta)
            nll += 0.5 * np.dot(z, z)
            nll += 0.5 * beta_precision * np.dot(beta, beta)
            residual = expit(eta) - y
            grad_z = sigma * (np.bincount(ia, weights=residual, minlength=n_fighters)
                              - np.bincount(ib, weights=residual, minlength=n_fighters)) + z
            grad_beta = X.T @ residual + beta_precision * beta
            grad = np.concatenate([grad_z, grad_beta])
            return float(nll), grad

        initial = np.zeros(n_fighters + n_features, dtype=float)
        result = minimize(objective, initial, method="L-BFGS-B", jac=True,
                          options={"maxiter": self.max_iter, "ftol": 1e-10, "gtol": 1e-6, "maxls": 40})
        if not result.success and not np.isfinite(result.fun):
            raise RuntimeError(f"Bayesian model optimization failed: {result.message}")

        params = result.x
        self.fighter_latent_z_ = params[:n_fighters].copy()
        self.beta_ = params[n_fighters:n_fighters+n_features].copy()
        self.sigma_ = float(sigma)
        self.fighter_effects_ = self.sigma_ * self.fighter_latent_z_
        self.optimization_ = {"success": bool(result.success), "status": int(result.status),
                              "message": str(result.message), "iterations": int(result.nit),
                              "objective": float(result.fun), "gradient_inf_norm": float(np.max(np.abs(result.jac)))}

        eta = self.fighter_effects_[ia] - self.fighter_effects_[ib] + X @ self.beta_
        p = expit(eta)
        curvature = p * (1.0-p)
        z_curvature = self.sigma_**2 * (np.bincount(ia, weights=curvature, minlength=n_fighters)
                                        + np.bincount(ib, weights=curvature, minlength=n_fighters)) + 1.0
        beta_curvature = (X*X).T @ curvature + beta_precision
        z_variance = 1.0 / np.maximum(z_curvature, 1e-12)
        self.fighter_variances_ = self.sigma_**2 * z_variance
        self.beta_variances_ = 1.0 / np.maximum(beta_curvature, 1e-12)
        self.training_rows_ = int(len(data))
        self.training_fighters_ = int(n_fighters)
        self.training_target_rate_ = float(y.mean())
        self.fitted_ = True
        return self

    def predict_posterior(self, frame: pd.DataFrame,
                          fighter_a_col: str | None = None, fighter_b_col: str | None = None) -> pd.DataFrame:
        if not self.fitted_:
            raise RuntimeError("Model must be fitted before prediction")
        fighter_a_col = fighter_a_col or self.fighter_a_col_
        fighter_b_col = fighter_b_col or self.fighter_b_col_
        X = self.transform_.transform(frame)
        a_ids = frame[fighter_a_col].astype(str).to_numpy()
        b_ids = frame[fighter_b_col].astype(str).to_numpy()
        a_idx = np.array([self.fighter_index_.get(x, -1) for x in a_ids], dtype=int)
        b_idx = np.array([self.fighter_index_.get(x, -1) for x in b_ids], dtype=int)
        ua = np.where(a_idx >= 0, self.fighter_effects_[np.maximum(a_idx, 0)], 0.0)
        ub = np.where(b_idx >= 0, self.fighter_effects_[np.maximum(b_idx, 0)], 0.0)
        new_fighter_variance = self.sigma_**2
        va = np.where(a_idx >= 0, self.fighter_variances_[np.maximum(a_idx, 0)], new_fighter_variance)
        vb = np.where(b_idx >= 0, self.fighter_variances_[np.maximum(b_idx, 0)], new_fighter_variance)
        eta = ua - ub + X @ self.beta_
        eta_var = va + vb + (X*X) @ self.beta_variances_
        eta_sd = np.sqrt(np.maximum(eta_var, 0.0))

        # Logistic-normal expectation by Gauss-Hermite quadrature.
        nodes, weights = hermgauss(20)
        samples = eta[:, None] + np.sqrt(2.0)*eta_sd[:, None]*nodes[None, :]
        mean_p = (expit(samples) @ weights) / np.sqrt(np.pi)
        low = expit(eta - 1.959963984540054*eta_sd)
        high = expit(eta + 1.959963984540054*eta_sd)
        return pd.DataFrame({"probability_a": mean_p, "probability_b": 1.0-mean_p,
                             "posterior_mean_logit": eta, "posterior_logit_sd": eta_sd,
                             "probability_a_approx_95_low": low,
                             "probability_a_approx_95_high": high,
                             "fighter_a_seen": a_idx >= 0, "fighter_b_seen": b_idx >= 0}, index=frame.index)

    def summary(self) -> dict:
        if not self.fitted_:
            raise RuntimeError("Model is not fitted")
        return {"model": "hierarchical_bayesian_bradley_terry_laplace_diagonal",
                "training_rows": self.training_rows_, "training_fighters": self.training_fighters_,
                "training_target_rate": self.training_target_rate_, "fighter_population_sd_map": self.sigma_,
                "fighter_ability_prior_sd_fixed": self.fighter_ability_prior_sd,
                "beta_prior_sd": self.beta_prior_sd,
                "feature_columns": self.feature_columns,
                "optimization": self.optimization_,
                "posterior_approximation": "Diagonal Laplace approximation; parameter correlations omitted; intervals approximate."}
