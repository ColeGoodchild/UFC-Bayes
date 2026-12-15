"""Particle approximation for one completed-round Bayesian state snapshot.

The current training artifact contains round-specific cumulative-state models.
Those models are not incremental likelihood models, so this filter deliberately
restarts from the frozen pre-fight prior for each new completed-round snapshot.
It must not be fed multiple cumulative rounds as independent evidence.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.special import expit, logit, logsumexp
from scipy.stats import multivariate_normal


@dataclass(frozen=True)
class ParticleResult:
    probability_a: float
    lower_a: float
    upper_a: float
    effective_sample_size: float
    particle_count: int
    round_number: int
    method: str = "single_snapshot_particle_posterior"

    def as_dict(self) -> dict:
        return {
            "probability_a": self.probability_a,
            "lower_a": self.lower_a,
            "upper_a": self.upper_a,
            "effective_sample_size": self.effective_sample_size,
            "particle_count": self.particle_count,
            "round_number": self.round_number,
            "method": self.method,
            "research_only": True,
        }


class RoundStateParticleFilter:
    """Importance-sample latent pre-fight log-odds through a round-state model.

    Each particle is a plausible pre-fight logit. The round updater's
    survival-conditioned prior and class-conditional Gaussian feature
    likelihoods produce a posterior win probability for that particle.
    Predictive likelihoods reweight particles; weighted quantiles describe
    uncertainty. A new round snapshot must be recomputed from the original
    pre-fight prior because the existing models use cumulative round stats.
    """

    def __init__(self, updater, n_particles: int = 20_000, prior_logit_sd: float = 0.12,
                 seed: int = 17, credible_mass: float = 0.90):
        if n_particles < 500:
            raise ValueError("n_particles must be at least 500")
        if prior_logit_sd < 0:
            raise ValueError("prior_logit_sd must be nonnegative")
        if not 0 < credible_mass < 1:
            raise ValueError("credible_mass must be between 0 and 1")
        if not getattr(updater, "fitted_", False):
            raise ValueError("updater must be fitted")
        self.updater = updater
        self.n_particles = int(n_particles)
        self.prior_logit_sd = float(prior_logit_sd)
        self.seed = int(seed)
        self.credible_mass = float(credible_mass)

    @staticmethod
    def _weighted_quantile(values, weights, q):
        order = np.argsort(values)
        v, w = values[order], weights[order]
        cdf = np.cumsum(w) / np.sum(w)
        return float(np.interp(q, cdf, v))

    def update(self, features: dict, prior_probability_a: float, round_number: int) -> ParticleResult:
        if not 0 < float(prior_probability_a) < 1:
            raise ValueError("prior_probability_a must be strictly between 0 and 1")
        if int(round_number) < 1:
            raise ValueError("round_number must be positive")
        missing = [c for c in self.updater.feature_columns if c not in features]
        if missing:
            raise ValueError(f"missing round-state features: {missing}")
        x = np.asarray([float(features[c]) for c in self.updater.feature_columns], dtype=float)
        if not np.all(np.isfinite(x)):
            raise ValueError("round-state features must be finite")

        rng = np.random.default_rng(self.seed)
        center = float(logit(np.clip(prior_probability_a, 1e-6, 1 - 1e-6)))
        orientation = 1.0 if prior_probability_a >= 0.5 else -1.0
        particle_logits = center + orientation * rng.normal(0.0, self.prior_logit_sd, self.n_particles)
        prior_particles = expit(particle_logits)
        clipped = np.clip(prior_particles, 1e-6, 1 - 1e-6)
        conditioned_logits = self.updater.survival_model_.decision_function(logit(clipped).reshape(-1, 1))
        conditioned_p = expit(conditioned_logits)
        residual = np.column_stack([
            x[j] - self.updater.residualizers_[j].predict(conditioned_logits.reshape(-1, 1))
            for j in range(len(x))
        ])
        cov = self.updater.covariance_
        ll_win = multivariate_normal.logpdf(residual, mean=self.updater.means_[1], cov=cov, allow_singular=True)
        ll_loss = multivariate_normal.logpdf(residual, mean=self.updater.means_[0], cov=cov, allow_singular=True)
        log_predictive = np.logaddexp(np.log(conditioned_p) + ll_win,
                                      np.log1p(-conditioned_p) + ll_loss)
        log_weights = log_predictive - logsumexp(log_predictive)
        weights = np.exp(log_weights)
        posterior_particles = expit(logit(np.clip(conditioned_p, 1e-7, 1 - 1e-7)) + ll_win - ll_loss)
        mean = float(np.sum(weights * posterior_particles))
        alpha = (1.0 - self.credible_mass) / 2.0
        lower = self._weighted_quantile(posterior_particles, weights, alpha)
        upper = self._weighted_quantile(posterior_particles, weights, 1.0 - alpha)
        ess = float(1.0 / np.sum(weights ** 2))
        return ParticleResult(mean, lower, upper, ess, self.n_particles, int(round_number))
