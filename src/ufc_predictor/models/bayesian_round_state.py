"""End-of-round Bayesian evidence updates for fight outcome probabilities.

Round aggregates are not timestamped events. This model updates only after a
completed round. It applies a class-conditional Gaussian evidence likelihood
ratio to the pre-fight Bayesian log-odds; it does not claim second-by-second
resolution or exact MCMC posterior intervals.
"""
from __future__ import annotations
import numpy as np
from scipy.special import expit, logit
from scipy.stats import multivariate_normal
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.covariance import LedoitWolf

class BayesianRoundEvidenceUpdater:
    def __init__(self, feature_columns):
        self.feature_columns=list(feature_columns)

    def fit(self, frame, prior_col="prior_probability_a", target_col="target"):
        x=frame[self.feature_columns].astype(float).replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy()
        p=np.clip(frame[prior_col].to_numpy(float),1e-6,1-1e-6)
        y=frame[target_col].to_numpy(int)
        # Mirror every matchup to enforce exact A/B orientation symmetry.
        x=np.vstack([x,-x]); p=np.concatenate([p,1.0-p]); y=np.concatenate([y,1-y])
        self.prior_logit_=logit(p)
        self.target_=y
        # Conditioning on having completed round r changes the prior outcome
        # probability (survivor selection). Estimate P(win | pre-fight prior,
        # reached round r) before applying the round-stat evidence likelihood.
        self.survival_model_=LogisticRegression(C=1e4,solver="lbfgs",max_iter=2000).fit(self.prior_logit_.reshape(-1,1),self.target_)
        self.conditioned_prior_logit_=self.survival_model_.decision_function(self.prior_logit_.reshape(-1,1))
        if len(np.unique(self.target_)) != 2: raise ValueError("Both outcome classes are required")
        self.residualizers_=[]; residual=np.zeros_like(x)
        for j in range(x.shape[1]):
            reg=LinearRegression().fit(self.conditioned_prior_logit_.reshape(-1,1),x[:,j])
            self.residualizers_.append(reg)
            residual[:,j]=x[:,j]-reg.predict(self.conditioned_prior_logit_.reshape(-1,1))
        self.means_={c:residual[self.target_==c].mean(axis=0) for c in (0,1)}
        if min((self.target_==0).sum(),(self.target_==1).sum()) < 3:
            raise ValueError("Insufficient observations per outcome class")
        self.covariance_=LedoitWolf().fit(residual).covariance_
        self.covariance_ += np.eye(self.covariance_.shape[0])*1e-6
        self.fitted_=True
        return self

    def predict(self, frame, prior_col="prior_probability_a"):
        if not getattr(self,"fitted_",False): raise RuntimeError("Model not fitted")
        x=frame[self.feature_columns].astype(float).replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy()
        p=np.clip(frame[prior_col].to_numpy(float),1e-6,1-1e-6); lp=logit(p)
        conditioned_logit=self.survival_model_.decision_function(lp.reshape(-1,1))
        conditioned_prior=expit(conditioned_logit)
        residual=np.column_stack([x[:,j]-self.residualizers_[j].predict(conditioned_logit.reshape(-1,1)) for j in range(x.shape[1])])
        llr=multivariate_normal.logpdf(residual,mean=self.means_[1],cov=self.covariance_,allow_singular=True)-multivariate_normal.logpdf(residual,mean=self.means_[0],cov=self.covariance_,allow_singular=True)
        posterior=expit(conditioned_logit+llr)
        return {"probability_a":posterior,"log_bayes_factor":llr,"prior_probability_a":p,"survival_conditioned_prior_probability_a":conditioned_prior}

    def predict_calibrated(self, frame, prior_col="prior_probability_a"):
        """Return calibrated probabilities when a symmetry-preserving slope exists.

        Calibration is zero-intercept Platt scaling on mirrored A/B OOF rows.
        If no calibration slope was fitted (e.g. sparse late rounds), raw
        probabilities are returned unchanged.
        """
        result = self.predict(frame, prior_col=prior_col)
        slope = getattr(self, "calibration_slope_", None)
        if slope is None:
            result["probability_a_calibrated"] = result["probability_a"].copy()
            result["calibration_applied"] = np.full(len(result["probability_a"]), False, dtype=bool)
        else:
            result["probability_a_calibrated"] = expit(
                float(slope) * logit(np.clip(result["probability_a"], 1e-7, 1-1e-7))
            )
            result["calibration_applied"] = np.full(len(result["probability_a"]), True, dtype=bool)
        return result
