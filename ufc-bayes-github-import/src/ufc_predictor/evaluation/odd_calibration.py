"""Nonnegative logit slope, no intercept: calibrated p(-x)=1-p(x)."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit


def odd_logit(p):
    tail=np.clip(np.minimum(p,1-p),1e-12,.5)
    return np.sign(p-.5)*(np.log1p(-tail)-np.log(tail))


class OddCalibrator:
    def fit(self,p,y):
        p=np.asarray(p,dtype=float);y=np.asarray(y,dtype=float)
        if len(p)!=len(y) or not len(p) or not np.isfinite(p).all() or not np.isin(y,[0,1]).all() or (p<0).any() or (p>1).any():raise ValueError('Invalid calibration sample')
        logits=odd_logit(p)
        def objective(slope):
            z=slope*logits
            return float(np.mean(np.logaddexp(0,z)-y*z))+.001*(slope-1)**2
        result=minimize_scalar(objective,bounds=(0,3),method='bounded')
        if not result.success:raise ValueError('Calibration fit failed')
        self.slope_=float(result.x);return self

    def predict(self,p):
        p=np.asarray(p,dtype=float)
        if not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('Invalid probabilities')
        return expit(self.slope_*odd_logit(p))
