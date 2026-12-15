"""Order-invariant logistic model: odd features, zero intercept, zero imputation."""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_symmetric_model():
    # Negating all features negates the logit. Constant zero imputation preserves
    # this property; centering or an intercept would break it.
    return Pipeline([('imputer',SimpleImputer(strategy='constant',fill_value=0,keep_empty_features=True)),
                     ('scaler',StandardScaler(with_mean=False)),
                     ('model',LogisticRegression(fit_intercept=False,max_iter=2000))])


def fit_symmetric(model,x,y):
    # Augmentation is inside the training fold only, never across splits.
    import pandas as pd
    augmented=pd.concat([x,-x],ignore_index=True)
    target=np.r_[np.asarray(y),1-np.asarray(y)]
    model.fit(augmented,target,model__sample_weight=np.full(len(target),.5))
    return model
