"""Fixed exploratory forests with exact matchup-swap projection."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


def forest_design(data, base, context=False):
    x = data[base].copy().astype(float)
    if context:
        # Symmetric means recover absolute levels without assigning a preferred corner.
        for field in [f.removeprefix('diff_') for f in base if f.startswith('diff_pre_')]:
            x['context_mean_' + field] = (data['a_' + field] + data['b_' + field]) / 2
        x['context_mean_age'] = (data.a_age + data.b_age) / 2
        x['context_min_history'] = data[['a_pre_observed_fights', 'b_pre_observed_fights']].min(axis=1)
        x['context_rounds'] = data.scheduled_rounds.astype(float)
        x['context_title'] = data.title_bout.astype(float)
    return x


def reverse_design(x):
    result = x.copy()
    odd = [c for c in x if not c.startswith('context_')]
    result[odd] = -result[odd]
    return result


def nonlinear_design(data, base):
    x = data[base].copy().astype(float)
    x['diff_age_squared'] = (data.a_age ** 2 - data.b_age ** 2) / 100
    x['diff_log_layoff'] = np.log1p(data.a_pre_layoff_days.clip(lower=0)) - np.log1p(data.b_pre_layoff_days.clip(lower=0))
    x['diff_log_experience'] = np.log1p(data.a_pre_observed_fights) - np.log1p(data.b_pre_observed_fights)
    return x


class SymmetricForest:
    def __init__(self):
        self.model = Pipeline([('imputer', SimpleImputer(strategy='constant', fill_value=0, keep_empty_features=True)),
            ('classifier', RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=10,
                max_features='sqrt', random_state=42, n_jobs=2))])

    def fit(self, x, y):
        self.model.fit(pd.concat([x, reverse_design(x)], ignore_index=True),
                       np.r_[np.asarray(y), 1-np.asarray(y)],
                       classifier__sample_weight=np.full(2 * len(y), .5))
        return self

    def probability(self, x):
        return .5 * (self.model.predict_proba(x)[:, 1] + 1 - self.model.predict_proba(reverse_design(x))[:, 1])
