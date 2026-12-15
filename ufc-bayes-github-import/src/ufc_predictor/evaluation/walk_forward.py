import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss, roc_auc_score

def evaluate_walk_forward(df, feature_cols, model, date_col="event_date", min_train_years=5):
    data = df.copy()
    data[date_col] = pd.to_datetime(data[date_col])
    years = sorted(data[date_col].dt.year.dropna().unique())
    results = []

    for test_year in years:
        if sum(y < test_year for y in years) < min_train_years:
            continue
        train = data[data[date_col].dt.year < test_year]
        test = data[data[date_col].dt.year == test_year]
        if train.empty or test.empty:
            continue

        model.fit(train[feature_cols], train.target)
        p = model.predict_proba(test[feature_cols])[:,1]
        pred = (p >= 0.5).astype(int)

        results.append({
            "test_year": test_year,
            "n_test": len(test),
            "accuracy": accuracy_score(test.target, pred),
            "balanced_accuracy": balanced_accuracy_score(test.target, pred),
            "roc_auc": roc_auc_score(test.target, p) if test.target.nunique() == 2 else np.nan,
            "log_loss": log_loss(test.target, p, labels=[0,1]),
            "brier": brier_score_loss(test.target, p),
        })
    return pd.DataFrame(results)
