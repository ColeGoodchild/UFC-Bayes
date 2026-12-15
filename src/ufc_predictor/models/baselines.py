from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def build_models(random_state=42):
    models = {
        "logistic_regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000)),
        ]),
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", RandomForestClassifier(
                n_estimators=500, min_samples_leaf=5,
                max_features="sqrt", random_state=random_state, n_jobs=-1)),
        ]),
        "hist_gradient_boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.04, max_leaf_nodes=15,
                l2_regularization=1.0, random_state=random_state)),
        ]),
    }
    try:
        from xgboost import XGBClassifier
        models["xgboost"] = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", XGBClassifier(
                n_estimators=400, max_depth=3, learning_rate=0.04,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
                objective="binary:logistic", eval_metric="logloss",
                random_state=random_state, n_jobs=-1)),
        ])
    except ImportError:
        pass
    return models
