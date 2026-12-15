"""Development-fold sensitivity analysis for fighter ability prior scale."""
import pandas as pd
from ufc_predictor.config import REPORT_DIR
from ufc_predictor.models.bayesian_bradley_terry import BayesianBradleyTerry
from train_bayesian_model import BASE_FEATURES, load_dataset, metrics


def main():
    data = load_dataset()
    rows = []
    for prior_sd in [0.10, 0.20, 0.35, 0.50, 0.75, 1.00]:
        y_all, p_all = [], []
        for year in range(2019, 2025):
            train = data[data.event_date < pd.Timestamp(year, 1, 1)]
            test = data[(data.event_date >= pd.Timestamp(year, 1, 1)) &
                        (data.event_date < pd.Timestamp(year+1, 1, 1))]
            model = BayesianBradleyTerry(BASE_FEATURES, fighter_ability_prior_sd=prior_sd).fit(train)
            prediction = model.predict_posterior(test)
            y_all.extend(test.target.tolist())
            p_all.extend(prediction.probability_a.tolist())
        rows.append({"fighter_ability_prior_sd": prior_sd, **metrics(y_all, p_all)})
        print(rows[-1], flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(REPORT_DIR / "bayesian_bradley_terry_prior_sensitivity.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
