import json
import pandas as pd
from ufc_predictor.config import PROCESSED_DIR, REPORT_DIR
from ufc_predictor.features.asof import build_snapshots, build_matchups


def main():
    fights=pd.read_parquet(PROCESSED_DIR/'fights.parquet')
    stats=pd.read_parquet(PROCESSED_DIR/'fight_stats.parquet')
    snapshots=build_snapshots(fights,stats)
    dataset=build_matchups(fights,snapshots)
    snapshots.to_parquet(PROCESSED_DIR/'pre_fight_snapshots.parquet',index=False)
    dataset.to_parquet(PROCESSED_DIR/'matchup_dataset.parquet',index=False)
    dataset.to_csv(PROCESSED_DIR/'matchup_dataset.csv',index=False)
    features=[c for c in dataset if c.startswith(('a_pre_','b_pre_','diff_'))]+['a_striking_vs_b_defense','b_striking_vs_a_defense','title_bout','scheduled_rounds','overtime_rounds']
    features=[c for c in features if c in dataset]
    report=dict(source_fights=len(fights),snapshots=len(snapshots),model_rows=len(dataset),excluded_nonbinary=len(fights)-len(dataset),
        cutoff='All historical observations strictly before event date; same-date results excluded',
        earliest_date=str(fights.event_date.min()),latest_date=str(fights.event_date.max()),
        no_history_snapshots=int(snapshots.pre_no_history.sum()),
        both_with_history=int(((dataset.a_pre_observed_fights>0)&(dataset.b_pre_observed_fights>0)).sum()),
        missingness=dataset[features].isna().mean().to_dict(),feature_columns=features,
        cautions=['Observed history starts at dataset boundary; counts are not full career records.',
                  'Current physical attributes/stance excluded by default: historical availability is not established.',
                  'Elo starts at 1500 at first observation; K=32; no-contest does not update rating.',
                  'No imputation fitted; fit preprocessing only inside each temporal training fold.',
                  'Outcome corrections may be retrospective; historical result versions are unavailable.'])
    (REPORT_DIR/'feature_quality.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ('missingness','feature_columns','cautions')},indent=2))

if __name__=='__main__':main()
