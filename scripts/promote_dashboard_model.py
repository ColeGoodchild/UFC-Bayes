"""Promote a named fitted detailed-round model for subsequent dashboard forecasts."""
import json,hashlib,shutil,sys
from datetime import datetime,timezone
from pathlib import Path
import joblib,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ufc_predictor.config import MODEL_DIR,REPORT_DIR,DATA_DIR

def main():
    latest=json.loads((REPORT_DIR/'detailed_round_research_latest.json').read_text());directory=REPORT_DIR/latest['report_directory'];source=directory/'expanded_breakdowns.joblib';bundle=joblib.load(source);protocol=json.loads((directory/'protocol.json').read_text())
    for name,digest in protocol['data_sha256'].items():
        if hashlib.sha256((DATA_DIR/'notebook/detailed_rounds'/name).read_bytes()).hexdigest()!=digest:raise ValueError('Source model input hash mismatch: '+name)
    score=pd.read_csv(directory/'model_comparison.csv').query("candidate=='expanded_breakdowns' and period=='development_2019_2024' and population=='all'").iloc[0]
    experienced=pd.read_csv(directory/'model_comparison.csv').query("candidate=='expanded_breakdowns' and period=='development_2019_2024' and population=='both_two_prior'").iloc[0]
    target=MODEL_DIR/'dashboard_main.joblib';metadata=dict(model_name='pooled_breakdown_logistic',display_name='Logistic + pooled strike breakdowns',promoted_at=datetime.now(timezone.utc).isoformat(),promotion_authority='User explicitly requested dashboard promotion on October 11, 2026',source_report=latest['report_directory'],source_model_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),source_data_sha256=protocol['data_sha256'],feature_count=len(bundle['feature_columns']),train_end=bundle['train_end'],calibration_mode='raw',development_accuracy=float(score.accuracy),development_log_loss=float(score.log_loss),development_cohort='2970 year-forward 2019-2024 fights, including rookie matchups; no experience filter',experienced_subset_accuracy=float(experienced.accuracy),experienced_subset_log_loss=float(experienced.log_loss),experienced_subset_n=int(experienced.n),profitability_established=False)
    # Copy the exact fitted model; selection experiments never implicitly alter it.
    shutil.copyfile(source,target);metadata['model_sha256']=hashlib.sha256(target.read_bytes()).hexdigest();(MODEL_DIR/'dashboard_main.json').write_text(json.dumps(metadata,indent=2));(REPORT_DIR/'dashboard_main.json').write_text(json.dumps(metadata,indent=2));print(json.dumps(metadata,indent=2))
if __name__=='__main__':main()
