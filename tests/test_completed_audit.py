import json
from pathlib import Path
import pandas as pd
import pytest
from ufc_predictor.evaluation.paper import settle

ROOT=Path(__file__).parents[1]

def test_chronological_exports_and_latest_card():
    d=pd.read_csv(ROOT/'data/notebook/matchup_features.csv')
    assert len(d)==6230 and not d.fight_id.duplicated().any()
    assert len(d[d.event_date.eq('2026-10-10')])==11
    latest=json.loads((ROOT/'reports/audit_revalidation_latest.json').read_text())
    p=pd.read_csv(ROOT/'reports'/latest['report_directory']/'all_oof_predictions.csv')
    assert (pd.to_datetime(p.train_end)<pd.to_datetime(p.event_date)).all()
    calibrated=p[p.calibration_end.notna()]
    assert (pd.to_datetime(calibrated.calibration_end)<pd.to_datetime(calibrated.event_date)).all()
    assert pd.to_datetime(p.event_date).max()<pd.Timestamp('2026-10-10')
    config=json.loads((ROOT/'data/notebook/feature_columns.json').read_text())
    assert 'target' not in config['candidate_features']
    assert set(config['default_features'])<=set(config['symmetric_candidate_features'])

def test_actual_card_settlement_and_source_host_validation():
    folder=ROOT/'reports/paper_evaluation/45c527aa3b3330f9d87bf4c7edfe805b0dc4cef3ef6fd89807a016a696e0ee5b'
    results=pd.read_csv(ROOT/'data/notebook/latest_card_outcomes.csv')
    rows,s=settle(folder,results)
    assert s['settled']==7 and s['void']==1 and s['pending']==0
    assert s['net_units']==pytest.approx(3.45)
    results.loc[0,'result_source_url']='https://jp.ufc.com.evil.example/news/result'
    with pytest.raises(ValueError,match='official outcome'):settle(folder,results)
