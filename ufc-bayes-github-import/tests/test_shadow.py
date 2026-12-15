"""Synthetic study fixtures exercise provenance, fair pairing and review gates."""
import hashlib
import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import pytest
from ufc_predictor.evaluation.shadow import (cohort_report, score_card, save_score,
                                            verify_card, OUTCOME_COLUMNS)


def json_lock(path, value):
    raw = json.dumps(value).encode()
    path.write_bytes(raw)
    path.with_suffix('.sha256').write_text(hashlib.sha256(raw).hexdigest())


@pytest.fixture
def study(tmp_path):
    for name in ['shrink3.joblib', 'symmetric_age_logistic.joblib']:
        (tmp_path / name).write_bytes(b'synthetic-test-only')
    json_lock(tmp_path / 'protocol.json', dict(study='baseline_shrink3_v1',
              registered_at='2026-01-01T00:00:00Z',
              models={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.glob('*.joblib')}))
    return tmp_path


def card(study, index=0, baseline=.6, challenger=.7, count=4):
    date = pd.Timestamp('2026-02-01') + pd.Timedelta(days=index)
    dest = study / date.strftime('%Y-%m-%d'); dest.mkdir()
    source = pd.DataFrame([dict(provider_event_id=f'{index}_{j}',
              fighter_home_id=f'home{j}', fighter_away_id=f'away{j}',
              ufc_event_date=date.strftime('%Y-%m-%d'), event_name=f'Card {index}') for j in range(count)])
    pred = source.assign(locked_at='2026-01-20T00:00:00Z', baseline_p_home=baseline, shrink3_p_home=challenger)
    source.to_csv(dest / 'source_card.csv', index=False)
    pred.to_csv(dest / 'paired_forecasts.csv', index=False)
    protocol = json.loads((study / 'protocol.json').read_text())
    json_lock(dest / 'manifest.json', dict(n=count, locked_at='2026-01-20T00:00:00Z',
              history_max_date='2026-01-19', models=protocol['models'],
              protocol_sha256=hashlib.sha256((study / 'protocol.json').read_bytes()).hexdigest(),
              files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.glob('*.csv')}))
    return dest


def outcomes(dest, values=None):
    pred = pd.read_csv(dest / 'paired_forecasts.csv')
    return pred[['provider_event_id', 'fighter_home_id', 'fighter_away_id']].assign(
        result=values or ['home'] * len(pred), result_observed_at='2026-05-01T12:00:00Z',
        result_source_url='https://ufcstats.com/fight-details/synthetic')

NOW = datetime(2026, 5, 2, tzinfo=timezone.utc)


def test_pending_is_not_zero_loss(study):
    card(study)
    report = cohort_report(study)
    assert report['pending'] == 4 and report['paired_decisive'] == 0
    assert report['metrics'] is None and report['primary_gain_95ci'] is None


def test_identical_pairing_and_nondecisive_exclusions(study):
    dest = card(study)
    result = outcomes(dest, ['home', 'away', 'draw', 'no_contest'])
    rows, summary = score_card(dest, result.iloc[:3], NOW)
    assert summary == dict(scored_at=pd.Timestamp(NOW).isoformat(), card=dest.name,
        forecast_manifest_sha256=hashlib.sha256((dest / 'manifest.json').read_bytes()).hexdigest(), decisive=2, pending=1, excluded=1)
    assert rows.loc[rows.status != 'decisive', 'log_loss_gain'].isna().all()
    assert rows.baseline_log_loss.iloc[0] == pytest.approx(-np.log(.6))
    assert rows.shrink3_log_loss.iloc[1] == pytest.approx(-np.log(.3))


@pytest.mark.parametrize('kind', ['early', 'unknown', 'duplicate', 'identity', 'source', 'timezone', 'future_observed', 'missing'])
def test_reject_invalid_outcomes(study, kind):
    dest = card(study); result = outcomes(dest); now = NOW
    if kind == 'early': now = datetime(2026, 1, 30, tzinfo=timezone.utc)
    if kind == 'unknown': result.loc[0, 'provider_event_id'] = 'unknown'
    if kind == 'duplicate': result = pd.concat([result, result.iloc[:1]])
    if kind == 'identity': result.loc[0, 'fighter_home_id'] = 'wrong'
    if kind == 'source': result.loc[0, 'result_source_url'] = 'https://ufcstats.com.attacker.test/fight-details/fake'
    if kind == 'timezone': result.loc[0, 'result_observed_at'] = '2026-05-01T12:00:00'
    if kind == 'future_observed': result.loc[0, 'result_observed_at'] = '2026-05-03T12:00:00Z'
    if kind == 'missing': result.loc[0, 'result'] = None
    with pytest.raises(ValueError): score_card(dest, result, now)


@pytest.mark.parametrize('filename', ['protocol.json', 'shrink3.joblib', 'paired_forecasts.csv', 'manifest.json'])
def test_tampering_detected(study, filename):
    dest = card(study)
    path = (study if filename in ['protocol.json', 'shrink3.joblib'] else dest) / filename
    path.write_bytes(path.read_bytes() + b'altered')
    with pytest.raises(ValueError): verify_card(dest)


def test_append_requires_retaining_previous_outcomes(study):
    dest = card(study); result = outcomes(dest)
    save_score(dest, result.iloc[:2], NOW)
    later = datetime(2026, 5, 3, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match='drops'): save_score(dest, result.iloc[2:], later)
    changed = result.copy(); changed.loc[0, 'result'] = 'away'
    with pytest.raises(ValueError, match='Conflicting'): save_score(dest, changed, later)
    save_score(dest, result, later)
    report = cohort_report(study)
    assert report['reconciled_cards'] == 1 and report['paired_decisive'] == 4
    assert report['mean_log_loss_gain'] == pytest.approx(np.log(.7/.6))
    assert report['primary_gain_95ci'] is None
    assert report['demonstrated_positive_return'] is False


def test_cohort_recomputes_and_rejects_modified_score(study):
    dest = card(study); folder = save_score(dest, outcomes(dest), NOW)
    summary = json.loads((folder / 'summary.json').read_text()); summary['decisive'] = 200
    json_lock(folder / 'summary.json', summary)
    with pytest.raises(ValueError, match='retained outcome'): cohort_report(study)


def test_primary_horizon_and_no_extension_until_positive(study):
    for i in range(30):
        dest = card(study, i, baseline=.6, challenger=.7)
        save_score(dest, outcomes(dest), NOW)
    report = cohort_report(study)
    assert report['paired_decisive'] == 120 and report['review_status'] == 'primary_horizon_complete'
    assert report['primary_gain_95ci'] == pytest.approx([np.log(.7/.6)] * 2)
    assert report['predictive_improvement_criterion_met'] is True
    assert report['cloud_productization_gate'] == 'paused'
    # Extra favorable or unfavorable cards cannot alter the first-30 primary cohort.
    dest = card(study, 30, baseline=.9, challenger=.1)
    save_score(dest, outcomes(dest), NOW)
    extra = cohort_report(study)
    assert extra['cards_outside_primary'] == 1
    assert extra['primary_gain_95ci'] == report['primary_gain_95ci']


def test_minimum_and_reconciliation_required(study):
    for i in range(30):
        dest = card(study, i, count=3)
        save_score(dest, outcomes(dest), NOW)
    report = cohort_report(study)
    assert report['reconciled_cards'] == 30 and report['paired_decisive'] == 90
    assert report['review_status'] == 'incomplete' and report['primary_gain_95ci'] is None
