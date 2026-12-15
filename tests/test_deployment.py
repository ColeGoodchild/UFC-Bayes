import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from ufc_predictor.api.app import create_app

ROOT=Path(__file__).parents[1]
spec=importlib.util.spec_from_file_location('smoke',ROOT/'scripts/smoke_dashboard.py')
smoke=importlib.util.module_from_spec(spec);spec.loader.exec_module(smoke)


def test_staging_smoke_contract(tmp_path):
    client=TestClient(create_app(ROOT/'reports',tmp_path/'dashboard.sqlite3'))
    def transport(path):
        response=client.get(path)
        assert response.status_code==200
        return response.json() if path.startswith(('/api/','/health')) else response.text
    summary=smoke.check(transport=transport)
    assert summary['status']=='passed' and summary['snapshots']==2
    assert summary['prediction_records']==24 and summary['quote_records']==162
    assert smoke.check(health_only=True,transport=transport)['checks']==['health']


def test_smoke_rejects_missing_import_and_invalid_probabilities(tmp_path):
    client=TestClient(create_app(ROOT/'reports',tmp_path/'dashboard.sqlite3'))
    def transport(path):
        response=client.get(path)
        payload=response.json() if path.startswith(('/api/','/health')) else response.text
        if path=='/api/cards':return {'cards':[]}
        return payload
    with pytest.raises(smoke.SmokeFailure,match='No locked'):smoke.check(transport=transport)
    def malformed(path):
        response=client.get(path)
        payload=response.json() if path.startswith(('/api/','/health')) else response.text
        if path.startswith('/api/cards/') and not path.endswith(('/odds','/evaluation')):
            payload['fights'][0]['p_home']=float('nan')
        return payload
    with pytest.raises(smoke.SmokeFailure,match='probabilities'):smoke.check(transport=malformed)


@pytest.mark.parametrize('url',['ftp://host','http://user:password@host','https://host/?key=SECRET','https://host/#secret'])
def test_smoke_rejects_credential_urls(url):
    with pytest.raises(smoke.SmokeFailure,match='without credentials'):smoke.check(url)
