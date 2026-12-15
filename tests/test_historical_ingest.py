import json
from pathlib import Path
import subprocess, sys
ROOT = Path(__file__).resolve().parents[1]

def test_sample_ingestion_generates_canonical_and_features(tmp_path):
    cmd = [sys.executable, str(ROOT/'scripts/ingest_ufcalendar_historical.py'),
           '--fight-json', str(ROOT/'tests/fixtures_historical_fight.json'),
           '--rounds-json', str(ROOT/'tests/fixtures_fight_93366_rounds.json'),
           '--captured-at', '2026-12-15T14:30:00+00:00', '--output-dir', str(tmp_path)]
    run = subprocess.run(cmd, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    data = json.loads((tmp_path/'ufcalendar_fight_93366_canonical.json').read_text(encoding='utf-8-sig'))
    assert len(data['canonical']['observations']) == 18
    assert len(data['feature_rows']) == 1
    assert data['evaluation_status'] == 'NOT_EVALUATED_SINGLE_FIGHT_IMPORT_ONLY'
    assert 'source event timestamps unavailable' in data['timestamp_warning']

def test_rejects_noncompleted_fight(tmp_path):
    payload = json.loads((ROOT/'tests/fixtures_historical_fight.json').read_text(encoding='utf-8-sig'))
    payload['data'][0]['status'] = 'scheduled'
    fight_file = tmp_path/'fight.json'; fight_file.write_text(json.dumps(payload))
    cmd = [sys.executable, str(ROOT/'scripts/ingest_ufcalendar_historical.py'),
           '--fight-json', str(fight_file), '--rounds-json', str(ROOT/'tests/fixtures_fight_93366_rounds.json'),
           '--output-dir', str(tmp_path/'out')]
    run = subprocess.run(cmd, capture_output=True, text=True)
    assert run.returncode == 2
    assert 'only completed fights' in run.stderr
