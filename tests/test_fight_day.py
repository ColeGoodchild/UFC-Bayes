import json
from pathlib import Path
import pytest
from ufc_predictor.evaluation.fight_day import lock_context,read_context_lock
ROOT=Path(__file__).parents[1]
LOCK=ROOT/'reports/paper_evaluation/45c527aa3b3330f9d87bf4c7edfe805b0dc4cef3ef6fd89807a016a696e0ee5b'
CONTEXT=ROOT/'data/fight_context/2026-10-10.json'


def test_lock_preserves_baseline_and_marks_stale_context(tmp_path):
    path=lock_context(LOCK,CONTEXT,tmp_path,now='2026-10-10T20:00:00Z');data=read_context_lock(path)
    assert len(data['fights'])==12 and data['probabilities_adjusted'] is False
    assert all('stale_odds' in r['review_flags'] for r in data['fights'])
    assert sum(bool(r['context']) for r in data['fights'])==3
    f=path/'reviewed_context.json';f.write_text('{}')
    with pytest.raises(ValueError,match='integrity'):read_context_lock(path)


def test_refuse_late_or_changed_card(tmp_path):
    with pytest.raises(ValueError,match='already started'):lock_context(LOCK,CONTEXT,tmp_path,now='2026-10-10T21:00:00Z')
    c=json.loads(CONTEXT.read_text());c['verified_pairs'].pop();f=tmp_path/'bad.json';f.write_text(json.dumps(c))
    with pytest.raises(ValueError,match='Card changed'):lock_context(LOCK,f,tmp_path,now='2026-10-10T20:00:00Z')
