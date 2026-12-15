import importlib.util,json
from pathlib import Path
import pandas as pd
p=Path(__file__).parents[1]
spec=importlib.util.spec_from_file_location('live',p/'scripts/run_live_pipeline.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_upcoming_card_reads_stable_ids():
    html='''<span class="b-content__title-highlight">Test</span><li class="b-list__box-list-item">Date: October 10, 2026</li><table><tr><td><a href="http://ufcstats.com/fighter-details/a">A</a><a href="http://ufcstats.com/fighter-details/b">B</a></td></tr></table>'''
    card=m.parse_upcoming(html,'http://ufcstats.com/event-details/e')
    assert card.fighter_home_id.tolist()==['a'] and card.fighter_away_id.tolist()==['b']


def test_verified_pair_matching_ignores_provider_order():
    card=pd.read_csv(p/'reports/verified_upcoming_card.csv')
    fighters=pd.read_parquet(p/'data/processed/fighters.parquet')
    snapshot=json.loads((p/'data/odds_api/20261008T160952483263Z.json').read_text())
    aliases=json.loads((p/'reports/reviewed_card_aliases.json').read_text())['aliases']
    c,q,excluded=m.match_quotes(card,snapshot,fighters,aliases)
    assert len(c)==12 and len(q)==81 and len(excluded)==41
    one=snapshot['events'][18]
    one['home_team'],one['away_team']=one['away_team'],one['home_team']
    c2,_,_=m.match_quotes(card,snapshot,fighters,aliases)
    assert len(c2)==12
