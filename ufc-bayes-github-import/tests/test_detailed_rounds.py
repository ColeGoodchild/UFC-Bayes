import copy
import numpy as np,pandas as pd,pytest
from ufc_predictor.data.detailed_rounds import parse_detailed_rounds,round_duration
from ufc_predictor.features.detailed_round_history import add_detailed_features

def fixture(rounds=2):
    def cell(a,b):return f'<td><p>{a}</p><p>{b}</p></td>'
    identities='<td><p><a href="http://ufcstats.com/fighter-details/a">A</a></p><p><a href="http://ufcstats.com/fighter-details/b">B</a></p></td>'
    totals=identities+''.join(cell(a,b) for a,b in [('1','0'),('6 of 10','3 of 8'),('60%','37%'),('8 of 12','4 of 9'),('1 of 2','0 of 0'),('50%','---'),('2','0'),('1','0'),('2:00','0:10')])
    splits=identities+''.join(cell(a,b) for a,b in [('6 of 10','3 of 8'),('60%','37%'),('3 of 5','1 of 3'),('2 of 3','1 of 3'),('1 of 2','1 of 2'),('4 of 6','2 of 6'),('1 of 2','1 of 1'),('1 of 2','0 of 1')])
    def table(header,row,round_table):
        return '<table class="b-fight-details__table '+('js-fight-table' if round_table else '')+'"><thead><tr><th>'+header+'</th></tr></thead><tbody>'+''.join('<tr><th>Round '+str(i+1)+'</th></tr><tr>'+row+'</tr>' for i in range(rounds if round_table else 1))+'</tbody></table>'
    return table('KD SIG. STR. TOTAL STR. TD SUB. ATT REV CTRL',totals,False)+table('HEAD BODY LEG DISTANCE CLINCH GROUND',splits,False)+table('KD SIG. STR. TOTAL STR. TD SUB. ATT REV CTRL',totals,True)+table('SIG. STR. HEAD BODY LEG DISTANCE CLINCH GROUND',splits,True)

def bout(rounds=2):return dict(fight_id='f',fighter_a_id='a',fighter_b_id='b',finish_round=rounds,finish_time_seconds=180,scheduled_rounds=3,time_format='3 Rnd (5-5-5)')

def test_both_tables_and_percentages():
    r=parse_detailed_rounds(fixture(),bout());assert len(r)==4
    a=[x for x in r if x['fighter_id']=='a' and x['round']==1][0]
    assert a['head_landed']==3 and a['ground_attempted']==2 and a['sub_attempts']==2
    assert a['total_str_landed']==8 and a['sig_str_landed']==6
    assert a['round_seconds']==300 and a['control_seconds']==120
    assert a['sig_str_percentage']==.6
    b=[x for x in r if x['fighter_id']=='b'][0];assert np.isnan(b['td_percentage'])

def test_single_round_totals_are_not_mistaken_for_round_table():
    r=parse_detailed_rounds(fixture(1),bout(1));assert len(r)==2
    assert all(x['round_seconds']==180 for x in r)
    with pytest.raises(ValueError,match='Both explicit'):parse_detailed_rounds(fixture().replace('js-fight-table',''),bout())
    with pytest.raises(ValueError,match='Breakdown sum'):parse_detailed_rounds(fixture().replace('3 of 5','2 of 5'),bout())
    assert round_duration(dict(finish_round=2,finish_time_seconds=20,time_format='2 Rnd (10-5)'),1)==600

def test_future_and_same_event_statistics_cannot_change_features():
    fights=pd.DataFrame([dict(fight_id=str(i),event_date=d,fighter_a_id='a',fighter_b_id='b') for i,d in enumerate(['2020-01-01','2020-02-01','2020-02-01','2020-03-01'])])
    rows=[]
    for i in range(4):
        for r in parse_detailed_rounds(fixture(),bout()):r['fight_id']=str(i);r['breakdown_valid']=True;rows.append(r)
    rounds=pd.DataFrame(rows);a,features=add_detailed_features(fights[['fight_id']],fights,rounds)
    rounds.loc[rounds.fight_id.eq('1')&rounds.fighter_id.eq('a'),'sig_str_landed']=1000
    b,_=add_detailed_features(fights[['fight_id']],fights,rounds)
    pd.testing.assert_frame_equal(a.loc[:2,features],b.loc[:2,features])
    assert not a.loc[3,features].equals(b.loc[3,features])
    assert a.loc[0,features].eq(0).all()
    # Missing control does not zero other observed striking evidence.
    original=pd.DataFrame(rows);original['control_seconds']=np.nan
    c,_=add_detailed_features(fights[['fight_id']],fights,original)
    assert c.loc[1,'detailed_prior_r1_sig_output']!=0
    assert c.loc[1,'detailed_prior_r1_control_fraction']==0

def test_metadata_only_path_ignores_aggregate_parser_after_round_toggle():
    from bs4 import BeautifulSoup
    from ufc_predictor.data.normalized import parse_fight
    soup=BeautifulSoup(fixture(),'lxml')
    # The toggled breakdown table can precede aggregate breakdowns in the DOM.
    for aggregate in soup.select('table:not(.js-fight-table)'):
        for row in aggregate.select('tbody tr'):
            if not row.select('td'):row.decompose()
    table=soup.select('table.js-fight-table')[-1]
    table.thead.clear()
    table.thead.append(BeautifulSoup('<tr>'+''.join('<th>'+h+'</th>' for h in ['FIGHTER','SIG. STR.','SIG. STR. %','HEAD','BODY','LEG','DISTANCE','CLINCH','GROUND'])+'</tr>','lxml').tr)
    people=''.join('<div class="b-fight-details__person"><a href="http://ufcstats.com/fighter-details/'+fid+'">'+fid+'</a><i class="b-fight-details__person-status">'+status+'</i></div>' for fid,status in [('a','W'),('b','L')])
    html=people+'<p class="b-fight-details__text">Round: 2 Time: 3:00 Time format: 3 Rnd (5-5-5)</p>'+str(soup)
    url='http://ufcstats.com/fight-details/f';event={'event_id':'e','event_date':'2026-10-10'}
    with pytest.raises(ValueError,match='Expected a single aggregate striking row'):parse_fight(html,url,event)
    fight,fighters,stats=parse_fight(html,url,event,include_stats=False)
    assert len(fighters)==2 and stats==[] and fight['finish_round']==2
    rows=parse_detailed_rounds(html,fight)
    assert len(rows)==4 and rows[0]['head_landed']==3
