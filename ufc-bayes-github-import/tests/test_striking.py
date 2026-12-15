import pytest
from ufc_predictor.data.striking import parse_striking_breakdown,ZONES


def html(pair=('5 of 10','2 of 8')):
    people=''.join(f'<div class="b-fight-details__person"><a href="http://ufcstats.com/fighter-details/{f}">{f}</a></div>' for f in ['a','b'])
    head='<th>Fighter</th>'+''.join(f'<th>{z.upper()}</th>' for z in ZONES)
    cells='<td><p>a</p><p>b</p></td>'+''.join(f'<td><p>{pair[0]}</p><p>{pair[1]}</p></td>' for _ in ZONES)
    return people+f'<table class="b-fight-details__table"><thead><tr>{head}</tr></thead><tbody><tr>{cells}</tr></tbody></table>'


def test_paired_targets_and_positions_are_totals_not_round_sums():
    page=html();table=html(('99 of 100','88 of 100')).split('<table',1)[1]
    rows=parse_striking_breakdown(page+'<table'+table,'http://ufcstats.com/fight-details/f1')
    assert rows[0]['head_landed']==5 and rows[1]['ground_attempted']==8
    assert rows[1]['fighter_id']=='b' and len(rows)==2


def test_optional_missing_data_stays_missing():
    rows=parse_striking_breakdown(html(('--','0 of 0')),'http://ufcstats.com/fight-details/f1')
    assert rows[0]['head_landed'] is None and rows[1]['head_landed']==0
    assert parse_striking_breakdown(html().split('<table')[0],'http://ufcstats.com/fight-details/f1')==[]


def test_invalid_strike_counts_fail():
    with pytest.raises(ValueError,match='exceed'):parse_striking_breakdown(html(('11 of 10','0 of 0')),'url/f1')


def test_normalized_parser_collects_optional_fields_without_changing_totals():
    from test_normalized import fight_html
    from ufc_predictor.data.normalized import parse_fight
    table=html().split('<table',1)[1]
    _,_,stats=parse_fight(fight_html()+'<table'+table,'http://ufcstats.com/fight-details/f1',{'event_id':'e1','event_date':'2025-01-02'})
    assert stats[0]['sig_str_landed']==12
    assert stats[0]['head_landed']==5
    assert stats[1]['ground_attempted']==8
