from ufc_predictor.data.normalized import parse_event, parse_fight, parse_attributes, seconds
import pytest


def test_event_date_from_metadata():
    event, links = parse_event('''<span class="b-content__title-highlight">Example</span><li class="b-list__box-list-item"><i>Date:</i> January 02, 2025</li><tr data-link="http://ufcstats.com/fight-details/f1"></tr>''', 'http://ufcstats.com/event-details/e1')
    assert event['event_date'] == '2025-01-02'
    assert len(links) == 1


def fight_html(status_a='W',status_b='L'):
    people = ''.join(f'<div class="b-fight-details__person"><a href="http://ufcstats.com/fighter-details/{id}">{id}</a><i class="b-fight-details__person-status">{status}</i></div>' for id,status in [('a',status_a),('b',status_b)])
    pairs=[('1','0'),('12 of 20','8 of 30'),('60%','26%'),('20 of 30','15 of 40'),('1 of 2','0 of 1'),('50%','0%'),('0','1'),('0','0'),('1:20','--')]
    cells='<td><p>A</p><p>B</p></td>'+''.join(f'<td><p>{a}</p><p>{b}</p></td>' for a,b in pairs)
    return people+'''<p class="b-fight-details__text"><i class="b-fight-details__text-item_first">Method: KO/TKO</i><i>Round: 2</i><i>Time: 1:30</i><i>Time format: 3 Rnd (5-5-5)</i></p>'''+f'<table class="b-fight-details__table"><thead><tr><th>TOTAL STR.</th></tr></thead><tbody><tr>{cells}</tr></tbody></table>'


def test_totals_pairing_and_duration():
    fight, fighters, stats=parse_fight(fight_html(), 'http://ufcstats.com/fight-details/f1', {'event_id':'e1','event_date':'2025-01-02'})
    assert fight['winner']=='A'
    assert fight['duration_seconds']==390
    assert stats[0]['sig_str_landed']==12
    assert stats[1]['sig_str_attempted']==30
    assert stats[0]['control_seconds']==80
    assert stats[1]['control_seconds'] is None
    assert len(fighters)==2


@pytest.mark.parametrize('status,winner',[('D','draw'),('NC','no_contest')])
def test_nonbinary_results(status,winner):
    fight,_,_=parse_fight(fight_html(status,status),'http://ufcstats.com/fight-details/f1',{'event_id':'e1','event_date':'2025-01-02'})
    assert fight['winner']==winner


def test_attributes_and_missingness():
    attrs=parse_attributes('''<li class="b-list__box-list-item">Height: 6' 2"</li><li class="b-list__box-list-item">Reach: --</li><li class="b-list__box-list-item">DOB: Jan 01, 1990</li>''',{'fighter_id':'a','fighter_url':'url'},'now')
    assert attrs['height_inches']==74
    assert attrs['reach_inches'] is None
    assert attrs['dob']=='1990-01-01'
    assert seconds('--') is None
    with pytest.raises(ValueError): seconds('1:99')


def test_challenge_is_not_a_valid_index():
    from ufc_predictor.data.normalized import validate_page
    with pytest.raises(ValueError, match='browser challenge'):
        validate_page('<html><title>Loading…</title><p>Checking your browser…</p></html>',
                      'http://ufcstats.com/statistics/events/completed?page=all')
    validate_page('<a href="http://ufcstats.com/event-details/e1">Event</a>',
                  'http://ufcstats.com/statistics/events/completed?page=all')


@pytest.mark.parametrize('method', ['Decision - Unanimous', 'Decision - Split', 'Decision - Majority'])
def test_decision_metadata(method):
    html = fight_html().replace('KO/TKO', method).replace('Round: 2', 'Round: 3').replace('Time: 1:30', 'Time: 5:00')
    fight, _, _ = parse_fight(html, 'http://ufcstats.com/fight-details/f1', {'event_id':'e1','event_date':'2025-01-02'})
    assert fight['finish_round'] == 3
    assert fight['duration_seconds'] == 900


def test_bonus_icon_does_not_mean_title_and_ot_is_separate():
    html = fight_html().replace('3 Rnd (5-5-5)', '3 Rnd + OT (5-5-5-5)')
    html += '<div class="b-fight-details__fight-title">Middleweight Bout<img src="bonus.png"></div>'
    fight,_,_=parse_fight(html,'http://ufcstats.com/fight-details/f1',{'event_id':'e1','event_date':'2025-01-02'})
    assert fight['title_bout'] is False
    assert fight['scheduled_rounds'] == 3
    assert fight['overtime_rounds'] == 1


def test_multi_round_table_is_summed_not_first_row_only():
    from bs4 import BeautifulSoup
    html=fight_html();soup=BeautifulSoup(html,'lxml');tbody=soup.select_one('tbody')
    tbody.append(BeautifulSoup(str(tbody.select_one('tr')),'lxml').select_one('tr'))
    _,_,stats=parse_fight(str(soup),'http://ufcstats.com/fight-details/f1',{'event_id':'e1','event_date':'2025-01-02'})
    assert stats[0]['sig_str_landed']==24
    assert stats[0]['control_seconds']==160
    assert stats[1]['control_seconds'] is None
