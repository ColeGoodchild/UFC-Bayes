"""Strict extraction into a review queue; collection alone does not publish facts."""
import re
from urllib.parse import urljoin
from bs4 import BeautifulSoup
import pandas as pd


def record(text):
    m=re.search(r'(\d+)-(\d+)(?:-(\d+))?',text)
    return dict(wins=int(m[1]),losses=int(m[2]),draws=int(m[3] or 0)) if m else None


def parse_professional_ledger(html,url):
    soup=BeautifulSoup(html,'html.parser')
    label=soup.find(string=lambda t:t and 'Pro MMA Record:' in t)
    if label is None:raise ValueError('Professional record header unavailable')
    header_text=label.parent.parent.get_text(' ',strip=True);header=record(header_text)
    if header is None:raise ValueError('Professional record invalid')
    nc=re.search(r'(\d+) NC',header_text);header['no_contests']=int(nc[1]) if nc else 0
    bouts=[];exhibitions=[]
    for sequence,node in enumerate(reversed(soup.select('[data-bout-id]'))):
        if node.get('data-division')!='pro' or node.get('data-sport')!='mma':continue
        outcome={'win':'W','loss':'L','draw':'D','no contest':'NC','nc':'NC','no_contest':'NC'}.get(node.get('data-status'))
        if outcome is None:continue
        opponent=node.select_one('a[title$="Fighter Page"]')
        if opponent is None:raise ValueError('Missing opponent identity')
        dates={re.sub(r'\s+',' ',a.get_text(' ',strip=True)) for a in node.select('a') if re.fullmatch(r'\d{4}\s+[A-Z][a-z]{2}\s+\d{1,2}',a.get_text(' ',strip=True))}
        if len(dates)!=1:raise ValueError('Missing or ambiguous bout date')
        event=node.select_one('a[title="Event Page"]') or node.select_one('a[title="Promotion Page"]');bout=node.select_one('a[title="Bout Page"]')
        event_name=event.get_text(' ',strip=True) if event else 'Event not linked'
        methods=node.select('.result > div')
        if len(methods)<2:raise ValueError('Missing method')
        item=dict(bout_id=node['data-bout-id'],sequence=sequence,event_date=pd.to_datetime(next(iter(dates)),format='%Y %b %d').date().isoformat(),outcome=outcome,opponent=opponent.get_text(' ',strip=True),opponent_source_url=urljoin(url,opponent['href']),event_name=event_name,method=methods[1].get_text(' ',strip=True),source_url=urljoin(url,bout['href']) if bout else url+'#'+node.get('id',''))
        for prefix,label in [('fighter','Fighter'),('opponent','Opponent')]:
            value=node.select_one('[title="'+label+' Record Before Fight"]');item[prefix+'_record_before']=record(value.get_text()) if value else None
        (exhibitions if 'ultimate fighter' in event_name.lower() else bouts).append(item)
    counts={key:sum(b['outcome']==code for b in bouts) for key,code in [('wins','W'),('losses','L'),('draws','D'),('no_contests','NC')]}
    if counts!=header:raise ValueError('Ledger totals do not match professional record; review required')
    if len({b['bout_id'] for b in bouts})!=len(bouts):raise ValueError('Duplicate bout IDs')
    return dict(record=header,bouts=bouts,exhibitions=exhibitions,validation_status='pending_independent_source_review')
