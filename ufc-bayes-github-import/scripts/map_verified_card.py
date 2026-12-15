"""Reviewed Oct 10 card only. Other provider listings remain unverified."""
import json,re,unicodedata
from pathlib import Path
import pandas as pd
from ufc_predictor.config import PROCESSED_DIR,REPORT_DIR,DATA_DIR

SOURCE='https://www.ufc.com/news/ufc-vegas-122-fight-by-fight-preview-allen-vs-duncan'
ALIASES={'Lupita Godinez':'Loopy Godinez','Kai Kamaka':'Kai Kamaka III','Darya Zheleznyakova':'Daria Zhelezniakova'}
PAIRS=[('Brendan Allen','Christian Leroy Duncan'),('Matheus Camilo','Jai Herbert'),('Lupita Godinez','Ketlen Souza'),('Andre Fili','Kai Kamaka'),('Malcolm Wellmaker','Otari Tanzilovi'),('Julius Walker','Gerald Meerschaert'),('Francisco Prado','Ismael Bonfim'),('Niko Price','Leon Shahbazyan'),('Felipe Franco','Brendson Ribeiro'),('Allen Frye Jr.','RJ Harris'),('Alice Pereira','Darya Zheleznyakova'),('Ernesta Kareckaite','Melissa Gatto')]


def normalize(x):return re.sub('[^a-z0-9]','',unicodedata.normalize('NFKD',str(x)).encode('ascii','ignore').decode().lower())


def main():
    f=pd.read_parquet(PROCESSED_DIR/'fighters.parquet');index={}
    for r in f.to_dict('records'):index.setdefault(normalize(r['fighter_name']),[]).append(r)
    snapshot=json.loads((DATA_DIR/'odds_api/20261008T160952483263Z.json').read_text())
    pairset={frozenset(p) for p in PAIRS};rows=[];quotes=[]
    for e in snapshot['events']:
        if frozenset([e['home_team'],e['away_team']]) not in pairset:continue
        row=dict(provider_event_id=e['id'],ufc_event_date='2026-10-10',event_name='UFC Fight Night: Allen vs Duncan',provider_commence_time=e['commence_time'],verification_source=SOURCE,verified_at='2026-10-08',odds_collected_at=snapshot['collected_at'])
        for side in ['home','away']:
            name=e[side+'_team'];canonical=ALIASES.get(name,name);matches=index[normalize(canonical)]
            if len(matches)!=1:raise ValueError('Unresolved canonical identity')
            row['fighter_'+side]=matches[0]['fighter_name'];row['fighter_'+side+'_id']=matches[0]['fighter_id'];row['provider_'+side+'_name']=name
        rows.append(row)
        for b in e['bookmakers']:
            for m in b['markets']:
                if m['key']!='h2h':continue
                outcomes={o['name']:o['price'] for o in m['outcomes']}
                if len(outcomes)!=2 or not all(e[s+'_team'] in outcomes for s in ['home','away']):continue
                quotes.append(dict(**row,bookmaker=b['key'],market_updated_at=m.get('last_update') or b.get('last_update'),decimal_odds_home=outcomes[e['home_team']],decimal_odds_away=outcomes[e['away_team']]))
    if len(rows)!=12:raise ValueError('Verified card snapshot missing expected pair')
    pd.DataFrame(rows).to_csv(REPORT_DIR/'verified_upcoming_card.csv',index=False)
    pd.DataFrame(quotes).to_csv(REPORT_DIR/'verified_card_odds.csv',index=False)
    (REPORT_DIR/'reviewed_card_aliases.json').write_text(json.dumps(dict(aliases=ALIASES,card_source=SOURCE,additional_alias_sources=['https://www.ufc.com/news/the-full-story-loopy-godinez-ufc-atlantic-city','https://www.ufc.com/athlete/kai-kamaka-iii?page=1','https://www.ufc.com/athlete/dariya-zheleznyakova?page=1'],note='Card verification as of Oct 8; provider timestamps are not confirmed individual fight starts.'),indent=2))
    print(json.dumps(dict(verified_matches=len(rows),paired_quotes=len(quotes),unverified_listings=len(snapshot['events'])-len(rows))))

if __name__=='__main__':main()
