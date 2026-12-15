"""Extract optional zone totals from cached HTML only; never fetch missing pages."""
import argparse,json,hashlib
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd
from ufc_predictor.config import RAW_DIR,PROCESSED_DIR,REPORT_DIR
from ufc_predictor.data.striking import parse_striking_breakdown,FIELDS


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cache',type=Path,default=RAW_DIR/'html');args=parser.parse_args()
    fights=pd.read_parquet(PROCESSED_DIR/'fights.parquet');records=[];missing=0;no_breakdown=0;errors=[];hashes={}
    for row in fights.to_dict('records'):
        file=args.cache/(hashlib.sha256(row['fight_url'].encode()).hexdigest()+'.html')
        if not file.exists():missing+=1;continue
        try:parsed=parse_striking_breakdown(file.read_text(encoding='utf-8'),row['fight_url'])
        except ValueError as exc:errors.append(dict(fight_id=row['fight_id'],error=str(exc)));continue
        if not parsed:no_breakdown+=1;continue
        if {p['fighter_id'] for p in parsed}!={row['fighter_a_id'],row['fighter_b_id']}:
            errors.append(dict(fight_id=row['fight_id'],error='Cached identity mismatch'));continue
        records.extend(parsed);hashes[row['fight_id']]=hashlib.sha256(file.read_bytes()).hexdigest()
    dest=REPORT_DIR/'striking_extraction'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');dest.mkdir(parents=True)
    if records:pd.DataFrame(records).to_parquet(dest/'striking_breakdowns.parquet',index=False)
    report=dict(fights_total=len(fights),parsed_fights=len(records)//2,missing_cached_fights=missing,without_breakdown=no_breakdown,
        errors=errors,source_hashes=hashes,fields=FIELDS,network_requests=0,
        usable_for_model_testing=bool(records and not errors),notes=['Optional fields only; no primary processed table overwritten.',
        'Missing cache means unobserved data, never zero strike counts. Coverage and parser validation require review before modeling.',
        'No feature is computed from the current fight; any future aggregate must use strictly earlier events.'])
    (dest/'coverage.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='source_hashes'},indent=2));print('Saved:',dest)

if __name__=='__main__':main()
