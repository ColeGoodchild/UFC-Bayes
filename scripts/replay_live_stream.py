#!/usr/bin/env python3
"""Import provider-neutral captured observations and replay a fight as-of a cutoff."""
import argparse,json
from pathlib import Path
from ufc_predictor.live.stream_store import LiveStreamStore
p=argparse.ArgumentParser(); p.add_argument('--db',default='data/live_stream/live_stream.sqlite3'); s=p.add_subparsers(dest='cmd',required=True)
i=s.add_parser('ingest'); i.add_argument('--input',required=True)
r=s.add_parser('replay'); r.add_argument('--fight-id',required=True); r.add_argument('--as-of',required=True)
s.add_parser('status'); a=p.parse_args(); store=LiveStreamStore(a.db)
if a.cmd=='ingest': out={'batch_id':store.ingest_observations(json.loads(Path(a.input).read_text()))}
elif a.cmd=='replay': out=store.replay_fight(a.fight_id,a.as_of)
else: out=store.summary()
print(json.dumps(out,indent=2,default=str))
