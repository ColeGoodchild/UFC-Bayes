"""Export the cached event index for coverage diagnosis without network access."""
import hashlib
from shutil import copyfile
from ufc_predictor.config import RAW_DIR,UFCSTATS_BASE

url=UFCSTATS_BASE+'/statistics/events/completed?page=all'
source=RAW_DIR/'html'/(hashlib.sha256(url.encode()).hexdigest()+'.html')
if not source.exists(): raise SystemExit(f'Cached index not found: {source}')
out=RAW_DIR/'events_index.html'
copyfile(source,out)
print(f'Upload this file for coverage diagnosis: {out}')
