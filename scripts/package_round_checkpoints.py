"""Package downloaded fight checkpoints for audit without browser profiles or keys."""
import hashlib,json,sys,zipfile,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ufc_predictor.config import DATA_DIR,REPORT_DIR,ROOT

def main():
    files=sorted((DATA_DIR/'external/official_rounds').glob('*.json'))
    if not files:raise SystemExit('No completed direct fight checkpoints to package. Run the Chromium collector first.')
    output=ROOT/'ufcstats-round-checkpoints.zip';temporary=output.with_suffix('.building')
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,'data/external/official_rounds/'+p.name)
        report=REPORT_DIR/'detailed_ufcstats_collection.json'
        if report.exists():z.write(report,'reports/detailed_ufcstats_collection.json')
        z.writestr('checkpoint_sha256.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(temporary) as z:
        if z.testzip() is not None:raise ValueError('Checkpoint archive integrity failed')
    os.replace(temporary,output);print('Packaged',len(files),'fights:',output)
if __name__=='__main__':main()
