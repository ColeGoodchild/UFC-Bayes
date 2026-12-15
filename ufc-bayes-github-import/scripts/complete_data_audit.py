from ufc_predictor.config import PROCESSED_DIR,DATA_DIR,REPORT_DIR
from ufc_predictor.data.audit import audit_dataset
import json
if __name__=='__main__':
    *_,summary=audit_dataset(PROCESSED_DIR,DATA_DIR/'external',DATA_DIR/'notebook',REPORT_DIR)
    print(json.dumps(summary,indent=2))
