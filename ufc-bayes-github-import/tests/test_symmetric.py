import numpy as np
import pandas as pd
from ufc_predictor.models.symmetric import build_symmetric_model,fit_symmetric


def test_swaps_complement_with_missing_values():
    x=pd.DataFrame({'diff_age':[-2.,4.,np.nan,0.],'diff_skill':[.5,-1.,.2,np.nan]});y=np.array([1,0,1,0])
    m=fit_symmetric(build_symmetric_model(),x,y)
    np.testing.assert_allclose(m.predict_proba(x)[:,1]+m.predict_proba(-x)[:,1],1,atol=1e-12)
    assert abs(m.predict_proba(pd.DataFrame({'diff_age':[0.],'diff_skill':[0.]}))[0,1]-.5)<1e-12
