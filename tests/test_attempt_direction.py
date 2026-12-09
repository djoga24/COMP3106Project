"""Positive attempt differential belongs to the team requesting advice."""
from itertools import product
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest
from planner import Situation,recommend

ROOT=Path(__file__).resolve().parents[1]
MODEL_DIR=next(folder for folder in [ROOT/'model_context',ROOT/'results'] if (folder/'context.joblib').exists())


@pytest.mark.parametrize('profile',['context','live'])
@pytest.mark.parametrize('horizon',[1,5])
def test_positive_attempt_advantage_improves_scoring_and_reduces_conceding(profile,horizon):
    model=joblib.load(MODEL_DIR/f'{profile}.joblib')
    contexts=list(product([5,180,300,600],[0,1,3],[0,1],[.2,.5,.8],[-3.,0.,3.],[0,30,60,120]))
    rows=[dict(seconds_left=t,deficit=d,pulled=p,xgf_share=x,opponent_game_gsax=g,
               extra_attacker_seconds=age,shot_diff=sd)
          for sd in [-40,0,40] for t,d,p,x,g,age in contexts]
    probabilities=model.predict_horizon(pd.DataFrame(rows),seconds=horizon).reshape(3,len(contexts),3)
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=-1),1)
    assert np.all(np.diff(probabilities[:,:,1],axis=0)>0)
    assert np.all(np.diff(probabilities[:,:,2],axis=0)<0)


@pytest.mark.parametrize('profile',['context','live'])
@pytest.mark.parametrize('seconds,xgf,gsax,caution',[
    (180,.5,0.,0),(300,.65,1.2,0),(300,.65,1.2,50),(300,.65,1.2,100)])
def test_positive_attempt_advantage_improves_selected_plan_probability(profile,seconds,xgf,gsax,caution):
    model=joblib.load(MODEL_DIR/f'{profile}.joblib')
    results=[recommend(model,Situation(seconds,1,sd,xgf,gsax),caution_percent=caution)
             for sd in [-40,0,40]]
    assert np.all(np.diff([r['nonloss_probability'] for r in results])>0)
    # Pull time may move either way: both the goalie-in and goalie-out
    # forecasts improve, so earlier pulling is not the definition of benefit.
