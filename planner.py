"""Optimize the chance of being tied or ahead at the final regulation horn."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from data import LIVE_COLUMNS



@dataclass(frozen=True)
class Situation:
    seconds_left: int = 180
    deficit: int = 1
    shot_diff: int = 0
    xgf_share: float = .5
    opponent_game_gsax: float = 0.

    def validate(self):
        if isinstance(self.seconds_left,bool) or not isinstance(self.seconds_left,int) or not 1 <= self.seconds_left <= 600:
            raise ValueError('seconds_left must be a whole number from 1 to 600')
        if not isinstance(self.deficit,int) or not 1 <= self.deficit <= 5:
            raise ValueError('deficit must be an integer from one to five')
        if not np.isfinite(self.xgf_share) or not 0 <= self.xgf_share <= 1:
            raise ValueError('xgf_share must be between zero and one')
        if not np.isfinite(self.shot_diff):
            raise ValueError('shot_diff must be finite')
        if not np.isfinite(self.opponent_game_gsax):
            raise ValueError('opponent_game_gsax must be finite')


def planning_times(seconds_left):
    """Keep the supplied clock offset; the last interval ends exactly at zero."""
    return np.arange(seconds_left,0,-5,dtype=int)[::-1]


def transition_grid(situation,steps,maximum,ages=(0,0)):
    n,d,status=np.meshgrid(np.arange(1,steps+1),np.arange(-maximum,maximum+1),np.arange(len(ages)),indexing='ij')
    return pd.DataFrame({'seconds_left':planning_times(situation.seconds_left)[n.ravel()-1],'deficit':d.ravel(),'pulled':(status.ravel()>0).astype(int),
        'extra_attacker_seconds':np.asarray(ages)[status.ravel()],
        'shot_diff':situation.shot_diff,'xgf_share':situation.xgf_share,
        **{col:getattr(situation,col) for col in LIVE_COLUMNS}})


def transition_probabilities(model,frame,seconds=5):
    if hasattr(model,'predict_horizon'):
        p=model.predict_horizon(frame,seconds=seconds)
    else:
        p=model.predict(frame)
    if (p.shape!=(len(frame),3) or not np.isfinite(p).all() or (p<0).any() or (p>1).any()
            or not np.allclose(p.sum(axis=-1),1)):
        raise ValueError('Invalid transition probabilities')
    if not hasattr(model,'predict_horizon'):
        # Predict-only research models describe their native interval (five
        # seconds by default). Scale their risks for a shorter terminal step.
        base=getattr(model,'interval_seconds',5)
        if seconds!=base:
            no_goal=p[:,0]**(seconds/base)
            event=p[:,1]+p[:,2]
            share=np.divide(p[:,1],event,out=np.full(len(p),.5),where=event>0)
            p=np.column_stack([no_goal,(1-no_goal)*share,(1-no_goal)*(1-share)])
    return p


def probability_grid(model,grid,shape,responding,seconds=5):
    probabilities=transition_probabilities(model,grid,seconds=seconds).reshape(shape)
    if responding:
        # When we lead, six-on-five belongs to the opponent. Reverse the
        # perspective, then swap goal-for/against columns back to our side.
        mask=(grid.deficit<0)&grid.pulled.eq(1)
        mirrored=grid.loc[mask].copy()
        mirrored['deficit']=-mirrored.deficit
        mirrored['shot_diff']=-mirrored.shot_diff
        mirrored['xgf_share']=1-mirrored.xgf_share
        other=getattr(model,'opponent_model',model)
        if getattr(other,'live',False):
            raise ValueError('Opponent response needs a model without unobserved own-goalie live GSAx')
        mirrored_p=transition_probabilities(other,mirrored,seconds=seconds)[:,[0,2,1]]
        probabilities.reshape(-1,3)[mask.to_numpy()]=mirrored_p
    return probabilities


def policy_tables(environment,situation,fixed_pull=None,policy_model=None):
    """Bellman planning with stint age and a learned approximate opponent policy.

    Age zero means both goalies in. Other ages track the trailing side's
    extra attacker. A tie resets age, allowing future pulls by either side.
    The reward is still one for tied/ahead at the final horn, zero otherwise.
    A separate policy model is evaluated in the SAME opponent environment.
    """
    situation.validate()
    if fixed_pull is not None and (not np.isfinite(fixed_pull) or fixed_pull<0):
        raise ValueError('fixed_pull must be nonnegative')
    clocks=planning_times(situation.seconds_left)
    steps=len(clocks)
    maximum=situation.deficit+steps
    deficits=np.arange(-maximum,maximum+1)
    offset=maximum+1
    opponent_policy=getattr(environment,'opponent_pull_policy',{})
    responding=bool(opponent_policy)
    predictors=[environment] if policy_model is None else [policy_model,environment]
    duration=any(getattr(m,'duration',False) or getattr(getattr(m,'opponent_model',None),'duration',False) for m in predictors)
    regimes=(0,0,30,60,120) if duration else (0,0)
    # Once elapsed time reaches 120s the final duration band is stationary.
    age_seconds=np.r_[0,np.arange(0,121,5)] if duration else np.array([0,0])
    age_regime=np.r_[0,np.searchsorted([30,60,120],age_seconds[1:],side='right')+1] if duration else np.array([0,1])
    next_age=np.minimum(np.arange(len(age_seconds))+1,len(age_seconds)-1)
    grid=transition_grid(situation,steps,maximum,regimes)
    shape=(steps,2*maximum+1,len(regimes),3)
    p_sets=[probability_grid(m,grid,shape,responding) for m in predictors]
    if clocks[0]<5:
        # All preceding decisions are five seconds apart. Only the interval
        # immediately before the horn is shorter; do not discard or pad it.
        terminal_grid=grid.loc[grid.seconds_left.eq(clocks[0])]
        terminal_shape=(1,*shape[1:])
        for m,probabilities in zip(predictors,p_sets):
            probabilities[0]=probability_grid(m,terminal_grid,terminal_shape,responding,seconds=int(clocks[0]))[0]
    values=[np.zeros((steps+1,2*maximum+3,len(age_seconds))) for _ in p_sets]
    for table in values:
        table[0,deficits+offset,:]=(deficits<=0)[:,None]
    actions=np.zeros((steps+1,2*maximum+3),dtype=bool)
    pull_values=np.zeros_like(actions,dtype=float)
    wait_values=np.zeros_like(actions,dtype=float)
    for n in range(1,steps+1):
        for table in values:
            table[n,deficits[deficits < -n]+offset,:]=1.
        ds=deficits[(deficits>=-n)&(deficits<=n)]
        ix=ds+offset
        thresholds=np.array([opponent_policy.get(str(int(-d)),{}).get('seconds',0) for d in ds])
        opponent_starts=(ds<0)&(clocks[n-1]<=thresholds)
        choices=None
        for table,probabilities in zip(values,p_sets):
            # q[:,age] is the value of taking one step with that active stint.
            active=np.broadcast_to(np.arange(len(age_seconds)),(len(ds),len(age_seconds))).copy()
            active[ds==0]=0
            if not responding:active[ds<0]=0
            active[opponent_starts,0]=1
            p=probabilities[n-1,ds[:,None]+maximum,age_regime[active]]
            progressed=next_age[active]
            progressed[active==0]=0
            q=np.zeros((len(ds),len(age_seconds)))
            for outcome,change in enumerate([0,-1,1]):
                nd=ds+change
                # Crossings into a tie return the goalie. With one goal per
                # step, changing trailing side always passes through a tie.
                next_status=np.where((nd==0)[:,None],0,progressed)
                q+=p[:,:,outcome]*table[n-1,(ix+change)[:,None],next_status]
            wait=q[:,0]
            pull=q[:,1]
            if choices is None:
                choices=(ds>0)&(pull>wait+1e-12)
                if fixed_pull is not None:
                    choices=(ds>0)&(clocks[n-1]<=fixed_pull)
                actions[n,ix]=choices
            table[n,ix,:]=q
            table[n,ix,0]=np.where(choices,pull,wait)
            if table is values[-1]:
                pull_values[n,ix]=pull
                wait_values[n,ix]=wait
        if fixed_pull is not None and clocks[n-1]<=fixed_pull:
            actions[n,deficits[deficits>0]+offset]=True
    return values[-1],actions,pull_values,wait_values,offset


def solve(model,situation,fixed_pull=None,policy_model=None):
    """Choose timing directly from model values, without timing guardrails.

    fixed_pull is for evaluating research baselines only. Normal inference
    leaves it unset. No pull is forced, even in the final five seconds.
    """
    values,actions,pull_values,wait_values,offset=policy_tables(model,situation,fixed_pull,policy_model=policy_model)
    clocks=planning_times(situation.seconds_left)
    steps=len(clocks)
    idx=situation.deficit+offset
    curve=pd.DataFrame([{'seconds_left':int(clocks[n-1]),'action':'PULL' if actions[n,idx] else 'WAIT',
        'nonloss_probability':values[n,idx,0],'pull_now_probability':pull_values[n,idx],
        'wait_then_optimize_probability':wait_values[n,idx]} for n in range(steps,0,-1)])
    candidates=curve.loc[curve.action.eq('PULL'),'seconds_left']
    pull_seconds=int(candidates.iloc[0]) if len(candidates) else None
    return {'objective':'tied_or_ahead_at_final_horn',
        'nonloss_probability':float(values[steps,idx,0]),
        'pull_now_probability':float(pull_values[steps,idx]),
        'wait_then_optimize_probability':float(wait_values[steps,idx]),
        'seconds_until_pull':situation.seconds_left-pull_seconds if pull_seconds is not None else None,
        'action_now':curve.action.iloc[0],'recommended_pull_seconds':pull_seconds,
        'pull_now_advantage_percentage_points':float(100*(pull_values[steps,idx]-wait_values[steps,idx])),
        'timing_is_conditional_on_no_new_events':True,
        'final_step_seconds':int(clocks[0]),
        'opponent_response_modeled':bool(getattr(model,'opponent_pull_policy',{})),
        'extra_attacker_duration_modeled':bool(getattr(model,'duration',False)),
        'policy':'model_only' if fixed_pull is None else 'fixed_threshold_baseline',
        'curve':curve}


class CautiousScoring:
    """Sensitivity scenario: discount only our positive extra-attacker uplift.

    This is a user-selected assumption, not a fitted correction or confidence
    bound. Five-on-five and the opponent's forecasts are left unchanged.
    """
    def __init__(self,model,fraction):
        if not np.isfinite(fraction) or not 0<=fraction<=1:
            raise ValueError('Caution fraction must be between zero and one')
        self.model,self.fraction=model,float(fraction)
        self.duration=getattr(model,'duration',False)
        self.live=getattr(model,'live',False)
        self.interval_seconds=getattr(model,'interval_seconds',5)
        self.opponent_pull_policy=getattr(model,'opponent_pull_policy',{})
        # Mirrored opponent attacks must NOT inherit our caution adjustment.
        self.opponent_model=getattr(model,'opponent_model',model)

    def base_probabilities(self,frame,seconds):
        return transition_probabilities(self.model,frame,seconds=seconds)

    def predict_horizon(self,frame,seconds=5):
        probabilities=self.base_probabilities(frame,seconds)
        if self.fraction==0:return probabilities
        mask=frame.pulled.eq(1).to_numpy() & frame.deficit.gt(0).to_numpy()
        if not mask.any():return probabilities
        outside=probabilities[mask]
        reference=frame.loc[mask].copy()
        reference['pulled']=0
        reference['extra_attacker_seconds']=0
        inside=self.base_probabilities(reference,seconds)
        def hazards(p):
            total=-np.log(np.clip(p[:,0],1e-15,1.))
            events=p[:,1]+p[:,2]
            share=np.divide(p[:,1],events,out=np.full(len(p),.5),where=events>0)
            return total*share,total*(1-share)
        scoring,conceding=hazards(outside)
        reference_scoring,_=hazards(inside)
        uplift=np.maximum(scoring-reference_scoring,0.)
        adjusted=scoring-self.fraction*uplift
        total=adjusted+conceding
        no_goal=np.exp(-total)
        share=np.divide(adjusted,total,out=np.full(len(total),.5),where=total>0)
        replacement=np.column_stack([no_goal,(1-no_goal)*share,(1-no_goal)*(1-share)])
        result=probabilities.copy()
        changed=np.flatnonzero(mask)[uplift>0]
        result[changed]=replacement[uplift>0]
        return result


def recommend(model,situation,caution_percent=0.):
    """Re-optimize with reduced scoring uplift; never move a clock by hand.

    The reported probability evaluates the selected policy under the original
    learned environment. A separate value describes the cautious scenario.
    """
    if isinstance(caution_percent,bool) or not np.isfinite(caution_percent) or not 0<=caution_percent<=100:
        raise ValueError('caution_percent must be between 0 and 100')
    unadjusted=solve(model,situation)
    if caution_percent==0:return unadjusted
    scenario_model=CautiousScoring(model,caution_percent/100.)
    scenario=solve(scenario_model,situation)
    result=solve(model,situation,policy_model=scenario_model)
    if result['recommended_pull_seconds']!=scenario['recommended_pull_seconds'] or result['action_now']!=scenario['action_now']:
        raise ValueError('Cautious policy evaluation disagrees with its optimized scenario')
    result.update({'policy':'cautious_scoring_assumptions','caution_percent':float(caution_percent),
        'caution_is_learned':False,
        'caution_assumption':'Reduce the positive six-on-five scoring hazard uplift relative to five-on-five; keep conceding hazards and opponent forecasts unchanged.',
        'unadjusted_model_action_now':unadjusted['action_now'],
        'unadjusted_model_pull_seconds':unadjusted['recommended_pull_seconds'],
        'unadjusted_model_nonloss_probability':unadjusted['nonloss_probability'],
        'cautious_scenario_nonloss_probability':scenario['nonloss_probability'],
        'decision_pull_now_probability':scenario['pull_now_probability'],
        'decision_wait_then_optimize_probability':scenario['wait_then_optimize_probability'],
        'decision_pull_now_advantage_percentage_points':scenario['pull_now_advantage_percentage_points'],
        'probability_source':'original_model_evaluation_of_selected_policy',
        'model_estimated_cost_percentage_points':max(0.,100*(unadjusted['nonloss_probability']-result['nonloss_probability']))})
    result['curve']=result['curve'].copy()
    result['curve']['decision_pull_now_probability']=scenario['curve'].pull_now_probability.to_numpy()
    result['curve']['decision_wait_then_optimize_probability']=scenario['curve'].wait_then_optimize_probability.to_numpy()
    result['curve']['cautious_scenario_nonloss_probability']=scenario['curve'].nonloss_probability.to_numpy()
    return result
