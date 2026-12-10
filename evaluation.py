"""Independent model evaluation. Run explicitly with: python evaluation.py.

Reads the saved models and final dataset; writes evaluation_results/.
The Streamlit application does not import or run this module.
"""
from dataclasses import asdict
from itertools import product
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from planner import Situation, solve, recommend, policy_tables
from data import LIVE_COLUMNS, LIVE_SCHEMA

def compare_policies(frame, models, output, sample_size=100, seed=3106):
    """One goalie-in state per held-out game; shared states for all policies.

    Probabilities below are all evaluated under the richest available transition model,
    including policies chosen by the baseline models. This makes the policies
    comparable but is a model-based assessment, not a causal performance test.
    """
    output = Path(output)
    eligible = frame[(frame.season == 2024) & (frame.pulled == 0) & (frame.deficit.between(1,2))].copy()
    # Use real on-grid states; rounding a state forward could cross a goal.
    eligible = eligible[eligible.seconds_left.mod(5).eq(0)]
    eligible = eligible[eligible.seconds_left >= 5]
    states = eligible.sample(frac=1, random_state=seed).drop_duplicates(['season', 'game_id'])
    states = states.head(sample_size)
    if states.empty:
        raise ValueError('No eligible test situations')
    primary = 'live' if 'live' in models else 'context'
    environment = models[primary]
    rows = []
    for index, state in enumerate(states.itertuples(index=False)):
        context_inputs = {col: getattr(state, col) for col in LIVE_COLUMNS if hasattr(state, col)}
        situation = Situation(int(state.seconds_left), int(state.deficit), int(state.shot_diff),
                              float(state.xgf_share), **context_inputs)
        full = solve(environment, situation)
        ablated = solve(models['score_clock'], situation)
        row = {'season': state.season, 'game_id': state.game_id,
               'seconds_left': situation.seconds_left, 'deficit': situation.deficit,
               'shot_diff': situation.shot_diff, 'xgf_share': situation.xgf_share,
               'optimal_action': full['action_now'], 'ablated_action': ablated['action_now'],
               **context_inputs, 'optimal_pull': full['recommended_pull_seconds'],
               'ablated_pull': ablated['recommended_pull_seconds'],
               primary + '_policy': full['nonloss_probability'],
               'never_pull':solve(environment,situation,fixed_pull=0)['nonloss_probability'],
               'ablated_policy': evaluate_other_policy(environment, models['score_clock'], situation),
               'fixed_60': solve(environment, situation, fixed_pull=60)['nonloss_probability'],
               'fixed_120': solve(environment, situation, fixed_pull=120)['nonloss_probability']}
        if primary == 'live':
            row['context_policy'] = evaluate_other_policy(environment, models['context'], situation)
            row['context_pull'] = solve(models['context'], situation)['recommended_pull_seconds']
        rows.append(row)
        if index % 20 == 0:
            print(f'Policy comparisons: {index + 1}/{len(states)}', flush=True)
    result = pd.DataFrame(rows)
    rng = np.random.default_rng(seed)
    summary = []
    alternatives = ['never_pull', 'ablated_policy', 'fixed_60', 'fixed_120']
    if primary == 'live':
        alternatives.insert(0, 'context_policy')
    for policy in alternatives:
        gains = (result[primary + '_policy'] - result[policy]).to_numpy()
        means = rng.choice(gains, size=(2000, len(gains)), replace=True).mean(axis=1)
        summary.append({'comparison': policy, 'games': len(result), 'mean_model_gain': gains.mean(),
                        'bootstrap_low': np.quantile(means, .025), 'bootstrap_high': np.quantile(means, .975)})
    pd.DataFrame(summary).to_csv(output / 'policy_summary.csv', index=False)
    return result


def evaluate_other_policy(environment, policy_model, situation):
    """Evaluate another model's chosen actions in a common learned environment."""
    values,_,_,_,offset=policy_tables(environment,situation,policy_model=policy_model)
    return float(values[-1,situation.deficit+offset,0])


def plots(output, model):
    output = Path(output)
    calibration = pd.read_csv(output / 'calibration.csv')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for status, ax in enumerate(axes):
        for name, group in calibration[(calibration.pulled == status) & (calibration.outcome == 1)].groupby('model'):
            ax.plot(group.predicted, group.observed, 'o-', label=name)
        limit = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([0, limit], [0, limit], '--', color='gray')
        ax.set(xlabel='Predicted one-second scoring probability', ylabel='Observed frequency',
               title='Goalie out' if status else 'Goalie in')
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / 'calibration.png', dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    for share in [.35, .5, .65]:
        result = solve(model, Situation(600, 1, 0, share))
        curve = result['curve']
        ax.plot(curve.seconds_left, curve.pull_now_probability, label=f'xGF {share:.0%} pull now')
        ax.plot(curve.seconds_left, curve.wait_then_optimize_probability, '--', label=f'xGF {share:.0%} wait')
    ax.invert_xaxis()
    ax.set(xlabel='Seconds remaining', ylabel='Probability tied or ahead at final horn', title='Down one, shot differential zero')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / 'decision_curves.png', dpi=160)
    plt.close(fig)


def check_models(frame, models, output):
    """Verify saved fits, chronological separation and independently reported loss."""
    assert not frame.duplicated(['season','game_id','seconds_left']).any()
    assert frame.seconds_left.between(1,600).all() and frame.interval_seconds.eq(1).all()
    assert frame.xgf_share.between(0,1).all()
    assert 'opponent_attempts' not in frame
    assert np.isfinite(frame.opponent_game_gsax).all()
    refit=frame[frame.season<=2023]
    test=frame[frame.season==2024]
    assert not refit.empty and not test.empty
    assert set(map(tuple,refit[['season','game_id']].values)).isdisjoint(
        set(map(tuple,test[['season','game_id']].values)))
    reported=pd.read_csv(Path(output)/'test_metrics.csv').set_index(['model','status'])
    records=[]
    for name,model in models.items():
        assert model.interval_seconds==1 and model.supports_terminal_states
        if model.live:
            assert model.live_goalie_schema==LIVE_SCHEMA
            assert not hasattr(model,'attempts_imputation')
        assert not hasattr(model,'strength')
        matrix=model.feature_matrix(refit)
        assert not {'team_xgf_diff','own_goalie_gsax','opponent_goalie_gsax'} & set(matrix.columns)
        assert not {'opponent_attempts','opponent_game_gsax_per100_shrunk'} & set(matrix.columns)
        np.testing.assert_allclose(model.pipeline[0].mean_,matrix.mean(),rtol=1e-10,atol=1e-10)
        assert model.pipeline[0].n_samples_seen_==len(refit)
        assert model.pipeline[-1].n_iter_.max()<model.pipeline[-1].max_iter
        probabilities=model.predict(test)
        assert np.isfinite(probabilities).all() and (probabilities>=0).all() and (probabilities<=1).all()
        np.testing.assert_allclose(probabilities.sum(axis=1),1)
        loss=float(-np.log(np.maximum(probabilities[np.arange(len(test)),test.outcome.to_numpy(int)],np.finfo(float).eps)).mean())
        assert abs(loss-float(reported.loc[(name,'all'),'log_loss']))<1e-12
        records.append({'model':name,'refit_rows':len(refit),'test_rows':len(test),
                        'recomputed_log_loss':loss,'solver_converged':True})
    return records


def check_live_features(model):
    """Measure the learned GSAx effect without any timing post-processing."""
    records=[]
    for seconds,deficit,xgf,gsax in product([180,300,600],[1,2],[.35,.65],[-3.,0.,3.]):
        state=Situation(seconds,deficit,0,xgf,opponent_game_gsax=gsax)
        result=solve(model,state)
        probabilities=model.predict_horizon(pd.DataFrame([{**asdict(state),'pulled':p} for p in [0,1]]))
        records.append({'seconds':seconds,'deficit':deficit,'xgf':xgf,'gsax':gsax,
                        'p_for_goalie_out':float(probabilities[1,1]),
                        'pull_seconds':result['recommended_pull_seconds']})
    data=pd.DataFrame(records)
    contexts=data.groupby(['seconds','deficit','xgf']).agg(
        probability_range=('p_for_goalie_out',lambda x:x.max()-x.min()),
        time_range=('pull_seconds',lambda x:x.max()-x.min()))
    examples=[]
    for gsax in [-2.,0.,2.]:
        result=solve(model,Situation(300,1,0,.65,opponent_game_gsax=gsax))
        result.pop('curve')
        examples.append({'opponent_game_gsax':gsax,**result})
    return {'scenarios':len(data),'contexts':len(contexts),
            'contexts_with_changed_probabilities':int(contexts.probability_range.gt(1e-8).sum()),
            'contexts_with_changed_pull_time':int(contexts.time_range.gt(0).sum()),
            'policy':'model_only','examples':examples}


class PerturbedRates:
    """Hypothetical six-on-five hazard perturbations; not fitted improvements."""
    def __init__(self,model,scoring,conceding):
        self.model,self.scoring,self.conceding=model,scoring,conceding
        self.duration=getattr(model,'duration',False)
        self.opponent_pull_policy=getattr(model,'opponent_pull_policy',{})
        self.live=getattr(model,'live',False)
        if hasattr(model,'opponent_model'):
            self.opponent_model=PerturbedRates(model.opponent_model,scoring,conceding)

    def predict_horizon(self,frame,seconds=5):
        probabilities=self.model.predict(frame)
        event=probabilities[:,1]+probabilities[:,2]
        hazard=-np.log(np.maximum(probabilities[:,0],1e-15))
        fraction=np.divide(probabilities[:,1],event,out=np.full(len(frame),.5),where=event>0)
        pulled=frame.pulled.to_numpy()==1
        goal_for=hazard*fraction*np.where(pulled,self.scoring,1.)
        goal_against=hazard*(1-fraction)*np.where(pulled,self.conceding,1.)
        total=goal_for+goal_against
        no_goal=np.exp(-total*seconds/self.model.interval_seconds)
        fraction=np.divide(goal_for,total,out=np.full(len(frame),.5),where=total>0)
        return np.column_stack([no_goal,(1-no_goal)*fraction,(1-no_goal)*(1-fraction)])


def sensitivity(model):
    rows=[]
    for seconds,deficit,scoring,conceding in product([180,300,600],[1,2],[.8,1.,1.2],[.8,1.,1.2]):
        result=solve(PerturbedRates(model,scoring,conceding),Situation(seconds,deficit,0,.65))
        rows.append({'seconds':seconds,'deficit':deficit,'scoring_multiplier':scoring,
                     'conceding_multiplier':conceding,'pull_seconds':result['recommended_pull_seconds']})
    return rows


def duration_exposure(frame):
    if 'extra_attacker_seconds' not in frame:
        return []
    out=frame[frame.pulled.eq(1)].copy()
    out['duration_band']=pd.cut(out.extra_attacker_seconds,[-1,29,59,119,np.inf],labels=['0-29','30-59','60-119','120+'])
    records=[]
    for (season,band),group in out.groupby(['season','duration_band'],observed=True):
        records.append({'season':int(season),'duration_band':str(band),'seconds':len(group),
            'games':int(group.game_id.nunique()),'goals_for':int(group.outcome.eq(1).sum()),
            'goals_against':int(group.outcome.eq(2).sum())})
    return records


def duration_comparison(frame,models,output):
    """Compare duration with a pooled model selected on the same validation year.

    Cluster bootstrap samples entire held-out games, not independent seconds.
    These intervals describe predictive log-loss differences, not policy benefit.
    """
    from model import GoalModel,metrics
    metadata=json.loads((Path(output)/'training_metadata.json').read_text())
    candidates=[r for r in metadata['validation_tuning'] if r['model']=='context' and not r['duration']]
    best=min(candidates,key=lambda r:r['validation_balanced_log_loss'])
    if not getattr(models['context'],'duration',False):
        return {'duration_selected':False,'interpretation':'Pooled rates won validation; duration was not forced.'}
    baseline=GoalModel(regularization=best['C']).fit(frame[frame.season<=2023])
    assert baseline.pipeline[-1].n_iter_.max()<baseline.pipeline[-1].max_iter
    test=frame[frame.season.eq(2024)&frame.pulled.eq(1)].copy()
    selected=models['context']
    y=test.outcome.to_numpy(int)
    predictions=[m.predict(test) for m in [selected,baseline]]
    loss=[-np.log(np.maximum(p[np.arange(len(test)),y],np.finfo(float).eps)) for p in predictions]
    test['loss_delta']=loss[0]-loss[1]
    games=test.groupby('game_id').agg(delta=('loss_delta','sum'),seconds=('loss_delta','size'))
    rng=np.random.default_rng(3106)
    samples=rng.integers(0,len(games),size=(2000,len(games)))
    differences=games.delta.to_numpy()[samples].sum(axis=1)/games.seconds.to_numpy()[samples].sum(axis=1)
    return {'duration_selected':True,'baseline_C_selected_on_2023':best['C'],
        'heldout_season':2024,'goalie_out_games':len(games),
        'duration_metrics':metrics(selected,test),'pooled_metrics':metrics(baseline,test),
        'log_loss_duration_minus_pooled':float(test.loss_delta.mean()),
        'game_bootstrap_95_percent_interval':np.quantile(differences,[.025,.975]).tolist(),
        'interpretation':'Negative log-loss difference favors duration. The cluster interval is predictive, not a confidence interval for real-world pull timing or causal benefit.'}


def caution_sensitivity(model):
    """Document timing/value changes from chosen assumptions, not causal gains."""
    rows=[]
    for xgf,gsax in [(.35,0.),(.65,1.2)]:
        for caution in [0,25,50,75]:
            state=Situation(300,1,0,xgf,opponent_game_gsax=gsax)
            result=recommend(model,state,caution_percent=caution)
            rows.append({'xgf':xgf,'opponent_game_gsax':gsax,'caution_percent':caution,
                'pull_seconds':result['recommended_pull_seconds'],'action_now':result['action_now'],
                'original_model_policy_value':result['nonloss_probability'],
                'scenario_value':result.get('cautious_scenario_nonloss_probability',result['nonloss_probability'])})
    return {'interpretation':'User-selected reductions of positive six-on-five scoring uplift. These are sensitivity scenarios, not fitted corrections or confidence intervals.',
            'examples':rows}


def evaluate(frame,models,output='results',sample_size=100,data_path='data/intervals.csv.gz'):
    """Run evaluation and write reusable result files."""
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    checks=check_models(frame,models,output)
    comparisons=compare_policies(frame,models,output,sample_size)
    primary='live' if 'live' in models else 'context'
    plots(output,models[primary])
    exposure=[]
    for (season,pulled),group in frame.groupby(['season','pulled']):
        seconds=int(group.interval_seconds.sum())
        exposure.append({'season':int(season),'pulled':int(pulled),'seconds':seconds,
            'goals_for_per60':float(3600*group.outcome.eq(1).sum()/seconds),
            'goals_against_per60':float(3600*group.outcome.eq(2).sum()/seconds)})
    summary={'checks':'passed','dataset_rows':len(frame),'primary_model':primary,
             'sampled_games':len(comparisons),'sampling_seed':3106,
             'actions_now':comparisons.optimal_action.value_counts().to_dict(),
             'model_checks':checks,'exposure_rates':exposure,
             'frequency_baselines':frequency_baselines(frame,output),
             'live_features':check_live_features(models['live']) if 'live' in models else None,
             'rate_sensitivity':sensitivity(models['context']),
             'duration_exposure':duration_exposure(frame),
             'duration_comparison':duration_comparison(frame,models,output),
             'opponent_pull_policy':getattr(models[primary],'opponent_pull_policy',{}),
             'data_sha256':hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
             'decision_policy':'model_only',
             'optional_caution':caution_sensitivity(models[primary]),
             'interpretation':'All policy values use a common learned environment. Model timing has no historical-coverage constraint, pull-by deadline or possession-delay rule. Fixed thresholds are research baselines only. These comparisons do not establish causal real-world benefit.'}
    (output/'evaluation.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(f"Evaluation passed: {len(comparisons)} sampled games; {summary['actions_now']}",flush=True)
    return summary

def write_prediction_reports(frame, models, output):
    """Recalculate held-out metrics and calibration without changing any fit."""
    from model import metrics
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    test = frame.loc[frame.season.eq(2024)]
    if test.empty:
        raise ValueError('Evaluation requires the held-out 2024-25 season')
    scores, calibration = [], []
    for name, model in models.items():
        for status, subset in [('all', test), ('goalie_in', test[test.pulled.eq(0)]),
                               ('goalie_out', test[test.pulled.eq(1)])]:
            if not subset.empty:
                scores.append({'model': name, 'status': status, **metrics(model, subset)})
        probabilities = model.predict(test)
        for status in [0, 1]:
            mask = test.pulled.to_numpy() == status
            for outcome in [1, 2]:
                bins = pd.DataFrame({'p': probabilities[mask, outcome],
                                     'y': (test.outcome.to_numpy()[mask] == outcome).astype(int)})
                bins['bin'] = pd.qcut(bins.p, 5, duplicates='drop')
                for _, group in bins.groupby('bin', observed=True):
                    calibration.append({'model': name, 'pulled': status, 'outcome': outcome,
                                        'n': len(group), 'predicted': group.p.mean(),
                                        'observed': group.y.mean()})
    pd.DataFrame(scores).to_csv(output / 'test_metrics.csv', index=False)
    pd.DataFrame(calibration).to_csv(output / 'calibration.csv', index=False)


def frequency_baselines(frame, output):
    """Fit class frequencies on refit seasons only, then score the test season."""
    refit = frame.loc[frame.season.le(2023)]
    test = frame.loc[frame.season.eq(2024)]
    y = test.outcome.to_numpy(int)
    rows = []
    for by_status in [False, True]:
        predictions = np.empty((len(test), 3))
        for status in ([0, 1] if by_status else [None]):
            training = refit if status is None else refit.loc[refit.pulled.eq(status)]
            probabilities = training.outcome.value_counts(normalize=True).reindex([0, 1, 2], fill_value=0).to_numpy()
            if np.any(probabilities <= 0):
                raise ValueError('Frequency baselines require all three outcomes in each fitting group')
            mask = np.ones(len(test), dtype=bool) if status is None else test.pulled.to_numpy() == status
            predictions[mask] = probabilities
        rows.append({'baseline': 'goalie_status_frequencies' if by_status else 'global_frequencies',
                     'n': len(test),
                     'log_loss': float(-np.log(predictions[np.arange(len(test)), y]).mean()),
                     'multiclass_brier': float(np.mean(np.sum((predictions - np.eye(3)[y]) ** 2, axis=1)))})
    pd.DataFrame(rows).to_csv(Path(output) / 'frequency_baselines.csv', index=False)
    return rows


def run_evaluation(project_root=None, sample_size=100):
    """Evaluate supplied assets; write only evaluation_results/, never model_context/.

    The duration experiment fits a separate pooled baseline in memory. It does
    not retrain or overwrite the saved models used by the GUI.
    """
    import joblib
    from model import saved_model_names
    root = Path(project_root).resolve() if project_root is not None else Path(__file__).resolve().parent
    data_path = root / 'data' / 'intervals.csv.gz'
    model_dir = root / 'model_context'
    output = root / 'evaluation_results'
    if isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size < 1:
        raise ValueError('sample_size must be a positive integer')
    if output.resolve() == model_dir.resolve() or model_dir.resolve() in output.resolve().parents:
        raise ValueError('Evaluation output must be separate from trained model storage')
    print('Loading the processed dataset and existing models...', flush=True)
    frame = pd.read_csv(data_path)
    required = {'season', 'game_id', 'seconds_left', 'deficit', 'pulled', 'shot_diff',
                'xgf_share', 'outcome', 'interval_seconds', 'opponent_game_gsax',
                'extra_attacker_seconds'}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f'This CSV is not the final prepared dataset. Missing columns: {sorted(missing)}')
    metadata = json.loads((model_dir / 'training_metadata.json').read_text())
    models = {name: joblib.load(model_dir / f'{name}.joblib')
              for name in saved_model_names(model_dir)}
    if not {'context', 'live', 'score_clock'}.issubset(models):
        raise ValueError('The complete evaluation requires context, live and score_clock models')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'training_metadata.json').write_text(json.dumps(metadata, indent=2))
    print('Recalculating one-second metrics and calibration...', flush=True)
    write_prediction_reports(frame, models, output)
    result = evaluate(frame, models, output=output, sample_size=sample_size, data_path=data_path)
    print(f'Results saved to {output}', flush=True)
    return result


if __name__ == '__main__':
    run_evaluation()
