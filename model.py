"""Chronological supervised learning and probability diagnostics."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from data import LIVE_COLUMNS, LIVE_SCHEMA


def features(frame, context=True, live=False, duration=False):
    """Five-on-five clock plus optional elapsed extra-attacker duration.

    Six-on-five calendar time remains pooled within each duration band to
    avoid extrapolating sparse early-pull clock trends. Duration is observed
    time out of the net, not a causal fatigue estimate or a manual penalty.
    """
    cols = ['seconds_left', 'deficit']
    if context:
        cols += ['shot_diff', 'xgf_share']
    result = frame[cols].astype(float).copy()
    pulled = frame.pulled.astype(float)
    # Bin 5v5 clock features; identical feature/outcome rows are aggregated
    # with occurrence weights during fitting, preserving every exposure second.
    result['seconds_left'] = (result.seconds_left // 15) * 15 * (1 - pulled)
    result['pulled'] = pulled
    if duration:
        age = frame.get('extra_attacker_seconds', pd.Series(0., index=frame.index))
        if not np.isfinite(age).all() or (age < 0).any():
            raise ValueError('Extra-attacker elapsed time must be finite and nonnegative')
        for low, high in [(30,60),(60,120),(120,np.inf)]:
            result[f'out_age_{low}'] = ((age >= low) & (age < high)).astype(float) * pulled
    for column in cols:
        if column != 'seconds_left':
            result[column + '_pulled'] = result[column] * pulled
    if live:
        gsax = frame.opponent_game_gsax.astype(float)
        # Current-game goalie context uses the raw GSAx total only. No attempt
        # count, count imputation, residual rate or count-based shrinkage enters.
        result['opponent_game_gsax'] = gsax
        result['opponent_game_gsax_pulled'] = gsax * pulled
    result['time_deficit'] = result.seconds_left * result.deficit
    return result


def training_examples(frame,context=True,live=False,duration=False):
    matrix=features(frame,context,live,duration)
    columns=list(matrix.columns)
    matrix['outcome']=frame.outcome.to_numpy()
    grouped=matrix.groupby(columns+['outcome'],sort=False,dropna=False).size().reset_index(name='count')
    return grouped[columns],grouped.outcome,grouped['count']


class GoalModel:
    def __init__(self, context=True, regularization=1.0, live=False, duration=False):
        self.duration = duration
        self.context = context
        self.live = live
        self.regularization = regularization
        self.pipeline = make_pipeline(StandardScaler(), LogisticRegression(
            C=regularization, solver='lbfgs', max_iter=1500, tol=1e-7))

    def fit(self, frame, prepared=None):
        if set(frame.outcome.unique()) != {0, 1, 2}:
            raise ValueError('Training requires all three outcomes')
        self.pull_clock_assumption = 'duration_bands' if self.duration else 'pooled_six_on_five'
        self.planner_schema = 3
        if self.duration and 'extra_attacker_seconds' not in frame:
            raise ValueError('Duration model requires observed extra-attacker stint ages')
        self.live_goalie_schema = LIVE_SCHEMA if self.live else 0
        if self.live:
            if frame[list(LIVE_COLUMNS)].isna().any().any():
                raise ValueError('Live-goalie training requires observed current-game GSAx')
            self.gsax_training_range = [float(frame.opponent_game_gsax.min()), float(frame.opponent_game_gsax.max())]
        self.supports_terminal_states = bool(frame.deficit.eq(0).any() and frame.deficit.lt(0).any())
        self.interval_seconds = int(frame['interval_seconds'].iloc[0]) if 'interval_seconds' in frame else 5
        if 'interval_seconds' in frame and not frame.interval_seconds.eq(self.interval_seconds).all():
            raise ValueError('Training examples must have a common exposure duration')
        # Natural class frequencies are essential for probability estimation.
        matrix, labels, weights = prepared if prepared is not None else training_examples(frame,self.context,self.live,self.duration)
        self.pipeline.fit(matrix, labels, standardscaler__sample_weight=weights,
                          logisticregression__sample_weight=weights)
        return self

    def feature_matrix(self, frame):
        if getattr(self,'planner_schema',0)!=3:
            raise ValueError('Old model detected. Retrain with the strength-free project or use the included models.')
        if getattr(self, 'live', False) and getattr(self, 'live_goalie_schema', 0) != LIVE_SCHEMA:
            raise ValueError('Incompatible live-goalie model. Use the retrained GSAx-only model from the updated project.')
        return features(frame, self.context, getattr(self, 'live', False), getattr(self, 'duration', False))

    def predict(self, frame):
        probabilities = self.pipeline.predict_proba(self.feature_matrix(frame))
        classes = self.pipeline[-1].classes_.astype(int)
        return probabilities[:, np.argsort(classes)]


    def predict_horizon(self, frame, seconds=5):
        """Competing-risk conversion from learned exposure to planner steps.

        Constant hazards within the short forecast step. This is the
        first-event distribution; the planner still assumes at most one goal
        per planning interval (up to five seconds).
        """
        p = self.predict(frame)
        base = getattr(self, 'interval_seconds', 5)
        if seconds == base:
            return p
        no_goal = p[:, 0] ** (seconds / base)
        event = p[:, 1] + p[:, 2]
        share = np.divide(p[:, 1], event, out=np.full(len(p), .5), where=event > 0)
        return np.column_stack([no_goal, (1-no_goal)*share, (1-no_goal)*(1-share)])


def metrics(model, frame):
    p = model.predict(frame)
    y = frame.outcome.to_numpy(dtype=int)
    onehot = np.eye(3)[y]
    return {'n': len(frame), 'goals_for': int((y == 1).sum()),
            'goals_against': int((y == 2).sum()),
            'log_loss': float(log_loss(y, p, labels=[0, 1, 2])),
            'multiclass_brier': float(np.mean(np.sum((p - onehot) ** 2, axis=1))),
            'predicted_for': float(p[:, 1].mean()), 'observed_for': float((y == 1).mean()),
            'predicted_against': float(p[:, 2].mean()), 'observed_against': float((y == 2).mean())}


def saved_model_names(output):
    metadata = Path(output) / 'training_metadata.json'
    fallback = ['context', 'score_clock']
    return json.loads(metadata.read_text()).get('models', fallback) if metadata.exists() else fallback


def model_specs(frame):
    specs = [('context', True, False), ('score_clock', False, False)]
    if set(LIVE_COLUMNS).issubset(frame.columns):
        specs.insert(0, ('live', True, True))
    return specs


def opponent_pull_policy(frame):
    """Median first strategic pull per game/team, from refit seasons only.

    Infer the first instant from stint age, even if the stint began before
    the observation window. Already-filtered delayed penalties do not count.
    This is an explicit approximate opponent policy, not our timing target.
    """
    if 'extra_attacker_seconds' not in frame:
        return {}
    out = frame[frame.pulled.eq(1) & frame.deficit.gt(0)].copy()
    out['start_countdown'] = out.seconds_left + out.extra_attacker_seconds
    first = out.sort_values('seconds_left',ascending=False).drop_duplicates(['season','game_id','team'])
    result = {}
    for deficit, group in first.groupby('deficit'):
        count = len(group)
        if count >= 20:
            seconds = int(np.clip(5 * round(float(group.start_countdown.median()) / 5),5,600))
            result[str(int(deficit))] = {'seconds':seconds, 'games':count}
    return result


def train(frame, output):
    """Select C on 2023; refit through 2023; report out-of-time 2024 metrics."""
    if 'extra_attacker_seconds' not in frame:
        raise ValueError('This CSV predates elapsed extra-attacker state. Run prepare again or use the included refined CSV.')
    if not np.isfinite(frame.extra_attacker_seconds).all() or frame.extra_attacker_seconds.lt(0).any():
        raise ValueError('Observed extra-attacker elapsed times must be finite and nonnegative')
    if not set(LIVE_COLUMNS).issubset(frame.columns):
        raise ValueError('This dataset predates live GSAx. Call the updated prepare() function or use the included processed CSV.')
    if (not frame.deficit.eq(0).any() or not frame.deficit.lt(0).any()
            or 'interval_seconds' not in frame or not frame.interval_seconds.eq(1).all()):
        raise ValueError('Training requires one-second clock data including ties and leads. Call the updated prepare() function first.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    train_data = frame[frame.season <= 2022]
    validation = frame[frame.season == 2023]
    test = frame[frame.season == 2024]
    if any(part.empty for part in [train_data, validation, test]):
        raise ValueError('Need train <=2022, validation 2023 and test 2024 seasons')
    scores, calibration = [], []
    models = {}
    tuning = []
    # Choose duration complexity on 2023 only, using equal influence for the
    # two manpower regimes. Training itself retains natural class frequencies.
    duration_choices = [False, True] if 'extra_attacker_seconds' in frame else [False]
    duration_candidates = []
    for duration in duration_choices:
        prepared = training_examples(train_data, duration=duration)
        for c in [0.01, 0.1, 1.0, 10.0]:
            print(f"Validating context, duration={duration}, C={c}", flush=True)
            candidate = GoalModel(regularization=c, duration=duration).fit(train_data, prepared)
            losses = [metrics(candidate, validation[validation.pulled == status])['log_loss'] for status in [0,1]]
            score = float(np.mean(losses))
            record = {'model':'context', 'duration':duration, 'C':c,
                      'validation_goalie_in_log_loss':losses[0],
                      'validation_goalie_out_log_loss':losses[1],
                      'validation_balanced_log_loss':score}
            tuning.append(record)
            duration_candidates.append((score, duration, c))
    _, selected_duration, context_c = min(duration_candidates)
    refit = frame[frame.season <= 2023]
    opponent_policy = opponent_pull_policy(refit)
    for name, context, live in model_specs(frame):
        if name == 'context':
            best_c = context_c
        else:
            candidates = []
            prepared = training_examples(train_data,context,live,selected_duration)
            for c in [0.01, 0.1, 1.0, 10.0]:
                print(f"Fitting {name}, C={c}, duration={selected_duration}", flush=True)
                candidate = GoalModel(context,c,live,selected_duration).fit(train_data,prepared)
                losses = [metrics(candidate,validation[validation.pulled == status])['log_loss'] for status in [0,1]]
                score = float(np.mean(losses))
                candidates.append((score,c))
                tuning.append({'model':name, 'duration':selected_duration, 'C':c,
                               'validation_goalie_in_log_loss':losses[0],
                               'validation_goalie_out_log_loss':losses[1],
                               'validation_balanced_log_loss':score})
            best_c = min(candidates)[1]
        print(f"Refitting {name} through 2023, C={best_c}",flush=True)
        model = GoalModel(context,best_c,live,selected_duration).fit(refit)
        model.opponent_pull_policy = opponent_policy
        model.decision_policy = 'model_only'
        models[name] = model
        for status, subset in [('all', test), ('goalie_in', test[test.pulled == 0]),
                               ('goalie_out', test[test.pulled == 1])]:
            if not subset.empty:
                scores.append({'model': name, 'status': status, **metrics(model, subset)})
        p = model.predict(test)
        # Quantile groups are descriptive; boundaries are not fitted parameters.
        for status in [0, 1]:
            mask = test.pulled.to_numpy() == status
            for k in [1, 2]:
                data = pd.DataFrame({'p': p[mask, k], 'y': (test.outcome.to_numpy()[mask] == k).astype(int)})
                data['bin'] = pd.qcut(data.p, 5, duplicates='drop')
                for _, group in data.groupby('bin', observed=True):
                    calibration.append({'model': name, 'pulled': status, 'outcome': k,
                                        'n': len(group), 'predicted': group.p.mean(), 'observed': group.y.mean()})
    # The mirrored opponent attack cannot use an unobserved live GSAx for our
    # goalie. Use the fitted game-context model for that forecast.
    if 'live' in models:
        models['live'].opponent_model = models['context']
    for name, model in models.items():
        joblib.dump(model, output / f'{name}.joblib')
    pd.DataFrame(scores).to_csv(output / 'test_metrics.csv', index=False)
    pd.DataFrame(calibration).to_csv(output / 'calibration.csv', index=False)
    versions = {key: __import__(key).__version__ for key in ['numpy', 'pandas', 'sklearn']}
    (output / 'training_metadata.json').write_text(json.dumps({'versions': versions,
        'validation_tuning': tuning, 'training_seasons': [2018, 2022], 'tuning_season': 2023, 'refit_through': 2023,
        'test_season': 2024, 'optimizer_tolerance': 1e-7, 'exposure_source': 'official_NHL_shifts', 'score_states': 'trailing_tied_leading', 'feature_clock_bin_seconds': 15, 'pull_clock_assumption': 'duration_bands' if selected_duration else 'pooled_six_on_five', 'planner_schema': 3, 'duration_selected_on': 2023, 'selection_metric': 'mean goalie-in/out validation log loss', 'opponent_pull_policy': opponent_policy, 'decision_policy': 'model_only', 'live_goalie_schema': LIVE_SCHEMA, 'live_goalie_features': list(LIVE_COLUMNS),
        'interval_seconds': int(frame.interval_seconds.iloc[0]) if 'interval_seconds' in frame else 5, 'models': list(models), 'classes': ['no_goal', 'goal_for', 'goal_against']}, indent=2))
    return models
