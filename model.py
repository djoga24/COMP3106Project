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
from strength import STRENGTH_COLUMNS, LIVE_COLUMNS, LIVE_SCHEMA


def features(frame, context=True, strength=False, live=False):
    """Clock varies 5v5 rates; 6v5 rates pool clock exposure.

    Early strategic pulls are sparse. Giving six-on-five its own linear clock
    slope extrapolated a very low empty-net risk into that sparse region.
    Stationary six-on-five rates are an explicit simplifying assumption,
    while score, shot context and historical strengths can still change them.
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
    for column in cols:
        if column != 'seconds_left':
            result[column + '_pulled'] = result[column] * pulled
    if strength:
        team, own_goalie, opponent_goalie = STRENGTH_COLUMNS
        for column in (team, opponent_goalie):
            result[column] = frame[column].astype(float)
            result[column + '_pulled'] = result[column] * pulled
        result[own_goalie] = frame[own_goalie].astype(float) * (1 - pulled)
    if live:
        gsax = frame.opponent_game_gsax.astype(float)
        # Current-game goalie context uses the raw GSAx total only. No attempt
        # count, count imputation, residual rate or count-based shrinkage enters.
        result['opponent_game_gsax'] = gsax
        result['opponent_game_gsax_pulled'] = gsax * pulled
    result['time_deficit'] = result.seconds_left * result.deficit
    return result


def training_examples(frame,context=True,strength=False,live=False):
    matrix=features(frame,context,strength,live)
    columns=list(matrix.columns)
    matrix['outcome']=frame.outcome.to_numpy()
    grouped=matrix.groupby(columns+['outcome'],sort=False,dropna=False).size().reset_index(name='count')
    return grouped[columns],grouped.outcome,grouped['count']


class GoalModel:
    def __init__(self, context=True, regularization=1.0, strength=False, live=False):
        self.context = context
        self.strength = strength
        self.live = live
        self.regularization = regularization
        self.pipeline = make_pipeline(StandardScaler(), LogisticRegression(
            C=regularization, solver='lbfgs', max_iter=1500, tol=1e-7))

    def fit(self, frame, prepared=None):
        if set(frame.outcome.unique()) != {0, 1, 2}:
            raise ValueError('Training requires all three outcomes')
        self.pull_clock_assumption = 'pooled_six_on_five'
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
        matrix, labels, weights = prepared if prepared is not None else training_examples(frame,self.context,self.strength,self.live)
        self.pipeline.fit(matrix, labels, standardscaler__sample_weight=weights,
                          logisticregression__sample_weight=weights)
        return self

    def feature_matrix(self, frame):
        if getattr(self, 'live', False) and getattr(self, 'live_goalie_schema', 0) != LIVE_SCHEMA:
            raise ValueError('Incompatible live-goalie model. Use the retrained GSAx-only model from the updated project.')
        return features(frame, self.context, getattr(self, 'strength', False),
                        getattr(self, 'live', False))

    def predict(self, frame):
        probabilities = self.pipeline.predict_proba(self.feature_matrix(frame))
        classes = self.pipeline[-1].classes_.astype(int)
        return probabilities[:, np.argsort(classes)]


    def predict_horizon(self, frame, seconds=5):
        """Competing-risk conversion from learned exposure to planner steps.

        Constant hazards within the short forecast step. This is the
        first-event distribution; the planner still assumes at most one goal
        per five-second step.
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
    if set(STRENGTH_COLUMNS).issubset(frame.columns):
        specs.insert(0, ('strength', True, True))
        if set(LIVE_COLUMNS).issubset(frame.columns):
            specs.insert(0, ('live', True, True))
    return specs


def train(frame, output):
    """Select C on 2023; refit through 2023; report out-of-time 2024 metrics."""
    if not set(LIVE_COLUMNS).issubset(frame.columns):
        raise ValueError('This dataset predates live GSAx. Run the updated prepare command or use the included processed CSV.')
    if (not frame.deficit.eq(0).any() or not frame.deficit.lt(0).any()
            or 'interval_seconds' not in frame or not frame.interval_seconds.eq(1).all()):
        raise ValueError('Training requires one-second clock data including ties and leads. Run the updated prepare command first.')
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
    for name, context, strength in model_specs(frame):
        candidates = []
        live = name == 'live'
        prepared = training_examples(train_data,context,strength,live)
        for c in [0.01, 0.1, 1.0, 10.0]:
            print(f"Fitting {name}, C={c}, on {len(train_data):,} clock intervals", flush=True)
            model = GoalModel(context, c, strength, live=live).fit(train_data,prepared=prepared)
            loss = metrics(model, validation)['log_loss']
            candidates.append((loss, c))
            tuning.append({'model': name, 'C': c, 'validation_log_loss': loss})
        best_c = min(candidates)[1]
        model = GoalModel(context, best_c, strength, live=live).fit(frame[frame.season <= 2023])
        joblib.dump(model, output / f'{name}.joblib')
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
    pd.DataFrame(scores).to_csv(output / 'test_metrics.csv', index=False)
    pd.DataFrame(calibration).to_csv(output / 'calibration.csv', index=False)
    versions = {key: __import__(key).__version__ for key in ['numpy', 'pandas', 'sklearn']}
    (output / 'training_metadata.json').write_text(json.dumps({'versions': versions,
        'validation_tuning': tuning, 'training_seasons': [2018, 2022], 'tuning_season': 2023, 'refit_through': 2023,
        'test_season': 2024, 'optimizer_tolerance': 1e-7, 'exposure_source': 'official_NHL_shifts', 'score_states': 'trailing_tied_leading', 'feature_clock_bin_seconds': 15, 'pull_clock_assumption': 'pooled_six_on_five', 'live_goalie_schema': LIVE_SCHEMA, 'live_goalie_features': list(LIVE_COLUMNS),
        'possession_is_learned': False, 'interval_seconds': int(frame.interval_seconds.iloc[0]) if 'interval_seconds' in frame else 5, 'models': list(models), 'classes': ['no_goal', 'goal_for', 'goal_against']}, indent=2))
    return models
