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


def features(frame, context=True):
    """Interactions allow goalie removal to change each feature's effect."""
    cols = ['seconds_left', 'deficit']
    if context:
        cols += ['shot_diff', 'xgf_share']
    result = frame[cols].astype(float).copy()
    pulled = frame.pulled.astype(float)
    result['pulled'] = pulled
    for column in cols:
        result[column + '_pulled'] = result[column] * pulled
    result['time_deficit'] = result.seconds_left * result.deficit
    return result


class GoalModel:
    def __init__(self, context=True, regularization=1.0):
        self.context = context
        self.regularization = regularization
        self.pipeline = make_pipeline(StandardScaler(), LogisticRegression(
            C=regularization, solver='lbfgs', max_iter=1500))

    def fit(self, frame):
        if set(frame.outcome.unique()) != {0, 1, 2}:
            raise ValueError('Training requires all three outcomes')
        # Natural class frequencies are essential for probability estimation.
        self.pipeline.fit(features(frame, self.context), frame.outcome)
        return self

    def predict(self, frame):
        probabilities = self.pipeline.predict_proba(features(frame, self.context))
        classes = self.pipeline[-1].classes_.astype(int)
        return probabilities[:, np.argsort(classes)]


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


def train(frame, output):
    """Select C on 2023; refit through 2023; evaluate untouched 2024 once."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    train_data = frame[frame.season <= 2022]
    validation = frame[frame.season == 2023]
    test = frame[frame.season == 2024]
    if any(part.empty for part in [train_data, validation, test]):
        raise ValueError('Need train <=2022, validation 2023 and test 2024 seasons')
    scores, calibration, predictions, coefficients = [], [], [], []
    models = {}
    tuning = []
    for name, context in [('context', True), ('score_clock', False)]:
        candidates = []
        for c in [0.01, 0.1, 1.0, 10.0]:
            model = GoalModel(context, c).fit(train_data)
            loss = metrics(model, validation)['log_loss']
            candidates.append((loss, c))
            tuning.append({'model': name, 'C': c, 'validation_log_loss': loss})
        best_c = min(candidates)[1]
        model = GoalModel(context, best_c).fit(frame[frame.season <= 2023])
        joblib.dump(model, output / f'{name}.joblib')
        models[name] = model
        for outcome, weights, intercept in zip(model.pipeline[-1].classes_,
                                                model.pipeline[-1].coef_, model.pipeline[-1].intercept_):
            for feature, weight in zip(features(test, context).columns, weights):
                coefficients.append({'model': name, 'outcome': int(outcome), 'feature': feature,
                                     'standardized_coefficient': float(weight), 'intercept': float(intercept)})
        for status, subset in [('all', test), ('goalie_in', test[test.pulled == 0]),
                               ('goalie_out', test[test.pulled == 1])]:
            if not subset.empty:
                scores.append({'model': name, 'status': status, **metrics(model, subset)})
        p = model.predict(test)
        pred = test[['season', 'game_id', 'seconds_left', 'pulled', 'outcome']].copy()
        pred['model'] = name
        for k, label in enumerate(['none', 'for', 'against']):
            pred['p_' + label] = p[:, k]
        predictions.append(pred)
        # Quantile groups are descriptive; boundaries are not fitted parameters.
        for status in [0, 1]:
            mask = test.pulled.to_numpy() == status
            for k in [1, 2]:
                data = pd.DataFrame({'p': p[mask, k], 'y': (test.outcome.to_numpy()[mask] == k).astype(int)})
                data['bin'] = pd.qcut(data.p, 5, duplicates='drop')
                for _, group in data.groupby('bin', observed=True):
                    calibration.append({'model': name, 'pulled': status, 'outcome': k,
                                        'n': len(group), 'predicted': group.p.mean(), 'observed': group.y.mean()})
    pd.DataFrame(coefficients).to_csv(output / 'coefficients.csv', index=False)
    pd.DataFrame(scores).to_csv(output / 'test_metrics.csv', index=False)
    pd.DataFrame(tuning).to_csv(output / 'validation_tuning.csv', index=False)
    pd.DataFrame(calibration).to_csv(output / 'calibration.csv', index=False)
    pd.concat(predictions).to_csv(output / 'test_predictions.csv.gz', index=False)
    summary = frame.groupby(['season', 'pulled', 'outcome']).size().rename('intervals')
    summary.to_csv(output / 'sample_counts.csv')
    versions = {key: __import__(key).__version__ for key in ['numpy', 'pandas', 'sklearn']}
    (output / 'training_metadata.json').write_text(json.dumps({'versions': versions,
        'training_seasons': [2018, 2022], 'tuning_season': 2023, 'refit_through': 2023,
        'test_season': 2024, 'classes': ['no_goal', 'goal_for', 'goal_against']}, indent=2))
    return models
