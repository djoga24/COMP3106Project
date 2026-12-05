"""Reproducible policy comparisons, uncertainty summaries, and exported plots."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from planner import Situation, solve


def compare_policies(frame, models, output, sample_size=100, seed=3106):
    """One goalie-in state per held-out game; shared states for all policies.

    Probabilities below are all evaluated under the context transition model,
    including the ablated model's chosen policy. This makes the policies
    comparable but is a model-based assessment, not a causal performance test.
    """
    output = Path(output)
    eligible = frame[(frame.season == 2024) & (frame.pulled == 0) & (frame.deficit <= 2)].copy()
    eligible['seconds_left'] = (eligible.seconds_left // 5) * 5
    eligible = eligible[eligible.seconds_left >= 5]
    states = eligible.sample(frac=1, random_state=seed).drop_duplicates(['season', 'game_id'])
    states = states.head(sample_size)
    if states.empty:
        raise ValueError('No eligible test situations')
    rows = []
    for index, state in enumerate(states.itertuples(index=False)):
        situation = Situation(int(state.seconds_left), int(state.deficit), int(state.shot_diff), float(state.xgf_share))
        full = solve(models['context'], situation)
        ablated = solve(models['score_clock'], situation)
        # Evaluate an entire state-dependent ablated policy under full transitions.
        # Its action can change after goals, so evaluating just its initial pull time
        # as a fixed schedule would not be an apples-to-apples policy comparison.
        ablated_value = evaluate_other_policy(models['context'], models['score_clock'], situation)
        rows.append({'season': state.season, 'game_id': state.game_id,
                     'seconds_left': situation.seconds_left, 'deficit': situation.deficit,
                     'shot_diff': situation.shot_diff, 'xgf_share': situation.xgf_share,
                     'optimal_pull': full['recommended_pull_seconds'],
                     'ablated_pull': ablated['recommended_pull_seconds'],
                     'context_policy': full['tie_probability'], 'ablated_policy': ablated_value,
                     'fixed_60': solve(models['context'], situation, 60)['tie_probability'],
                     'fixed_120': solve(models['context'], situation, 120)['tie_probability']})
        if index % 20 == 0:
            print(f'Policy comparisons: {index + 1}/{len(states)}', flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(output / 'policy_comparisons.csv', index=False)
    rng = np.random.default_rng(seed)
    summary = []
    for policy in ['ablated_policy', 'fixed_60', 'fixed_120']:
        gains = (result.context_policy - result[policy]).to_numpy()
        means = rng.choice(gains, size=(2000, len(gains)), replace=True).mean(axis=1)
        summary.append({'comparison': policy, 'games': len(result), 'mean_model_gain': gains.mean(),
                        'bootstrap_low': np.quantile(means, .025), 'bootstrap_high': np.quantile(means, .975)})
    pd.DataFrame(summary).to_csv(output / 'policy_summary.csv', index=False)
    return result


def evaluate_other_policy(environment, policy_model, situation):
    """Exact policy evaluation under a common learned environment."""
    return _policy_evaluation(environment, policy_model, situation)


def _policy_evaluation(environment, policy_model, situation):
    steps = situation.seconds_left // 5
    maximum = situation.deficit + steps
    n, d, status = np.meshgrid(np.arange(1, steps + 1), np.arange(1, maximum + 1), [0, 1], indexing='ij')
    frame = pd.DataFrame({'seconds_left': n.ravel() * 5, 'deficit': d.ravel(),
                          'pulled': status.ravel(), 'shot_diff': situation.shot_diff,
                          'xgf_share': situation.xgf_share})
    ps = [m.predict(frame).reshape(steps, maximum, 2, 3) for m in [policy_model, environment]]
    tables = [np.zeros((steps + 1, maximum + 2, 2)) for _ in range(2)]
    for table in tables:
        table[:, 0] = 1
    for remaining in range(1, steps + 1):
        ds = np.arange(1, min(remaining, maximum) + 1)
        choices = None
        for table, probs in zip(tables, ps):
            expected = []
            for pulled in [0, 1]:
                prev = table[remaining - 1, :, pulled]
                p = probs[remaining - 1, ds - 1, pulled]
                expected.append(p[:, 0] * prev[ds] + p[:, 1] * prev[ds - 1] + p[:, 2] * prev[ds + 1])
            wait, pull = expected
            if choices is None:
                choices = (pull > wait + 1e-12) | (remaining * 5 <= 30)
            table[remaining, ds, 0] = np.where(choices, pull, wait)
            table[remaining, ds, 1] = pull
    return float(tables[1][steps, situation.deficit, 0])


def plots(output, model):
    output = Path(output)
    calibration = pd.read_csv(output / 'calibration.csv')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for status, ax in enumerate(axes):
        for name, group in calibration[(calibration.pulled == status) & (calibration.outcome == 1)].groupby('model'):
            ax.plot(group.predicted, group.observed, 'o-', label=name)
        limit = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([0, limit], [0, limit], '--', color='gray')
        ax.set(xlabel='Predicted five-second scoring probability', ylabel='Observed frequency',
               title='Goalie out' if status else 'Goalie in')
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / 'calibration.png', dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    for share in [.35, .5, .65]:
        result = solve(model, Situation(300, 1, 0, share))
        curve = result['curve']
        ax.plot(curve.seconds_left, curve.pull_now_probability, label=f'xGF {share:.0%} pull now')
        ax.plot(curve.seconds_left, curve.wait_then_optimize_probability, '--', label=f'xGF {share:.0%} wait')
    ax.invert_xaxis()
    ax.set(xlabel='Seconds remaining', ylabel='Model probability of reaching a tie', title='Down one, shot differential zero')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / 'decision_curves.png', dpi=160)
    plt.close(fig)
