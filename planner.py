"""Finite-horizon optimal stopping with learned transition probabilities."""
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Situation:
    seconds_left: int = 180
    deficit: int = 1
    shot_diff: int = 0
    xgf_share: float = 0.5

    def validate(self):
        if not isinstance(self.seconds_left, int) or not 5 <= self.seconds_left <= 300 or self.seconds_left % 5:
            raise ValueError('seconds_left must be a multiple of five from 5 to 300')
        if not isinstance(self.deficit, int) or not 1 <= self.deficit <= 5:
            raise ValueError('deficit must be an integer from one to five')
        if not np.isfinite(self.xgf_share) or not 0 <= self.xgf_share <= 1:
            raise ValueError('xgf_share must be a fraction between zero and one')
        if not np.isfinite(self.shot_diff):
            raise ValueError('shot_diff must be finite')


def solve(model, situation, fixed_pull=None):
    """Goalie stays out after pulling. Tie is an absorbing success state.

    Backward induction enumerates every reachable deficit (one goal at most per
    step), so no arbitrary maximum-deficit truncation is needed. Beyond the
    remaining number of steps, a tie is impossible. Context is held fixed.
    fixed_pull=None optimizes; otherwise pull once seconds_left <= threshold.
    """
    situation.validate()
    if fixed_pull is not None and (not np.isfinite(fixed_pull) or fixed_pull < 0):
        raise ValueError('fixed_pull must be nonnegative')
    steps = situation.seconds_left // 5
    max_deficit = situation.deficit + steps
    n, d, pulled = np.meshgrid(np.arange(1, steps + 1),
                              np.arange(1, max_deficit + 1), [0, 1], indexing='ij')
    frame = pd.DataFrame({'seconds_left': n.ravel() * 5, 'deficit': d.ravel(),
                          'pulled': pulled.ravel(), 'shot_diff': situation.shot_diff,
                          'xgf_share': situation.xgf_share})
    probabilities = model.predict(frame).reshape(steps, max_deficit, 2, 3)
    if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or (probabilities > 1).any()
            or not np.allclose(probabilities.sum(axis=-1), 1)):
        raise ValueError('Invalid transition probabilities')
    values = np.zeros((steps + 1, max_deficit + 2, 2))
    values[:, 0, :] = 1.0
    action = np.zeros((steps + 1, max_deficit + 1), dtype=bool)
    pull_value = np.zeros_like(action, dtype=float)
    wait_value = np.zeros_like(action, dtype=float)
    for remaining in range(1, steps + 1):
        # Deficits > remaining cannot be erased under the one-goal-per-step model.
        deficits = np.arange(1, min(remaining, max_deficit) + 1)
        probs = probabilities[remaining - 1, deficits - 1]
        outcomes = []
        for status in [0, 1]:
            continuation = values[remaining - 1, :, status]
            outcomes.append(probs[:, status, 0] * continuation[deficits]
                            + probs[:, status, 1] * continuation[deficits - 1]
                            + probs[:, status, 2] * continuation[deficits + 1])
        wait, pull = outcomes
        # Waiting retains the option to pull on subsequent steps.
        forced = remaining * 5 <= 30
        if forced:
            action[remaining, :] = True
        choose_pull = (pull > wait + 1e-12) | forced
        if fixed_pull is not None:
            choose_pull = np.full(len(deficits), remaining * 5 <= max(30, fixed_pull))
        action[remaining, deficits] = choose_pull
        pull_value[remaining, deficits] = pull
        wait_value[remaining, deficits] = wait
        values[remaining, deficits, 0] = np.where(choose_pull, pull, wait)
        values[remaining, deficits, 1] = pull
    rows = []
    for remaining in range(steps, 0, -1):
        deficit = situation.deficit
        rows.append({'seconds_left': remaining * 5,
                     'action': 'PULL' if action[remaining, deficit] else 'WAIT',
                     'tie_probability': values[remaining, deficit, 0],
                     'pull_now_probability': pull_value[remaining, deficit],
                     'waiting_allowed': remaining * 5 > 30,
                     'wait_then_optimize_probability': (wait_value[remaining, deficit]
                                                        if remaining * 5 > 30 else np.nan)})
    curve = pd.DataFrame(rows)
    recommended = curve.loc[curve.action == 'PULL', 'seconds_left']
    return {'tie_probability': float(values[steps, situation.deficit, 0]),
            'action_now': curve.action.iloc[0],
            'recommended_pull_seconds': int(recommended.iloc[0]) if len(recommended) else 30,
            'curve': curve}
