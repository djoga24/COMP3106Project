# Methods and implementation decisions

## Objective and scope

The planner maximizes the probability of **reaching a tie at any point before regulation ends**, starting from a trailing position. Tying is an absorbing success. Running out of time while behind is failure. The simulation stops at the tie, corresponding to putting the goalie back in. It does not estimate whether the team subsequently stays tied or wins in overtime.

A conceded goal increases the deficit and lowers the chance of recovery. It is not an immediate failure. This interprets the proposal's phrase about avoiding goals against as part of the trade-off. Enforcing “never concede a goal” would be a different objective and would require an explicit failure transition after every conceded goal.

Once pulled, the goalie stays out until success. A goalie who is still in must be pulled by 30 seconds remaining. Decisions occur every five seconds in the final 300 seconds. At most one goal occurs per modeled step. The default public interface permits deficits of one through five; multiple conceded goals during planning can reach larger deficits internally. Teams, players, possession, stoppages and opponent actions are not additional state variables. Only 5v5 and 6v5 observations with the trailing team pulling are used.

## Exposure reconstruction from shot-only data

MoneyPuck supplies goalie status at shot events, not every second. The reconstruction is deliberately explicit.

1. Sort regulation, regular-season events by `time` (seconds since puck drop) and `shotID`, within `(season, game_id)`.
2. Compute cumulative five-on-five unblocked attempt counts and xG, including the current shot. Only rows with both goalies in and five skaters per side contribute.
3. Inspect consecutive shot anchors in the same period. Keep gaps of at most 30 seconds by default. Require matching home/away skater counts, empty-net flags and pre-shot scores. Score changes without a recorded goal indicate missing or corrected events, so those gaps are excluded. Exclude a gap whose left anchor is a goal, because substitutions often follow a goal.
4. Accept `(5,5,0,0)`, `(6,5,1,0)` or `(5,6,0,1)` as `(home skaters, away skaters, home empty, away empty)`. Require the empty net, if any, to belong to the trailing team.
5. Tile complete five-second intervals backwards from the right anchor, staying within the gap and the final five minutes. This includes goals at arbitrary integer seconds. A fixed global clock grid would systematically miss goal labels whose timestamps are not multiples of five.
6. Use the right anchor's **pre-shot score**, which is accepted only when it agrees with the left anchor’s score. A goal on the right anchor belongs to the interval ending there. Bins are `(t, t+5]`.
7. Use only shot context available at or before `t`. A future shot's xG is never included as a predictor. When there is no prior five-on-five xG, set xGF share to 0.5.

The input `shotID` is used for stable ordering within each season file. Games are keyed by both season and game ID because MoneyPuck's shorter game IDs repeat across seasons.

A gap's future anchor is used only to label approximate exposure. This is retrospective sample selection, not an observable live feature. Hidden substitutions, penalties and delayed penalties can still occur even when endpoints agree. Long quiet stretches and many transitions are excluded. The retained intervals therefore overrepresent short inter-shot gaps and may inflate goal rates relative to all game-clock time. The estimates should be described as conditional on this reconstructed sample. Sensitivity to gap length quantifies some, but not all, of this uncertainty. Accurate full-clock goalie exposure would require an additional data source beyond the requested MoneyPuck shot CSVs.

## Supervised learning

The response has classes `0 = no goal`, `1 = trailing team scores`, `2 = opponent scores`.

The full feature matrix includes seconds remaining, deficit, five-on-five unblocked attempt differential, five-on-five xGF share, goalie-pulled indicator, products of each continuous feature with goalie-pulled status, and a score-by-time interaction. The ablated model removes shot differential, xGF share and their goalie-status interactions.

Features are standardized using the training data. A logistic regression fits all three class probabilities using regularization strengths `C in {0.01, 0.1, 1, 10}`. Smaller C means stronger regularization. There is no class reweighting or oversampling, because that would distort uncorrected probabilities of rare goals.

Models initially train on seasons starting 2018 through 2022. Selection uses only the 2023 season's log loss. After selection, each model is refitted through 2023 and evaluated on 2024. Thus no game appears in more than one chronological partition. All intervals of a game stay together automatically. The held-out season is not used for tuning.

MoneyPuck's provided xG is an external model output. Its historical training cutoff is not controlled here. Chronological splitting of this project's goal models therefore does not establish a completely prospective historical backtest of the upstream xG provider.

## Sequential planning

Let `V(n,d,g)` be the best chance of reaching a tie with `n` five-second steps left, deficit `d`, and goalie status `g`. Let `g=0` mean in and `g=1` mean already out. Shot context is a fixed parameter during one forecast. The learned probabilities are `p0`, `pF`, and `pA` for no goal, a goal for, and a goal against.

For action `a` (keep in or pull), the expected continuation value is

```text
Q(n,d,a) = p0(n,d,a) V(n-1,d,a)
         + pF(n,d,a) V(n-1,d-1,a)
         + pA(n,d,a) V(n-1,d+1,a)
```

Boundary conditions are `V(n,0,g)=1` and `V(0,d>0,g)=0`. If `d>n`, a tie is impossible in the one-goal-per-step model, so the value is zero.

With the goalie already out, only the pull/out action is available. With the goalie in and more than 30 seconds left, choose the larger of `Q(...,0)` and `Q(...,1)`. With at most 30 seconds left, choose out. Ties in action value favor waiting until the forced threshold. This is backward dynamic programming over a finite-horizon Markov decision process. The learning stage supplies the transition distribution; planning performs the decision optimization.

The implementation allocates deficits up to the starting deficit plus the number of remaining steps. Every reachable deficit is represented, so it introduces no arbitrary score cap. Transition predictions are batched across states. Complexity is quadratic in the number of five-second steps and small enough for interactive use.

The recommended time follows the optimal no-goal path from the supplied situation. A goal changes the deficit and requires replanning. The model holds xGF and shot counts fixed within a forecast, a deliberate approximation. It does not simulate future shot contexts or learn a separate context transition process.

## Evaluation and interpretation

Predictive evaluation uses held-out observed outcomes. It reports multiclass log loss, sum-over-classes Brier score, and grouped calibration. The data are heavily dominated by no-goal intervals, so accuracy would be misleading and is not the primary metric.

Policy evaluation uses one reproducibly sampled goalie-in state per eligible held-out game. The planner, fixed 60-second and 120-second strategies, and the ablated planner are all evaluated under the **same context model**. The ablated strategy's complete state-dependent policy is evaluated under that environment, including its reactions after simulated goals. Its own probability estimate is not compared directly with another model's estimate.

All policy values are exact dynamic-programming expectations under the fitted environment. Monte Carlo noise is unnecessary. The bootstrap varies sampled games, not model parameters. A larger value for the context-optimal strategy is expected mathematically and does not by itself demonstrate a better real-world strategy.

The analysis also repeats reconstruction, learning and policy evaluation with maximum anchor gaps of 15, 30 and 60 seconds. Each reconstruction retains different states. Interpret changes as a sensitivity analysis of coverage and modeled predictions, not a matched causal experiment.

The model is observational. Coaching choices correlate with possession, player selection, faceoff location, team quality and game circumstances absent from the feature set. In particular, goalie-out examples early in the five-minute window can be sparse. Recommendations in poorly supported states are extrapolations. Neither the model-based comparison nor the held-out calibration identifies the causal effect of pulling earlier.
