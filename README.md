# When should an NHL team pull its goalie?

A Python project for **COMP 3106 A**, by **Dev Jogalekar**. It combines supervised learning with sequential planning to recommend **PULL** or **WAIT**, suggest a pull time, and estimate the chance of finishing regulation **tied or ahead**.

The application uses a Streamlit GUI. Inputs are entered manually; the trained models run locally without a live game feed. Overtime and shootouts are outside the objective.

## Run the app

Install **Python 3.12**, download and extract the project, then open a terminal in the folder containing `app.py`.

Install Streamlit and the other dependencies:

```bash
python -m pip install -r requirements.txt
```

Start the GUI:

```bash
python -m streamlit run app.py
```

Open the local URL printed in the terminal. The trained models are included and load automatically from `model_context/` or `results/`. No model-folder copying, data downloads or retraining is needed to use the app. After the first installation, only the launch command is needed.

## Using the GUI

| Input | Meaning |
| --- | --- |
| Seconds remaining | Any whole number from **1 to 600**. Enter `400` for **6:40**; the clock beneath the input confirms it. |
| Goals behind | Deficit from **1 to 5**. A 3–2 score means one goal behind. |
| Five-on-five unblocked attempt differential | Your team's cumulative five-on-five unblocked attempts minus the opponent's. **+40 means 40 more for your team; −40 means 40 more for the opponent.** Includes misses, rather than only shots on goal. |
| Five-on-five xGF percentage | Your team's share of the combined five-on-five expected goals. Enter `65` for 65%. |
| Use opponent goalie GSAx so far | Enables the live model and current-game GSAx input. Otherwise the context model is used. |
| Opponent goalie current-game GSAx | Expected goals faced minus goals allowed by that goalie this game. Exclude empty nets. Use the replacement goalie's own total after a goalie change. |
| Use cautious scoring assumptions | Enables an optional percentage reduction of the extra-attacker scoring boost, followed by replanning. |

The three main results show the action now, the recommended pull time, and the estimated chance of finishing regulation tied or ahead. **Pull time means time remaining on the game clock**, not how long to wait. A result of **No pull recommended** is possible.

The **Model info** section explains the calculation and shows the **Optimal Pull time** chart. Its lines compare **Pull now** with **Wait, then check again**. The dashed line marks the recommended pull time when one is recommended.

**Attempt direction:** Positive values favor your team. A stronger five-on-five attempt differential improves the learned scoring outlook, but the best pull time can move earlier or later because both the goalie-in and goalie-out forecasts change. A later pull does not mean the model treats positive attempts as an opponent advantage.

Update the inputs when the game changes. A future pull time follows the no-new-goal path with unchanged shot context and GSAx. Inputs outside the observed GSAx training range produce an extrapolation warning. Similar inputs can produce the same action even when their probability estimates differ.

## How the model works

### 1. Supervised learning: multinomial logistic regression

The response has three classes: **no goal**, **goal for**, and **goal against** during the next second. MoneyPuck supplies the underlying shot xG values; this project trains a short-term goal-outcome model using those values.

Features include time remaining, score deficit, goalie status, and, for the context model, shot differential and xGF share. The live model also uses raw opponent current-game GSAx. Goalie-status interactions let inputs have different effects with the goalie in or out. The selected model includes extra-attacker duration bands of **0–29, 30–59, 60–119 and 120+ seconds**. Five-on-five clock features use 15-second bands; six-on-five calendar time is pooled within duration bands.

`StandardScaler` standardizes the features. Regularized logistic regression estimates probabilities that sum to one. Duplicate feature/outcome rows are aggregated with occurrence weights, preserving the original observations and class frequencies. Goal events are not oversampled.

Three profiles are available in the training code:

- **score_clock:** score, clock, goalie status and selected duration features; a comparison baseline.
- **context:** adds shot differential and xGF share; the GUI default.
- **live:** also adds current-game opponent GSAx; selected by the GUI checkbox.

### 2. Sequential planning: backward dynamic programming

The scoring model supplies transition probabilities. A finite-horizon planner works backward from the final horn, where a tied or leading score has value **1** and a trailing score has value **0**. At each eligible decision it compares pulling immediately with waiting and choosing again later:

$$
V(s)=\max_a\sum_{s'}P(s'\mid s,a)V(s').
$$

The learned one-second risks are converted to competing first-event probabilities over each planning interval. Decisions are normally five seconds apart, starting from the exact input time: **4:52 → 4:47 → … → 0:02 → final horn**. The last interval uses two seconds of risk in that example. At most one goal is represented per interval.

Possible goals update the score and continuation value. After a pull, the goalie stays out while the team trails and returns after an equalizer; play continues after a tie. When the team leads, the model approximates the opponent's pulling behavior using historical first-pull timing. Future shot context and GSAx remain fixed during the forecast.

There is no forced pull deadline. Fixed 60- and 120-second strategies are evaluation baselines, rather than restrictions on the recommended policy. The best action is selected under the learned transition model and any chosen caution assumption.

## Optional caution setting

Caution is off by default. Enabling it reduces a chosen share of the **positive extra-attacker scoring-hazard boost** relative to five-on-five, keeps the conceding hazard unchanged, and solves the planning problem again. The opponent's attacking forecasts are unchanged.

For example, if scoring rates were 2 goals per 60 minutes at five-on-five and 6 at six-on-five, **50% caution** would use a six-on-five scoring rate of **4**. These rates are illustrative. The adjustment removes half the boost, not half the total scoring rate.

This is a user-selected sensitivity assumption. It can delay pulling or favor no pull; it is not a learned correction or a confidence interval. With caution enabled, the main probability evaluates the selected plan under the original model, while the chart compares actions under the cautious assumptions.

## Data and evaluation

The primary source is [MoneyPuck's shot data](https://moneypuck.com/data.htm): `shots_2018.zip` through `shots_2024.zip`, covering **2018–19 through 2024–25**. Season filenames use their starting year. MoneyPuck supplies shots, scoring outcomes and xG; the project derives current-game GSAx from the active goalie's observed history.

NHL shift charts supply goalie/skater occupancy, including quiet seconds without shots. NHL play-by-play, including the [SportsDataverse NHL event archive](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/nhl_pbp_lite), helps identify delayed penalties. SportsDataverse archive attribution is CC BY 4.0. Source manifests and the preparation audit are included under `data/`.

Preparation selects regular-season regulation play in the final ten minutes, with five-on-five or a trailing team attacking six-on-five. Inconsistent occupancy or score histories are excluded. Delayed-penalty situations are removed. Features at time `t` use only information observed by `t`; labels describe the following second. The README replaces the former separate methods document.

Model selection is chronological:

| Stage | Seasons |
| --- | --- |
| Initial fitting | 2018–19 through 2022–23 |
| Validation and regularization/duration selection | 2023–24 |
| Refit after selection | Through 2023–24 |
| Out-of-time evaluation | 2024–25 |

Probability evaluation uses **log loss**, **multiclass Brier score**, and grouped calibration, including separate goalie-in/out summaries. Accuracy alone would be misleading because most one-second observations contain no goal. Policy comparisons evaluate the learned strategies, never pulling, and fixed 60-/120-second baselines under a common learned environment. Game-level bootstrap summaries describe variation across sampled game states; they do not establish real-world coaching gains.

## Project files

| File or folder | Purpose |
| --- | --- |
| `app.py` | Streamlit inputs, recommendations, model explanation and chart. |
| `data.py` | Source downloads, clock reconstruction, filtering and current-game GSAx. |
| `model.py` | Feature construction, supervised learning, tuning and model storage. |
| `planner.py` | Dynamic programming and optional caution scenarios. |
| `evaluation.py` | Probability diagnostics, policy comparisons and sensitivity analysis. |
| `model_context/` | Included trained models and training metadata. |
| `results/` | Equivalent model folder used by the ZIP distribution; also holds its saved evaluation outputs. |
| `requirements.txt` | Python dependencies, including Streamlit and versions compatible with the saved models. |
| `tests/test_attempt_direction.py` | Checks that positive attempt differential favors the requesting team. |
| `data/` | Processed dataset, source manifests, dictionary and preparation audit. |

The GUI uses `context.joblib`, `live.joblib` and `training_metadata.json`. `score_clock.joblib` supports comparison experiments. The application uses the GUI for recommendations.

## Assumptions and limitations

- Recommendations optimize the chance of finishing regulation tied or ahead under the model's assumptions.
- Future pull times assume no new goal and unchanged shot differential, xGF share and GSAx.
- The forecast covers five-on-five and six-on-five play. Power plays, evolving possession, specific player matchups, overtime and shootouts are excluded.
- Historical coaching choices affect which goalie-out situations are observed. Sparse early-pull examples and unobserved context limit causal interpretation and extrapolation.
- Shift timing, event quality, goalie identification and exclusions affect the reconstructed exposure. The upstream xG model's historical training cutoff is outside this project's control.
- Repeated project development means the 2024–25 partition is not a pristine confirmatory test. An untouched later season or prospective evaluation would provide stronger evidence.

## References

- [MoneyPuck data and shot dictionary](https://moneypuck.com/data.htm)
- [MoneyPuck expected-goals methodology](https://moneypuck.com/about.htm)
- [SportsDataverse NHL event archive](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/nhl_pbp_lite)
- [Asness and Brown, Pulling the Goalie (2018)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3132563)
