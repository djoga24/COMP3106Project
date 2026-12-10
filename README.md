# Goalie Pull Model

**Author:** Dev Jogalekar — Carleton University  
**Last updated:** 2026-12-09

A Streamlit app that recommends **PULL or WAIT**, a pull time, and the estimated chance of finishing regulation tied or ahead.

## Run the app

Install **Python 3.12**, download and extract the project, then open a terminal in the folder containing `app.py`.

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Start the GUI:

```bash
python -m streamlit run app.py
```

The trained models are included. Running the GUI does not require downloading the original data or retraining.

## Using the GUI

| Input | Meaning |
| --- | --- |
| Seconds remaining | Any whole number from **1 to 600**. Enter `400` for **6:40**; the clock beneath the input confirms it. |
| Goals behind | Deficit from **1 to 5**. A 3–2 score means one goal behind. |
| Five-on-five unblocked attempt differential | Your team's cumulative five-on-five unblocked attempts minus the opponent's. **+40 means 40 more for your team; −40 means 40 more for the opponent.** Includes shots on goal and misses. |
| Five-on-five xGF percentage | Your team's share of the combined five-on-five expected goals. Enter `65` for 65%. |
| Opponent goalie current-game GSAx | Optional input for the live model: expected goals faced minus goals allowed by that goalie so far this game. |
| Use cautious scoring assumptions | Optionally reduces the modeled extra-attacker scoring boost by a chosen percentage, then replans. |

The main results show the action now, the recommended pull time, and the estimated chance of finishing regulation tied or ahead. This percentage is **not an outright win probability**: overtime and shootouts are excluded.

The **Model info** section explains the model and shows the **Optimal Pull time** chart, comparing **Pull now** with **Wait, then check again**.

## How the model works

### 1. Supervised learning: multinomial logistic regression

`data.py` prepares historical game situations with features and labels for the following second: **no goal**, **goal for**, or **goal against**. MoneyPuck supplies shot outcomes and xG values used to construct the game context.

In `model.py`, a scikit-learn pipeline combines `StandardScaler` with regularized multinomial logistic regression. The scaler learns feature means and standard deviations from the fitting data. Logistic regression then learns weights from the standardized examples to estimate three probabilities that sum to one. The saved pipeline applies the same scaling to new GUI inputs.

Features include score deficit, time remaining, goalie status and selected extra-attacker duration features. Three model profiles are available:

- **score_clock:** uses score, clock, goalie status and duration features; a comparison baseline.
- **context:** adds five-on-five attempt differential and xGF share; the GUI default.
- **live:** also adds opponent current-game GSAx; enabled by the GUI checkbox.

Duplicate feature/outcome rows are aggregated with occurrence weights, preserving the original observations and class frequencies. Goal events are not oversampled. Fitted models are saved with joblib in `model_context/`.

### 2. Sequential planning: backward dynamic programming

`planner.py` uses the trained model's probabilities to compare **pulling now** with **waiting and reconsidering later**. It works backward from the end of regulation, assigning a value of **1** to finishing tied or ahead and **0** to finishing behind:

$$
V(s)=\max_a\sum_{s'}P(s'\mid s,a)V(s').
$$

The model's one-second risks are converted into competing first-event probabilities over intervals of up to five seconds. The starting time is preserved exactly: **4:52 → 4:47 → … → 0:02 → final horn**. In this example, the final interval lasts two seconds. Each interval represents no goal, a goal for, or a goal against; at most one goal is represented per interval.

After each possible goal, the planner updates the score and evaluates the remaining game. A pulled goalie stays out while the team trails and returns after an equalizer. If the team takes the lead, the opponent's pulling behavior is approximated using historical first-pull timing.

Shot differential, xGF share and GSAx remain fixed during the forecast, while time, possible scores, goalie status and extra-attacker duration change. Future pull times therefore assume no intervening goal or change in game context. There is no forced pull deadline.

Caution mode changes a scoring assumption and recalculates the plan. It is a sensitivity setting, rather than a learned correction. The main displayed probability evaluates the selected plan under the original learned scoring model.

## Data and evaluation

The primary source is [MoneyPuck's shot data](https://moneypuck.com/data.htm): `shots_2018.zip` through `shots_2024.zip`, covering **2018–19 through 2024–25**. MoneyPuck supplies shots, scoring outcomes and xG; the project derives current-game GSAx from the active goalie's observed history.

NHL shift charts identify when goalies and skaters are on the ice. NHL play-by-play, including the [SportsDataverse NHL event archive](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/nhl_pbp_lite), identifies delayed penalties for filtering.

The included processed dataset contains **3,785,125 one-second observations** and matches the supplied trained models.

| Stage | Seasons |
| --- | --- |
| Initial fitting | 2018–19 through 2022–23 |
| Validation and regularization/duration selection | 2023–24 |
| Refit after selection | Through 2023–24 |
| Out-of-time evaluation | 2024–25 |

### Run the evaluation

From the project folder, run:

```bash
python evaluation.py
```

This reads the saved models from `model_context/` and writes tables, plots and run details to `evaluation_results/`. Results are also included for inspection without rerunning.

Evaluation covers:

- **Prediction quality:** test-season log loss, multiclass Brier score and calibration, including separate goalie-in and goalie-out results.
- **Baselines:** constant outcome-frequency predictions and simpler pulling strategies, including never pulling and pulling at 60 or 120 seconds remaining.
- **Sensitivity:** extra-attacker duration, GSAx and optional caution assumptions.

The default policy comparison samples **100 test-season games** using seed **3106**. Strategies are compared under the same learned scoring environment; these estimates do not demonstrate causal improvements in actual NHL games. Although fitting and selection use earlier seasons, repeated inspection during development limits treating the test season as a completely untouched final assessment.

Evaluation is separate from the GUI and does not overwrite its saved models. The duration experiment fits a separate comparison model in memory. A rerun replaces the evaluation reports and may take several minutes.

## Project files

| File or folder | Purpose |
| --- | --- |
| `app.py` | Runs the Streamlit GUI. |
| `data.py` | Reads in and processes the hockey data. |
| `model.py` | Creates and trains the scoring models. |
| `planner.py` | Plans pull timing in five-second intervals and handles caution mode. |
| `evaluation.py` | Checks prediction quality and compares pulling strategies. |
| `requirements.txt` | Lists the Python packages needed to run the project. |
| `data/` | Stores the processed dataset and supporting files. |
| `model_context/` | Stores trained models and training information. |
| `evaluation_results/` | Stores evaluation tables, plots and run details. |

The GUI loads `context.joblib`, `live.joblib` and `training_metadata.json` from `model_context/`. `score_clock.joblib` supports comparison experiments. The GUI does not import or run `evaluation.py`.

## Limitations

- The forecast covers five-on-five and six-on-five play. Power plays, evolving possession, specific player matchups, overtime and shootouts are excluded.
- Historical coaching choices affect which goalie-out situations are observed. Sparse early-pull examples and unobserved context limit causal interpretation and extrapolation.
- Shift timing, event quality, goalie identification and exclusions affect the reconstructed exposure. The upstream xG model's historical training cutoff is outside this project's control.
- Recommended timing is optimal within the model's assumptions, rather than a guarantee of the best real-world decision.

## References

- [MoneyPuck data and shot dictionary](https://moneypuck.com/data.htm)
- [MoneyPuck expected-goals methodology](https://moneypuck.com/about.htm)
- [SportsDataverse NHL event archive](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/nhl_pbp_lite)
- [Asness and Brown, Pulling the Goalie (2018)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3132563)
