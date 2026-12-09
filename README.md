# Goalie Pull Model

**Author:** Dev Jogalekar — Carleton University  
**Last updated:** 2026-12-08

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

## Using the GUI

| Input | Meaning |
| --- | --- |
| Seconds remaining | Any whole number from **1 to 600**. Enter `400` for **6:40**; the clock beneath the input confirms it. |
| Goals behind | Deficit from **1 to 5**. A 3–2 score means one goal behind. |
| Five-on-five unblocked attempt differential | Your team's cumulative five-on-five unblocked attempts minus the opponent's. **+40 means 40 more for your team; −40 means 40 more for the opponent.** Includes misses, rather than only shots on goal. |
| Five-on-five xGF percentage | Your team's share of the combined five-on-five expected goals. Enter `65` for 65%. |
| Opponent goalie current-game GSAx | Enables the live model to use current-game GSAx input. GSAx is expected goals faced minus goals allowed by that goalie this game. |
| Use cautious scoring assumptions | Enables an optional percentage reduction of the extra-attacker scoring boost, followed by replanning. |

The three main results show the action now, the recommended pull time, and the estimated chance of finishing regulation tied or ahead.


The **Model info** section explains more about the model and shows the **Optimal Pull time** chart. This chart compares **Pull now** verses **Waiting and checking again**. 


## How the model works

### 1. Supervised learning: multinomial logistic regression

The response has three classes: **no goal**, **goal for**, and **goal against** during the next second. MoneyPuck supplies the underlying shot xG values; this project trains a short-term goal-outcome model using those values.

Features include time remaining, score deficit, goalie status, and, for the context model, shot differential and xGF share. The live model also uses raw opponent current-game GSAx.

`StandardScaler` standardizes the features. Regularized logistic regression estimates probabilities that sum to one. Duplicate feature/outcome rows are aggregated with occurrence weights, preserving the original observations and class frequencies. Goal events are not oversampled.

Three profiles are available in the training code:

- **score_clock:** score, clock, goalie status and selected duration features; a comparison baseline.
- **context:** adds shot differential and xGF share; the GUI default.
- **live:** also adds current-game opponent GSAx; selected by the GUI checkbox.

### 2. Sequential planning: backward dynamic programming

The planner uses the scoring model’s probabilities to compare **pulling now** with **waiting and reconsidering later**. It works backward from the end of regulation, assigning a value of **1** to finishing tied or ahead and **0** to finishing behind. Each decision selects the action with the highest expected value:

$$
V(s)=\max_a\sum_{s'}P(s'\mid s,a)V(s').
$$

The model’s one-second probabilities are converted into planning intervals of up to five seconds. The starting time is preserved exactly: **4:52 → 4:47 → … → 0:02 → final horn**. In this example, the final interval lasts two seconds. Each interval allows for three outcomes: no goal, a goal for, or a goal against.

After each possible goal, the planner updates the score and evaluates the remaining game

## Data and evaluation

The primary source is [MoneyPuck's shot data](https://moneypuck.com/data.htm): `shots_2018.zip` through `shots_2024.zip`, covering **2018–19 through 2024–25**. MoneyPuck supplies shots, scoring outcomes and xG; the project derives current-game GSAx from the active goalie's observed history.

NHL shift charts supply goalie/skater occupancy. NHL play-by-play [SportsDataverse NHL event archive](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/nhl_pbp_lite), is also used 


| Stage | Seasons |
| --- | --- |
| Initial fitting | 2018–19 through 2022–23 |
| Validation and regularization/duration selection | 2023–24 |
| Refit after selection | Through 2023–24 |
| Out-of-time evaluation | 2024–25 |


## Project files

| File or folder | Purpose |
| --- | --- |
| `app.py` | Streamlit inputs, recommendations, model explanation and chart. |
| `data.py` | Source downloads, clock reconstruction, filtering and current-game GSAx. |
| `model.py` | Feature construction, supervised learning, tuning and model storage. |
| `planner.py` | Dynamic programming and optional caution scenarios. |
| `evaluation.py` | Probability diagnostics, policy comparisons and sensitivity analysis. |
| `model_context/` | Included trained models and training metadata. |
| `results/` | Trained model folder read by the app; also contains any saved evaluation outputs. |
| `requirements.txt` | Python dependencies, including Streamlit and versions compatible with the saved models. |
| `data/` | Processed dataset, source manifests, dictionary and preparation audit. |

The GUI uses `context.joblib`, `live.joblib` and `training_metadata.json`. `score_clock.joblib` supports comparison experiments. The application uses the GUI for recommendations.

## Limitations

- The forecast covers five-on-five and six-on-five play. Power plays, evolving possession, specific player matchups, overtime and shootouts are excluded.
- Historical coaching choices affect which goalie-out situations are observed. Sparse early-pull examples and unobserved context limit causal interpretation and extrapolation.
- Shift timing, event quality, goalie identification and exclusions affect the reconstructed exposure. The upstream xG model's historical training cutoff is outside this project's control.

## References

- [MoneyPuck data and shot dictionary](https://moneypuck.com/data.htm)
- [MoneyPuck expected-goals methodology](https://moneypuck.com/about.htm)
- [SportsDataverse NHL event archive](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/nhl_pbp_lite)
- [Asness and Brown, Pulling the Goalie (2018)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3132563)
