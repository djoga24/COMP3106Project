# When should an NHL team pull its goalie?

Python implementation for COMP 3106 A, Dev Jogalekar.

This project combines supervised learning with finite-horizon sequential planning. A multinomial logistic regression estimates goal outcomes over five seconds. A Markov decision process uses those probabilities to choose when a trailing team should pull its goalie during the final five minutes of regulation.

## Start here

1. Extract the ZIP and open a terminal **inside the `goalie_pull` folder**.
2. Install Python 3.11 or 3.12. Python 3.12 was used for the included results.
3. Create an environment and install dependencies.

Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

If PowerShell activation is disabled, use `.\.venv\Scripts\python.exe` instead of `python` for the remaining commands. For example, `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.

macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The included trained models, processed dataset and results let you start the demo immediately after installation. Original season downloads are only needed to regenerate the processed dataset or repeat gap sensitivity. Joblib files require compatible scikit-learn versions; `results/training_metadata.json` records the versions used. Retrain from the included processed CSV if a version mismatch occurs. Only load model files from sources you trust.

A quick terminal demonstration

```bash
python main.py recommend --seconds 180 --deficit 1 --shot-diff 8 --xgf 0.65 --csv decision.csv
```

`--xgf 0.65` means 65%, and `--shot-diff 8` means eight more five-on-five unblocked attempts than the opponent. `--seconds` accepts multiples of five from 5 to 300. The recommendation is conditional on still trailing with no intervening goal. Recalculate when the situation changes.

## What is included

| File | Purpose |
| --- | --- |
| `main.py` | Command-line download, preparation, training, evaluation and recommendations |
| `data_pipeline.py` | MoneyPuck downloads, schema checking and interval reconstruction |
| `model.py` | Features, regularized logistic regression, validation tuning and probability metrics |
| `planner.py` | Bellman recursion for pulling now versus waiting |
| `experiment.py` | Common-environment policy evaluation, bootstrap summaries and plots |
| `sensitivity.py` | Repeat the experiment with 15-, 30- and 60-second anchor gaps |
| `app.py` | Interactive Streamlit demonstration with downloadable decisions |
| `audit.py` | Recheck delivered data, saved model partitions, probability metrics and recommendations |
| `tests/test_project.py` | Tests of reconstruction, features, supervised probabilities and planning |
| `data/intervals.csv.gz` | Real processed five-second samples for all seven seasons |
| `data/download_manifest.json` | Original dataset URLs and SHA-256 hashes |
| `data/MoneyPuck_Shot_Data_Dictionary.csv` | Original MoneyPuck field definitions |
| `results/` | Trained full/ablated models, held-out predictions, metrics, policy comparisons and plots |
| `METHODS.md` | Detailed model, recurrence, assumptions and data limitations |
| `VERIFICATION.md` | Commands run and observed checks |

## Exact datasets

The sole hockey data source is [MoneyPuck's published shot downloads](https://moneypuck.com/data.htm). Download the ZIPs using the command below, or manually download/extract the CSVs into `data/raw/`.

| Season | MoneyPuck file |
| --- | --- |
| 2018–19 | `shots_2018.zip` containing `shots_2018.csv` |
| 2019–20 | `shots_2019.zip` containing `shots_2019.csv` |
| 2020–21 | `shots_2020.zip` containing `shots_2020.csv` |
| 2021–22 | `shots_2021.zip` containing `shots_2021.csv` |
| 2022–23 | `shots_2022.zip` containing `shots_2022.csv` |
| 2023–24 | `shots_2023.zip` containing `shots_2023.csv` |
| 2024–25 | `shots_2024.zip` containing `shots_2024.csv` |

The download URL pattern is `https://peter-tanner.com/moneypuck/downloads/shots_YEAR.zip`. MoneyPuck names each season by its **starting year**. The files include playoff shots, which this implementation filters out. It also filters out overtime and shootouts. MoneyPuck includes goals, saved shots and misses, and excludes blocked attempts. Accordingly, this project's shot differential means **unblocked shot attempts**, rather than shots on goal or all Corsi attempts.

Retain original filenames and columns. ZIP and CSV inputs are both accepted. If both exist for a season, the extracted CSV takes precedence. A missing season, malformed schema, out-of-range xG, duplicate shot ID or filename/season disagreement raises an error. Preparation loads one season at a time.

MoneyPuck provides xG values. This project learns short-term goal probabilities and an action policy using those values; it does not fit a new shot-location xG model. MoneyPuck asks users to credit MoneyPuck.com and permits the listed downloads for noncommercial use. The raw season ZIPs are omitted from this package because the downloader retrieves them reproducibly.

## Run the complete experiment

```bash
python main.py download
python main.py prepare
python main.py train
python main.py evaluate --sample 100
```

Or run all four stages in order

```bash
python main.py run
```

The seven original ZIP downloads total approximately 130 MB. Extracting all original CSVs is unnecessary. Downloads are cached. Successful downloads are atomically renamed after ZIP checks, and hashes are recorded. Re-running training or evaluation overwrites generated results in the selected output directory.

To work from CSVs already on your machine, put `shots_2018.csv` through `shots_2024.csv` into `data/raw/`, then start at `prepare`. No API key, Yahoo account or NHL API data is required.

To retrain directly from the included processed data

```bash
python main.py train --data data/intervals.csv.gz --output results
python main.py evaluate --data data/intervals.csv.gz --output results --sample 100
```

To test the most consequential reconstruction assumption

```bash
python sensitivity.py
```

This regenerates data, fits both models, evaluates policies and creates plots separately for each gap limit. Results go to `results/gap_15`, `results/gap_30` and `results/gap_60`, with an aggregate `results/gap_sensitivity.csv`. The raw CSVs/ZIPs are required for this command.

## How to read the results

- `test_metrics.csv` contains log loss, multiclass Brier score and observed versus predicted goal frequencies, overall and by goalie status. Lower log loss/Brier is better. Brier uses the sum over the three classes.
- `validation_tuning.csv` records each regularization choice tested on 2023–24.
- `test_predictions.csv.gz` contains held-out outcomes and all three predicted probabilities.
- `calibration.csv` groups probabilities into five quantile bins separately by goalie status and goal direction. Bins contain few goals in some cases, so inspect counts.
- `coefficients.csv` contains class-specific coefficients after feature standardization. These are associations, not causal effects.
- `policy_comparisons.csv` contains one sampled goalie-in state per held-out game, sampled with seed 3106. All strategies are evaluated under the same learned context transition model.
- `policy_summary.csv` contains paired differences in **model-estimated tie probability**. The bootstrap intervals resample games and measure variation across the selected states. They do not account for uncertainty in model fitting or hidden goalie changes.
- `decision_curves.png` shows the modeled value of pulling now versus waiting with the option to pull later.
- `gap_sensitivity.csv` shows how held-out metrics and coverage change with the anchor gap threshold. Each threshold retains a different set of observations.

The context planner is optimal *under its own learned transition model*. Its advantage over fixed strategies in that model follows partly from optimization itself. Held-out prediction performance and reconstruction sensitivity are the independent empirical checks. Do not present policy differences as proof that NHL coaches would obtain those gains.

## Demo outline

1. Run the app and explain the three outcomes learned by logistic regression.
2. Set down one, 180 seconds, shot differential zero, xGF 50%.
3. Change xGF to 35% and 65% while holding score and clock fixed.
4. Change the deficit to two and compare the recommended timing.
5. Show the fixed 1:00 and 2:00 strategies and the score/clock-only planner.
6. Explain the force-pull-by-0:30 assumption and show the goalie-state sensitivity results.
7. Download the decision table and show the held-out probability metrics.

The app recalculates locally from trained models. No live game feed is needed. A recommendation can remain the same after a slider change if the learned probabilities do not move the decision boundary.

## Testing

```bash
python -m pytest -q
python audit.py
```

Tests include unexplained score jumps, goals at times that are not multiples of five, no future xG in features, goalie-state disagreement, short/long gaps, correct team perspective, forced pulling, hand-computed probabilities, optimality relative to fixed policies, and exhaustive-tree agreement.

## GitHub submission

The course requires GitHub history. Add the source files to your own project repository and commit your actual work as it occurs. The included `.gitignore` excludes raw downloads, virtual environments and caches. No remote repository has been created by this package and no historical milestones have been fabricated.

## References

- [MoneyPuck data and shot dictionary](https://moneypuck.com/data.htm)
- [MoneyPuck expected-goals methodology](https://moneypuck.com/about.htm)
- [Asness and Brown, Pulling the Goalie (2018)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3132563)
