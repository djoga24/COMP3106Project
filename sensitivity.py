"""Rebuild exposure using short/long anchor gaps and repeat the experiment."""
from pathlib import Path
import pandas as pd
from data_pipeline import prepare
from model import train
from experiment import compare_policies, plots


def run(gaps=(15, 30, 60), sample=100):
    summaries = []
    for gap in gaps:
        output = Path('results') / f'gap_{gap}'
        output.mkdir(parents=True, exist_ok=True)
        data = prepare('data/raw', output / 'intervals.csv.gz', max_gap=gap)
        models = train(data, output)
        compare_policies(data, models, output, sample_size=sample)
        plots(output, models['context'])
        metrics = pd.read_csv(output / 'test_metrics.csv')
        metrics['max_gap'] = gap
        summaries.append(metrics)
    pd.concat(summaries).to_csv('results/gap_sensitivity.csv', index=False)


if __name__ == '__main__':
    run()
