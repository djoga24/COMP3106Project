"""Command-line entry point. Run `python main.py --help` for all commands."""
import argparse
from pathlib import Path
import json
import joblib
import pandas as pd
from data_pipeline import download, prepare
from model import train
from planner import Situation, solve
from experiment import compare_policies, plots


def main():
    parser = argparse.ArgumentParser(description='MoneyPuck goalie-pull learning and planning')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('download', help='Download seven original season ZIPs')
    prep = sub.add_parser('prepare', help='Build five-second examples from local CSVs/ZIPs')
    prep.add_argument('--max-gap', type=int, default=30)
    prep.add_argument('--output', default='data/intervals.csv.gz')
    fitting = sub.add_parser('train', help='Tune, train and evaluate both models')
    fitting.add_argument('--data', default='data/intervals.csv.gz')
    fitting.add_argument('--output', default='results')
    policy = sub.add_parser('evaluate', help='Compare policies on held-out game states and plot results')
    policy.add_argument('--sample', type=int, default=100)
    policy.add_argument('--data', default='data/intervals.csv.gz')
    policy.add_argument('--output', default='results')
    recommend = sub.add_parser('recommend', help='Plan for a supplied game situation')
    recommend.add_argument('--seconds', type=int, default=180)
    recommend.add_argument('--deficit', type=int, default=1)
    recommend.add_argument('--shot-diff', type=int, default=0)
    recommend.add_argument('--xgf', type=float, default=.5, help='Fraction, e.g. .65 for 65 percent')
    recommend.add_argument('--model', default='results/context.joblib')
    recommend.add_argument('--csv', help='Optional decision-curve CSV export')
    sub.add_parser('run', help='Download, prepare, train, evaluate (full real-data pipeline)')
    args = parser.parse_args()
    if args.command == 'download':
        download('data/raw')
    elif args.command == 'prepare':
        prepare('data/raw', args.output, args.max_gap)
    elif args.command == 'train':
        train(pd.read_csv(args.data), args.output)
    elif args.command == 'evaluate':
        if args.sample <= 0:
            parser.error('--sample must be positive')
        models = {name: joblib.load(Path(args.output) / f'{name}.joblib') for name in ['context', 'score_clock']}
        compare_policies(pd.read_csv(args.data), models, args.output, args.sample)
        plots(args.output, models['context'])
    elif args.command == 'recommend':
        result = solve(joblib.load(args.model), Situation(args.seconds, args.deficit, args.shot_diff, args.xgf))
        curve = result.pop('curve')
        print(json.dumps(result, indent=2))
        if args.csv:
            curve.to_csv(args.csv, index=False)
    else:
        download('data/raw')
        data = prepare('data/raw', 'data/intervals.csv.gz')
        models = train(data, 'results')
        compare_policies(data, models, 'results')
        plots('results', models['context'])


if __name__ == '__main__':
    main()
