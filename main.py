"""Command-line entry point. Run `python main.py --help` for all commands."""
import argparse
from pathlib import Path
import json
import joblib
import pandas as pd
from data import download_shots, download_shifts, prepare
from model import model_specs, saved_model_names, train
from planner import Situation, recommend as make_recommendation
from evaluation import evaluate
from data import LIVE_SCHEMA


def compact_output(result):
    """The normal CLI shows the decision, countdown time and objective value."""
    pull=result['recommended_pull_seconds']
    minutes,seconds=divmod(pull,60) if pull is not None else (0,0)
    output={'action':result['action_now'],
            'pull_at':f'{minutes}:{seconds:02d} remaining' if pull is not None else 'No pull recommended',
            'chance_tied_or_ahead':f"{result['nonloss_probability']:.1%}"}
    if result.get('gsax_outside_training_range',False):
        output['warning']='GSAx is outside the training range; this estimate extrapolates.'
    return output


def main():
    parser = argparse.ArgumentParser(description='MoneyPuck goalie-pull learning and planning',allow_abbrev=False)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('download', help='Download seven original season ZIPs')
    prep = sub.add_parser('prepare', help='Build one-second clock exposure from local CSVs/ZIPs')
    prep.add_argument('--shifts', default='data/nhl_shifts')
    prep.add_argument('--events', default='data/nhl_events',help='Cache for official delayed-penalty event timelines')
    prep.add_argument('--output', default='data/intervals.csv.gz')
    fitting = sub.add_parser('train', help='Tune, train and evaluate the available models')
    fitting.add_argument('--data', default='data/intervals.csv.gz')
    fitting.add_argument('--output', default='results')
    policy = sub.add_parser('evaluate', help='Compare policies on held-out game states and plot results')
    policy.add_argument('--sample', type=int, default=100)
    policy.add_argument('--data', default='data/intervals.csv.gz')
    policy.add_argument('--output', default='results')
    recommend = sub.add_parser('recommend', help='Plan for a supplied game situation',allow_abbrev=False)
    recommend.add_argument('--seconds', type=int, default=180)
    recommend.add_argument('--deficit', type=int, default=1, help='Goals behind: a 3-2 score means deficit 1')
    recommend.add_argument('--shot-diff', type=int, default=0, help='Five-on-five unblocked attempt differential')
    recommend.add_argument('--xgf', type=float, default=.5, help='Fraction, e.g. .65 for 65 percent')
    recommend.add_argument('--opponent-gsax', '--gsax', dest='opponent_gsax', type=float,
                           help='Opponent goalie current-game GSAx (xG faced minus goals allowed); selects the live model')
    recommend.add_argument('--model', help='Model file (defaults to live with GSAx, context otherwise)')
    recommend.add_argument('--caution',type=float,default=0.,help='Optional percentage reduction of the extra-attacker scoring boost (0-100); zero uses the original model')
    recommend.add_argument('--details',action='store_true',help='Show full diagnostic JSON instead of the short recommendation')
    recommend.add_argument('--csv', help='Optional decision-curve CSV export')
    sub.add_parser('run', help='Download, prepare, train, evaluate (full real-data pipeline)')
    args = parser.parse_args()
    if args.command == 'download':
        download_shots('data/raw')
        download_shifts('data/nhl_shifts')
    elif args.command == 'prepare':
        prepare('data/raw', args.shifts, args.output, args.events)
    elif args.command == 'train':
        train(pd.read_csv(args.data), args.output)
    elif args.command == 'evaluate':
        if args.sample <= 0:
            parser.error('--sample must be positive')
        data = pd.read_csv(args.data)
        models = {name: joblib.load(Path(args.output) / f'{name}.joblib')
                  for name, _, _ in model_specs(data)}
        evaluate(data, models, args.output, args.sample, args.data)
    elif args.command == 'recommend':
        has_live = args.opponent_gsax is not None
        default_profile = 'live' if has_live else 'context'
        if args.model is None and default_profile not in saved_model_names('results'):
            parser.error(f'Missing {default_profile} model. Use the complete updated archive or prepare and train first.')
        model_path = Path(args.model) if args.model else Path('results') / f'{default_profile}.joblib'
        if not model_path.is_file():
            parser.error(f'Model file not found: {model_path}. Use the complete archive or train first.')
        model = joblib.load(model_path)
        if getattr(model, 'interval_seconds', 5) != 1 or not getattr(model, 'supports_terminal_states', False):
            parser.error('Old model detected. Extract the complete updated project folder or rebuild clock data and train.')
        if getattr(model,'planner_schema',0)!=3:
            parser.error('Old model detected. Extract the complete refined project or prepare and train again.')
        if has_live and (not getattr(model, 'live', False) or getattr(model, 'live_goalie_schema', 0) != LIVE_SCHEMA):
            parser.error('GSAx inputs require the trained live model; this --model cannot use them.')
        if getattr(model, 'live', False) and not has_live:
            parser.error('The live model requires --opponent-gsax (or --gsax), including an explicit zero if appropriate.')
        state = Situation(args.seconds, args.deficit, args.shot_diff, args.xgf,
                          opponent_game_gsax=args.opponent_gsax if has_live else 0.)
        try:
            result = make_recommendation(model, state,caution_percent=args.caution)
        except ValueError as error:
            parser.error(str(error))
        result['model'] = Path(args.model).stem if args.model else default_profile
        result['model_interval_seconds'] = model.interval_seconds
        if has_live:
            result['live_goalie_inputs'] = {'opponent_game_gsax': args.opponent_gsax}
            low, high = model.gsax_training_range
            result['gsax_outside_training_range'] = not low <= args.opponent_gsax <= high
        curve = result.pop('curve')
        print(json.dumps(result if args.details else compact_output(result), indent=2, allow_nan=False))
        if args.csv:
            curve.to_csv(args.csv, index=False)
    else:
        download_shots('data/raw')
        download_shifts('data/nhl_shifts')
        data = prepare('data/raw', 'data/nhl_shifts', 'data/intervals.csv.gz')
        models = train(data, 'results')
        evaluate(data, models, 'results')


if __name__ == '__main__':
    main()
