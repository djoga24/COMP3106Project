"""Download official MoneyPuck CSVs and reconstruct conservative five-second samples."""
from pathlib import Path
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd
import requests

BASE_URL = 'https://peter-tanner.com/moneypuck/downloads/'
COLUMNS = ['season', 'game_id', 'shotID', 'time', 'period', 'isPlayoffGame',
           'team', 'goal', 'homeTeamGoals', 'awayTeamGoals', 'homeEmptyNet',
           'awayEmptyNet', 'homeSkatersOnIce', 'awaySkatersOnIce', 'xGoal',
           'homeTeamCode', 'awayTeamCode']


def download(raw_dir, seasons=range(2018, 2025)):
    """Cache each published season ZIP. Rename only after ZIP validation succeeds."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(max_retries=3)
    session.mount('https://', adapter)
    for season in seasons:
        path = raw_dir / f'shots_{season}.zip'
        url = BASE_URL + path.name
        if not path.exists():
            temporary = path.with_suffix('.tmp')
            print(f'Downloading {url}', flush=True)
            with session.get(url, stream=True, timeout=(15, 120)) as response:
                response.raise_for_status()
                with temporary.open('wb') as output:
                    for chunk in response.iter_content(1024 * 1024):
                        output.write(chunk)
            with zipfile.ZipFile(temporary) as archive:
                if archive.testzip() is not None:
                    raise ValueError(f'Corrupt ZIP: {temporary}')
                if f'shots_{season}.csv' not in archive.namelist():
                    raise ValueError(f'Unexpected ZIP contents: {temporary}')
            temporary.replace(path)
        with path.open('rb') as source:
            digest = hashlib.file_digest(source, 'sha256').hexdigest()
        manifest.append({'season': season, 'url': url, 'file': path.name, 'sha256': digest})
    (raw_dir.parent / 'download_manifest.json').write_text(json.dumps(manifest, indent=2))


def read_season(path):
    """Accept the original ZIP or an extracted CSV with the original column names."""
    frame = pd.read_csv(path, usecols=COLUMNS)
    if frame[COLUMNS].isna().any().any():
        raise ValueError(f'Missing required values in {path}')
    numeric = [c for c in COLUMNS if c not in ['team', 'homeTeamCode', 'awayTeamCode']]
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors='raise')
    if not frame['team'].isin(['HOME', 'AWAY']).all():
        raise ValueError('Expected team values HOME or AWAY')
    if not frame['xGoal'].between(0, 1).all():
        raise ValueError('xGoal outside [0, 1]')
    if frame.duplicated(['season', 'game_id', 'shotID']).any():
        raise ValueError('Duplicate shot identifiers')
    return frame.loc[(frame.isPlayoffGame == 0) & (frame.period <= 3)].copy()


def intervals_for_game(game, max_gap=30, window=300):
    """Use (t,t+5] outcomes, <=t features, and agreeing shot anchors.

    An anchor gap must fit inside the same regulation period, contain no left
    endpoint goal, and show equal skater counts and goalie flags at both ends.
    Future anchor fields label exposure only; they are never predictor features.
    Hidden substitutions/penalties remain a source of measurement error.
    """
    game = game.sort_values(['time', 'shotID']).reset_index(drop=True)
    times = game.time.to_numpy(dtype=int)
    home_shot = (game.team == 'HOME').to_numpy()
    goals = game.goal.to_numpy(dtype=int)
    even = ((game.homeSkatersOnIce == 5) & (game.awaySkatersOnIce == 5)
            & (game.homeEmptyNet == 0) & (game.awayEmptyNet == 0)).to_numpy()
    home_count = np.cumsum(even & home_shot)
    away_count = np.cumsum(even & ~home_shot)
    home_xg = np.cumsum(game.xGoal.to_numpy() * even * home_shot)
    away_xg = np.cumsum(game.xGoal.to_numpy() * even * ~home_shot)
    state_cols = ['homeSkatersOnIce', 'awaySkatersOnIce', 'homeEmptyNet', 'awayEmptyNet']
    states = game[state_cols].to_numpy(dtype=int)
    rows = []
    for i in range(len(game) - 1):
        left, right = int(times[i]), int(times[i + 1])
        if (right <= left or right - left > max_gap or goals[i]
                or game.period.iloc[i] != game.period.iloc[i + 1]
                or not np.array_equal(states[i], states[i + 1])):
            continue
        hs, aws, he, ae = states[i]
        if (hs, aws, he, ae) not in [(5, 5, 0, 0), (6, 5, 1, 0), (5, 6, 0, 1)]:
            continue
        # Missing or corrected goal events occasionally cause a score jump
        # between nominally consecutive shots. Such gaps cannot be labeled.
        if (game.homeTeamGoals.iloc[i] != game.homeTeamGoals.iloc[i + 1]
                or game.awayTeamGoals.iloc[i] != game.awayTeamGoals.iloc[i + 1]):
            continue
        # The left shot is not a goal and both anchors agree on the score.
        hscore, ascore = int(game.homeTeamGoals.iloc[i + 1]), int(game.awayTeamGoals.iloc[i + 1])
        if hscore == ascore:
            continue
        trailing_home = hscore < ascore
        pulled = he if trailing_home else ae
        opponent_empty = ae if trailing_home else he
        if opponent_empty:
            continue
        deficit = abs(hscore - ascore)
        sign = 1 if trailing_home else -1
        shot_diff = sign * int(home_count[i] - away_count[i])
        total_xg = home_xg[i] + away_xg[i]
        share = (home_xg[i] if trailing_home else away_xg[i]) / total_xg if total_xg else 0.5
        start = max(left, 3600 - window)
        # Anchor backwards from the next shot so goals at arbitrary seconds
        # are included. A global five-second grid would discard most goals.
        for t in range(right - 5, start - 1, -5):
            end = t + 5
            outcome = 0  # classes: no goal, goal for, goal against
            if end == right and goals[i + 1]:
                outcome = 1 if home_shot[i + 1] == trailing_home else 2
            rows.append({'season': int(game.season.iloc[0]), 'game_id': int(game.game_id.iloc[0]),
                         'team': game.homeTeamCode.iloc[0] if trailing_home else game.awayTeamCode.iloc[0],
                         'seconds_left': 3600 - t, 'deficit': deficit, 'pulled': int(pulled),
                         'shot_diff': shot_diff, 'xgf_share': float(share), 'outcome': outcome,
                         'anchor_gap': right - left})
    return rows


def prepare(raw_dir, output, max_gap=30):
    if max_gap < 5:
        raise ValueError('max_gap must be at least five seconds')
    files = {int(p.stem.split('_')[-1]): p for p in Path(raw_dir).glob('shots_*.zip')}
    files.update({int(p.stem.split('_')[-1]): p for p in Path(raw_dir).glob('shots_*.csv')})
    if set(files) != set(range(2018, 2025)):
        raise ValueError('Provide shots_2018 through shots_2024 as CSV or ZIP (all seven seasons).')
    rows = []
    audit = []
    for season, path in sorted(files.items()):
        frame = read_season(path)
        if set(frame.season.unique()) != {season}:
            raise ValueError(f'Season column does not match filename: {path}')
        season_rows = []
        for _, game in frame.groupby(['season', 'game_id'], sort=False):
            season_rows.extend(intervals_for_game(game, max_gap))
        rows.extend(season_rows)
        audit.append({'season': season, 'games': int(frame.game_id.nunique()),
                      'shots': len(frame), 'intervals': len(season_rows)})
        print(audit[-1], flush=True)
    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError('No usable intervals')
    if result.duplicated(['season', 'game_id', 'seconds_left']).any():
        raise ValueError('Overlapping intervals')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, compression='infer')
    output.with_suffix('.audit.json').write_text(json.dumps({'max_gap': max_gap, 'seasons': audit}, indent=2))
    return result
