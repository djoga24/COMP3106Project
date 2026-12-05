"""Download original sources and prepare uniform one-second training exposure."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import json
import zipfile
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from strength import (five_on_five,preseason_ratings,summarize_season,matchup_strengths,
                      goalie_histories,observed_gsax,LIVE_COLUMNS,LIVE_SCHEMA)

# MoneyPuck shot source
BASE_URL = 'https://peter-tanner.com/moneypuck/downloads/'


COLUMNS = ['season', 'game_id', 'shotID', 'time', 'period', 'isPlayoffGame',
           'team', 'goal', 'homeTeamGoals', 'awayTeamGoals', 'homeEmptyNet',
           'awayEmptyNet', 'homeSkatersOnIce', 'awaySkatersOnIce', 'xGoal',
           'homeTeamCode', 'awayTeamCode']


GOALIE_COLUMNS = ['goalieIdForShot', 'goalieNameForShot']


def download_shots(raw_dir, seasons=range(2018, 2025)):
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
    frame = pd.read_csv(path, usecols=lambda name: name in COLUMNS + GOALIE_COLUMNS)
    missing = set(COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing required columns in {path}: {sorted(missing)}')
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


def prepare(raw_dir, output, max_gap=30):
    if max_gap < 5:
        raise ValueError('max_gap must be at least five seconds')
    files = {int(p.stem.split('_')[-1]): p for p in Path(raw_dir).glob('shots_*.zip')}
    files.update({int(p.stem.split('_')[-1]): p for p in Path(raw_dir).glob('shots_*.csv')})
    if set(files) != set(range(2018, 2025)):
        raise ValueError('Provide shots_2018 through shots_2024 as CSV or ZIP (all seven seasons).')
    rows = []
    audit = []
    history = {}
    has_goalies = None
    for season, path in sorted(files.items()):
        frame = read_season(path)
        if set(frame.season.unique()) != {season}:
            raise ValueError(f'Season column does not match filename: {path}')
        season_has_goalies = 'goalieIdForShot' in frame
        if has_goalies is None:
            has_goalies = season_has_goalies
        if has_goalies != season_has_goalies:
            raise ValueError('Use files with consistent goalie ID columns across seasons')
        ratings = None
        if has_goalies:
            frame['goalieIdForShot'] = pd.to_numeric(frame.goalieIdForShot, errors='raise')
            if 'goalieNameForShot' not in frame:
                frame['goalieNameForShot'] = None
            ratings = preseason_ratings(history, season)
            history[season] = summarize_season(frame)
        season_rows = []
        for _, game in frame.groupby(['season', 'game_id'], sort=False):
            season_rows.extend(intervals_for_game(game, max_gap, ratings=ratings))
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
    if has_goalies:
        snapshot = preseason_ratings(history, max(files) + 1)
        output.with_name('strength_ratings.json').write_text(json.dumps(snapshot, indent=2))
    return result

# NHL shift source
URL = "https://api.nhle.com/stats/rest/en/shiftcharts"


PAGE_SIZE = 10000


SHIFT_FIELDS = [
    "id",
    "gameId",
    "period",
    "playerId",
    "teamAbbrev",
    "startTime",
    "endTime",
    "typeCode",
]


def shift_session():
    client = requests.Session()
    retry = Retry(
        total=4,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        respect_retry_after_header=True,
    )
    client.mount("https://", HTTPAdapter(max_retries=retry))
    return client


def download_shift_season(directory, season, workers=6):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    query = f"gameId>={season}020001 and gameId<={season}021999 and period=3"

    def page(start):
        path = directory / f"shifts_{season}_{start}.json.gz"
        if path.exists():
            with gzip.open(path, "rt") as source:
                return json.load(source)
        response = shift_session().get(
            URL,
            params={
                "cayenneExp": query,
                "limit": PAGE_SIZE,
                "start": start,
                "sort": json.dumps([{"property": "id", "direction": "ASC"}]),
            },
            timeout=(20, 180),
        )
        response.raise_for_status()
        raw = response.json()
        result = {
            "total": raw["total"],
            "data": [{k: row.get(k) for k in SHIFT_FIELDS} for row in raw["data"]],
        }
        temp = path.with_suffix(".tmp")
        with gzip.open(temp, "wt") as target:
            json.dump(result, target)
        temp.replace(path)
        return result

    first = page(0)
    pages = {0: first}
    starts = range(PAGE_SIZE, first["total"], PAGE_SIZE)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(page, start): start for start in starts}
        for future in as_completed(futures):
            start = futures[future]
            pages[start] = future.result()
    rows = [row for start in sorted(pages) for row in pages[start]["data"]]
    if len(rows) != first["total"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Incomplete or duplicate shift pages for {season}")
    return rows


def load_shifts(directory, season):
    paths = sorted(
        Path(directory).glob(f"shifts_{season}_*.json.gz"),
        key=lambda p: int(p.name.split("_")[2].split(".")[0]),
    )
    if not paths:
        raise ValueError(f"Missing shifts for {season}; run python main.py download")
    rows = []
    total = None
    for path in paths:
        with gzip.open(path, "rt") as source:
            data = json.load(source)
        if total is not None and total != data["total"]:
            raise ValueError("Shift page totals differ")
        total = data["total"]
        rows.extend(data["data"])
    if len(rows) != total or len({r["id"] for r in rows}) != total:
        raise ValueError("Incomplete or overlapping shift download_shifts")
    return rows


def download_shifts(directory, seasons=range(2018, 2025)):
    manifest = []
    for season in seasons:
        rows = download_shift_season(directory, season)
        print(f"Official shifts {season}: {len(rows):,} records", flush=True)
    for path in sorted(Path(directory).glob("*.json.gz")):
        manifest.append(
            {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        )
    Path(directory).parent.joinpath("nhl_shift_manifest.json").write_text(
        json.dumps(
            {
                "endpoint": URL,
                "period": 3,
                "sort": "id ASC",
                "page_size": PAGE_SIZE,
                "files": manifest,
            },
            indent=2,
        )
    )

# Clock reconstruction
INTERVAL_COLUMNS = [
    "season",
    "game_id",
    "team",
    "seconds_left",
    "deficit",
    "pulled",
    "shot_diff",
    "xgf_share",
    "outcome",
    "interval_seconds",
    "team_xgf_diff",
    "own_goalie_gsax",
    "opponent_goalie_gsax",
    *LIVE_COLUMNS,
]


def clock_seconds(clock):
    minutes, secs = map(int, clock.split(":"))
    return minutes * 60 + secs


def shift_clock(shifts, home, away, goalie_ids):
    """[start,end) convention, union overlapping records per player first."""
    skaters = np.zeros((2, 1200), dtype=np.int16)
    goalies = np.zeros((2, 1200), dtype=np.int16)
    goalie_at = np.zeros((2, 1200), dtype=np.int64)
    players = {}
    for row in shifts:
        if row["typeCode"] != 517 or row["period"] != 3:
            continue
        side = (
            0 if row["teamAbbrev"] == home else 1 if row["teamAbbrev"] == away else None
        )
        if side is None:
            continue
        try:
            start, end = clock_seconds(row["startTime"]), clock_seconds(row["endTime"])
        except (TypeError, ValueError, AttributeError):
            continue
        if not 0 <= start <= end <= 1200:
            continue
        player = int(row["playerId"])
        mask = players.setdefault((side, player), np.zeros(1200, dtype=bool))
        mask[start:end] = True
    for (side, player), mask in players.items():
        if player in goalie_ids:
            goalies[side] += mask
            goalie_at[side, mask] = player
        else:
            skaters[side] += mask
    return skaters, goalies, goalie_at


def consistent_scores(game):
    """Discard games with missing/corrected goal events instead of guessing labels."""
    home = (game.team == "HOME").to_numpy()
    goals = game.goal.to_numpy(int)
    hs = game.homeTeamGoals.to_numpy(int)
    aws = game.awayTeamGoals.to_numpy(int)
    return np.all(hs[1:] == hs[:-1] + home[:-1] * goals[:-1]) and np.all(
        aws[1:] == aws[:-1] + (~home[:-1]) * goals[:-1]
    )


def game_rows(game, shifts, goalie_ids, ratings):
    game = game.sort_values(["time", "shotID"]).reset_index(drop=True)
    if not consistent_scores(game):
        return [], {"excluded": "score_inconsistency"}
    home, away = game.homeTeamCode.iloc[0], game.awayTeamCode.iloc[0]
    skaters, goalies, goalie_at = shift_clock(shifts, home, away, goalie_ids)
    if not np.any(goalies):
        return [], {"excluded": "missing_goalie_shifts"}
    # Compare only the two relevant manpower situations. At an exact shift
    # boundary accept either adjacent second to accommodate event-clock rounding.
    third = game[game.period == 3]
    checks = []
    for row in third.itertuples(index=False):
        expected = (
            int(row.homeSkatersOnIce),
            int(row.awaySkatersOnIce),
            1 - int(row.homeEmptyNet),
            1 - int(row.awayEmptyNet),
        )
        if expected not in [(5, 5, 1, 1), (6, 5, 0, 1), (5, 6, 1, 0)]:
            continue
        t = int(row.time) - 2400
        checks.append(
            any(
                tuple(skaters[:, j]) + tuple(goalies[:, j]) == expected
                for j in [t - 1, t, t + 1]
                if 0 <= j < 1200
            )
        )
    agreement = float(np.mean(checks)) if checks else 0.0
    if agreement < 0.90:
        return [], {"excluded": "shift_shot_disagreement", "agreement": agreement}
    ts = game.time.to_numpy(int)
    histories = goalie_histories(game)
    is_home = game.team.eq("HOME").to_numpy()
    goal = game.goal.to_numpy(int)
    even = five_on_five(game).to_numpy()
    hcount = np.cumsum(even & is_home)
    acount = np.cumsum(even & ~is_home)
    hxg = np.cumsum(game.xGoal.to_numpy() * even * is_home)
    axg = np.cumsum(game.xGoal.to_numpy() * even * ~is_home)
    goal_times = {}
    for i in np.flatnonzero(goal):
        if ts[i] in goal_times:
            return [], {"excluded": "multiple_goals_same_second"}
        goal_times[ts[i]] = bool(is_home[i])
    rows = []
    home_post = game.homeTeamGoals.to_numpy(int) + goal * is_home
    away_post = game.awayTeamGoals.to_numpy(int) + goal * ~is_home
    game_id = int(game.game_id.iloc[0])
    season = int(game.season.iloc[0])
    # One random perspective per even-strength second keeps exposure unbiased
    # without duplicating every interval. Six-on-five uses the attacking side.
    focus_home = np.random.default_rng(3106 + season * 1000000 + game_id).integers(0, 2, 600).astype(bool)
    indices = np.searchsorted(ts, np.arange(3000, 3600), side="right") - 1
    for t in range(3000, 3600):
        j = t - 2400
        state = tuple(skaters[:, j]) + tuple(goalies[:, j])
        if state not in [(5, 5, 1, 1), (6, 5, 0, 1), (5, 6, 1, 0)]:
            continue
        i = indices[t - 3000]
        if i < 0:
            continue
        hs, aws = int(home_post[i]), int(away_post[i])
        if state == (6, 5, 0, 1):
            focus_is_home = True
        elif state == (5, 6, 1, 0):
            focus_is_home = False
        else:
            focus_is_home = bool(focus_home[t - 3000])
        side = 0 if focus_is_home else 1
        # No pulling while tied or ahead in this decision model.
        signed_deficit = (aws - hs) if focus_is_home else (hs - aws)
        if goalies[side, j] == 0 and signed_deficit <= 0:
            continue
        if goalies[1 - side, j] != 1:
            continue
        pulled = int(goalies[side, j] == 0)
        # Only even strength with a real sixth skater when the goalie is out.
        if skaters[side, j] != (6 if pulled else 5):
            continue
        share = (
            (hxg[i] if focus_is_home else axg[i]) / (hxg[i] + axg[i])
            if hxg[i] + axg[i] > 0
            else 0.5
        )
        strengths = matchup_strengths(
            ratings,
            home if focus_is_home else away,
            away if focus_is_home else home,
            int(goalie_at[side, j]),
            int(goalie_at[1 - side, j]),
        )
        live_gsax = observed_gsax(histories, int(goalie_at[1 - side, j]), i)
        outcome = 0
        if t + 1 in goal_times:
            outcome = 1 if goal_times[t + 1] == focus_is_home else 2
        rows.append(
            (
                season,
                game_id,
                home if focus_is_home else away,
                3600 - t,
                signed_deficit,
                pulled,
                int((hcount[i] - acount[i]) * (1 if focus_is_home else -1)),
                float(share),
                outcome,
                1,
                *strengths.values(),
                live_gsax,
            )
        )
    return rows, {"excluded": None, "agreement": agreement}


def prepare(raw_dir, shifts_dir, output):
    files = {int(p.stem.split("_")[-1]): p for p in Path(raw_dir).glob("shots_*.zip")}
    files.update(
        {int(p.stem.split("_")[-1]): p for p in Path(raw_dir).glob("shots_*.csv")}
    )
    if set(files) != set(range(2018, 2025)):
        raise ValueError("Provide shots_2018 through shots_2024")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    history = {}
    audit = []
    with gzip.open(temporary, "wt") as target:
        for season, path in sorted(files.items()):
            shots = read_season(path)
            if set(shots.season.unique()) != {season}:
                raise ValueError(f"Season values do not match filename: {path}")
            required_goalie_columns = {"goalieIdForShot", "goalieNameForShot"}
            if not required_goalie_columns.issubset(shots.columns):
                raise ValueError(
                    "Use the complete MoneyPuck shot CSV including goalie IDs and names"
                )
            goalie_ids = set(
                pd.to_numeric(shots.goalieIdForShot, errors="coerce")
                .dropna()
                .astype(int)
            ) - {0}
            ratings = preseason_ratings(history, season)
            history[season] = summarize_season(shots)
            shifts = pd.DataFrame(load_shifts(shifts_dir, season))
            grouped = {
                int(k): v.to_dict("records") for k, v in shifts.groupby("gameId")
            }
            rows = []
            excluded = {}
            agreements = []
            for game_id, game in shots.groupby("game_id", sort=False):
                full_id = season * 1000000 + int(game_id)
                sample, quality = game_rows(
                    game, grouped.get(full_id, []), goalie_ids, ratings
                )
                if quality["excluded"]:
                    reason = quality["excluded"]
                    excluded[reason] = excluded.get(reason, 0) + 1
                else:
                    agreements.append(quality["agreement"])
                rows.extend(sample)
            frame = pd.DataFrame(rows, columns=INTERVAL_COLUMNS)
            if frame.empty:
                raise ValueError(f"No usable shift-based exposure for {season}")
            frame.to_csv(target, index=False, header=(season == 2018))
            record = {
                "season": season,
                "candidate_games": int(shots.game_id.nunique()),
                "seconds": len(frame),
                "excluded_games": excluded,
                "mean_shot_shift_agreement": float(np.mean(agreements)),
                "goalie_in_seconds": int((frame.pulled == 0).sum()),
                "goalie_out_seconds": int((frame.pulled == 1).sum()),
                "trailing_seconds": int(frame.deficit.gt(0).sum()),
                "tied_seconds": int(frame.deficit.eq(0).sum()),
                "leading_seconds": int(frame.deficit.lt(0).sum()),
            }
            audit.append(record)
            print(record, flush=True)
    temporary.replace(output)
    output.with_suffix(".audit.json").write_text(
        json.dumps(
            {
                "exposure_source": "official_NHL_shifts",
                "interval_seconds": 1,
                "horizon_seconds": 600,
                "score_states": "trailing_tied_leading",
                "perspective_seed": 3106,
                "live_goalie_schema": LIVE_SCHEMA,
                "live_goalie_source": "MoneyPuck prefixes through current clock; goalie-specific; empty nets excluded",
                "seasons": audit,
            },
            indent=2,
        )
    )
    output.with_name("strength_ratings.json").write_text(
        json.dumps(preseason_ratings(history, 2025), indent=2)
    )
    return pd.read_csv(output)
