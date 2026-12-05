"""Preseason team and goalie ratings from completed regular seasons."""
import numpy as np
import pandas as pd

STRENGTH_COLUMNS = ('team_xgf_diff', 'own_goalie_gsax', 'opponent_goalie_gsax')
NEUTRAL_TEAM = 0.5


def five_on_five(shots):
    return ((shots.homeSkatersOnIce == 5) & (shots.awaySkatersOnIce == 5)
            & (shots.homeEmptyNet == 0) & (shots.awayEmptyNet == 0))


def summarize_season(shots):
    """Aggregate five-on-five xG and goals saved above expected."""
    even = shots.loc[five_on_five(shots)]
    home = even.team.eq('HOME')
    offense = even.homeTeamCode.where(home, even.awayTeamCode)
    defense = even.awayTeamCode.where(home, even.homeTeamCode)
    teams = pd.DataFrame({
        'xgf': even.xGoal.groupby(offense).sum(),
        'xga': even.xGoal.groupby(defense).sum(),
    }).fillna(0)
    goalie_shots = even.loc[even.goalieIdForShot.gt(0)].copy()
    goalie_shots['saved'] = goalie_shots.xGoal - goalie_shots.goal
    goalies = goalie_shots.groupby('goalieIdForShot').agg(
        attempts=('saved', 'size'), saved=('saved', 'sum'), name=('goalieNameForShot', 'last'))
    return teams, goalies


def preseason_ratings(history, season):
    """Use up to two seasons, with shrinkage toward league-neutral ratings."""
    years = sorted(set(history) & {season - 2, season - 1})
    result = {'season': season, 'source_seasons': years, 'teams': {}, 'goalies': {}}
    if years:
        teams = pd.concat([history[year][0] for year in years]).groupby(level=0).sum()
        result['teams'] = ((teams.xgf + 15) / (teams.xgf + teams.xga + 30)).to_dict()
        goalies = pd.concat([history[year][1] for year in years]).groupby(level=0).agg(
            {'attempts': 'sum', 'saved': 'sum', 'name': 'last'})
        for goalie, row in goalies.iterrows():
            key = str(int(goalie))
            result['goalies'][key] = {
                'name': key if pd.isna(row['name']) else row['name'],
                'attempts': int(row.attempts),
                'gsax': 100 * float(row.saved) / (int(row.attempts) + 250),
            }
    return result


def matchup_strengths(ratings, team=None, opponent=None, own_goalie=None, opponent_goalie=None):
    teams, goalies = ratings['teams'], ratings['goalies']
    return {
        'team_xgf_diff': teams.get(team, NEUTRAL_TEAM) - teams.get(opponent, NEUTRAL_TEAM),
        'own_goalie_gsax': goalies.get(str(own_goalie), {}).get('gsax', 0.0),
        'opponent_goalie_gsax': goalies.get(str(opponent_goalie), {}).get('gsax', 0.0),
    }


LIVE_COLUMNS = ('opponent_game_gsax',)


LIVE_SCHEMA = 2


def goalie_histories(game):
    """Return inclusive prefixes indexed exactly like a time/shotID-sorted game.

    The caller selects the last shot observed by clock t. Prefixes never use
    later shots, and missing goalie IDs are never assigned to the next goalie.
    """
    if 'goalieIdForShot' not in game:
        raise ValueError('Current-game GSAx requires MoneyPuck goalieIdForShot')
    ids = pd.to_numeric(game.goalieIdForShot, errors='coerce').fillna(0).to_numpy(int)
    shooting_home = game.team.eq('HOME').to_numpy()
    empty = np.where(shooting_home, game.awayEmptyNet, game.homeEmptyNet).astype(bool)
    saved = game.xGoal.to_numpy(float) - game.goal.to_numpy(int)
    histories = {}
    for goalie in np.unique(ids[ids > 0]):
        mask = (ids == goalie) & ~empty
        histories[int(goalie)] = np.cumsum(np.where(mask, saved, 0.))
    return histories


def observed_gsax(histories, goalie, last_observed_shot):
    """Unknown/new goalies have neutral GSAx, rather than future performance."""
    if goalie not in histories or last_observed_shot < 0:
        return 0.
    return float(histories[goalie][last_observed_shot])
