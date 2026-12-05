"""Interactive local demonstration. Start with `python -m streamlit run app.py`."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from planner import Situation, solve

st.set_page_config(page_title='When to pull the goalie', layout='wide')
st.title('When should a team pull its goalie?')
st.caption('COMP 3106 A · Dev Jogalekar · Data and expected goals courtesy of MoneyPuck.com')
st.write('Choose the current game situation to compare pulling immediately with waiting. The objective is to reach a tie before regulation ends.')

@st.cache_resource
def load_models():
    return {name: joblib.load(Path('results') / f'{name}.joblib') for name in ['context', 'score_clock']}

if not Path('results/context.joblib').exists():
    st.info('Train the models first with python main.py run from the project folder.')
    st.stop()
models = load_models()
with st.sidebar:
    st.header('Current situation')
    seconds = st.slider('Seconds remaining', 5, 300, 180, 5)
    deficit = st.selectbox('Goals behind', [1, 2, 3, 4, 5])
    shot_diff = st.slider('Five-on-five unblocked attempt differential', -40, 40, 0)
    xgf = st.slider('Five-on-five xGF percentage', 0, 100, 50) / 100
    st.caption('For example, 65% means the trailing team has generated 65% of the combined five-on-five expected goals.')
state = Situation(seconds, deficit, shot_diff, xgf)
result = solve(models['context'], state)
cols = st.columns(3)
cols[0].metric('Decision now', result['action_now'])
minutes, secs = divmod(result['recommended_pull_seconds'], 60)
cols[1].metric('Pull by, if no intervening goal', f'{minutes}:{secs:02d} remaining')
cols[2].metric('Estimated chance of reaching a tie', f"{result['tie_probability']:.1%}")
curve = result['curve'].set_index('seconds_left')
st.line_chart(curve[['pull_now_probability', 'wait_then_optimize_probability']].sort_index())
st.caption('Horizontal axis is seconds remaining. Each point assumes the goalie is still in. Waiting includes the option to pull later and is unavailable at 0:30 or less.')
policies = []
for label, threshold in [('Optimal timing', None), ('Pull at 1:00', 60), ('Pull at 2:00', 120)]:
    value = solve(models['context'], state, threshold)
    policies.append({'Strategy': label, 'Estimated tie probability': value['tie_probability']})
st.dataframe(pd.DataFrame(policies), hide_index=True)
ablated = solve(models['score_clock'], state)
st.write(f"Using only score and clock, the other planner would recommend pulling with {ablated['recommended_pull_seconds']} seconds remaining.")
st.download_button('Download decision table', result['curve'].to_csv(index=False), 'goalie_pull_decisions.csv', 'text/csv')
with st.expander('How the recommendation works'):
    st.write('Multinomial logistic regression estimates five-second scoring outcomes with the goalie in or out. Backward dynamic programming selects the action with the greatest probability of reaching a tie. Once pulled, the goalie stays out until a tie. Pulling is required by 30 seconds remaining.')
    st.write('Shot context stays fixed within a forecast. Recommendations should be recalculated after game changes. Goalie status between shots is inferred. The calculations describe a learned model, and alternative strategies are not validated causal outcomes. High deficits and unusually early pulls have less training support.')
with st.expander('Held-out results'):
    for name in ['test_metrics.csv', 'policy_summary.csv']:
        path = Path('results') / name
        if path.exists():
            st.write(name)
            st.dataframe(pd.read_csv(path), hide_index=True)
