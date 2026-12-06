"""Local model demo: python -m streamlit run app.py."""
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
from data import LIVE_SCHEMA
from model import saved_model_names
from planner import Situation,recommend

st.set_page_config(page_title='When to pull the goalie',layout='wide')
st.title('When should a team pull its goalie?')
st.caption('COMP 3106 A · Dev Jogalekar · Shot data and expected goals: MoneyPuck.com · Clock exposure: NHL shifts')
st.write('The model chooses timing to maximize the estimated chance of finishing regulation tied or ahead.')


@st.cache_resource
def load_models():
    return {name:joblib.load(Path('results')/f'{name}.joblib')
            for name in saved_model_names('results') if (Path('results')/f'{name}.joblib').exists()}


if not Path('results/context.joblib').exists():
    st.info('Extract the complete project with trained models, or run python main.py train.')
    st.stop()
models=load_models()
if any(getattr(m,'interval_seconds',5)!=1 or not getattr(m,'supports_terminal_states',False)
       or getattr(m,'planner_schema',0)!=3 for m in models.values()):
    st.error('Incompatible models. Extract the complete current project or rebuild and train.')
    st.stop()
with st.sidebar:
    st.header('Current situation')
    seconds=st.slider('Seconds remaining',5,600,180,5)
    deficit=st.selectbox('Goals behind',[1,2,3,4,5])
    shot_diff=st.slider('Five-on-five unblocked attempt differential',-40,40,0)
    xgf=st.slider('Five-on-five xGF percentage',0,100,50)/100
    st.caption('65% means your team generated 65% of the combined five-on-five expected goals.')
    live_enabled=st.checkbox('Use opponent goalie GSAx so far',key='live_enabled')
    gsax=0.
    if live_enabled:
        if 'live' not in models or getattr(models['live'],'live_goalie_schema',0)!=LIVE_SCHEMA:
            st.error('The trained live model is missing. Extract the complete project.')
            st.stop()
        gsax=st.number_input('Opponent goalie current-game GSAx',min_value=-15.,max_value=15.,value=0.,step=.1,key='opponent_gsax')
        st.caption('xG faced minus goals allowed by this goalie this game. Exclude empty nets.')
    st.divider()
    caution_enabled=st.checkbox('Use cautious scoring assumptions',value=False,key='caution_enabled')
    caution_percent=0
    if caution_enabled:
        caution_percent=st.slider('Reduce extra-attacker scoring boost (%)',0,100,25,5,key='caution_percent')
        st.caption('Discount this share of the predicted scoring boost from pulling. The planner recalculates the time. Zero preserves the original model; high settings can favor no pull. This is a chosen sensitivity assumption, not learned calibration.')

profile='live' if live_enabled else 'context'
model=models[profile]
state=Situation(seconds,deficit,shot_diff,xgf,opponent_game_gsax=gsax)
try:
    result=recommend(model,state,caution_percent=caution_percent)
except ValueError as error:
    st.error(str(error))
    st.stop()


def clock(value):
    if value is None:return 'No pull recommended'
    minutes,secs=divmod(int(value),60)
    return f'{minutes}:{secs:02d} remaining'


active_caution=caution_percent>0
cols=st.columns(3)
cols[0].metric('Decision now',result['action_now'])
cols[1].metric('Cautious pull time' if active_caution else 'Model pull time',clock(result['recommended_pull_seconds']))
cols[2].metric('Model estimate for selected plan' if active_caution else 'Estimated chance tied or ahead',f"{result['nonloss_probability']:.1%}")
if active_caution:
    st.caption(f"Original model time: {clock(result['unadjusted_model_pull_seconds'])}. Caution discounts {caution_percent}% of the positive extra-attacker scoring boost and re-optimizes the policy.")
    st.caption('The displayed probability evaluates this plan under the original learned model. The cautious-scenario probability is available in Details. Caution is not a confidence bound or proof that a later pull is better.')
st.caption('Future timing assumes no new goal and unchanged context. Reassess when the game changes.')
if live_enabled and not model.gsax_training_range[0]<=gsax<=model.gsax_training_range[1]:
    st.warning('GSAx is outside the training range; this estimate extrapolates.')
with st.expander('Details and model evidence'):
    st.write(f'Selected model: {profile}. Action comparisons below use the scoring assumptions that selected this plan.')
    st.dataframe(pd.DataFrame({'Action':['Pull now','Wait five seconds, then optimize'],
        'Estimated chance tied or ahead':[result.get('decision_pull_now_probability',result['pull_now_probability']),result.get('decision_wait_then_optimize_probability',result['wait_then_optimize_probability'])]}),hide_index=True)
    st.caption(f"Pulling now minus waiting: {result.get('decision_pull_now_advantage_percentage_points',result['pull_now_advantage_percentage_points']):+.4f} percentage points. This is a model estimate, not a confidence interval.")
    curve=result['curve'].set_index('seconds_left')
    columns=['decision_pull_now_probability','decision_wait_then_optimize_probability'] if active_caution else ['pull_now_probability','wait_then_optimize_probability']
    st.line_chart(curve[columns].sort_index())
    if active_caution:
        st.write(f"Chance under cautious assumptions: {result['cautious_scenario_nonloss_probability']:.1%}. Original-model value difference from its unadjusted optimum: {result['model_estimated_cost_percentage_points']:.3f} percentage points.")
    st.download_button('Download decision table',result['curve'].to_csv(index=False),'goalie_pull_decisions.csv','text/csv')
    st.write('Multinomial logistic regression estimates one-second goal outcomes. Five-second transitions feed backward dynamic programming. Extra-attacker stint duration advances during a pull; an equalizer returns the goalie and play continues. The opponent may pull after falling behind using an empirically estimated first-pull policy.')
    st.write('The model can recommend an early pull or no pull within the remaining window. The optional caution setting reduces scoring uplift under hypothetical assumptions. It does not add learned possession, substitution safety, power plays, personnel changes, overtime or shootouts. See README.md for the data and assumptions.')
    for name in ['test_metrics.csv','policy_summary.csv']:
        path=Path('results')/name
        if path.exists():
            st.write(name)
            st.dataframe(pd.read_csv(path),hide_index=True)
    path=Path('results/evaluation.json')
    if path.exists():
        summary=json.loads(path.read_text())
        st.json({key:summary[key] for key in ['checks','sampled_games','actions_now']})
