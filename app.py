"""Local model demo: python -m streamlit run app.py."""
from pathlib import Path
import joblib
import altair as alt
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

if get_script_run_ctx(suppress_warning=True) is None:
    raise SystemExit('This project uses the GUI. Start it with: python -m streamlit run app.py')

from data import LIVE_SCHEMA
from model import saved_model_names
from planner import Situation,recommend

st.set_page_config(page_title='When to pull the goalie',layout='wide')
st.title('When should a team pull its goalie?')
st.write('The model chooses timing to maximize the estimated chance of finishing regulation tied or ahead.')


APP_DIR=Path(__file__).resolve().parent
MODEL_DIR=next((folder for folder in [APP_DIR/'model_context',APP_DIR/'results']
                if (folder/'context.joblib').is_file()),APP_DIR/'model_context')


@st.cache_resource
def load_models(model_dir):
    folder=Path(model_dir)
    return {name:joblib.load(folder/f'{name}.joblib')
            for name in saved_model_names(folder) if (folder/f'{name}.joblib').exists()}


if not (MODEL_DIR/'context.joblib').exists():
    st.info('The trained models are missing. Download and extract the complete project, including its model folder.')
    st.stop()
models=load_models(str(MODEL_DIR))
if any(getattr(m,'interval_seconds',5)!=1 or not getattr(m,'supports_terminal_states',False)
       or getattr(m,'planner_schema',0)!=3 for m in models.values()):
    st.error('Incompatible models. Extract the complete current project or rebuild and train.')
    st.stop()
with st.sidebar:
    st.header('Current situation')
    seconds=st.number_input('Seconds remaining',min_value=1,max_value=600,value=180,step=1,key='seconds_left',help='Enter whole seconds from 1 to 600; 292 means 4:52 remaining.')
    st.markdown(f'**Game clock:** {seconds//60}:{seconds%60:02d} remaining')
    deficit=st.selectbox('Goals behind',[1,2,3,4,5])
    shot_diff=st.slider('Five-on-five unblocked attempts (your team − opponent)',-40,40,0,format='%+d',help='Positive favors your team: +40 means 40 more attempts for your team; −40 means 40 more for the opponent. Better five-on-five play can favor waiting longer before pulling.')
    xgf=st.slider('Five-on-five xGF percentage',0,100,50,help='Your team’s share of combined five-on-five expected goals. For example, 65 means 65%.')/100
    live_enabled=st.checkbox('Use opponent goalie GSAx so far',key='live_enabled')
    gsax=0.
    if live_enabled:
        if 'live' not in models or getattr(models['live'],'live_goalie_schema',0)!=LIVE_SCHEMA:
            st.error('The trained live model is missing. Extract the complete project.')
            st.stop()
        gsax=st.number_input('Opponent goalie current-game GSAx',min_value=-15.,max_value=15.,value=0.,step=.1,key='opponent_gsax',help='Expected goals faced minus goals allowed by this goalie this game. Exclude empty nets.')
    st.divider()
    caution_enabled=st.checkbox('Use cautious scoring assumptions',value=False,key='caution_enabled')
    caution_percent=0
    if caution_enabled:
        caution_percent=st.slider('Reduce extra-attacker scoring boost (%)',0,100,25,5,key='caution_percent',help='Discount this share of the positive extra-attacker scoring boost, then recalculate timing. This is a sensitivity assumption, not a learned correction.')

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
if live_enabled and not model.gsax_training_range[0]<=gsax<=model.gsax_training_range[1]:
    st.warning('GSAx is outside the training range; this estimate extrapolates.')
with st.expander('Model info'):
    st.write('**Data sources:** [MoneyPuck](https://moneypuck.com/data.htm) supplies shot data and expected goals for 2018–19 through 2024–25.')
    st.write('**1. Estimate what happens next.** A multinomial logistic regression model uses the score, time remaining, shot differential, xGF share and, when enabled, opponent goalie GSAx. It turns weighted combinations of these inputs into three probabilities that add up to 100%: your team scores, the opponent scores, or neither scores in the next second. It estimates these with the goalie in and out.')
    st.write('**2. Find the best pull time.** The planner compares pulling with waiting in five-second steps, choosing the plan with the highest estimated chance of finishing regulation tied or ahead')

    st.markdown('**Assumptions:**\n\n'
                '- Future pull times assume no new goal and unchanged shot differential, xGF share and GSAx.\n'
                '- Once pulled, the goalie stays out while trailing and returns after an equalizer.\n'
                '- The forecast covers five-on-five and six-on-five regulation play. Power plays, changing possession, overtime and shootouts are excluded.')
    if active_caution:
        st.write(f'**Caution:** The scoring boost is reduced by {caution_percent}%. The main probability evaluates the chosen plan using the original model; the chart compares choices using the cautious assumptions.')

    st.subheader('Optimal Pull time')
    columns=['decision_pull_now_probability','decision_wait_then_optimize_probability'] if active_caution else ['pull_now_probability','wait_then_optimize_probability']
    curve=result['curve'][['seconds_left',*columns]].rename(columns={columns[0]:'Pull now',columns[1]:'Wait, then check again'})
    curve['Time remaining']=curve['seconds_left'].map(lambda value:f'{int(value)//60}:{int(value)%60:02d}')
    chart_data=curve.melt(id_vars=['seconds_left','Time remaining'],var_name='Choice',value_name='Probability')
    # Anchor percentages at zero and keep the full range of both forecasts visible.
    upper=min(1.,max(.05,float(chart_data['Probability'].max())*1.1))
    lines=alt.Chart(chart_data).mark_line(strokeWidth=3,point=len(curve)==1).encode(
        x=alt.X('seconds_left:Q',title='Time remaining in regulation',
                scale=alt.Scale(domain=[0,seconds],reverse=True),
                axis=alt.Axis(values=sorted({0,seconds,*range(30,seconds,30)}),
                              labelExpr="floor(datum.value / 60) + ':' + (datum.value % 60 < 10 ? '0' : '') + datum.value % 60",
                              labelOverlap=True)),
        y=alt.Y('Probability:Q',title='Chance tied or ahead',
                scale=alt.Scale(domain=[0,upper]),axis=alt.Axis(format='.0%')),
        color=alt.Color('Choice:N',title=None,sort=['Pull now','Wait, then check again'],
                        scale=alt.Scale(domain=['Pull now','Wait, then check again'],range=['#c43e4f','#2878b5']),
                        legend=alt.Legend(orient='bottom')),
        tooltip=[alt.Tooltip('Time remaining:N'),alt.Tooltip('Choice:N'),alt.Tooltip('Probability:Q',format='.2%',title='Chance tied or ahead')])
    chart=lines
    pull_at=result['recommended_pull_seconds']
    if pull_at is not None:
        marker=alt.Chart(alt.Data(values=[{'seconds_left':pull_at,'Recommendation':clock(pull_at)}])).mark_rule(color='#666666',strokeDash=[5,5]).encode(
            x='seconds_left:Q',tooltip=[alt.Tooltip('Recommendation:N',title='Recommended pull')])
        chart=lines+marker
    st.altair_chart(chart.properties(height=320),width='stretch')
