import streamlit as st
import pandas as pd
import xgboost as xgb
import requests
import numpy as np

st.set_page_config(page_title="Super Bowl Tracker", layout="wide", page_icon="🏈")


# Load Models
@st.cache_resource
def load_dynamic_model():
    model = xgb.XGBClassifier()
    model.load_model('dynamic_live_model.json')
    return model

@st.cache_resource
def load_static_model():
    model = xgb.XGBClassifier()
    model.load_model('static_sb_model.json')
    return model

dynamic_model = load_dynamic_model()
static_model = load_static_model()

# Header
st.title("🏈 Super Bowl LX Live Win Predictor")
st.markdown("---")

# Sidebar: Live Sync
st.sidebar.header("Data Source")
sync_btn = st.sidebar.button("🔄 Sync Live ESPN Score")

# Default values initialization
if 'h_score' not in st.session_state:
    st.session_state.update({
        'h_score': 0, 
        'a_score': 0, 
        'qtr': 1, 
        'possession': 'Patriots',
        'h_timeouts': 3,
        'a_timeouts': 3,
        'time_left_str': "15:00",
        'down': 1,
        'dist': 10,
        'yrdline': 75
    })

if sync_btn:
    try:
        res = requests.get("https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard").json()
        game = res['events'][0]['competitions'][0]
        
        home_team = next(c for c in game['competitors'] if c['homeAway'] == 'home')
        away_team = next(c for c in game['competitors'] if c['homeAway'] == 'away')
        
        # Scores & Timeouts
        st.session_state.h_score = int(home_team['score'])
        st.session_state.a_score = int(away_team['score'])
        st.session_state.h_timeouts = int(home_team.get('timeoutsRemaining', 3))
        st.session_state.a_timeouts = int(away_team.get('timeoutsRemaining', 3))
        
        # Clock & Quarter
        status = game['status']['type']
        st.session_state.qtr = int(status.get('period', 1))
        display_clock = game['status']['displayClock']
        if display_clock and ":" in display_clock:
            st.session_state.time_left_str = display_clock
        
        # Situation (Down, Distance, Yardline, Possession)
        situation = game.get('situation', {})
        st.session_state.down = int(situation.get('down', 1))
        st.session_state.dist = int(situation.get('distance', 10))
        # Note: yardLine in API is yards to go or position. We use distance to goal (yardline_100).
        # We'll try to use yardLine directly if it looks like distance to goal.
        st.session_state.yrdline = int(situation.get('yardLine', 75))
        
        pos_id = situation.get('possession')
        if pos_id:
            if pos_id == home_team['team']['id']:
                st.session_state.possession = "Patriots"
            elif pos_id == away_team['team']['id']:
                st.session_state.possession = "Seahawks"

        st.sidebar.success(f"Synced: {status['detail']}")
        st.rerun()
    except Exception as e:
        st.sidebar.error(f"Sync failed: {e}. Using manual/cached values.")

# Main Inputs
col1, col2, col3, col4 = st.columns(4)

with col1:
    h_score = st.number_input("Patriots Score", min_value=0, key="h_score")
    h_timeouts = st.slider("Patriots Timeouts Left", 0, 3, key="h_timeouts")
    spread_input = st.number_input("Pre-game Spread (e.g., -3.5 for Pats favored)", value=-3.5, help="Standard betting: Negative means Patriots are favored.")

with col2:
    a_score = st.number_input("Seahawks Score", min_value=0, key="a_score")
    a_timeouts = st.slider("Seahawks Timeouts Left", 0, 3, key="a_timeouts")
    total_line = st.number_input("Over/Under", value=48.5)

with col3:
    qtr = st.selectbox("Quarter", [1, 2, 3, 4, 5], key="qtr")
    time_left_str = st.text_input("Time in Quarter (MM:SS)", key="time_left_str")
    possession = st.radio("Team with Possession", ["Patriots", "Seahawks"], key="possession")
    
    # Calculation for Prediction Model
    try:
        m, s = map(int, time_left_str.split(':'))
        sec_rem = ((4 - min(qtr, 4)) * 900) + (m * 60 + s)
    except:
        sec_rem = 1800

with col4:
    down = st.number_input("Down", 1, 4, key="down")
    dist = st.number_input("Distance", 1, 99, key="dist")
    yrdline = st.number_input("Yardline (100 = own 1yd, 1 = opp 1yd)", 1, 99, key="yrdline")

# Prediction Logic
diff = h_score - a_score
is_home_possession = 1 if possession == "Patriots" else 0

# Feature names MUST match dynamic.py exactly
features = pd.DataFrame([[
    sec_rem, diff, down, dist, yrdline, spread_input, is_home_possession, h_timeouts, a_timeouts
]], columns=[
    'game_seconds_remaining', 'home_score_differential', 'down', 'ydstogo', 'yardline_100', 
    'spread_betting', 'is_home_possession', 'home_timeouts_remaining', 'away_timeouts_remaining'
])

st.markdown("---")
st.markdown("### 📈 Live Win Probability")
st.info("💡 If results look illogical, try refreshing the page to clear the model cache.")

if st.button("Calculate Odds (Run Prediction)"):
    # Get probability of class 1 (Home Win)
    prob = dynamic_model.predict_proba(features)[0][1]
    clean_prob = float(np.clip(prob, 0.0, 1.0))

    # Static prediction for comparison (requires spread_line in static model)
    # Note: Static model was trained on spread_line (Home - Away).
    # If spread_input is -3.5 (Pats favored), spread_line is +3.5.
    static_spread = -spread_input 
    static_features = pd.DataFrame([[static_spread, total_line]], columns=['spread_line', 'total_line'])
    static_prob = static_model.predict_proba(static_features)[0][1]

    m1, m2 = st.columns(2)
    m1.metric(label="Patriots Win Prob", value=f"{clean_prob:.1%}", delta=f"{(clean_prob - static_prob):.1%} vs Pre-game")
    m2.metric(label="Seahawks Win Prob", value=f"{(1-clean_prob):.1%}")

    st.progress(clean_prob)

    if clean_prob > 0.8:
        st.success("Patriots are in control!")
        if clean_prob > 0.95:
            st.balloons()
    elif clean_prob < 0.2:
        st.warning("Seahawks have the momentum!")