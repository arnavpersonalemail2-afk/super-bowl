from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import xgboost as xgb
import requests
import numpy as np

app = FastAPI(title="Super Bowl Win Prob API")

# Load Models
dynamic_model = xgb.XGBClassifier()
dynamic_model.load_model('dynamic_live_model.json')

static_model = xgb.XGBClassifier()
static_model.load_model('static_sb_model.json')

class PredictionInput(BaseModel):
    h_score: int
    a_score: int
    qtr: int
    time_left: str  # MM:SS
    possession: str # "Patriots" or "Seahawks"
    spread: float   # e.g., -3.5 for Pats favored
    h_timeouts: int = 3
    a_timeouts: int = 3
    down: int = 1
    dist: int = 10
    yrdline: int = 75

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(data: PredictionInput):
    try:
        # 1. Feature Engineering
        m, s = map(int, data.time_left.split(':'))
        sec_rem = ((4 - min(data.qtr, 4)) * 900) + (m * 60 + s)
        diff = data.h_score - data.a_score
        is_h_pos = 1 if data.possession == "Patriots" else 0
        
        # 2. Dynamic Prediction using NumPy (Faster/Lighter than Pandas)
        feature_values = np.array([[
            sec_rem, diff, data.down, data.dist, data.yrdline, data.spread, is_h_pos, data.h_timeouts, data.a_timeouts
        ]], dtype=np.float32)
        
        prob = float(dynamic_model.predict_proba(feature_values)[0][1])
        
        return {
            "patriots_win_prob": round(prob, 4),
            "seahawks_win_prob": round(1 - prob, 4),
            "situation": {
                "score": f"Pats {data.h_score} - Hawks {data.a_score}",
                "sec_remaining": sec_rem
            }
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/sync-predict")
def sync_predict():
    try:
        # 1. Fetch from ESPN
        res = requests.get("https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard").json()
        game = res['events'][0]['competitions'][0]
        
        home_team = next(c for c in game['competitors'] if c['homeAway'] == 'home')
        away_team = next(c for c in game['competitors'] if c['homeAway'] == 'away')
        
        h_score = int(home_team['score'])
        a_score = int(away_team['score'])
        h_timeouts = int(home_team.get('timeoutsRemaining', 3))
        a_timeouts = int(away_team.get('timeoutsRemaining', 3))
        
        status = game['status']['type']
        qtr = int(status.get('period', 1))
        display_clock = game['status']['displayClock']
        
        situation = game.get('situation', {})
        down = int(situation.get('down', 1))
        dist = int(situation.get('distance', 10))
        yrdline = int(situation.get('yardLine', 75))
        
        possession = "Patriots" # Default
        pos_id = situation.get('possession')
        if pos_id == away_team['team']['id']:
            possession = "Seahawks"
            
        m, s = map(int, display_clock.split(':')) if ":" in display_clock else (15, 0)
        sec_rem = ((4 - min(qtr, 4)) * 900) + (m * 60 + s)
        
        # 2. Predict using NumPy
        feature_values = np.array([[
            sec_rem, h_score - a_score, down, dist, yrdline, -3.5, 1 if possession == "Patriots" else 0, h_timeouts, a_timeouts
        ]], dtype=np.float32)
        
        prob = float(dynamic_model.predict_proba(feature_values)[0][1])
        
        return {
            "status": status['detail'],
            "patriots_win_prob": round(prob, 4),
            "seahawks_win_prob": round(1 - prob, 4),
            "data": {
                "pats_score": h_score,
                "hawks_score": a_score,
                "qtr": qtr,
                "clock": display_clock,
                "possession": possession,
                "down": down,
                "distance": dist,
                "yardline": yrdline
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ESPN Sync/Predict Failed: {str(e)}")
