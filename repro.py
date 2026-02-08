import pandas as pd
import xgboost as xgb
import numpy as np

model = xgb.XGBClassifier()
model.load_model('dynamic_live_model.json')

def get_prob(h_score, a_score, qtr, time, possession, spread):
    m, s = map(int, time.split(':'))
    sec_rem = ((4 - min(qtr, 4)) * 900) + (m * 60 + s)
    diff = h_score - a_score
    is_h_pos = 1 if possession == "Patriots" else 0
    
    features = pd.DataFrame([[
        sec_rem, diff, 1, 10, 75, spread, is_h_pos, 3, 3
    ]], columns=[
        'game_seconds_remaining', 'home_score_differential', 'down', 'ydstogo', 'yardline_100', 
        'spread_betting', 'is_home_possession', 'home_timeouts_remaining', 'away_timeouts_remaining'
    ])
    return model.predict_proba(features)[0][1]

print("--- Testing Spread Impact ---")
print(f"Spread +7, 0-0, Q3: {get_prob(0, 0, 3, '15:00', 'Patriots', 7.0):.1%}")
print(f"Spread 0, 0-0, Q3: {get_prob(0, 0, 3, '15:00', 'Patriots', 0.0):.1%}")
print(f"Spread -7, 0-0, Q3: {get_prob(0, 0, 3, '15:00', 'Patriots', -7.0):.1%}")

print("\n--- Testing Score Impact ---")
print(f"Spread 3.5, +7 Lead, Q3: {get_prob(7, 0, 3, '15:00', 'Patriots', 3.5):.1%}")
print(f"Spread 3.5, Tied, Q3: {get_prob(0, 0, 3, '15:00', 'Patriots', 3.5):.1%}")
print(f"Spread 3.5, -9 Trailing, Q3: {get_prob(0, 9, 3, '15:00', 'Patriots', 3.5):.1%}")

print("\n--- Testing Possession Impact ---")
print(f"Pats Possession, Tied, Q3: {get_prob(0, 0, 3, '15:00', 'Patriots', 3.5):.1%}")
print(f"Hawks Possession, Tied, Q3: {get_prob(0, 0, 3, '15:00', 'Seahawks', 3.5):.1%}")
