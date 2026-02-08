import pandas as pd
import xgboost as xgb
import nflreadpy as nfl
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, brier_score_loss

# 1. Load PBP Data (2010-2024)
print("📥 Loading Play-by-Play data (2010-2024)...")
seasons = list(range(2010, 2025))
pbp = nfl.load_pbp(seasons).to_pandas()

# 2. Data Cleaning & Feature Engineering
print("🛠️  Engineering features...")

# Target: 1 if Home Team eventually won.
pbp['result_binary'] = (pbp['home_score'] > pbp['away_score']).astype(int)

# Use current score from posteam/defteam
pbp['current_home_score'] = pbp.apply(
    lambda x: x['posteam_score'] if x['posteam_type'] == 'home' else x['defteam_score'], axis=1
)
pbp['current_away_score'] = pbp.apply(
    lambda x: x['posteam_score'] if x['posteam_type'] == 'away' else x['defteam_score'], axis=1
)

pbp['home_score_differential'] = pbp['current_home_score'] - pbp['current_away_score']

# Possession feature: 1 if home team has ball, 0 otherwise
pbp['is_home_possession'] = (pbp['posteam_type'] == 'home').astype(int)

# Normalize Spread: We'll use (Away Score - Home Score) projected
# This means a NEGATIVE spread line means the Home team is favored (standard betting)
pbp['spread_betting'] = -pbp['spread_line']

features_list = [
    'game_seconds_remaining',
    'home_score_differential',
    'down',
    'ydstogo',
    'yardline_100',
    'spread_betting',
    'is_home_possession',
    'home_timeouts_remaining',
    'away_timeouts_remaining'
]

pbp_clean = pbp.dropna(subset=features_list + ['result_binary'])

X = pbp_clean[features_list]
y = pbp_clean['result_binary']

# 3. Training
print("🧠 Training XGBoost model...")
dynamic_model = xgb.XGBClassifier(
    objective='binary:logistic',
    n_estimators=500,
    learning_rate=0.03,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8
)
dynamic_model.fit(X, y)

# 4. SANITY CHECK
print("🩺 Performing Sanity Check...")
def check_prob(h_diff, spread):
    # Test case: Mid 3rd Quarter (1800s), 1st & 10 at 75, Home possession
    test_f = pd.DataFrame([[1800, h_diff, 1, 10, 75, spread, 1, 3, 3]], columns=features_list)
    return dynamic_model.predict_proba(test_f)[0][1]

p_tied = check_prob(0, -3.5) # Pats favored
p_trailing = check_prob(-9, -3.5)
p_leading = check_prob(7, -3.5)

print(f"Prob (Tied): {p_tied:.1%}")
print(f"Prob (-9): {p_trailing:.1%}")
print(f"Prob (+7): {p_leading:.1%}")

if p_trailing < p_tied < p_leading:
    print("✅ Logic Check Passed: Probability scales with score.")
    dynamic_model.save_model('dynamic_live_model.json')
    print("💾 Model saved.")
else:
    print("❌ Logic Check FAILED: Model is making illogical predictions. Check feature engineering.")