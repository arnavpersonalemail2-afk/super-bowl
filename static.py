import pandas as pd
import xgboost as xgb
import nflreadpy as nfl
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, brier_score_loss

# 1. Load Data (Last 10 seasons for static context)
print("📥 Loading schedule data...")
seasons = list(range(2015, 2025))
games = nfl.load_schedules(seasons).to_pandas()

# 2. Preprocess
games['home_win'] = (games['home_score'] > games['away_score']).astype(int)
# Filter for regular season and postseason games that have scores
data = games.dropna(subset=['spread_line', 'total_line', 'home_win'])

# 3. Training
features_list = ['spread_line', 'total_line']
X = data[features_list]
y = data['home_win']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("🧠 Training Static XGBoost model...")
static_model = xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=3)
static_model.fit(X_train, y_train)

# 4. Evaluate
y_pred_prob = static_model.predict_proba(X_test)[:, 1]
y_pred = (y_pred_prob > 0.5).astype(int)

print(f"✅ Training Complete.")
print(f"📊 Accuracy: {accuracy_score(y_test, y_pred):.2%}")
print(f"📊 Brier Score: {brier_score_loss(y_test, y_pred_prob):.4f}")

static_model.save_model('static_sb_model.json')
print("💾 Static Model saved.")