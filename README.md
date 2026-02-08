# 🏈 Super Bowl LX Win Prob Predictor

A data-driven machine learning application to predict the win probability of the New England Patriots vs. the Seattle Seahawks in Super Bowl LX.

## 🚀 Quick Start

### 1. Installation
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Dashboard
Launch the live interactive Streamlit dashboard:
```bash
streamlit run tracker.py
```

### 3. Run the API Locally
Expose the model as a REST API:
```bash
uvicorn main:app --reload
```

---

## 🔗 How to Integrate

You can consume the win probability model in your own apps or scripts via the REST API.

### Manual Prediction (JSON)
Send a POST request with the current game state:

**Python:**
```python
import requests

url = "http://localhost:8000/predict"
payload = {
    "h_score": 7,
    "a_score": 0,
    "qtr": 3,
    "time_left": "10:30",
    "possession": "Patriots",
    "spread": -3.5
}
response = requests.post(url, json=payload)
print(response.json())
```

### ESPN Live Sync Prediction
Get the live win probability directly from current ESPN scores:

**GET:** `http://localhost:8000/sync-predict`

---

## ☁️ Deployment (Render)

Render is the recommended way to host this API as it handles the machine learning dependencies better than Vercel.

1. **GitHub**: Push your code to a GitHub repository.
2. **Render**: 
   - Go to [dashboard.render.com](https://dashboard.render.com).
   - Click **New** > **Blueprint**.
   - Connect your GitHub repo.
   - Render will use the included `render.yaml` to automatically configure and deploy.
3. Your API will be live at `https://your-app-name.onrender.com`.

---

## 🧠 Model Details
- **Training Data**: 15 years of NFL Play-by-Play data (2010-2024).
- **Architecture**: XGBoost Classifier.
- **Features**: Seconds remaining, score differential, down, distance, yardline, betting spread, possession, and timeouts.
