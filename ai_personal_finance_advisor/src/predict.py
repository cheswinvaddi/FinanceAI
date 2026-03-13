import pickle
import os
import pandas as pd

def load_model(model_path):
    """Load a trained model from disk."""
    if os.path.exists(model_path):
        with open(model_path, 'rb') as f:
            return pickle.load(f)
    return None

def predict_categories(merchants):
    """Predict categories for a list of retail merchants."""
    model = load_model('models/classifier.pkl')
    if model is None:
        return ['Unknown'] * len(merchants)
        
    return model.predict(merchants)

def detect_anomalies(amounts):
    """Predict if spending amounts are anomalous (-1) or normal (1)."""
    model = load_model('models/anomaly_detector.pkl')
    if model is None or len(amounts) == 0:
        return [1] * len(amounts)
        
    df = pd.DataFrame({'amount': amounts})
    return model.predict(df[['amount']])

def predict_next_month_expenses():
    """Forecast the expenses for the next month."""
    model = load_model('models/forecaster.pkl')
    if model is None:
        return 0.0
        
    try:
        forecast = model.forecast(steps=1)
        if isinstance(forecast, pd.Series):
            return forecast.iloc[0]
        return forecast[0]
    except Exception as e:
        print(f"Error making forecast: {e}")
        return 0.0
