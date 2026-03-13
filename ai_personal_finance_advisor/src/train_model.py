import os
import pickle
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings('ignore')

from preprocessing import load_data, clean_data, filter_expenses
from feature_engineering import engineer_features

def train_classifier(df):
    """Train the expense classification model."""
    print("Training categorization model...")
    df_exp = filter_expenses(df)
    
    if df_exp.empty:
        print("Not enough expense data to train classifier.")
        return None
        
    X = df_exp['merchant']
    y = df_exp['category']
    
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2))),
        ('clf', RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    
    pipeline.fit(X, y)
    print(f"Classifier trained on {len(X)} records.")
    return pipeline

def train_anomaly_detector(df):
    """Train the anomaly detection model on expense amounts."""
    print("Training anomaly detection model...")
    df_exp = filter_expenses(df)
    
    if df_exp.empty:
        print("Not enough expense data to train anomaly detector.")
        return None
        
    X = df_exp[['amount']].fillna(0)
    
    iso_forest = IsolationForest(contamination=0.02, random_state=42)
    iso_forest.fit(X)
    
    print("Anomaly detector trained.")
    return iso_forest

def train_forecaster(df):
    """Train a time series model for expense forecasting."""
    print("Training forecasting model...")
    df_exp = filter_expenses(df).copy()
    
    if df_exp.empty:
        print("Not enough expense data to train forecaster.")
        return None
        
    df_exp['month_year'] = df_exp['date'].dt.to_period('M')
    monthly_expenses = df_exp.groupby('month_year')['amount'].sum().reset_index()
    monthly_expenses['date'] = monthly_expenses['month_year'].dt.to_timestamp()
    monthly_expenses = monthly_expenses.set_index('date')
    
    try:
        model = ARIMA(monthly_expenses['amount'], order=(1, 1, 1))
        model_fit = model.fit()
        print("Forecaster trained.")
        return model_fit
    except Exception as e:
        print(f"Error training forecaster: {e}")
        return None

def train_and_save_models():
    """Main function to train all models and save them to disk."""
    os.makedirs('models', exist_ok=True)
    
    df = load_data('data/transactions.csv')
    if df is None:
        print("Error: Could not load data.")
        return
        
    df_clean = clean_data(df)
    df_features = engineer_features(df_clean)
    
    classifier = train_classifier(df_features)
    anomaly_detector = train_anomaly_detector(df_features)
    forecaster = train_forecaster(df_features)
    
    if classifier:
        with open('models/classifier.pkl', 'wb') as f:
            pickle.dump(classifier, f)
            
    if anomaly_detector:
        with open('models/anomaly_detector.pkl', 'wb') as f:
            pickle.dump(anomaly_detector, f)
            
    if forecaster:
        with open('models/forecaster.pkl', 'wb') as f:
            pickle.dump(forecaster, f)
            
    print("All models successfully trained and saved into models/ directory.")

if __name__ == "__main__":
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    train_and_save_models()
