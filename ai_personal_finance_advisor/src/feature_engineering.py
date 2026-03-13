import pandas as pd

def add_time_features(df):
    """Add time-based features from the date column."""
    if 'date' not in df.columns:
        return df
        
    df_features = df.copy()
    df_features['year'] = df_features['date'].dt.year
    df_features['month'] = df_features['date'].dt.month
    df_features['day'] = df_features['date'].dt.day
    df_features['day_of_week'] = df_features['date'].dt.dayofweek
    df_features['is_weekend'] = df_features['day_of_week'].isin([5, 6]).astype(int)
    
    return df_features

def add_merchant_features(df):
    """Add features based on the merchant frequency."""
    if 'merchant' not in df.columns:
        return df
        
    df_features = df.copy()
    
    merchant_counts = df_features['merchant'].value_counts().to_dict()
    df_features['merchant_freq'] = df_features['merchant'].map(merchant_counts)
    
    return df_features

def engineer_features(df):
    """Run all feature engineering steps."""
    if df is None or df.empty:
        return df
        
    df = add_time_features(df)
    df = add_merchant_features(df)
    return df
