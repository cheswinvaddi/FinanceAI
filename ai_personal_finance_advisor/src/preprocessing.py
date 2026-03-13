import pandas as pd
import numpy as np

def load_data(file_path):
    """Load transaction data from a CSV file."""
    try:
        df = pd.read_csv(file_path)
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def clean_data(df):
    """Clean the transaction data (handle missing values, correct types)."""
    if df is None or df.empty:
        return pd.DataFrame()
        
    df_clean = df.copy()
    
    # 1. Handle missing values
    df_clean = df_clean.dropna(subset=['amount', 'date', 'merchant'])
    
    # 2. Correct data types
    df_clean['date'] = pd.to_datetime(df_clean['date'])
    df_clean['amount'] = pd.to_numeric(df_clean['amount'], errors='coerce')
    df_clean['merchant'] = df_clean['merchant'].astype(str)
    
    # Drop any new NaNs from conversion
    df_clean = df_clean.dropna(subset=['amount'])
    
    return df_clean

def filter_expenses(df):
    """Filter out non-expense transactions like Income."""
    i_mask = df.get('category', pd.Series(dtype='object')) != 'Income'
    return df[i_mask].copy()
