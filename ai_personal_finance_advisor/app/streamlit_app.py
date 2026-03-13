import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

# Add src to python path for imports
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'src'))

from preprocessing import load_data, clean_data, filter_expenses
from feature_engineering import engineer_features
from predict import predict_categories, detect_anomalies, predict_next_month_expenses

st.set_page_config(page_title="AI Personal Finance Advisor", layout="wide", page_icon="💰")

st.title("💰 AI Personal Finance Advisor")
st.markdown("Analyze your spending, get smart budget recommendations, and predict future expenses using Machine Learning.", unsafe_allow_html=True)

# --- File Uploader ---
st.sidebar.header("Data Source")
uploaded_file = st.sidebar.file_uploader("Upload your transactions (CSV)", type="csv")

if uploaded_file is not None:
    df_raw = pd.read_csv(uploaded_file)
    st.sidebar.success("File uploaded successfully!")
else:
    st.sidebar.info("Using default sample dataset.")
    default_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'transactions.csv')
    df_raw = load_data(default_path)

if df_raw is None or df_raw.empty:
    st.error("No data available. Please generate the sample dataset or upload a CSV.")
    st.stop()

# --- Process Data ---
with st.spinner("Processing data with AI..."):
    df_clean = clean_data(df_raw)
    df = engineer_features(df_clean)
    
    # Predict category if missing
    if 'category' not in df.columns:
        df['category'] = predict_categories(df['merchant'])
        
    df_exp = filter_expenses(df)
    
    # Anomaly Detection
    df_exp['is_anomaly'] = detect_anomalies(df_exp['amount'])
    
    # Pre-compute metrics
    if not df_exp.empty:
        total_spend = df_exp['amount'].sum()
        if 'month_year' not in df_exp.columns:
            df_exp['month_year'] = df_exp['date'].dt.to_period('M')
        unique_months = df_exp['month_year'].nunique()
        avg_monthly = total_spend / unique_months if unique_months > 0 else total_spend
        anomalies_count = (df_exp['is_anomaly'] == -1).sum()
    else:
        total_spend = avg_monthly = anomalies_count = 0

next_month_pred = predict_next_month_expenses()

st.header("Dashboard Overview")

# Top Level Metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Tracked Spend", f"${total_spend:,.2f}")
col2.metric("Avg Monthly Spend", f"${avg_monthly:,.2f}")
col3.metric("Predicted Next Month", f"${next_month_pred:,.2f}")
col4.metric("Unusual Transactions", anomalies_count)

st.markdown("---")

# Visualizations Row 1
if not df_exp.empty:
    col_v1, col_v2 = st.columns(2)

    with col_v1:
        st.subheader("Spending by Category")
        cat_spend = df_exp.groupby('category')['amount'].sum().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(x=cat_spend.values, y=cat_spend.index, ax=ax, palette='viridis')
        ax.set_xlabel("Amount ($)")
        ax.set_ylabel("")
        st.pyplot(fig)

    with col_v2:
        st.subheader("Monthly Spending Trend")
        monthly_trend = df_exp.groupby('month_year')['amount'].sum().reset_index()
        monthly_trend['month_year_str'] = monthly_trend['month_year'].astype(str)
        
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        sns.lineplot(data=monthly_trend, x='month_year_str', y='amount', marker='o', ax=ax2, color='coral')
        plt.xticks(rotation=45)
        ax2.set_xlabel("")
        ax2.set_ylabel("Total Spend ($)")
        st.pyplot(fig2)

st.markdown("---")

# Bottom Section
col_b1, col_b2 = st.columns(2)

with col_b1:
    st.subheader("🚨 Anomaly Alerts")
    st.markdown("These transactions are unusually high compared to your typical spending patterns:")
    if not df_exp.empty:
        anomalies = df_exp[df_exp['is_anomaly'] == -1][['date', 'merchant', 'category', 'amount']]
        if not anomalies.empty:
            st.dataframe(anomalies.sort_values(by='amount', ascending=False).head(10), use_container_width=True)
        else:
            st.success("No unusual spending detected!")

with col_b2:
    st.subheader("💡 Smart Budget Recommendations")
    
    if not df_exp.empty:
        top_cat = cat_spend.index[0] if not cat_spend.empty else "None"
        top_cat_amount = cat_spend.iloc[0] if not cat_spend.empty else 0
        top_cat_pct = (top_cat_amount / total_spend * 100) if total_spend > 0 else 0
        
        st.info(f"**Reduce {top_cat} Spending**: It accounts for {top_cat_pct:.1f}% of your total expenses. A 10% cut saves you ${(top_cat_amount*0.1):.2f}.")
        
        if next_month_pred > avg_monthly:
            st.warning(f"**Upcoming High Expenses**: We predict your next month's spending (${next_month_pred:.2f}) will exceed your historical average. Consider deferring non-essential purchases.")
        else:
            st.success("Great job! Your spending is projected to stay below your historical average next month.")
            
        st.write(f"**Anomaly Tip**: You have **{anomalies_count}** unusually large transactions. Tracking and preventing these alone can boost your savings.")

st.markdown("---")
with st.expander("View Recent Transactions Data"):
    st.dataframe(df_raw.sort_values(by='date', ascending=False).head(100), use_container_width=True)
