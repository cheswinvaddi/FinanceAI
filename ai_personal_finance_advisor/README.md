# AI Personal Finance Advisor

An end-to-end machine learning application that analyzes financial transactions, categorizes spending, predicts future expenses, and provides smart budgeting suggestions.

## Features
- **Transaction Upload**: Upload your bank statements natively via CSV.
- **Expense Categorization**: Automatically categorizes transactions using a machine learning classifier.
- **Spending Analytics**: Visualize where your money goes with interactive charts.
- **Expense Prediction**: Time-series forecasting to predict your spending for the next month.
- **Anomaly Detection**: Receive alerts for unusual or exceptionally high transactions.
- **Budget Recommendations**: Smart tips based on your spending history.

## Project Structure
- `data/`: Contains sample and uploaded transaction datasets.
- `models/`: Saved, pre-trained machine learning models.
- `notebooks/`: Jupyter notebooks for exploratory data analysis.
- `src/`: Source code for data preprocessing, feature engineering, and model training.
- `app/`: Streamlit web dashboard application.

## Setup Instructions
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Generate sample data (if you don't have your own CSV):
   ```bash
   python data/generate_sample_data.py
   ```
3. Train the machine learning models:
   ```bash
   python src/train_model.py
   ```
4. Run the Streamlit dashboard:
   ```bash
   streamlit run app/streamlit_app.py
   ```
