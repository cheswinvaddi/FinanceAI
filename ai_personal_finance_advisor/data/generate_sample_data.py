import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import os

def generate_transactions(num_records=1000):
    np.random.seed(42)
    random.seed(42)

    categories = {
        'Food': ['Supermarket', 'Restaurant', 'Coffee Shop', 'Fast Food', 'Grocery Store'],
        'Transport': ['Gas Station', 'Uber', 'Subway', 'Train Ticket', 'Bus Fare'],
        'Bills': ['Electricity', 'Water', 'Internet', 'Phone', 'Rent'],
        'Shopping': ['Amazon', 'Clothing Store', 'Electronics', 'Bookstore'],
        'Entertainment': ['Movie Theater', 'Netflix', 'Spotify', 'Concert'],
        'Health': ['Pharmacy', 'Gym', 'Doctor'],
        'Income': ['Salary', 'Freelance', 'Dividend']
    }

    # Generate dates over the last year
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365)
    
    dates = [start_date + timedelta(days=random.randint(0, 365)) for _ in range(num_records)]
    dates.sort()

    data = []
    
    # Add regular monthly bills and income
    current_date = start_date
    while current_date <= end_date:
        # Salary
        data.append({
            'date': current_date.replace(day=1).strftime('%Y-%m-%d'),
            'amount': round(random.uniform(4000, 5000), 2),
            'merchant': 'Employer Inc',
            'category': 'Income'
        })
        # Rent
        data.append({
            'date': current_date.replace(day=2).strftime('%Y-%m-%d'),
            'amount': round(random.uniform(1200, 1500), 2),
            'merchant': 'Landlord LLC',
            'category': 'Bills'
        })
        # Utilities
        data.append({
            'date': current_date.replace(day=5).strftime('%Y-%m-%d'),
            'amount': round(random.uniform(100, 200), 2),
            'merchant': 'City Utilities',
            'category': 'Bills'
        })
        # Subscription
        data.append({
            'date': current_date.replace(day=15).strftime('%Y-%m-%d'),
            'amount': 15.99,
            'merchant': 'Netflix',
            'category': 'Entertainment'
        })
        current_date += timedelta(days=30)
    
    # Generate random daily transactions
    for _ in range(num_records):
        cat = random.choice(list(categories.keys()))
        while cat == 'Income' or cat == 'Bills': # keep bills and income mostly regular
            cat = random.choice(list(categories.keys()))
            
        merchant = random.choice(categories[cat])
        
        # Determine amount based on category
        if cat == 'Food':
            amount = round(random.uniform(5, 100), 2)
        elif cat == 'Transport':
            amount = round(random.uniform(2, 60), 2)
        elif cat == 'Shopping':
            amount = round(random.uniform(20, 300), 2)
        elif cat == 'Entertainment':
            amount = round(random.uniform(10, 150), 2)
        elif cat == 'Health':
            amount = round(random.uniform(15, 200), 2)
        else:
            amount = round(random.uniform(10, 50), 2)
            
        # Add some anomalies (very high expenses)
        if random.random() < 0.02: # 2% chance of anomaly
            amount = round(random.uniform(500, 2000), 2)
            
        data.append({
            'date': random.choice(dates).strftime('%Y-%m-%d'),
            'amount': amount,
            'merchant': merchant,
            'category': cat
        })
        
    df = pd.DataFrame(data)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    
    return df

if __name__ == "__main__":
    print("Generating sample transaction data...")
    df = generate_transactions(1500)
    
    # Ensure data directory exists
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = script_dir
    output_path = os.path.join(output_dir, 'transactions.csv')
    
    df.to_csv(output_path, index=False)
    print(f"Sample data generated and saved to {output_path}")
    print(f"Total transactions: {len(df)}")
    print(df.head())
