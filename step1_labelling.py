import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# 1. Load Data
ptps = pd.read_csv('ptps.csv', parse_dates=['captured_ts', 'promised_date'])
payments = pd.read_csv('payments.csv', parse_dates=['payment_ts'])
splits = pd.read_csv('splits.csv')

# Exclude Field PTPs for transcript modeling
# Only keep PTPs that have an attempt_id (call PTPs)
call_ptps = ptps[ptps['attempt_id'].notna()].copy()
print(f"Total Call PTPs: {len(call_ptps)}")

# 2. Join Splits
call_ptps = call_ptps.merge(splits, on='account_id', how='left')

# 3. Label Generation Logic
def calculate_labels(ptps_df, payments_df, grace_days):
    """Calculates labels based on grace period and >= 90% paid."""
    # Ensure datetime matching
    ptps_df = ptps_df.copy()
    
    # Left join all payments for the account
    merged = ptps_df.merge(payments_df, on='account_id', how='left')
    
    # Filter valid payments: captured_ts <= payment_ts <= promised_date + grace_days
    # We use `.dt.floor('D')` to normalize the grace period to midnight of the promised date + grace days
    # Alternatively, just use the exact timestamp if promised_date is date-only (00:00:00).
    end_window = merged['promised_date'] + pd.Timedelta(days=grace_days, hours=23, minutes=59, seconds=59)
    valid_payments = merged[
        (merged['payment_ts'] >= merged['captured_ts']) &
        (merged['payment_ts'] <= end_window)
    ]
    
    # Sum paid amount per PTP
    paid_amounts = valid_payments.groupby('ptp_id')['amount'].sum().reset_index()
    paid_amounts.columns = ['ptp_id', f'paid_amount_grace_{grace_days}']
    
    # Merge back
    ptps_df = ptps_df.merge(paid_amounts, on='ptp_id', how='left')
    ptps_df[f'paid_amount_grace_{grace_days}'] = ptps_df[f'paid_amount_grace_{grace_days}'].fillna(0)
    
    # Binary Label (>= 90%)
    ptps_df[f'kept_grace_{grace_days}'] = (
        ptps_df[f'paid_amount_grace_{grace_days}'] >= 0.9 * ptps_df['promised_amount']
    ).astype(int)
    
    # Censoring Check
    # If the end window extends past the last observed payment in the dataset, it's censored.
    max_payment_ts = payments_df['payment_ts'].max()
    ptps_df[f'censored_grace_{grace_days}'] = (
        ptps_df['promised_date'] + pd.Timedelta(days=grace_days) > max_payment_ts
    ).astype(int)
    
    return ptps_df

# Calculate for 0, 3, and 7 days
call_ptps = calculate_labels(call_ptps, payments, grace_days=0)
call_ptps = calculate_labels(call_ptps, payments, grace_days=3)
call_ptps = calculate_labels(call_ptps, payments, grace_days=7)

# Exclude heavily censored rows (using 7-day grace as the strictest censoring bound)
initial_len = len(call_ptps)
call_ptps = call_ptps[call_ptps['censored_grace_7'] == 0]
print(f"Censored PTPs removed: {initial_len - len(call_ptps)}")

print("\n--- KEEP RATES ---")
for grace in [0, 3, 7]:
    keep_rate = call_ptps[f'kept_grace_{grace}'].mean()
    kept_count = call_ptps[f'kept_grace_{grace}'].sum()
    print(f"Grace {grace} days: {keep_rate*100:.2f}% ({kept_count}/{len(call_ptps)})")

print("\n--- KEEP RATES BY SPLIT (Primary Label: 3 Days) ---")
print(call_ptps.groupby('split')['kept_grace_3'].agg(['mean', 'count', 'sum']))

# Keep primary label as simply 'label'
call_ptps['label'] = call_ptps['kept_grace_3']

# Save intermediate file
call_ptps.to_csv('labelled_call_ptps.csv', index=False)
