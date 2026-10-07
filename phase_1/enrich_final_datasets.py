import pandas as pd
import numpy as np
import os

def enrich_datasets():
    print("=" * 65)
    print("ENRICHING FINAL CSVs WITH SALARY, SETTLEMENT SPEED & AVOIDANCE")
    print("=" * 65)

    # 1. Load Data
    ptps = pd.read_csv('data/ps1_fake_ptp/ptps.csv')
    payments = pd.read_csv('data/shared/payments.csv')
    accounts = pd.read_csv('data/shared/accounts.csv')
    dials = pd.read_csv('data/shared/dial_attempts.csv')

    ptps['captured_dt'] = pd.to_datetime(ptps['captured_ts'])
    ptps['promised_dt'] = pd.to_datetime(ptps['promised_date'])
    payments['payment_dt'] = pd.to_datetime(payments['payment_ts'])
    dials['attempt_dt'] = pd.to_datetime(dials['attempt_ts'])

    # 2. Compute Engineered Features per ptp_id
    feats = ptps[['ptp_id', 'account_id', 'promised_amount', 'captured_dt', 'promised_dt']].copy()

    # A. Salary Alignment
    feats = feats.merge(
        accounts[['account_id', 'salary_credit_day', 'prev_ptp_count', 'prev_ptp_broken', 
                  'overdue_start', 'outstanding', 'emi_amount', 'paid_other_lenders_30d']], 
        on='account_id', 
        how='left'
    )
    feats['promised_day'] = feats['promised_dt'].dt.day
    feats['days_from_salary'] = np.where(
        feats['salary_credit_day'].notna(),
        np.abs(feats['promised_day'] - feats['salary_credit_day']),
        -1.0
    ).round(1)

    feats['is_salary_window'] = np.where(
        (feats['salary_credit_day'].notna()) & 
        (feats['promised_day'] >= feats['salary_credit_day']) & 
        (feats['promised_day'] <= feats['salary_credit_day'] + 5),
        1, 0
    )

    feats['is_pre_salary_hazard'] = np.where(
        (feats['salary_credit_day'].notna()) & 
        (feats['promised_day'] >= feats['salary_credit_day'] - 4) & 
        (feats['promised_day'] < feats['salary_credit_day']),
        1, 0
    )

    # B. Historical Settlement Speed (Prior Payment Latency)
    prior_pay = payments.merge(ptps[['ptp_id', 'account_id', 'captured_dt']], on='account_id')
    prior_pay = prior_pay[prior_pay['payment_dt'] < prior_pay['captured_dt']]

    if len(prior_pay) > 0:
        last_pay = prior_pay.sort_values('payment_dt').groupby('ptp_id').last().reset_index()
        last_pay['days_since_last_payment'] = (
            (last_pay['captured_dt'] - last_pay['payment_dt']).dt.total_seconds() / 86400.0
        ).round(1)
        last_pay.rename(columns={'amount': 'last_payment_amount'}, inplace=True)
        feats = feats.merge(last_pay[['ptp_id', 'days_since_last_payment', 'last_payment_amount']], on='ptp_id', how='left')
    else:
        feats['days_since_last_payment'] = -1.0
        feats['last_payment_amount'] = 0.0

    feats['days_since_last_payment'] = feats['days_since_last_payment'].fillna(-1.0)
    feats['last_payment_amount'] = feats['last_payment_amount'].fillna(0.0)

    # C. Telephony Avoidance Intensity (Dodged Calls Prior to Connect)
    dials_sub = dials[['attempt_id', 'account_id', 'attempt_dt', 'disposition']].copy()
    prior_dials = dials_sub.merge(ptps[['ptp_id', 'account_id', 'captured_dt']], on='account_id')
    prior_unans = prior_dials[
        (prior_dials['attempt_dt'] < prior_dials['captured_dt']) & 
        (prior_dials['disposition'].isin(['no_answer', 'call_rejected', 'switched_off']))
    ]
    avoidance_counts = prior_unans.groupby('ptp_id').size().reset_index(name='prior_unanswered_calls')
    feats = feats.merge(avoidance_counts, on='ptp_id', how='left')
    feats['prior_unanswered_calls'] = feats['prior_unanswered_calls'].fillna(0).astype(int)

    # D. Solvency & Debt Ratios
    feats['broken_ptp_ratio'] = (feats['prev_ptp_broken'] / (feats['prev_ptp_count'] + 1)).round(4)
    feats['overdue_ratio'] = (feats['overdue_start'] / (feats['outstanding'] + 1)).round(4)
    feats['promised_to_emi_ratio'] = (feats['promised_amount'] / (feats['emi_amount'] + 1)).round(4)

    # Clean subset of columns to merge
    cols_to_add = [
        'ptp_id',
        'salary_credit_day',
        'days_from_salary',
        'is_salary_window',
        'is_pre_salary_hazard',
        'days_since_last_payment',
        'last_payment_amount',
        'prior_unanswered_calls',
        'broken_ptp_ratio',
        'overdue_ratio',
        'promised_to_emi_ratio',
        'paid_other_lenders_30d'
    ]
    feature_slice = feats[cols_to_add].copy()

    # 3. Enrich team_a_final_labels_full_pseudolabeled.csv
    pseudo_path = 'team_a_final_labels_full_pseudolabeled.csv'
    if os.path.exists(pseudo_path):
        df_p = pd.read_csv(pseudo_path)
        # Avoid duplicating columns if already present
        existing_new_cols = [c for c in cols_to_add if c != 'ptp_id' and c in df_p.columns]
        if existing_new_cols:
            df_p.drop(columns=existing_new_cols, inplace=True)
        df_p = df_p.merge(feature_slice, on='ptp_id', how='left')
        try:
            df_p.to_csv(pseudo_path, index=False)
            print(f"  [Updated] {pseudo_path} enriched with {len(cols_to_add)-1} new features!")
        except PermissionError:
            df_p.to_csv('team_a_final_labels_full_pseudolabeled_enriched.csv', index=False)
            print(f"  [Saved to fallback] team_a_final_labels_full_pseudolabeled_enriched.csv (file locked in Excel)")

    # 4. Enrich team_a_final_labels.csv
    base_path = 'team_a_final_labels.csv'
    if not os.path.exists(base_path):
        base_path = 'team_a_final_labels_updated.csv'
    if os.path.exists(base_path):
        df_b = pd.read_csv(base_path)
        existing_new_cols = [c for c in cols_to_add if c != 'ptp_id' and c in df_b.columns]
        if existing_new_cols:
            df_b.drop(columns=existing_new_cols, inplace=True)
        df_b = df_b.merge(feature_slice, on='ptp_id', how='left')
        try:
            df_b.to_csv('team_a_final_labels.csv', index=False)
            print(f"  [Updated] team_a_final_labels.csv enriched!")
        except PermissionError:
            df_b.to_csv('team_a_final_labels_enriched.csv', index=False)
            print(f"  [Saved to fallback] team_a_final_labels_enriched.csv (file locked in Excel)")

    print("\n" + "=" * 65)
    print("ENRICHMENT COMPLETE! Sample Rows with New Features:")
    print("=" * 65)
    sample_view = feature_slice[['ptp_id', 'days_from_salary', 'is_salary_window', 
                                 'days_since_last_payment', 'prior_unanswered_calls', 
                                 'broken_ptp_ratio']].head(6)
    print(sample_view.to_string(index=False))
    print("=" * 65)

if __name__ == '__main__':
    enrich_datasets()
