import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

def run_iterative_self_training():
    print("=" * 65)
    print("ITERATIVE CURRICULUM SELF-TRAINING PIPELINE")
    print("Bootstrap: P > 0.80 -> Retrain Loop -> Full 100% Coverage")
    print("=" * 65)

    # 1. Load Data
    ptps = pd.read_csv('data/ps1_fake_ptp/ptps.csv')
    accounts = pd.read_csv('data/shared/accounts.csv')
    annotations = pd.read_csv('data/ps1_fake_ptp/annotated_ptp_sample.csv')
    dials = pd.read_csv('data/shared/dial_attempts.csv')
    transcripts = pd.read_csv('data/ps1_fake_ptp/call_transcripts.csv')
    
    try:
        phase1_labels = pd.read_csv('team_a_final_labels.csv')
    except Exception:
        phase1_labels = pd.read_csv('team_a_final_labels_updated.csv')

    # 2. NLP & Conversational Features
    transcripts['text'] = transcripts['text'].fillna('')
    hedging_pat = r'(?:try|maybe|not sure|probably|we will see|dekhta|koshish|sochta|shayad|nodona|nodtini|gottilla|swalpa|try madtini)'
    hardship_pat = r'(?:salary|hospital|medical|bimari|dhandha|nuksan|loss|problem|kashta|tumba|paise nahi|job|stuck)'

    transcripts['has_hedging'] = transcripts['text'].str.contains(hedging_pat, case=False, regex=True).astype(int)
    transcripts['has_hardship'] = transcripts['text'].str.contains(hardship_pat, case=False, regex=True).astype(int)
    transcripts['is_customer'] = (transcripts['speaker'] == 'customer').astype(int)

    tr_feats = transcripts.groupby('call_id').agg(
        total_turns=('turn_idx', 'max'),
        customer_turns=('is_customer', 'sum'),
        hedging_count=('has_hedging', 'sum'),
        hardship_count=('has_hardship', 'sum'),
        avg_pause_ms=('pause_before_ms', 'mean'),
        max_pause_ms=('pause_before_ms', 'max'),
        avg_asr_conf=('asr_confidence', 'mean')
    ).reset_index().rename(columns={'call_id': 'attempt_id'})

    # 3. Assemble Full Dataset
    df = ptps.merge(accounts, on='account_id', how='left')
    df = df.merge(dials[['attempt_id', 'talk_duration_s', 'ring_duration_s', 'hangup_by']], on='attempt_id', how='left')
    df = df.merge(tr_feats, on='attempt_id', how='left')
    df = df.merge(phase1_labels[['ptp_id', 'fulfillment_score', 'on_time_score', 'kept_promise']], on='ptp_id', how='left')
    df = df.merge(annotations[['ptp_id', 'annotated_type', 'annotator_confidence']], on='ptp_id', how='left')

    # Accounts Feature Engineering
    df['promised_day'] = pd.to_datetime(df['promised_date']).dt.day
    df['days_from_salary'] = np.where(df['salary_credit_day'].notna(), np.abs(df['promised_day'] - df['salary_credit_day']), -1)
    df['is_aligned_with_salary'] = np.where(
        (df['salary_credit_day'].notna()) & 
        (df['promised_day'] >= df['salary_credit_day']) & 
        (df['promised_day'] <= df['salary_credit_day'] + 5), 
        1, 0
    )
    df['broken_ptp_ratio'] = df['prev_ptp_broken'] / (df['prev_ptp_count'] + 1)
    df['has_prior_broken'] = (df['prev_ptp_broken'] > 0).astype(int)
    df['overdue_ratio'] = df['overdue_start'] / (df['outstanding'] + 1)
    df['promised_to_emi_ratio'] = df['promised_amount'] / (df['emi_amount'] + 1)
    df['paid_other_lenders_int'] = df['paid_other_lenders_30d'].astype(int)
    df['ability_imputed'] = df['ability_to_pay_estimate'].fillna(df['ability_to_pay_estimate'].median())

    num_cols = [
        'dpd_start', 'emi_amount', 'overdue_start', 'outstanding', 'promised_amount', 'overdue_at_capture',
        'prev_ptp_count', 'prev_ptp_broken', 'broken_ptp_ratio', 'has_prior_broken',
        'days_from_salary', 'is_aligned_with_salary', 'overdue_ratio', 'promised_to_emi_ratio',
        'paid_other_lenders_int', 'other_active_loans', 'ability_imputed',
        'talk_duration_s', 'ring_duration_s', 'total_turns', 'customer_turns',
        'hedging_count', 'hardship_count', 'avg_pause_ms', 'max_pause_ms', 'avg_asr_conf',
        'fulfillment_score', 'on_time_score', 'kept_promise'
    ]
    for c in num_cols:
        df[c] = df[c].fillna(0.0)

    cat_cols = ['portfolio', 'income_type', 'bucket_start', 'bureau_score_band', 'last_bounce_reason', 'answerer_recorded', 'hangup_by', 'channel']
    encoded = pd.get_dummies(df[num_cols + cat_cols], columns=cat_cols, drop_first=True)
    X = encoded.values

    le = LabelEncoder()
    all_classes = sorted(df['annotated_type'].dropna().unique())
    le.fit(all_classes)

    # State tracking
    labels = df['annotated_type'].copy()
    confidences = pd.Series(index=df.index, dtype=float)
    weights = pd.Series(index=df.index, dtype=float)
    iteration_added = pd.Series(index=df.index, dtype=int)

    # Initialize gold labels (iteration 0)
    for idx in df[df['annotated_type'].notna()].index:
        conf_str = df.loc[idx, 'annotator_confidence']
        weights[idx] = {'high': 1.0, 'medium': 0.7, 'low': 0.3}.get(conf_str, 0.7)
        confidences[idx] = 1.0
        iteration_added[idx] = 0

    print(f"\n[Round 0] Initial Gold Seed Labels: {labels.notna().sum()}")

    # 4. Self-Training Curriculum Loop
    threshold = 0.80
    iteration = 1

    while labels.isna().sum() > 0:
        train_mask = labels.notna()
        X_train = X[train_mask]
        y_train = le.transform(labels[train_mask])
        w_train = weights[train_mask].values

        clf = lgb.LGBMClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.05,
            class_weight='balanced',
            random_state=42,
            verbose=-1
        )
        clf.fit(X_train, y_train, sample_weight=w_train)

        unlabeled_mask = labels.isna()
        X_unlabeled = X[unlabeled_mask]
        unlabeled_indices = df[unlabeled_mask].index

        probs = clf.predict_proba(X_unlabeled)
        max_p = np.max(probs, axis=1)
        preds = np.argmax(probs, axis=1)

        eligible = max_p >= threshold
        n_eligible = eligible.sum()

        if n_eligible == 0:
            threshold = max(0.20, round(threshold - 0.05, 2))
            continue

        for local_i, is_elig in enumerate(eligible):
            if is_elig:
                orig_idx = unlabeled_indices[local_i]
                pred_class = le.inverse_transform([preds[local_i]])[0]
                labels[orig_idx] = pred_class
                confidences[orig_idx] = max_p[local_i]
                weights[orig_idx] = max_p[local_i] * 0.85
                iteration_added[orig_idx] = iteration

        if iteration <= 5 or labels.isna().sum() == 0 or iteration % 10 == 0:
            print(f"  Iteration {iteration} (Threshold >= {threshold:.2f}): +{n_eligible} rows labeled. Total: {labels.notna().sum()} / {len(df)}")
        iteration += 1

    # 5. Compile Final Output
    df['final_pseudo_label'] = labels
    df['final_confidence'] = confidences.round(4)
    df['iteration_added'] = iteration_added

    def categorize_quality(row):
        if row['iteration_added'] == 0:
            return 'gold_annotated'
        elif row['final_confidence'] >= 0.80:
            return 'pseudo_high_conf_ge_80'
        elif row['final_confidence'] >= 0.60:
            return 'pseudo_medium_conf_ge_60'
        else:
            return 'pseudo_low_conf'

    df['label_quality'] = df.apply(categorize_quality, axis=1)

    output_cols = [
        'ptp_id', 'account_id', 'channel', 'source', 'promised_amount', 'overdue_at_capture',
        'kept_promise', 'fulfillment_score', 'on_time_score',
        'annotated_type', 'annotator_confidence',
        'final_pseudo_label', 'final_confidence', 'iteration_added', 'label_quality'
    ]
    output_file = 'team_a_final_labels_full_pseudolabeled.csv'
    df[output_cols].to_csv(output_file, index=False)
    print(f"\n[Finished] Saved 100% complete dataset to: {output_file}")

    print("\n" + "=" * 65)
    print("FINAL 100% PSEUDO-LABEL DISTRIBUTION:")
    print("=" * 65)
    print(df['final_pseudo_label'].value_counts())
    print("\nLabel Quality Breakdown:")
    print(df['label_quality'].value_counts())
    print("=" * 65)

if __name__ == '__main__':
    run_iterative_self_training()
