import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder

def run_method_b():
    print("=" * 65)
    print("METHOD B: SUPERVISED PSEUDO-LABELING WITH CONFIDENCE GATING")
    print("=" * 65)

    # 1. Load Datasets
    print("\n[Step 1/6] Loading datasets...")
    ptps = pd.read_csv('data/ps1_fake_ptp/ptps.csv')
    accounts = pd.read_csv('data/shared/accounts.csv')
    dials = pd.read_csv('data/shared/dial_attempts.csv')
    transcripts = pd.read_csv('data/ps1_fake_ptp/call_transcripts.csv')
    annotations = pd.read_csv('data/ps1_fake_ptp/annotated_ptp_sample.csv')
    
    # Load Phase 1 generated targets
    try:
        phase1_labels = pd.read_csv('team_a_final_labels.csv')
    except Exception:
        phase1_labels = pd.read_csv('team_a_final_labels_updated.csv')

    print(f"  - Total PTPs: {len(ptps)}")
    print(f"  - Gold annotations: {len(annotations)}")

    # 2. Extract NLP & Conversational Features from Transcripts
    print("\n[Step 2/6] Extracting conversational, acoustic, and linguistic NLP features...")
    transcripts['text'] = transcripts['text'].fillna('')

    # Hedging keywords regex across Hinglish, Kanglish, English
    hedging_pat = r'\b(try|maybe|not sure|probably|we will see|dekhta|koshish|sochta|shayad|nodona|nodtini|gottilla|swalpa|try madtini)\b'
    # Hardship keywords regex
    hardship_pat = r'\b(salary|hospital|medical|bimari|dhandha|nuksan|loss|problem|kashta|tumba|paise nahi|job|stuck)\b'

    transcripts['has_hedging'] = transcripts['text'].str.contains(hedging_pat, case=False, regex=True).astype(int)
    transcripts['has_hardship'] = transcripts['text'].str.contains(hardship_pat, case=False, regex=True).astype(int)
    transcripts['is_customer'] = (transcripts['speaker'] == 'customer').astype(int)
    transcripts['is_agent'] = (transcripts['speaker'] == 'agent').astype(int)

    # Group by call_id (which maps to attempt_id)
    transcript_feats = transcripts.groupby('call_id').agg(
        total_turns=('turn_idx', 'max'),
        customer_turns=('is_customer', 'sum'),
        agent_turns=('is_agent', 'sum'),
        hedging_count=('has_hedging', 'sum'),
        hardship_count=('has_hardship', 'sum'),
        total_pause_ms=('pause_before_ms', 'sum'),
        avg_pause_ms=('pause_before_ms', 'mean'),
        max_pause_ms=('pause_before_ms', 'max'),
        avg_asr_conf=('asr_confidence', 'mean'),
        min_asr_conf=('asr_confidence', 'min')
    ).reset_index()
    transcript_feats.rename(columns={'call_id': 'attempt_id'}, inplace=True)
    transcript_feats['customer_turn_ratio'] = (
        transcript_feats['customer_turns'] / (transcript_feats['total_turns'] + 1)
    ).round(4)

    # 3. Assemble Full Feature Matrix for All 3,696 PTPs
    print("\n[Step 3/6] Merging account, telephony, payment, and conversational features...")
    df = ptps.merge(accounts, on='account_id', how='left')
    df = df.merge(dials[['attempt_id', 'talk_duration_s', 'ring_duration_s', 'hangup_by']], on='attempt_id', how='left')
    df = df.merge(transcript_feats, on='attempt_id', how='left')
    df = df.merge(
        phase1_labels[['ptp_id', 'fulfillment_score', 'on_time_score', 'kept_promise']], 
        on='ptp_id', 
        how='left'
    )
    df = df.merge(annotations[['ptp_id', 'annotated_type', 'annotator_confidence']], on='ptp_id', how='left')

    # ADVANCED FEATURE ENGINEERING FROM accounts.csv:
    # A. Salary Alignment Signal
    df['promised_day'] = pd.to_datetime(df['promised_date']).dt.day
    df['days_from_salary'] = np.where(df['salary_credit_day'].notna(), np.abs(df['promised_day'] - df['salary_credit_day']), -1)
    df['is_aligned_with_salary'] = np.where(
        (df['salary_credit_day'].notna()) & 
        (df['promised_day'] >= df['salary_credit_day']) & 
        (df['promised_day'] <= df['salary_credit_day'] + 5), 
        1, 0
    )

    # B. Broken PTP & Default Track Record
    df['broken_ptp_ratio'] = df['prev_ptp_broken'] / (df['prev_ptp_count'] + 1)
    df['has_prior_broken'] = (df['prev_ptp_broken'] > 0).astype(int)

    # C. Financial Ratios & Liquidity Priorities
    df['overdue_ratio'] = df['overdue_start'] / (df['outstanding'] + 1)
    df['promised_to_emi_ratio'] = df['promised_amount'] / (df['emi_amount'] + 1)
    df['paid_other_lenders_int'] = df['paid_other_lenders_30d'].astype(int)
    df['ability_imputed'] = df['ability_to_pay_estimate'].fillna(df['ability_to_pay_estimate'].median())

    # Numerical feature columns
    num_cols = [
        'promised_amount', 'overdue_at_capture', 'dpd_start', 'emi_amount', 'outstanding',
        'prev_ptp_count', 'prev_ptp_broken', 'broken_ptp_ratio', 'has_prior_broken',
        'days_from_salary', 'is_aligned_with_salary', 'overdue_ratio', 'promised_to_emi_ratio',
        'paid_other_lenders_int', 'other_active_loans', 'ability_imputed',
        'talk_duration_s', 'ring_duration_s', 'total_turns', 'customer_turn_ratio',
        'hedging_count', 'hardship_count', 'total_pause_ms', 'avg_pause_ms', 'max_pause_ms',
        'avg_asr_conf', 'min_asr_conf', 'fulfillment_score', 'on_time_score', 'kept_promise'
    ]
    for c in num_cols:
        df[c] = df[c].fillna(0.0)

    # Categorical one-hot encoding
    cat_cols = ['portfolio', 'income_type', 'bucket_start', 'bureau_score_band', 'last_bounce_reason', 'answerer_recorded', 'hangup_by', 'channel']
    df_encoded = pd.get_dummies(df[num_cols + cat_cols], columns=cat_cols, drop_first=True)

    feature_names = df_encoded.columns.tolist()
    X = df_encoded.values

    # 4. Prepare Training Set (200 Annotated Rows)
    print("\n[Step 4/6] Training Supervised Classifier with Sample Confidence Weights & Accounts Signals...")
    labeled_mask = df['annotated_type'].notna()
    X_train = X[labeled_mask]
    y_raw = df.loc[labeled_mask, 'annotated_type'].values
    conf_raw = df.loc[labeled_mask, 'annotator_confidence'].values

    # Sample weights based on human annotator confidence:
    weight_map = {'high': 1.0, 'medium': 0.7, 'low': 0.3}
    sample_weights = np.array([weight_map.get(c, 0.7) for c in conf_raw])

    le = LabelEncoder()
    y_train = le.fit_transform(y_raw)
    class_names = le.classes_

    # Train LightGBM / RF ensemble
    import lightgbm as lgb
    clf = lgb.LGBMClassifier(
        n_estimators=120,
        max_depth=5,
        learning_rate=0.05,
        class_weight='balanced',
        random_state=42,
        verbose=-1
    )

    # 5-fold cross validation score on the 200 labels
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring='accuracy', params={'sample_weight': sample_weights})
    print(f"  - 5-Fold Cross Validation Accuracy on Gold Labels: {cv_scores.mean():.1%} (+/- {cv_scores.std():.1%})")

    # Fit on all 200 labeled examples
    clf.fit(X_train, y_train, sample_weight=sample_weights)

    # 5. Inference & Confidence Gating on All 3,696 Rows
    print("\n[Step 5/6] Generating Pseudo-Labels with Confidence Gating (Threshold = 0.60)...")
    prob_preds = clf.predict_proba(X)
    pred_indices = np.argmax(prob_preds, axis=1)
    max_probs = np.max(prob_preds, axis=1)

    predicted_classes = le.inverse_transform(pred_indices)

    # Add predictions to dataset
    df['pseudo_label'] = predicted_classes
    df['pseudo_confidence'] = max_probs.round(4)

    # Assign source tags
    def assign_source(row):
        if pd.notna(row['annotated_type']):
            return 'gold_annotated'
        elif row['pseudo_confidence'] >= 0.60:
            return 'pseudo_high_conf'
        else:
            return 'pseudo_low_conf'

    df['label_source'] = df.apply(assign_source, axis=1)

    # 6. Save Enriched Labels File
    print("\n[Step 6/6] Exporting results...")
    output_cols = [
        'ptp_id',
        'account_id',
        'channel',
        'source',
        'promised_amount',
        'overdue_at_capture',
        'kept_promise',
        'fulfillment_score',
        'on_time_score',
        'annotated_type',        # Original 200 gold labels (NaN for rest)
        'annotator_confidence',  # Gold confidence
        'pseudo_label',          # Propagated to ALL 3,696 rows!
        'pseudo_confidence',     # Model prediction confidence [0.0 - 1.0]
        'label_source'           # gold_annotated, pseudo_high_conf, pseudo_low_conf
    ]
    result_df = df[output_cols]

    output_file = 'team_a_final_labels_with_pseudo.csv'
    result_df.to_csv(output_file, index=False)
    print(f"  - Saved to: {output_file}")

    print("\n" + "=" * 65)
    print("METHOD B SUMMARY RESULTS:")
    print("=" * 65)
    print("Overall Distribution of Pseudo-Labels (Across ALL 3,696 PTPs):")
    print(result_df['pseudo_label'].value_counts())
    print("\nLabel Source Breakdown:")
    print(result_df['label_source'].value_counts())
    print("\nHigh Confidence Coverage:")
    high_conf_pct = (result_df['label_source'].isin(['gold_annotated', 'pseudo_high_conf'])).mean()
    print(f"  {high_conf_pct:.1%} of all rows now have high-confidence labels!")
    print("=" * 65)

if __name__ == '__main__':
    run_method_b()
