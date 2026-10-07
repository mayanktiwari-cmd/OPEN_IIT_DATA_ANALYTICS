import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.calibration import IsotonicRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

print("Loading Feature Matrix...")
fm = pd.read_csv('feature_matrix.csv')
annotated = pd.read_csv('annotated_ptp_sample.csv')

# ---------------------------------------------------------
# Feature Group Definitions
# ---------------------------------------------------------
CAT_FEATURES = [
    'channel', 'answerer_recorded', 'portfolio', 'income_type',
    'preferred_language', 'bucket_start', 'bureau_score_band',
    'last_bounce_reason', 'lender_type'
]

# 1. History / Account / PTP Facts
HISTORY_FEATURES = [
    'emi_amount', 'outstanding', 'ability_to_pay_estimate',
    'prev_ptp_count', 'prev_ptp_broken', 'prev_ptp_keep_rate',
    'prior_attempt_count', 'prior_rpc_count', 'prior_hardship_flag',
    'prior_connected_count', 'agent_peer_keep_rate', 'agent_tenure_months',
    'days_to_promised', 'promised_overdue_ratio'
] + CAT_FEATURES

# 2. Text / Dynamics
TEXT_DYN_FEATURES = [
    'hedge_count', 'firm_count', 'condition_count', 'inaudible_count',
    'cust_turn_count', 'hedge_ratio', 'firm_minus_hedge', 'has_hedging',
    'has_firm', 'has_condition', 'last_turn_hedge', 'last_turn_firm',
    'last_turn_condition', 'mean_pause_ms', 'max_pause_ms',
    'call_duration_ms', 'cust_talk_ratio', 'mean_asr_confidence',
    'min_asr_confidence', 'call_progress'
]

ALL_FEATURES = HISTORY_FEATURES + TEXT_DYN_FEATURES

for col in CAT_FEATURES:
    fm[col] = fm[col].astype('category')

# ---------------------------------------------------------
# Row Weighting (Equal weight per PTP)
# ---------------------------------------------------------
# A PTP with 10 turns has 10 rows. We weight each row 1/10 so the PTP sums to 1.
turn_counts = fm.groupby('ptp_id').size().reset_index(name='ptp_row_count')
fm = fm.merge(turn_counts, on='ptp_id')
fm['row_weight'] = 1.0 / fm['ptp_row_count']

train_mask = fm['split'] == 'train'
val_mask = fm['split'] == 'validation'
test_mask = fm['split'] == 'test'

y = fm['label']
w = fm['row_weight']

def train_and_eval(feature_cols, model_name):
    print(f"\n{'='*50}\nTraining Model: {model_name}\n{'='*50}")
    X = fm[feature_cols]
    
    X_train, y_train, w_train = X[train_mask], y[train_mask], w[train_mask]
    X_val, y_val, w_val = X[val_mask], y[val_mask], w[val_mask]
    X_test, y_test, w_test = X[test_mask], y[test_mask], w[test_mask]
    
    # Dataset grouping isn't strictly necessary for LightGBM unless using ranking, 
    # but row weights handle the imbalance.
    train_data = lgb.Dataset(X_train, label=y_train, weight=w_train, categorical_feature=[c for c in CAT_FEATURES if c in feature_cols])
    val_data = lgb.Dataset(X_val, label=y_val, weight=w_val, categorical_feature=[c for c in CAT_FEATURES if c in feature_cols], reference=train_data)
    
    params = {
        'objective': 'binary',
        'metric': 'auc',
        'learning_rate': 0.05,
        'max_depth': 6,
        'num_leaves': 31,
        'verbose': -1,
        'scale_pos_weight': 2.5 # approx imbalance
    }
    
    gbm = lgb.train(
        params,
        train_data,
        num_boost_round=500,
        valid_sets=[train_data, val_data],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
    )
    
    # Predict on Validation to fit calibrator
    val_preds_raw = gbm.predict(X_val)
    iso = IsotonicRegression(out_of_bounds='clip')
    iso.fit(val_preds_raw, y_val)
    
    # Predict on Test (End of call only for standard AUC)
    end_of_call_mask = test_mask & (fm['call_progress'] == 1.0)
    X_test_end = fm.loc[end_of_call_mask, feature_cols]
    y_test_end = fm.loc[end_of_call_mask, 'label']
    
    test_preds_raw = gbm.predict(X_test_end)
    test_preds_calib = iso.predict(test_preds_raw)
    
    auc = roc_auc_score(y_test_end, test_preds_calib)
    ece = np.abs(y_test_end.mean() - test_preds_calib.mean()) # Simplified ECE approximation for summary
    
    print(f"End-of-Call Test AUC: {auc:.4f}")
    
    return gbm, iso, auc

# ABLATION STUDIES
gbm_hist, iso_hist, auc_hist = train_and_eval(HISTORY_FEATURES, "History & Account Only")
gbm_text, iso_text, auc_text = train_and_eval(TEXT_DYN_FEATURES, "Text & Dynamics Only")
gbm_both, iso_both, auc_both = train_and_eval(ALL_FEATURES, "Combined (Both)")

print("\n" + "-"*40)
print("ABLATION RESULTS (Test AUC, End of Call)")
print("-"*40)
print(f"History/Account Only: {auc_hist:.4f}")
print(f"Text/Dynamics Only:   {auc_text:.4f}")
print(f"Combined Both:        {auc_both:.4f}")

# ---------------------------------------------------------
# Feature Importance (Combined Model)
# ---------------------------------------------------------
print("\nTop 15 Feature Importances (Combined Model):")
importance = pd.DataFrame({
    'feature': ALL_FEATURES,
    'importance': gbm_both.feature_importance(importance_type='gain')
}).sort_values('importance', ascending=False)
print(importance.head(15).to_string(index=False))

# ---------------------------------------------------------
# AUC by Call Progress (Prefix Number) - Combined Model
# ---------------------------------------------------------
print("\nAUC by Turn Index (Call Progress):")
test_fm = fm[test_mask].copy()
test_fm['raw_pred'] = gbm_both.predict(test_fm[ALL_FEATURES])
test_fm['calib_pred'] = iso_both.predict(test_fm['raw_pred'])

for k in range(1, 8):
    turn_mask = test_fm['turn_k'] == (k - 1)
    if turn_mask.sum() > 50:
        auc_k = roc_auc_score(test_fm.loc[turn_mask, 'label'], test_fm.loc[turn_mask, 'calib_pred'])
        print(f"  Turn {k}: AUC = {auc_k:.4f} (n={turn_mask.sum()})")

# ---------------------------------------------------------
# PTP Type Evaluation
# ---------------------------------------------------------
print("\n" + "="*50)
print("Evaluating PTP Type Rules (on Annotated Sample)")
print("="*50)

# Merge predictions with Annotated sample
test_fm_end = test_fm[test_fm['call_progress'] == 1.0].copy()
val_fm = fm[val_mask].copy()
val_fm_end = val_fm[val_fm['call_progress'] == 1.0].copy()
val_fm_end['raw_pred'] = gbm_both.predict(val_fm_end[ALL_FEATURES])
val_fm_end['calib_pred'] = iso_both.predict(val_fm_end['raw_pred'])

eval_set = pd.concat([val_fm_end, test_fm_end])
eval_merged = eval_set.merge(annotated, on='ptp_id', how='inner')

def assign_ptp_type(row):
    prob = row['calib_pred']
    if row['answerer_recorded'] == 'third_party':
        return 'third_party'
    if (row['prev_ptp_count'] >= 2) and ((row['prev_ptp_broken'] / row['prev_ptp_count']) > 0.5):
        return 'repeat_promiser'
    if prob < 0.2 and row['cust_turn_count'] <= 2 and row['has_hedging'] == 0 and row['has_firm'] == 0:
        return 'agent_recorded_or_pushed'
    if prob >= 0.5 and row['has_condition'] == 0:
        return 'genuine_feasible'
    if prob >= 0.5 and row['has_condition'] == 1:
        return 'genuine_infeasible'
    return 'escape'

eval_merged['pred_type'] = eval_merged.apply(assign_ptp_type, axis=1)

print(f"Evaluated {len(eval_merged)} annotated PTPs from Val/Test splits.")
print("\nConfusion Matrix (True \ Predicted):")
labels = annotated['annotated_type'].unique()
cm = confusion_matrix(eval_merged['annotated_type'], eval_merged['pred_type'], labels=labels)
cm_df = pd.DataFrame(cm, index=labels, columns=labels)
print(cm_df)

print("\nModel Training and Evaluation complete.")
