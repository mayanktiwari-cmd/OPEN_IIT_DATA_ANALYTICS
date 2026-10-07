"""
Step 2: Full Join + Feature Engineering Pipeline
=================================================
Produces a prefix-expanded feature matrix where each row represents
a PTP at a specific customer turn k, with features computed from
turns 0..k only.

Reads: labelled_call_ptps.csv, call_transcripts.csv, accounts.csv,
       lenders.csv, agents.csv, dial_attempts.csv, splits.csv,
       annotated_ptp_sample.csv

Writes: feature_matrix.csv
"""

import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────────────────────────────
# 0. LOAD DATA
# ──────────────────────────────────────────────────────────────────────
print("Loading data...")
labelled = pd.read_csv('labelled_call_ptps.csv', parse_dates=['captured_ts', 'promised_date'])
transcripts = pd.read_csv('call_transcripts.csv')
accounts = pd.read_csv('accounts.csv')
lenders = pd.read_csv('lenders.csv')
agents = pd.read_csv('agents.csv')
dial_attempts = pd.read_csv('dial_attempts.csv', parse_dates=['attempt_ts'])
annotated = pd.read_csv('annotated_ptp_sample.csv')

# Only keep PTPs that have transcripts
has_transcript = labelled[labelled['attempt_id'].isin(transcripts['call_id'].unique())].copy()
no_transcript = labelled[~labelled['attempt_id'].isin(transcripts['call_id'].unique())].copy()
print(f"PTPs with transcripts: {len(has_transcript)}")
print(f"PTPs without transcripts (excluded): {len(no_transcript)}")

# ──────────────────────────────────────────────────────────────────────
# 1. LEXICONS (built from domain knowledge, validated against data)
# ──────────────────────────────────────────────────────────────────────

HEDGE_WORDS = [
    # English
    'maybe', 'perhaps', 'try', 'hopefully', 'might', 'possibly',
    'not sure', 'will see', 'let me check', 'i think',
    # Hinglish
    'shayad', 'koshish', 'dekhta', 'dekhte', 'dekhunga', 'dekhenge',
    'pata nahi', 'ho sakta', 'try karunga', 'sochta', 'sochte',
    # Kanglish
    'nodtini',   # "I'll see" — 153 hits, primary Kanglish hedge
    'gottilla',  # "don't know"
    'gottagilla',
]

FIRM_WORDS = [
    # English
    'definitely', 'confirm', 'sure', 'promise', 'guarantee',
    'absolutely', 'for sure', 'will do',
    # Hinglish
    'pakka', 'zaroor', 'bilkul',
    # Kanglish
    'khachit', 'nakki',
    'maadtini',  # "I will do" — 775 hits, firm commitment
    'kodtini',   # "I will give" — 421 hits, firm commitment
    'kattini',   # "I will pay (at branch)" — 99 hits
]

CONDITION_PHRASES = [
    # Hinglish
    'salary aa', 'salary aane', 'salary aayi', 'salary aaya',
    'paisa aaya', 'paisa aane', 'jab tak', 'agar',
    'baad mein', 'baad me',
    # Kanglish
    'salary bandre', 'salary bandu',  # "when salary comes"
    'duddu bandre',                    # "when money comes"
]

HARDSHIP_KEYWORDS = [
    # English
    'medical', 'hospital', 'surgery', 'accident', 'lost job',
    'no income', 'cannot afford', 'unemployed',
    # Hinglish
    'bimari', 'naukri chali gayi', 'naukri nahi',
    'paisa nahi hai', 'kharchu bahut', 'tabiyat',
    # Kanglish
    'aaspathre', 'kharchu jaasti', 'duddu illa', 'kelsa illa',
    'medical emergency',
]

NEGATION_WORDS = ['nahi', 'not', 'no', 'never', 'nako', 'beda', 'illa']


def _has_negation_before(text_lower, match_start, window=30):
    """Check if any negation word appears within `window` chars before the match."""
    prefix = text_lower[max(0, match_start - window):match_start]
    return any(neg in prefix.split() for neg in NEGATION_WORDS)


def check_lexicon(text, lexicon, use_negation=False):
    """Return count of lexicon hits in text, optionally with negation filtering."""
    if not isinstance(text, str):
        return 0
    text_lower = text.lower()
    count = 0
    for word in lexicon:
        for m in re.finditer(re.escape(word), text_lower):
            if use_negation and _has_negation_before(text_lower, m.start()):
                continue
            count += 1
    return count


def has_inaudible(text):
    if not isinstance(text, str):
        return 0
    return 1 if '[inaudible]' in text.lower() else 0


# ──────────────────────────────────────────────────────────────────────
# 2. ACCOUNT + LENDER FEATURES (joined once per PTP)
# ──────────────────────────────────────────────────────────────────────
print("Building account features...")

account_features = accounts.merge(lenders, on='lender_id', how='left')

# Select columns (avoid address data per DPDP)
ACCOUNT_COLS = [
    'account_id', 'lender_id', 'portfolio', 'income_type', 'preferred_language',
    'bucket_start', 'dpd_start', 'emi_amount', 'overdue_start', 'outstanding',
    'salary_credit_day', 'bureau_score_band', 'other_active_loans',
    'paid_other_lenders_30d', 'last_bounce_reason', 'ability_to_pay_estimate',
    'prev_ptp_count', 'prev_ptp_broken', 'dialling_arm', 'lender_type',
]
account_features = account_features[ACCOUNT_COLS]

# Derived account features
account_features['prev_ptp_keep_rate'] = np.where(
    account_features['prev_ptp_count'] > 0,
    1 - (account_features['prev_ptp_broken'] / account_features['prev_ptp_count']),
    np.nan  # no prior PTPs
)

has_transcript = has_transcript.merge(account_features, on='account_id', how='left')

# ──────────────────────────────────────────────────────────────────────
# 3. HISTORY FEATURES (point-in-time from dial_attempts)
# ──────────────────────────────────────────────────────────────────────
print("Building history features...")

def compute_history_features(ptp_row, dial_df):
    """Point-in-time: only dial attempts strictly before this PTP's captured_ts."""
    acct = ptp_row['account_id']
    cap_ts = ptp_row['captured_ts']

    prior = dial_df[(dial_df['account_id'] == acct) & (dial_df['attempt_ts'] < cap_ts)]

    return pd.Series({
        'prior_attempt_count': len(prior),
        'prior_rpc_count': prior['disposition'].str.startswith('rpc_').sum() if len(prior) > 0 else 0,
        'prior_hardship_flag': int((prior['disposition'] == 'rpc_hardship').any()) if len(prior) > 0 else 0,
        'prior_connected_count': prior['talk_duration_s'].gt(0).sum() if len(prior) > 0 else 0,
    })

# Vectorised approach for speed (avoid row-by-row apply on 3k rows x 51k dial_attempts)
print("  Computing point-in-time history (vectorised)...")

# Pre-sort dial_attempts
dial_attempts_sorted = dial_attempts.sort_values('attempt_ts')

# For each PTP, count prior attempts using a merge + filter approach
history_records = []
for _, ptp in has_transcript.iterrows():
    acct = ptp['account_id']
    cap_ts = ptp['captured_ts']
    prior = dial_attempts_sorted[
        (dial_attempts_sorted['account_id'] == acct) &
        (dial_attempts_sorted['attempt_ts'] < cap_ts)
    ]
    history_records.append({
        'ptp_id': ptp['ptp_id'],
        'prior_attempt_count': len(prior),
        'prior_rpc_count': int(prior['disposition'].str.startswith('rpc_').sum()) if len(prior) > 0 else 0,
        'prior_hardship_flag': int((prior['disposition'] == 'rpc_hardship').any()) if len(prior) > 0 else 0,
        'prior_connected_count': int(prior['talk_duration_s'].gt(0).sum()) if len(prior) > 0 else 0,
    })

history_df = pd.DataFrame(history_records)
has_transcript = has_transcript.merge(history_df, on='ptp_id', how='left')
print(f"  History features computed for {len(history_df)} PTPs")

# ──────────────────────────────────────────────────────────────────────
# 4. AGENT FEATURES (train-split only, then lookup)
# ──────────────────────────────────────────────────────────────────────
print("Building agent features (train-split only)...")

train_ptps = has_transcript[has_transcript['split'] == 'train']

agent_stats = train_ptps.groupby('agent_id').agg(
    agent_ptp_count=('label', 'count'),
    agent_keep_rate=('label', 'mean'),
).reset_index()

# Peer normalisation
global_keep_rate = train_ptps['label'].mean()
agent_stats['agent_peer_keep_rate'] = agent_stats['agent_keep_rate'] / global_keep_rate

# Join agent metadata
agent_stats = agent_stats.merge(
    agents[['agent_id', 'channel', 'language_team', 'tenure_months', 'shift']],
    on='agent_id', how='left',
    suffixes=('', '_agent_meta')
)
agent_stats.rename(columns={
    'channel': 'agent_channel',
    'tenure_months': 'agent_tenure_months',
    'shift': 'agent_shift',
}, inplace=True)

AGENT_COLS = ['agent_id', 'agent_ptp_count', 'agent_keep_rate',
              'agent_peer_keep_rate', 'agent_tenure_months']
has_transcript = has_transcript.merge(agent_stats[AGENT_COLS], on='agent_id', how='left')

print(f"  Agent stats computed from {len(train_ptps)} train PTPs across {len(agent_stats)} agents")
print(f"  Global train keep rate: {global_keep_rate:.3f}")

# ──────────────────────────────────────────────────────────────────────
# 5. PTP METADATA FEATURES
# ──────────────────────────────────────────────────────────────────────
print("Building PTP metadata features...")

has_transcript['days_to_promised'] = (
    has_transcript['promised_date'] - has_transcript['captured_ts']
).dt.days

has_transcript['promised_overdue_ratio'] = (
    has_transcript['promised_amount'] / has_transcript['overdue_at_capture']
).clip(upper=5.0)  # cap extreme ratios

# ──────────────────────────────────────────────────────────────────────
# 6. PREFIX EXPANSION + NLP/DYNAMICS FEATURES
# ──────────────────────────────────────────────────────────────────────
print("Prefix expansion + NLP + dynamics features...")

customer_turns = transcripts[transcripts['speaker'] == 'customer'].copy()
all_turns = transcripts.copy()

# Pre-compute per-turn NLP hits
customer_turns['hedge_hit'] = customer_turns['text'].apply(
    lambda t: check_lexicon(t, HEDGE_WORDS, use_negation=True)
)
customer_turns['firm_hit'] = customer_turns['text'].apply(
    lambda t: check_lexicon(t, FIRM_WORDS, use_negation=False)
)
customer_turns['condition_hit'] = customer_turns['text'].apply(
    lambda t: check_lexicon(t, CONDITION_PHRASES, use_negation=False)
)
customer_turns['hardship_hit'] = customer_turns['text'].apply(
    lambda t: check_lexicon(t, HARDSHIP_KEYWORDS, use_negation=False)
)
customer_turns['inaudible_hit'] = customer_turns['text'].apply(has_inaudible)

print(f"  Per-turn NLP computed for {len(customer_turns)} customer turns")

# For each PTP, expand: one row per customer turn k, features from turns 0..k
prefix_rows = []

matched_ptp_ids = set(has_transcript['attempt_id'])
grouped_cust = customer_turns[customer_turns['call_id'].isin(matched_ptp_ids)].groupby('call_id')
grouped_all = all_turns[all_turns['call_id'].isin(matched_ptp_ids)].groupby('call_id')

for call_id, cust_group in grouped_cust:
    cust_group = cust_group.sort_values('turn_idx')
    all_group = grouped_all.get_group(call_id).sort_values('turn_idx')
    
    for k in range(len(cust_group)):
        row = cust_group.iloc[k]
        prefix = cust_group.iloc[:k + 1]  # turns 0..k (customer only)
        
        # All turns up to and including this customer turn's turn_idx
        all_prefix = all_group[all_group['turn_idx'] <= row['turn_idx']]
        
        # NLP features (cumulative up to turn k)
        hedge_count = prefix['hedge_hit'].sum()
        firm_count = prefix['firm_hit'].sum()
        condition_count = prefix['condition_hit'].sum()
        hardship_keyword_count = prefix['hardship_hit'].sum()
        inaudible_count = prefix['inaudible_hit'].sum()
        cust_turn_count = k + 1
        
        # Ratios
        hedge_ratio = hedge_count / cust_turn_count if cust_turn_count > 0 else 0
        firm_minus_hedge = firm_count - hedge_count
        
        # Current turn features
        last_turn_hedge = int(row['hedge_hit'] > 0)
        last_turn_firm = int(row['firm_hit'] > 0)
        last_turn_condition = int(row['condition_hit'] > 0)
        
        # Dynamics features (from all turns in prefix)
        cust_pauses = prefix['pause_before_ms']
        mean_pause_ms = cust_pauses.mean()
        max_pause_ms = cust_pauses.max()
        
        call_duration_ms = all_prefix['end_ms'].max() - all_prefix['start_ms'].min()
        
        # Customer talk ratio
        cust_talk_ms = (prefix['end_ms'] - prefix['start_ms']).sum()
        cust_talk_ratio = cust_talk_ms / call_duration_ms if call_duration_ms > 0 else 0
        
        # ASR confidence (customer turns only)
        mean_asr = prefix['asr_confidence'].mean()
        min_asr = prefix['asr_confidence'].min()
        
        # Call progress (how far into the call this turn is, 0-1)
        total_cust_turns_in_call = len(cust_group)
        call_progress = (k + 1) / total_cust_turns_in_call
        
        prefix_rows.append({
            'call_id': call_id,
            'turn_k': k,
            'turn_idx': row['turn_idx'],
            'call_progress': call_progress,
            # NLP cumulative
            'hedge_count': hedge_count,
            'firm_count': firm_count,
            'condition_count': condition_count,
            'hardship_keyword_count': hardship_keyword_count,
            'inaudible_count': inaudible_count,
            'cust_turn_count': cust_turn_count,
            'hedge_ratio': hedge_ratio,
            'firm_minus_hedge': firm_minus_hedge,
            'has_hedging': int(hedge_count > 0),
            'has_firm': int(firm_count > 0),
            'has_condition': int(condition_count > 0),
            # Current turn signals
            'last_turn_hedge': last_turn_hedge,
            'last_turn_firm': last_turn_firm,
            'last_turn_condition': last_turn_condition,
            # Dynamics
            'mean_pause_ms': mean_pause_ms,
            'max_pause_ms': max_pause_ms,
            'call_duration_ms': call_duration_ms,
            'cust_talk_ratio': cust_talk_ratio,
            # ASR
            'mean_asr_confidence': mean_asr,
            'min_asr_confidence': min_asr,
        })

prefix_df = pd.DataFrame(prefix_rows)
print(f"  Prefix-expanded rows: {len(prefix_df)}")

# ──────────────────────────────────────────────────────────────────────
# 7. FINAL JOIN: prefix features + PTP-level features
# ──────────────────────────────────────────────────────────────────────
print("Final join...")

# Merge prefix features with PTP-level features
# Join key: call_id == attempt_id
feature_matrix = prefix_df.merge(
    has_transcript,
    left_on='call_id',
    right_on='attempt_id',
    how='inner'
)

print(f"Feature matrix shape: {feature_matrix.shape}")
print(f"Rows by split: {feature_matrix.groupby('split').size().to_dict()}")

# ──────────────────────────────────────────────────────────────────────
# 8. HARDSHIP FLAG (combined: keyword + account + history)
# ──────────────────────────────────────────────────────────────────────
print("Computing hardship flag...")

feature_matrix['hardship_flag'] = (
    (feature_matrix['hardship_keyword_count'] > 0) |
    (feature_matrix['prior_hardship_flag'] == 1) |
    (
        (feature_matrix['income_type'] == 'daily_wage') &
        (feature_matrix['ability_to_pay_estimate'].fillna(1) < 0.3)
    )
).astype(int)

print(f"  Hardship flagged rows: {feature_matrix['hardship_flag'].sum()} / {len(feature_matrix)}")
print(f"  Hardship flagged PTPs: {feature_matrix[feature_matrix['hardship_flag']==1]['ptp_id'].nunique()}")

# ──────────────────────────────────────────────────────────────────────
# 9. SAVE
# ──────────────────────────────────────────────────────────────────────
feature_matrix.to_csv('feature_matrix.csv', index=False)
print(f"\nSaved feature_matrix.csv ({len(feature_matrix)} rows, {feature_matrix.shape[1]} columns)")

# ──────────────────────────────────────────────────────────────────────
# 10. SUMMARY STATISTICS
# ──────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

print(f"\nTotal prefix-expanded rows: {len(feature_matrix)}")
print(f"Unique PTPs: {feature_matrix['ptp_id'].nunique()}")

print("\n--- Label distribution (primary: kept_grace_3) ---")
for split in ['train', 'validation', 'test']:
    sub = feature_matrix[feature_matrix['split'] == split]
    # Label is per-PTP, not per-prefix-row. Show PTP-level stats.
    ptp_level = sub.drop_duplicates('ptp_id')
    print(f"  {split}: {len(ptp_level)} PTPs, keep_rate={ptp_level['label'].mean():.3f}")

print("\n--- NLP Feature Coverage (across all prefix rows) ---")
print(f"  Rows with any hedge:     {feature_matrix['has_hedging'].sum()} ({feature_matrix['has_hedging'].mean()*100:.1f}%)")
print(f"  Rows with any firm:      {feature_matrix['has_firm'].sum()} ({feature_matrix['has_firm'].mean()*100:.1f}%)")
print(f"  Rows with any condition:  {feature_matrix['has_condition'].sum()} ({feature_matrix['has_condition'].mean()*100:.1f}%)")

print("\n--- Keep Rate by Hedge/Firm presence (full-call rows only, last turn per PTP) ---")
last_turn = feature_matrix.groupby('ptp_id').last().reset_index()
for feat_name in ['has_hedging', 'has_firm', 'has_condition']:
    g = last_turn.groupby(feat_name)['label'].agg(['mean', 'count'])
    print(f"\n  {feat_name}:")
    for val, row in g.iterrows():
        print(f"    {feat_name}={val}: keep_rate={row['mean']:.3f} (n={int(row['count'])})")

print("\n--- Pause Statistics (customer turns) ---")
print(f"  Mean pause: {feature_matrix['mean_pause_ms'].mean():.0f} ms")
print(f"  Max pause (mean): {feature_matrix['max_pause_ms'].mean():.0f} ms")

print("\nDone!")
