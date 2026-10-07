"""
Pre-training checks before modelling.
"""
import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings('ignore')

# Load
fm = pd.read_csv('feature_matrix.csv', parse_dates=['captured_ts', 'promised_date'])
transcripts = pd.read_csv('call_transcripts.csv')
labelled = pd.read_csv('labelled_call_ptps.csv')
annotated = pd.read_csv('annotated_ptp_sample.csv')

# ══════════════════════════════════════════════════════════════════════
# CHECK 1: Hedge/Firm/Condition keep-rate on TRAIN split only
# ══════════════════════════════════════════════════════════════════════
print("=" * 70)
print("CHECK 1: Lexicon keep-rate tables (TRAIN SPLIT ONLY)")
print("=" * 70)

# Use last-turn (full-call) rows only for per-PTP analysis
last_turn = fm.groupby('ptp_id').last().reset_index()
train_last = last_turn[last_turn['split'] == 'train']

print(f"\nTrain PTPs (full-call, last prefix row): {len(train_last)}")

for feat in ['has_hedging', 'has_firm', 'has_condition']:
    g = train_last.groupby(feat)['label'].agg(['mean', 'count'])
    print(f"\n  {feat} (TRAIN only):")
    for val, row in g.iterrows():
        print(f"    {feat}={val}: keep_rate={row['mean']:.3f} (n={int(row['count'])})")

# Now validate individual lexicon terms on TRAIN customer turns
print("\n--- Individual term keep rates (TRAIN split, full-call customer turns) ---")
train_ptp_ids = set(train_last['ptp_id'])
train_attempt_ids = set(train_last['call_id'])

train_cust = transcripts[
    (transcripts['call_id'].isin(train_attempt_ids)) &
    (transcripts['speaker'] == 'customer')
].copy()

# Get label per call_id
call_label = train_last[['call_id', 'label']].drop_duplicates()
train_cust = train_cust.merge(call_label, on='call_id', how='left')

from step2_features import HEDGE_WORDS, FIRM_WORDS, CONDITION_PHRASES, HARDSHIP_KEYWORDS

print("\n  HEDGE WORDS:")
for w in HEDGE_WORDS:
    mask = train_cust['text'].str.contains(re.escape(w), case=False, na=False)
    hits = mask.sum()
    if hits > 0:
        # Keep rate of PTPs that have at least one hit
        hit_calls = train_cust[mask]['call_id'].unique()
        hit_labels = call_label[call_label['call_id'].isin(hit_calls)]['label']
        no_hit_labels = call_label[~call_label['call_id'].isin(hit_calls)]['label']
        print(f"    '{w}': {hits} turn-hits, {len(hit_calls)} PTPs, "
              f"keep_rate={hit_labels.mean():.3f} vs no-hit={no_hit_labels.mean():.3f}")

print("\n  FIRM WORDS:")
for w in FIRM_WORDS:
    mask = train_cust['text'].str.contains(re.escape(w), case=False, na=False)
    hits = mask.sum()
    if hits > 0:
        hit_calls = train_cust[mask]['call_id'].unique()
        hit_labels = call_label[call_label['call_id'].isin(hit_calls)]['label']
        no_hit_labels = call_label[~call_label['call_id'].isin(hit_calls)]['label']
        print(f"    '{w}': {hits} turn-hits, {len(hit_calls)} PTPs, "
              f"keep_rate={hit_labels.mean():.3f} vs no-hit={no_hit_labels.mean():.3f}")

print("\n  CONDITION PHRASES:")
for w in CONDITION_PHRASES:
    mask = train_cust['text'].str.contains(re.escape(w), case=False, na=False)
    hits = mask.sum()
    if hits > 0:
        hit_calls = train_cust[mask]['call_id'].unique()
        hit_labels = call_label[call_label['call_id'].isin(hit_calls)]['label']
        no_hit_labels = call_label[~call_label['call_id'].isin(hit_calls)]['label']
        print(f"    '{w}': {hits} turn-hits, {len(hit_calls)} PTPs, "
              f"keep_rate={hit_labels.mean():.3f} vs no-hit={no_hit_labels.mean():.3f}")

# ══════════════════════════════════════════════════════════════════════
# CHECK 2: Unit test — prefix expansion correctness
# ══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("CHECK 2: Unit test — prefix expansion correctness (20 random PTPs)")
print("=" * 70)

from step2_features import check_lexicon, has_inaudible

np.random.seed(42)
test_ptp_ids = np.random.choice(fm['ptp_id'].unique(), size=20, replace=False)
errors = 0
tests = 0

for ptp_id in test_ptp_ids:
    ptp_rows = fm[fm['ptp_id'] == ptp_id].sort_values('turn_k')
    call_id = ptp_rows.iloc[0]['call_id']
    
    cust_turns = transcripts[
        (transcripts['call_id'] == call_id) &
        (transcripts['speaker'] == 'customer')
    ].sort_values('turn_idx')
    
    all_turns = transcripts[transcripts['call_id'] == call_id].sort_values('turn_idx')
    
    for _, stored_row in ptp_rows.iterrows():
        k = int(stored_row['turn_k'])
        prefix = cust_turns.iloc[:k + 1]
        this_turn = cust_turns.iloc[k]
        all_prefix = all_turns[all_turns['turn_idx'] <= this_turn['turn_idx']]
        
        # Recompute
        recomputed_hedge = sum(check_lexicon(t, HEDGE_WORDS, use_negation=True) for t in prefix['text'])
        recomputed_firm = sum(check_lexicon(t, FIRM_WORDS, use_negation=False) for t in prefix['text'])
        recomputed_cust_count = k + 1
        recomputed_mean_pause = prefix['pause_before_ms'].mean()
        recomputed_duration = all_prefix['end_ms'].max() - all_prefix['start_ms'].min()
        recomputed_mean_asr = prefix['asr_confidence'].mean()
        
        # Compare
        checks = [
            ('hedge_count', recomputed_hedge, stored_row['hedge_count']),
            ('firm_count', recomputed_firm, stored_row['firm_count']),
            ('cust_turn_count', recomputed_cust_count, stored_row['cust_turn_count']),
            ('mean_pause_ms', recomputed_mean_pause, stored_row['mean_pause_ms']),
            ('call_duration_ms', recomputed_duration, stored_row['call_duration_ms']),
            ('mean_asr_confidence', recomputed_mean_asr, stored_row['mean_asr_confidence']),
        ]
        
        for name, recomp, stored in checks:
            tests += 1
            if isinstance(recomp, float):
                if not np.isclose(recomp, stored, atol=1e-6):
                    print(f"  FAIL: {ptp_id} turn_k={k} {name}: recomputed={recomp:.4f} stored={stored:.4f}")
                    errors += 1
            else:
                if recomp != stored:
                    print(f"  FAIL: {ptp_id} turn_k={k} {name}: recomputed={recomp} stored={stored}")
                    errors += 1

if errors == 0:
    print(f"  ALL {tests} checks PASSED across 20 PTPs")
else:
    print(f"  {errors} FAILURES out of {tests} checks")

# ══════════════════════════════════════════════════════════════════════
# CHECK 3: Keep rate by hedge/firm within voice_bot vs tele_agent
# ══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("CHECK 3: Keep rate by hedge/firm within voice_bot and tele_agent")
print("=" * 70)

for channel in ['voice_bot', 'tele_agent']:
    ch_data = last_turn[last_turn['channel'] == channel]
    print(f"\n  Channel: {channel} (n={len(ch_data)})")
    for feat in ['has_hedging', 'has_firm']:
        g = ch_data.groupby(feat)['label'].agg(['mean', 'count'])
        for val, row in g.iterrows():
            print(f"    {feat}={val}: keep_rate={row['mean']:.3f} (n={int(row['count'])})")

# ══════════════════════════════════════════════════════════════════════
# CHECK 4: Hardship flag analysis
# ══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("CHECK 4: Hardship flag analysis")
print("=" * 70)

flagged_ptps = last_turn[last_turn['hardship_flag'] == 1]
print(f"\nTotal flagged PTPs: {len(flagged_ptps)} / {len(last_turn)}")

# Which trigger terms fire
flagged_call_ids = set(flagged_ptps['call_id'])
flagged_cust = transcripts[
    (transcripts['call_id'].isin(flagged_call_ids)) &
    (transcripts['speaker'] == 'customer')
]

print("\n--- Hardship keyword hit counts across flagged PTPs ---")
keyword_hits = {}
for w in HARDSHIP_KEYWORDS:
    mask = flagged_cust['text'].str.contains(re.escape(w), case=False, na=False)
    count = mask.sum()
    if count > 0:
        keyword_hits[w] = count
        
for w, c in sorted(keyword_hits.items(), key=lambda x: -x[1]):
    print(f"  '{w}': {c} turn-hits")

# Check if "salary"-type words are in hardship list (they shouldn't be)
print("\n--- Checking for salary/timing words in hardship list ---")
salary_like = [w for w in HARDSHIP_KEYWORDS if 'salary' in w.lower() or 'paisa' in w.lower()]
if salary_like:
    print(f"  WARNING: These terms look like timing/condition words, not hardship:")
    for w in salary_like:
        print(f"    '{w}'")
else:
    print("  OK: No salary/timing words in hardship list")

# Also check: how many are flagged purely from prior_hardship_flag or income_type
flagged_by_keyword = last_turn[last_turn['hardship_keyword_count'] > 0]
flagged_by_prior = last_turn[last_turn['prior_hardship_flag'] == 1]
flagged_by_income = last_turn[
    (last_turn['income_type'] == 'daily_wage') &
    (last_turn['ability_to_pay_estimate'].fillna(1) < 0.3)
]
print(f"\n--- Hardship flag breakdown ---")
print(f"  Flagged by keyword: {len(flagged_by_keyword)}")
print(f"  Flagged by prior rpc_hardship: {len(flagged_by_prior)}")
print(f"  Flagged by daily_wage + low ATP: {len(flagged_by_income)}")

# Print 30 random flagged transcripts
print("\n--- 30 random flagged PTP transcripts (customer turns + matched terms) ---")
np.random.seed(123)
sample_calls = np.random.choice(list(flagged_call_ids), size=min(30, len(flagged_call_ids)), replace=False)
for call_id in sample_calls[:30]:
    cust_texts = transcripts[
        (transcripts['call_id'] == call_id) &
        (transcripts['speaker'] == 'customer')
    ].sort_values('turn_idx')['text'].tolist()
    
    # Find which hardship terms match
    matched_terms = []
    full_text = ' '.join([str(t) for t in cust_texts]).lower()
    for w in HARDSHIP_KEYWORDS:
        if w.lower() in full_text:
            matched_terms.append(w)
    
    # Check if also flagged by prior/income
    ptp_row = last_turn[last_turn['call_id'] == call_id].iloc[0]
    triggers = []
    if ptp_row.get('prior_hardship_flag', 0) == 1:
        triggers.append('prior_rpc_hardship')
    if ptp_row.get('income_type') == 'daily_wage' and ptp_row.get('ability_to_pay_estimate', 1) < 0.3:
        triggers.append('daily_wage+low_atp')
    
    print(f"\n  [{call_id}] terms={matched_terms} triggers={triggers}")
    for t in cust_texts:
        print(f"    > {t}")

# Hardship recall on annotated genuine_infeasible
print("\n--- Hardship recall on annotated genuine_infeasible (proxy set) ---")
gi = annotated[annotated['annotated_type'] == 'genuine_infeasible']
gi_in_fm = gi.merge(last_turn[['ptp_id', 'hardship_flag']], on='ptp_id', how='inner')
print(f"  Annotated genuine_infeasible: {len(gi)}")
print(f"  Matched in feature_matrix: {len(gi_in_fm)}")
if len(gi_in_fm) > 0:
    recall = gi_in_fm['hardship_flag'].mean()
    print(f"  Hardship recall on genuine_infeasible: {recall:.3f} ({gi_in_fm['hardship_flag'].sum()}/{len(gi_in_fm)})")

# ══════════════════════════════════════════════════════════════════════
# CHECK 5: Why 24 labelled PTPs are missing from feature_matrix
# ══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("CHECK 5: Why 24 labelled PTPs are missing from feature_matrix")
print("=" * 70)

labelled_ids = set(labelled[labelled['attempt_id'].notna()]['ptp_id'])
# After censoring
labelled_call = pd.read_csv('labelled_call_ptps.csv')
labelled_call = labelled_call[labelled_call['attempt_id'].notna()]
# censored removal happened in step1 — there's 1 censored row removed there 
# but the feature matrix also excludes PTPs without transcripts

fm_ptp_ids = set(fm['ptp_id'])
missing = labelled_call[~labelled_call['ptp_id'].isin(fm_ptp_ids)]
print(f"\nLabelled call PTPs: {len(labelled_call)}")
print(f"In feature_matrix: {len(fm_ptp_ids)}")
print(f"Missing: {len(missing)}")

# Check if they have transcripts
ct_call_ids = set(transcripts['call_id'].unique())
missing_no_transcript = missing[~missing['attempt_id'].isin(ct_call_ids)]
missing_has_transcript = missing[missing['attempt_id'].isin(ct_call_ids)]
print(f"\n  Missing because no transcript: {len(missing_no_transcript)}")
print(f"  Missing despite having transcript: {len(missing_has_transcript)}")

if len(missing_no_transcript) > 0:
    print(f"\n  These {len(missing_no_transcript)} PTPs have attempt_ids not found in call_transcripts.csv:")
    for _, r in missing_no_transcript.head(10).iterrows():
        print(f"    {r['ptp_id']} -> attempt_id={r['attempt_id']}, channel={r['channel']}")

# Check what disposition these attempts have in dial_attempts
da = pd.read_csv('dial_attempts.csv')
missing_attempts = missing_no_transcript['attempt_id'].tolist()
da_missing = da[da['attempt_id'].isin(missing_attempts)]
if len(da_missing) > 0:
    print(f"\n  Dial attempt dispositions for missing PTPs:")
    print(f"    {da_missing['disposition'].value_counts().to_dict()}")
    print(f"    has_transcript: {da_missing['has_transcript'].value_counts().to_dict()}")

print("\nAll pre-training checks complete.")
