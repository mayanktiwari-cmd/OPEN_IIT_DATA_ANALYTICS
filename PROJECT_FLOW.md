# PROJECT_FLOW.md — 2-Day Sprint Plan

> **Team B Focus**: Phase 2 Feature Engineering (NLP hedging/hesitation + dynamics features)
> **Deadline**: End of Day 2

---

## Timeline Overview

| Block | Time | Focus | Deliverable |
|---|---|---|---|
| **Day 1 AM** | 4 hours | Phase 1 (Labelling) + Data Validation | `labelled_ptps.csv` with correct labels + split tags |
| **Day 1 PM** | 4 hours | Phase 2 (Feature Engineering) | `call_features.csv` with all NLP + dynamics features |
| **Day 2 AM** | 4 hours | Phase 3 (Model Training + Calibration + Type Rules) | Trained model, calibrator, type predictions, hardship flags |
| **Day 2 PM** | 4 hours | Evaluation + Polish + Submission Prep | Evaluation report, visualisations, final notebook/script |

---

## Day 1 — Morning (Labelling + Validation)

### Task 1.1: Correct Labelling (1.5 hours)
**What**: Implement the labelling logic with the correct payment window.

```
1. Load ptps.csv, payments.csv, splits.csv
2. Parse captured_ts, promised_date, payment_ts as datetime
3. For each PTP, find payments WHERE:
   - Same account_id
   - payment_ts >= captured_ts
   - payment_ts <= promised_date + 3 days (grace)
4. Sum amounts -> total_paid
5. kept_90 = (total_paid >= 0.9 * promised_amount)
6. Mark censored if promised_date + 3 > max(payment_ts)
7. Join splits.csv on account_id
8. Save labelled_ptps.csv
```

**Deliverable**: `labelled_ptps.csv` (3,695 rows, with `kept_90`, `kept_any`, `keep_ratio`, `is_censored`, `split` columns)

**Fallback**: If the payment join is tricky (accounts with multiple PTPs), simplify: use the first payment after captured_ts only. Still better than the PDF's unbounded logic.

### Task 1.2: Data Validation Checks (1 hour)
**What**: Verify joins, check for issues, document findings.

```
1. Verify 3,067 call PTPs match to transcripts
2. Verify 0 accounts are missing from splits
3. Confirm column name: answerer_recorded (NOT answerer_relationship)
4. Confirm annotated types: agent_recorded_or_pushed (NOT agent_recorded)
5. Log 24 call PTPs with no transcript
6. Log agent leakage: all 30 agents in all 3 splits
7. Print keep rates by channel: voice_bot 33.2%, tele_agent 28.8%, field 21.3%
```

**Deliverable**: Validation log (printed in notebook or saved as text file)

### Task 1.3: Lexicon Preparation (1.5 hours)
**What**: Build the hedging, firm-commitment, and condition phrase dictionaries from actual data.

```
Hedge lexicon (verified against real data):
  EN:  maybe, perhaps, try, hopefully, might, possibly, not sure, will see, let me check
  HI:  shayad, koshish, dekhta, dekhte, dekhunga, pata nahi, ho sakta, try karunga, sochta
  KN:  nodtini (153 hits — primary Kanglish hedge marker)
  NOTE: nodona (0 hits), swalpa (0 hits) — REMOVE these from lexicon

Firm lexicon:
  EN:  definitely, confirm, sure, promise, guarantee, absolutely, for sure
  HI:  pakka (587 hits!), zaroor, bilkul
  KN:  khachit, nakki, maadtini (775 — "I will do"), kodtini (421 — "I will give")

Condition phrases:
  salary aayi toh, salary aane ke baad, salary bandre, jab tak, agar,
  paisa aaya toh, aane do, business se

Hardship keywords:
  medical, hospital, surgery, accident, lost job, no income, daily wage,
  bimari, naukri chali gayi, paisa nahi hai, kharchu bahut,
  aaspathre, kharchu jaasti, duddu illa, kelsa illa, dukaan mein sale nahi
```

**Deliverable**: `lexicons.json` or Python dict in `nlp_features.py`

---

## Day 1 — Afternoon (Feature Engineering — YOUR CORE WORK)

### Task 2.1: NLP Feature Pipeline (2.5 hours)
**What**: Build the feature extraction on customer turns.

```python
# Core function signature
def extract_nlp_features(call_id, transcripts_df, lexicons):
    """
    Filter to customer turns for this call_id.
    For each turn, check:
      - hedge_hit (with negation window: skip if preceded by "nahi", "not", "no" within 3 words)
      - firm_hit
      - condition_hit
      - inaudible_hit
    Return per-call aggregates.
    """
    return {
        'hedge_count': int,
        'firm_count': int,
        'condition_count': int,
        'inaudible_count': int,
        'has_hedging': bool,
        'has_firm': bool,
        'has_condition': bool,
        'hedge_ratio': float,        # hedge_count / cust_turn_count
        'firm_minus_hedge': int,     # net commitment signal
        'last_turn_hedge': bool,     # hedge in final customer turn
        'mean_asr_confidence': float,
    }
```

**Key implementation notes**:
- Use `str.contains()` with word boundaries where possible
- Negation check: if any of ["nahi", "not", "no", "never", "nako", "beda"] appears within 3 words before a hedge word, do NOT count it as a hedge
- `maadtini` and `kodtini` are Kanglish FIRM words (meaning "I will do/give"), not hedge words
- Handle `[inaudible]` separately as its own feature (high inaudible count = low-quality transcript = uncertain prediction)

**Deliverable**: `nlp_features.py` that can process all 3,067 call PTPs

### Task 2.2: Dynamics Feature Pipeline (1 hour)
**What**: Extract temporal features from transcript metadata.

```python
def extract_dynamics_features(call_id, transcripts_df):
    return {
        'cust_turn_count': int,
        'mean_pause_ms': float,
        'max_pause_ms': float,
        'call_duration_ms': int,     # max(end_ms) - min(start_ms)
        'cust_talk_ratio': float,    # sum of customer (end_ms - start_ms) / call_duration
    }
```

**Deliverable**: `dynamics_features.py`

### Task 2.3: Assemble Full Feature Matrix (0.5 hours)
**What**: Join all features into one DataFrame.

```
1. Start with labelled_ptps (3,695 rows)
2. Left-join NLP features on attempt_id (call PTPs only; field PTPs get NaN)
3. Left-join dynamics features on attempt_id
4. Left-join accounts.csv on account_id
5. Left-join lenders.csv on lender_id
6. Compute: days_to_promised, promised_overdue_ratio
7. Add: prev_ptp_count, prev_ptp_broken from accounts.csv
8. Compute point-in-time prior_attempt_count from dial_attempts.csv
9. Save as call_features.csv
```

**Deliverable**: `call_features.csv` — the complete feature matrix ready for model training

**Fallback**: If time runs out on the LLM fallback or dynamics features, you can skip them. The NLP features + account features alone will give a working model.

---

## Day 2 — Morning (Model Training)

### Task 3.1: Train LightGBM (2 hours)
**What**: Train the keep/broken binary classifier.

```
1. Load call_features.csv
2. Split by 'split' column (train / validation / test)
3. Define feature columns (drop IDs, dates, labels, payment_link_sent)
4. Handle categoricals: label-encode or one-hot (channel, answerer_recorded,
   portfolio, income_type, preferred_language, bucket_start, bureau_score_band,
   last_bounce_reason, lender_type)
5. Fill NaN for field PTPs' NLP features with 0 or -1 (explicit missing indicator)
6. Train LightGBM with:
   - objective='binary'
   - scale_pos_weight = (n_broken / n_kept) ~ 2.6
   - n_estimators=500, learning_rate=0.05, max_depth=6
   - early_stopping_rounds=50 on val AUC
7. Print feature importances
8. Save model.pkl
```

**Deliverable**: Trained model with train AUC, val AUC printed

**Fallback**: If LightGBM install fails, use `sklearn.ensemble.GradientBoostingClassifier` or `RandomForestClassifier`. Both work out of the box.

### Task 3.2: Calibration + Type + Hardship (2 hours)
**What**: Calibrate probabilities, assign PTP types, flag hardship.

```
1. Get val predictions -> fit IsotonicRegression
2. Apply calibration to test predictions
3. Run PTP type cascade (see ARCHITECTURE.md Step 14)
4. Run hardship keyword check on customer turns + account features
5. Compare predicted types to annotated_ptp_sample.csv on val+test (61 PTPs)
6. Print confusion matrix for type classifier
7. Save calibrator.pkl, type_rules.json
```

**Deliverable**: Calibrated predictions + type assignments + hardship flags on test set

---

## Day 2 — Afternoon (Evaluation + Submission)

### Task 4.1: Evaluation Report (2 hours)
**What**: Compute all metrics and generate plots.

```
Metrics to compute:
1. AUC-ROC on test set
2. AUC-PR on test set
3. ECE (10-bin) + reliability plot
4. Lift by decile table
5. Hardship detection recall (on accounts with rpc_hardship history or hardship keywords)
6. PTP type confusion matrix on annotated sample
7. Feature importance bar chart (top 15 features)
8. Ablation table: history-only AUC vs text-only AUC vs combined AUC
```

**Deliverable**: `evaluation_report.md` or section in final notebook with all plots

### Task 4.2: Final Notebook + Submission Prep (2 hours)
**What**: Clean up, document, package.

```
1. Create final notebook or script that runs end-to-end:
   labelling -> features -> train -> calibrate -> type -> hardship -> evaluate
2. Add markdown cells explaining each section
3. Include the JSON output example
4. Include ARCHITECTURE.md content as an appendix or separate file
5. Ensure all file paths are relative and reproducible
6. Test: restart kernel and run all cells
7. Package: zip the workspace folder
```

**Deliverable**: Submission-ready package

---

## Fallback Ladder (If Things Go Wrong)

| Problem | Fallback |
|---|---|
| LLM API fails / rate-limited | Drop LLM features entirely. Dictionary-only features are sufficient. |
| LightGBM install fails | Use `sklearn.ensemble.GradientBoostingClassifier` or `RandomForestClassifier` |
| Dynamics features buggy | Drop them. NLP + account + history features are enough. |
| Calibration is poor | Report uncalibrated probabilities with a disclaimer |
| Type classifier performs badly | Fall back to rules-only (no small classifier). 61 val+test PTPs is tiny anyway. |
| Time pressure on Day 2 PM | Skip ablation studies. Focus on: 1 AUC number, 1 calibration plot, 1 feature importance chart. |
| Entire NLP pipeline fails | Use ONLY account + history features. This will still give a reasonable baseline since `prev_ptp_broken` and `ability_to_pay_estimate` are strong predictors. |

---

## Critical Reminders

1. **Column name**: Use `answerer_recorded`, NOT `answerer_relationship`
2. **Type name**: Use `agent_recorded_or_pushed`, NOT `agent_recorded`
3. **Kanglish**: Use `nodtini` (153 hits), NOT `nodona` (0 hits) or `swalpa` (0 hits)
4. **Leakage**: Do NOT use `payment_link_sent` or `post_call_events` as features in the in-call model
5. **Agent stats**: Compute on train split ONLY, then lookup for val/test
6. **Hardship override**: When hardship_flag is True, action is ALWAYS escalate, NEVER a harder prompt
7. **Speaker filter**: NLP features on `speaker == 'customer'` ONLY (not 'agent', not 'bot')

---

## Questions I Could Not Answer From The Files

1. **Grace days**: I defaulted to 3. Do you want to try 5 or 7 as well and compare keep rates?
2. **Keep threshold**: I used 90% of promised_amount. Should we also report results at 80% and 100%?
3. **Prefix expansion**: Should we actually expand training data (one row per customer turn prefix) or just use the full-call features? Prefix expansion is more correct but increases training data 5x and adds complexity. With a 2-day deadline, full-call features might be more practical.
4. **Field PTPs**: Should we build a separate history-only model for the 605 field PTPs, or just include them in the same model with NLP features filled as NaN?
5. **LLM budget**: Do you have a Gemini / Groq API key ready? If not, we should skip the LLM fallback entirely and focus on the dictionary approach.
6. **Team coordination**: Are Teams A and C working in parallel on the labelling and model training? Or is your team doing everything end-to-end?
7. **Submission format**: Is the expected deliverable a Jupyter notebook, a Python script, a PDF report, or a combination?
