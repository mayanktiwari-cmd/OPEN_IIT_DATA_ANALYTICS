# ARCHITECTURE.md — Real-Time Fake PTP Detection

> **Problem Statement 1 — CreditNirvana**
> While a collections call is happening, estimate how likely the borrower's promise-to-pay is to be kept, classify its PTP type, flag hardship, and recommend an action — all in real time.

---

## 0. Data Inspection Findings and Mismatches

Before the architecture, here is everything found by inspecting the actual CSVs against the assumptions in the prompt and the PDF code.

### 0a. File-by-File Summary

| File | Rows | Cols | Key Nulls | Notes |
|---|---|---|---|---|
| `ptps.csv` | 3,696 | 13 | `attempt_id` 605 (16.4%), `visit_id` 3,091 (83.6%) | 3,091 call PTPs + 605 field PTPs, mutually exclusive |
| `call_transcripts.csv` | 39,194 | 8 | None | 3,367 unique `call_id`s; 16,223 customer turns |
| `post_call_events.csv` | 8,466 | 3 | None | 6 event types |
| `annotated_ptp_sample.csv` | 200 | 3 | None | 6 PTP types, split: train 139 / val 34 / test 27 |
| `payments.csv` | 2,162 | 5 | None | Date range: 2026-04-01 to 2026-07-24 |
| `accounts.csv` | 2,400 | 20 | `salary_credit_day` 68.2%, `ability_to_pay_estimate` 30.3% | Rich account-level features |
| `lenders.csv` | 6 | 4 | None | 6 lenders |
| `agents.csv` | 30 | 6 | `town_id` 70%, `tenure_months` 3.3% | 21 tele + 9 field agents + BOT01 |
| `dial_attempts.csv` | 51,105 | 16 | `ptp_id` 94% | Only 3,091 attempts have a PTP |
| `field_visits.csv` | 5,578 | 15 | `ptp_id` 89.2% | Only 605 visits have a PTP |
| `splits.csv` | 2,400 | 2 | None | train 1,680 / val 360 / test 360 (by account) |
| `addresses.csv` | 3,117 | 7 | None | Kannada and Hindi mixed addresses |

### 0b. Column Name Mismatch

> **CRITICAL**: The column in `ptps.csv` is **`answerer_recorded`**, NOT `answerer_relationship`.
> Values: `self` (3,524), `third_party` (114), `family_member` (58).
> All code and references must use `answerer_recorded`.

### 0c. Annotated Type Name Mismatch

> The 6th type in `annotated_ptp_sample.csv` is **`agent_recorded_or_pushed`**, not `agent_recorded`.
> Full distribution: genuine_feasible (54), genuine_infeasible (51), escape (35), repeat_promiser (29), third_party (18), agent_recorded_or_pushed (13).

### 0d. Join Gaps

| Join | Match | Gap |
|---|---|---|
| `ptps.attempt_id` to `call_transcripts.call_id` | 3,067 / 3,091 call PTPs | **24 call PTPs have no transcript** |
| `call_transcripts.call_id` to `ptps.attempt_id` | 3,067 / 3,367 transcribed calls | **300 transcribed calls have no PTP** (dispositions: third_party_contact 113, rpc_hung_up 60, rpc_call_back 42, rpc_refused 37, wrong_number 35, etc.) |
| `ptps.account_id` to `splits.account_id` | 1,933 / 1,933 | 0 missing |
| `ptps.account_id` to `accounts.account_id` | 1,933 / 2,400 accounts | All PTP accounts have account data |

### 0e. Speaker Values

> The PDF assumes `bot` and `customer`. The actual values are: **`agent`** (21,200 turns), **`customer`** (16,223 turns), **`bot`** (1,771 turns).
> Bot calls have 261 unique call_ids; agent calls have 3,106.
> Hedging features must filter on `speaker == 'customer'` only.

### 0f. Agent Leakage in Splits

> **ALL 30 agents appear in ALL 3 splits** (train, val, test). The split is by `account_id`, not by agent. This means agent-level aggregate features (e.g., peer keep rate) computed on train data could leak information about val/test accounts served by the same agent.
> **Mitigation**: Compute agent-level statistics using **train-split data only**, then look up during val/test.

### 0g. Keep Rate After Labelling

Using the correct label logic (payment between `captured_ts` and `promised_date + 3 days`, summed amount >= 90% of `promised_amount`):

| Segment | Keep Rate (>=90%) | Count |
|---|---|---|
| Overall | 27.9% | 1,030 / 3,696 |
| voice_bot | 33.2% | 83 / 250 |
| tele_agent | 28.8% | 818 / 2,841 |
| field | 21.3% | 129 / 605 |
| Any payment | 38.3% | 1,416 / 3,696 |

Only **1 PTP** is right-censored (promised_date + grace extends past data window end).

### 0h. Hedging Word Coverage (Customer Turns Only)

| Pattern Category | Hits | Examples |
|---|---|---|
| Hedge words (all langs) | 1,498 | shayad (220), koshish (153), try (401), maybe (117), nodtini (153) |
| Firm-commitment words | 2,022 | pakka (587), definitely, confirm, zaroor |
| Condition phrases | 685 | "salary aayi toh", "jab tak", "agar" |
| `[inaudible]` | 1,314 | -- |

> **Important Kanglish finding**: `nodona` and `swalpa` have **0 hits**. The actual Kanglish hesitation marker is **`nodtini`** (153 hits, meaning "I'll see / let me see"). Other high-frequency Kanglish words: `maadtini` (775), `kodtini` (421), `poora` (1,017), `haudu` (327), `illa` (324), `baaki` (394).

### 0i. Bugs in the PDF Code

1. **Payment-window label logic**: The PDF uses `payments['payment_ts'] >= ptps['captured_ts']` with no upper bound. This counts payments made months later for unrelated reasons as "kept". Must use `promised_date + grace_days` as the upper bound.
2. **Column name**: PDF may reference `answerer_relationship`; actual column is `answerer_recorded`.
3. **No censoring check**: PDF does not flag PTPs whose `promised_date + grace` extends past the last observable payment date.
4. **Aggregation loses sequence**: PDF's `groupby('call_id')` with `sum` / `max` discards the position of hedging within the call. A hedge on the last turn is more meaningful than one on the first.

### 0j. Hardship Signals

- `dial_attempts.csv` has **237 rows** with `disposition = 'rpc_hardship'`. **None** of these have a PTP. Only 5 have transcripts.
- Hardship must be detected from transcript text (e.g., "medical emergency", "hospital", "dukaan mein sale nahi ho rahi") since the disposition-based signal is unavailable for PTP calls.

---

## 1. System Overview (Plain Language)

The system has **four stages**:

1. **Training Pipeline (offline)**: Join all CSVs, create labels, compute features from transcripts + account history + agent stats, train a LightGBM model to predict keep probability, calibrate it, and build a PTP type classifier.

2. **Live Inference (per-turn, during a call)**: As each customer turn arrives, the system incrementally computes features from turns seen so far, combines them with pre-computed account/history features, and outputs a calibrated keep probability, PTP type, hardship flag, and a recommended action (selected from an approved prompt template list).

3. **Post-Call Stage**: After the call ends, post-call events (link opened, WhatsApp reply, inbound call) feed a second-stage model that adjusts the parking window and reminder schedule. Payments are later joined back to evaluate predictions.

4. **Dashboard and Feedback Loop**: Prediction logs + payment outcomes + agent stats feed a monitoring dashboard that tracks calibration drift, per-agent PTP quality, and model performance over time.

---

## 2. Mermaid Diagrams

### 2a. Training Pipeline

```mermaid
flowchart TD
    subgraph "Phase 1: Labelling"
        A["ptps.csv\n(3,696 rows)"] --> B["Join payments.csv\non account_id"]
        B --> C["Label: payment in\ncaptured_ts to promised_date+3d\nsum >= 90% promised_amount"]
        C --> D["Censoring check:\nexclude if promised_date+3d\n> last payment_ts"]
        D --> E["labelled_ptps\n(3,695 usable)"]
    end

    subgraph "Phase 1b: Split"
        E --> F["Join splits.csv\non account_id"]
        F --> G["train / val / test"]
    end

    subgraph "Phase 2: Feature Engineering"
        G --> H["Join call_transcripts.csv\non attempt_id = call_id"]
        H --> I["Customer-turn NLP features:\nhedge_count, firm_count,\ncondition_phrases, inaudible_count,\nmean_asr_confidence"]
        H --> J["Dynamics features:\ncust_turn_count, mean/max pause,\ntime_to_agree_ms, call_duration_ms"]
        G --> K["Account features:\nfrom accounts.csv\nbucket, dpd, portfolio,\nbureau_score_band, etc."]
        G --> L["History features point-in-time:\nprev_ptp_count, prev_ptp_broken,\nprior_dial_attempts\nall strictly before captured_ts"]
        G --> M["Agent features train-only:\npeer_keep_rate,\nagent_tenure, agent_channel"]
        G --> N["PTP metadata:\ndays_to_promised, promised/overdue ratio,\nchannel, answerer_recorded"]
    end

    subgraph "Phase 3: Model Training"
        I & J & K & L & M & N --> O["Feature matrix X, label y"]
        O --> P["Train LightGBM\nbinary: kept vs broken"]
        P --> Q["Isotonic calibration\nfit on val split"]
        Q --> R["Calibrated keep_probability"]
    end

    subgraph "Phase 4: Type and Hardship"
        R --> S["PTP Type Classifier:\nrule cascade + small model\ndev/test on annotated_ptp_sample"]
        S --> T["Hardship Flag:\nkeyword rules, recall-tuned"]
        T --> U["Save artifacts:\nmodel.pkl, calibrator.pkl,\ntype_rules.json, lexicons.json"]
    end
```

### 2b. Live Inference Sequence (Per Turn)

```mermaid
sequenceDiagram
    participant Call as Call Stream
    participant State as Call State Buffer
    participant Gate as PTP Gate
    participant FE as Feature Engine
    participant Model as LightGBM + Calibrator
    participant Rules as Decision Rules
    participant Out as Output

    Call->>State: New customer turn (turn_idx, text, pause_before_ms, asr_confidence)
    State->>State: Append to turn history
    State->>Gate: Has date/amount been stated?
    alt No date/amount yet
        Gate->>Out: SILENT (no prediction yet)
    else Date/amount present
        Gate->>FE: Compute features from turns 0..k
        FE->>FE: NLP features (hedge, firm, condition, inaudible)
        FE->>FE: Dynamics (pause stats, turn count, time_to_agree)
        FE->>FE: Lookup pre-computed account + history + agent features
        FE->>Model: Feature vector
        Model->>Model: LightGBM predict_proba then isotonic calibrate
        Model->>Rules: keep_probability
        Rules->>Rules: Assign PTP type (rule cascade)
        Rules->>Rules: Check hardship flag
        alt Hardship detected
            Rules->>Out: ESCALATE to human / restructuring offer
        else keep_prob below 0.3 (confident weak)
            Rules->>Out: Approved prompt template (counter-offer)
        else keep_prob between 0.3 and 0.7 (uncertain)
            Rules->>Out: ABSTAIN (no prompt, log only)
        else keep_prob above 0.7 (confident strong)
            Rules->>Out: Approved confirmation prompt
        end
        Out->>Out: Log prediction + evidence
    end
```

### 2c. Post-Call Stage

```mermaid
flowchart LR
    A["Call ends\nPTP recorded"] --> B["Post-call events stream:\npayment_link_sent,\nlink_opened,\nwhatsapp_confirmation,\nconfirmation_reply,\ninbound_call"]
    B --> C["Stage-2 model:\nupdate keep_probability\nwith post-call signals"]
    C --> D{"Updated probability"}
    D -->|High| E["Park: wait for payment"]
    D -->|Medium| F["Send reminder\napproved template"]
    D -->|Low| G["Escalate:\nearly follow-up call"]
    E & F & G --> H["Payment window closes\npromised_date + grace"]
    H --> I["Join payment outcome\nto feedback dashboard"]
```

### 2d. Feedback / Dashboard Loop

```mermaid
flowchart TD
    A["Prediction log\nptp_id, score, type,\nhardship_flag, timestamp"] --> D["Dashboard"]
    B["Payment outcomes\npayments.csv join"] --> D
    C["Agent stats\nagents.csv + dial_attempts"] --> D

    D --> E["Calibration plot\nby lender / channel"]
    D --> F["Score-decile lift chart"]
    D --> G["Agent PTP quality:\nraw vs quality-weighted"]
    D --> H["Flagged agent_recorded PTPs"]
    D --> I["Drift detection:\nfeature distributions over time"]
    D --> J["Hardship miss-rate audit"]

    E & F & G & H & I & J --> K["Retrain trigger\nif drift detected"]
```

---

## 3. Component-by-Component Table

| No | Component | Purpose | Inputs | Outputs | Owner/Team | Key Files/Code |
|---|---|---|---|---|---|---|
| 1 | **Labeller** | Create binary `kept` label from payment data | `ptps.csv`, `payments.csv` | `labelled_ptps` DataFrame with `kept_90`, `kept_any`, `keep_ratio`, `is_censored` | Team A (Phase 1) | `labelling.py` |
| 2 | **Splitter** | Assign train/val/test using provided splits | `splits.csv`, `labelled_ptps` | Split-tagged DataFrame | Team A | `labelling.py` |
| 3 | **NLP Feature Engine** | Extract hedging, firm-commitment, condition, inaudible features from customer turns | `call_transcripts.csv` (customer turns only) | Per-turn and per-call NLP feature columns | **Team B (Phase 2)** | `nlp_features.py`, `lexicons.json` |
| 4 | **Dynamics Feature Engine** | Compute temporal/behavioural features from transcript metadata | `call_transcripts.csv` (all turns) | `cust_turn_count`, `mean_pause_ms`, `max_pause_ms`, `time_to_agree_ms`, `call_duration_ms` | Team B | `dynamics_features.py` |
| 5 | **Account Feature Joiner** | Enrich PTPs with account-level attributes | `accounts.csv`, `lenders.csv` | Account feature columns joined to PTP rows | Team A | `account_features.py` |
| 6 | **History Feature Engine** | Compute point-in-time history features | `ptps.csv`, `dial_attempts.csv`, `accounts.csv` (`prev_ptp_count`, `prev_ptp_broken`) | `prior_attempt_count`, `prior_ptp_count`, `prior_keep_rate` (all strictly before `captured_ts`) | Team A | `history_features.py` |
| 7 | **Agent Feature Engine** | Peer-normalised agent stats (train-only) | `agents.csv`, `labelled_ptps` (train split) | `agent_peer_keep_rate`, `agent_tenure_months` | Team A | `agent_features.py` |
| 8 | **PTP Metadata Features** | Derived PTP-level features | `ptps.csv` | `days_to_promised`, `promised_overdue_ratio`, `channel`, `answerer_recorded` | Team A | `ptp_features.py` |
| 9 | **LightGBM Trainer** | Train binary classifier | Feature matrix + `kept_90` label | `model.pkl` | Team C (Phase 3) | `train.py` |
| 10 | **Isotonic Calibrator** | Calibrate raw probabilities | Model predictions on val split + true labels | `calibrator.pkl` | Team C | `calibrate.py` |
| 11 | **PTP Type Classifier** | Assign one of 6 PTP types | Calibrated score + features + rule cascade | `predicted_type` | Team C | `type_classifier.py` |
| 12 | **Hardship Flagger** | Detect hardship signals (recall-tuned) | Customer turn texts + account features | `hardship_flag` (bool) | Team B + C | `hardship.py` |
| 13 | **Decision Layer** | Map score + type + hardship to action | All model outputs | Approved prompt template ID or ESCALATE or ABSTAIN | Team C | `decision_rules.py` |
| 14 | **Optional LLM Fallback** | For turns with no dictionary hedge hit, query LLM for hesitation | Customer turn text (no-hedge subset) | `llm_hesitation_flag` (bool), cached to disk | Team B | `llm_fallback.py` |

---

## 4. Exact Order of Execution (Raw CSVs to Final Predictions)

### Step 1: Load and Parse
Load all CSVs. Parse `captured_ts`, `promised_date`, `payment_ts`, `attempt_ts` as datetime.

### Step 2: Label (Phase 1)
```
For each PTP in ptps.csv:
  1. Find all payments in payments.csv WHERE payment.account_id == ptp.account_id
     AND payment.payment_ts >= ptp.captured_ts
     AND payment.payment_ts <= ptp.promised_date + 3 days
  2. Sum matched payment amounts -> total_paid
  3. kept_90  = 1 if total_paid >= 0.9 * promised_amount, else 0
  4. kept_any = 1 if total_paid > 0, else 0
  5. is_censored = 1 if promised_date + 3 days > max(payments.payment_ts)
  6. Exclude censored PTPs (only 1 in this dataset)
```
**Output**: `labelled_ptps` (3,695 rows) with columns: all original ptps columns + `total_paid`, `keep_ratio`, `kept_90`, `kept_any`, `is_censored`.

### Step 3: Split
Join `labelled_ptps` on `account_id` to `splits.csv`. Tag every PTP with `train`, `validation`, or `test`.

### Step 4: NLP Features (Team B — Your Work)
```
For each call PTP (attempt_id is not null AND attempt_id exists in call_transcripts):
  1. Filter call_transcripts WHERE call_id == attempt_id AND speaker == 'customer'
  2. For each customer turn, compute:
     - hedge_hit:     regex match against hedge lexicon (with negation window check)
     - firm_hit:      regex match against firm-commitment lexicon
     - condition_hit: regex match against condition phrases
     - inaudible_hit: contains '[inaudible]'
  3. Aggregate per call:
     - hedge_count, firm_count, condition_count, inaudible_count
     - has_hedging (bool), has_firm (bool), has_condition (bool)
     - hedge_ratio = hedge_count / cust_turn_count
     - firm_minus_hedge = firm_count - hedge_count (net commitment signal)
     - last_turn_hedge (bool): was the LAST customer turn a hedge?
     - mean_asr_confidence (customer turns only)
```
**Output**: NLP feature columns joined to each PTP row.

### Step 5: Dynamics Features
```
For each call PTP with transcript:
  1. cust_turn_count = count of customer turns
  2. mean_pause_ms = mean of pause_before_ms for customer turns
  3. max_pause_ms = max of pause_before_ms for customer turns
  4. call_duration_ms = max(end_ms) - min(start_ms) across all turns
  5. time_to_agree_ms = start_ms of the first customer turn containing
     a date/amount or firm word minus start_ms of the first bot/agent turn
     asking for commitment
```

### Step 6: Account + Lender Features
```
Join accounts.csv on account_id.
Join lenders.csv on lender_id.
Select: portfolio, income_type, preferred_language, bucket_start, dpd_start,
        emi_amount, overdue_start, outstanding, salary_credit_day,
        bureau_score_band, other_active_loans, paid_other_lenders_30d,
        last_bounce_reason, ability_to_pay_estimate, lender_type.
```

### Step 7: History Features (Point-in-Time)
```
From accounts.csv: prev_ptp_count, prev_ptp_broken.
  (These are static snapshots from before the dataset period — safe to use.)

From dial_attempts.csv (strictly attempt_ts < current ptp.captured_ts):
  prior_attempt_count = count of dial attempts for this account before captured_ts
  prior_rpc_count = count where disposition starts with 'rpc_'
  prior_hardship_flag = any disposition == 'rpc_hardship'

From ptps.csv itself (for repeat promisers — strictly captured_ts < current PTP):
  within_dataset_prior_ptps = count of earlier PTPs for same account
  within_dataset_prior_kept = count of earlier kept PTPs (needs careful ordering)
```

### Step 8: Agent Features (Train-Split Only)
```
On train split only:
  For each agent_id, compute:
    agent_ptp_count = count of PTPs handled
    agent_keep_rate = mean of kept_90
    agent_peer_keep_rate = agent_keep_rate / mean(all agents keep_rate)

  From agents.csv: tenure_months, channel, language_team, shift

  For val/test: lookup the train-computed agent stats.
```

### Step 9: PTP Metadata Features
```
days_to_promised = (promised_date - captured_ts).days
promised_overdue_ratio = promised_amount / overdue_at_capture
channel (one-hot or label encode)
answerer_recorded (one-hot or label encode)
payment_link_sent -> EXCLUDED from in-call model (leakage)
```

### Step 10: Optional LLM Fallback
```
Filter customer turns where hedge_hit == False AND firm_hit == False.
Sample 500 of these. Send to Gemini Flash / Groq with:
  "Does this borrower show hesitation or weak intent? Answer YES or NO."
  Temperature=0, cache results to disk.
Evaluate: if adding llm_hesitation_flag improves val AUC, keep it.
Otherwise, drop it.
```

### Step 11: Assemble Feature Matrix
```
Concatenate all feature groups into X (feature matrix).
y = kept_90.
Drop: ptp_id, account_id, attempt_id, visit_id, captured_ts, promised_date,
      payment_link_sent, any post_call columns.
```

### Step 12: Train LightGBM
```
Train on train split. Tune on val split.
Key hyperparameters: n_estimators, max_depth, learning_rate, min_child_samples.
Use class_weight='balanced' or scale_pos_weight (kept rate about 28%).
```

### Step 13: Isotonic Calibration
```
Fit IsotonicRegression on val predictions vs val true labels.
Apply to all predictions going forward.
```

### Step 14: PTP Type Assignment (Rule Cascade)
```
Priority order:
  1. IF answerer_recorded == 'third_party' -> type = 'third_party'
  2. IF annotated_type available (from annotated_ptp_sample) -> use it (dev/test only)
  3. IF prev_ptp_broken / prev_ptp_count > 0.5 AND prev_ptp_count >= 2 -> 'repeat_promiser'
  4. IF keep_probability < 0.2 AND cust_turn_count <= 2 AND no hedge/firm words ->
     'agent_recorded_or_pushed' (agent likely recorded PTP without real borrower consent)
  5. IF keep_probability >= 0.5 AND condition_count == 0 -> 'genuine_feasible'
  6. IF keep_probability >= 0.5 AND condition_count > 0 -> 'genuine_infeasible'
  7. ELSE -> 'escape'
```

### Step 15: Hardship Flag (Recall-Tuned)
```
Hardship keyword list (customer turns):
  EN: "medical", "hospital", "surgery", "accident", "lost job", "no income",
      "daily wage", "cannot afford"
  HI: "bimari", "hospital", "naukri chali gayi", "paisa nahi hai",
      "kharchu bahut hai"
  KN: "aaspathre", "kharchu jaasti", "duddu illa", "kelsa illa"

Also flag if: accounts.income_type == 'daily_wage' AND ability_to_pay_estimate < 0.3
Also flag if: any prior dial_attempt for this account had disposition == 'rpc_hardship'

hardship_flag = True if ANY of the above triggers.
When hardship_flag is True: action is ALWAYS escalate/restructure, NEVER a harder prompt.
```

### Step 16: Final Output Record

```json
{
  "ptp_id": "PTP001234",
  "call_id": "AT0012345",
  "turn_idx": 7,
  "keep_probability": 0.34,
  "calibrated": true,
  "ptp_type": "escape",
  "hardship_flag": false,
  "action": "counter_offer",
  "prompt_template_id": "TMPL_PARTIAL_OFFER_01",
  "evidence": {
    "hedge_count": 2,
    "firm_count": 0,
    "condition_phrases": ["salary aayi toh"],
    "last_turn_hedge": true,
    "mean_pause_ms": 620.5,
    "prev_ptp_broken": 1,
    "key_text": "Koshish karunga. tareekh tak ho jayega shayad."
  },
  "timestamp": "2026-05-15T10:32:44+05:30"
}
```

---

## 5. Scoring Section

### 5a. Keep Probability
- **Model**: LightGBM binary classifier (kept_90 = 1 vs 0).
- **Raw output**: `predict_proba[:, 1]` gives uncalibrated probability.
- **Calibration**: Isotonic Regression fitted on validation split predictions. This ensures that "a score of 0.3 means roughly 30% of PTPs at this score level are actually kept."
- **Why isotonic over Platt**: LightGBM outputs can be non-linearly miscalibrated; isotonic is more flexible.

### 5b. PTP Type Assignment
See Step 14 above. Priority order ensures:
1. Structural facts (third_party, repeat history) override model score.
2. Model score + NLP features determine the remaining types.
3. The annotated sample (200 rows) is used for dev/test validation of this cascade, not for training.

### 5c. Hardship Override
- Hardship flag is computed independently of the keep probability.
- When `hardship_flag == True`, the decision layer **always** outputs `ESCALATE` regardless of score.
- This is a compliance requirement: nothing may lead to harsher treatment when hardship is present.

### 5d. Abstain Rule
- When `keep_probability` is between 0.3 and 0.7 AND `hardship_flag == False`: the system **abstains** from recommending a prompt.
- The PTP is logged with score and type, but no action is taken.
- Rationale: uncertain predictions should not drive agent behaviour.

---

## 6. Training vs Inference Differences

| Aspect | Training | Inference (Live Call) |
|---|---|---|
| **Data** | All turns of a completed call | Turns 0..k (prefix only, call in progress) |
| **Features** | Computed on full call transcript | Incrementally updated as each turn arrives |
| **Labels** | `kept_90` from payment join | Not available (predicted) |
| **History** | Point-in-time from CSVs | Looked up from a feature store / pre-computed table |
| **Agent stats** | Computed on train split | Frozen from last training run |
| **Latency** | Minutes (batch) | Under 200ms per turn (dictionary + model predict) |
| **Calibration** | Isotonic fitted on val | Same isotonic object applied |

### Avoiding Train/Serve Skew
1. **Shared feature code**: The exact same Python functions (`nlp_features.py`, `dynamics_features.py`, etc.) are used in both training and inference. No separate "inference feature pipeline."
2. **Prefix expansion during training**: To simulate live inference, training data is expanded so that for a call with K customer turns, there are K rows — one for each prefix length. Features for row k use only turns 0..k. This matches inference where we only see the call up to the current turn.
3. **Frozen lookups**: Agent stats and account features are pre-computed and stored in a lookup table. Both training and inference read from the same table format.

---

## 7. Evaluation Plan

### 7a. Primary Metrics
| Metric | Target | Notes |
|---|---|---|
| **AUC-ROC** | >= 0.75 | Primary ranking metric |
| **AUC-PR** | Report | Important due to class imbalance (28% positive) |
| **ECE (Expected Calibration Error)** | <= 0.05 | After isotonic calibration |
| **Reliability Plot** | Visual | 10-bin calibration curve |

### 7b. Operational Metrics
| Metric | Notes |
|---|---|
| **Lift by decile** | Top decile should have >= 2x base keep rate |
| **Hardship miss rate** | Percentage of true hardship cases that the flag misses. Target: <= 5% |
| **AUC vs call progress** | Plot AUC at turn 1, 2, 3, ..., max. Shows when the model becomes useful. |
| **PTP type accuracy** | On the 61 annotated val+test PTPs (34+27). Report confusion matrix. |

### 7c. Ablation Studies
| Ablation | Features Included | Expected |
|---|---|---|
| History only | prev_ptp_count, prev_ptp_broken, prior_attempts, agent stats, account | Baseline |
| Text only | NLP features (hedge, firm, condition, asr) | Shows NLP value-add |
| History + Text | Both | Should be best |
| + Dynamics | + pause, turn count, time_to_agree | Marginal improvement |
| + LLM fallback | + llm_hesitation_flag | Only if val AUC improves |

---

## 8. Risks and Limitations

### 8a. Data Risks
- **Censoring**: Only 1 PTP is right-censored, so this is negligible in this dataset. But in production with live data, censoring must be checked continuously.
- **Small annotated set**: Only 200 PTPs have annotated types (train: 139, val: 34, test: 27). The type classifier cannot be trained on this; it must be rule-based with the annotated set used only for validation.
- **24 call PTPs have no transcript**: These must use history-only features. Report their keep rate separately.

### 8b. Evaluation Risks
- **Offline-only evaluation**: We can only evaluate on historical data. A true test requires a randomised prompt/no-prompt trial in production to measure whether the model recommendations actually change behaviour.
- **No field-PTP transcripts**: 605 field PTPs (16.4%) have no transcript. They can only use account + history + agent features. Report their AUC separately as a known limitation.

### 8c. Fairness and Compliance Risks
- **Proxy discrimination**: `bureau_score_band`, `income_type`, `town_id`, and `preferred_language` may correlate with protected attributes (caste, religion, geography). Monitor per-group calibration.
- **Addresses.csv**: Per DPDP purpose limitation, raw address text should NOT be used as a feature. Only the `town_id` (already in accounts.csv) is safe.
- **Agent leakage**: All agents span all splits. Agent-level features must be computed on train only.
- **RBI Fair Practices**: All recommended prompts must come from a pre-approved template list. The system must never generate free-text prompts, even with an LLM.

### 8d. Production Risks
- **LLM dependency**: If the LLM API is down, the system must gracefully fall back to dictionary-only features. The LLM is optional, not critical.
- **Latency**: Dictionary lookup + LightGBM predict is under 10ms. LLM call adds 200-500ms. For real-time use, LLM should be async with the prediction served from dictionary features first and updated if LLM returns in time.
