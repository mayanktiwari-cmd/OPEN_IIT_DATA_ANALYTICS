# CreditNirvana Problem Statement 1: Real-Time Fake PTP Detection
## Comprehensive System, Methodology & Data Engineering Architecture

---

## 1. Executive Summary & Problem Context

In debt collections and recovery across Indian retail loans, MSME, credit cards, two-wheelers, and microfinance, the standard successful milestone of a borrower interaction is a **Promise to Pay (PTP)**.

### The Core Problem
Historically, **more than half of captured PTPs never turn into a payment**. In this synthetic portfolio:
* **64.8% of promises break**; only **35.2% are kept**.
* Each broken promise incurs three severe business costs:
  1. **Lost Contact Window**: The account is "parked" (suppressed from outreach) for 7–10 days until the promised date, allowing delinquency to age.
  2. **Escalated Channel Costs**: When the promise breaks, the account must be touched via higher-cost channels:
     - SMS / WhatsApp: Fraction of a rupee
     - AI Voice Bot: ₹1–3 per call
     - Tele-callers: ₹15–30 per connected call
     - Field Visits: ₹150–400 per visit
  3. **Metric Gaming**: Human agents and voice bots evaluated on raw PTP counts inflate numbers with fake promises, hiding true cash recovery.

### The Objective
Build a **real-time AI credibility service** running inside CreditNirvana’s platform that:
1. Analyzes live conversation audio and streaming code-mixed transcripts in **$<300\text{ ms}$**.
2. Evaluates the probability that the promise will be fulfilled ($P(\text{kept})$) and classifies the borrower's intent across **6 operational PTP types**.
3. Prompts the agent/bot *before the call hangs up* (e.g., ask for ₹1,500 token payment via UPI immediately, or shift the date to post-salary).
4. Replaces static 7-day parking with **risk-adjusted dynamic parking windows**.

---

## 2. Master Data Architecture & Schema Overview

The workspace combines shared platform tables with PS-1 specific interaction tables:

```
                      ┌──────────────────────┐
                      │    lenders.csv       │
                      │     (6 lenders)      │
                      └──────────┬───────────┘
                                 │
                                 ▼
┌──────────────────┐  ┌──────────────────────┐  ┌──────────────────┐
│   splits.csv     │◄─┤    accounts.csv      ├─►│   payments.csv   │
│  (2,400 rows)    │  │ (2,400 loan accounts)│  │ (2,162 payments) │
└──────────────────┘  └──────────┬───────────┘  └──────────────────┘
                                 │
                 ┌───────────────┴───────────────┐
                 │ 1:N                           │ 1:N
                 ▼                               ▼
       ┌───────────────────┐           ┌───────────────────┐
       │ dial_attempts.csv │           │     ptps.csv      │
       │  (51,105 calls)   │           │   (3,696 PTPs)    │
       └─────────┬─────────┘           └─────────┬─────────┘
                 │ 1:1                           │ 1:N
                 ▼                               ▼
       ┌───────────────────┐           ┌───────────────────┐
       │call_transcripts   │           │ post_call_events  │
       │  (39,194 turns)   │           │  (8,466 events)   │
       └───────────────────┘           └─────────┬─────────┘
                                                 │
                                                 ▼
                                       ┌───────────────────┐
                                       │  annotated_sample │
                                       │   (200 labels)    │
                                       └───────────────────┘
```

| Table | File Path | Total Rows | Primary Purpose |
| :--- | :--- | :--- | :--- |
| **`ptps`** | `data/ps1_fake_ptp/ptps.csv` | 3,696 | Every recorded PTP (calls: 3,091, field: 605). |
| **`call_transcripts`** | `data/ps1_fake_ptp/call_transcripts.csv` | 39,194 | Turn-by-turn dialogue in Hinglish, Kanglish, English with pause latencies. |
| **`post_call_events`** | `data/ps1_fake_ptp/post_call_events.csv` | 8,466 | WhatsApp delivery, payment links opened, customer replies. |
| **`annotated_sample`** | `data/ps1_fake_ptp/annotated_ptp_sample.csv` | 200 | Benchmark sample labeled into 6 PTP categories. |
| **`accounts`** | `data/shared/accounts.csv` | 2,400 | Master credit file: salary credit day, DPD, bureau score, prior broken PTPs. |
| **`payments`** | `data/shared/payments.csv` | 2,162 | Actual money received across UPI, NACH, branch cash, etc. |
| **`dial_attempts`** | `data/shared/dial_attempts.csv` | 51,105 | Call attempts, talk durations, who hung up, agent remarks. |
| **`agents`** | `data/shared/agents.csv` | 30 | Tele-callers, field agents, voice bots. |
| **`splits`** | `data/shared/splits.csv` | 2,400 | Account-level train/val/test splits (70/15/15) with zero leakage. |

---

## 3. Phase 1 (Team A): Target Engineering & Label Generation

### Flaws in the Initial Guide Baseline
The initial PDF guideline proposed:
```python
# Baseline Guide Check
merged_data['is_valid_payment'] = merged_data['payment_ts'] >= merged_data['captured_ts']
ptp_labels = merged_data.groupby('ptp_id')['is_valid_payment'].max()
```
* **Flaw 1**: Unbounded time horizon allowed payments made 3 months later to count as fulfilling this promise (inflating keep rate to an artificial 70.9%).
* **Flaw 2**: Ignored multi-installment partial payments.
* **Flaw 3**: Ignored rupee amounts (treating ₹200 the same as ₹20,000).

### The Upgraded Labeling Framework
We engineered a multi-horizon, continuous target framework with multi-installment summation:

$$\text{fulfillment\_score} = \text{clip}\left(\frac{\sum (\text{Payment Amount} \times \text{Decay Factor})}{\text{Promised Amount}},\ 0.0,\ 1.0\right)$$

$$\text{kept\_promise} = \mathbf{1}_{(\text{fulfillment\_score} \ge 0.90)}$$

---

## 4. Parameter Justifications: Why We Chose Every Number

| Parameter | Value | Operational & Banking Justification |
| :--- | :--- | :--- |
| **Operational Grace Period** | **+2 Days (48 Hours)** | **Clearing Latency**: NEFT and NACH auto-debits process in T+1 or T+2 cycles. Payments made on weekends clear on Monday. A 48-hour grace window prevents false negatives caused by banking delays. |
| **Extended Cure Window** | **+14 Days** | **Billing Cycle Boundary**: Retail loans follow a 30-day EMI cycle. An observation window beyond 14 days risks attributing payments meant for the *next* EMI to this promise. |
| **Kept Promise Threshold** | **90% (`0.90`)** | **Bank Charges & Rounding**: Bounced loans incur ₹250–₹500 bounce fees and GST. A customer owing ₹10,400 often pays ₹10,000 round EMI. In banking, recovering $\ge 90\%$ is a successful commercial resolution. Calling a 95% recovery a "defaulter" is economically invalid. |
| **Daily Delay Penalty** | **3% / day (Floor: 50%)** | **Cost of Waiting**: Delayed funds still recover principal, but capital was tied up and collection follow-up costs were incurred. A 3% daily decay discounts late completions while the 50% floor ensures 100% cures always receive substantial positive credit. |
| **Continuous Target Bounds** | **$[0.0, 1.0]$** | **Expected Rupee Recovery**: Allows management to calculate $\mathbb{E}[\text{Cash Recovered}] = \text{Promised Amount} \times \widehat{\text{Score}}$. Natively supports soft-label binary cross-entropy. |

### Empirical Results of Phase 1
* **`kept_promise = 1`**: **1,181 promises (32.0%)**
* **`kept_promise = 0`**: **2,515 promises (68.0%)**
* Granular Operational Breakdown (`cure_status`):
  - `ON_TIME_FULL`: **984** (Cleared 100% on time)
  - `LATE_CURED`: **40** (Split payment: partial on time, remainder cleared late)
  - `DELAYED_FULL`: **444** (Cleared 100% with minor delay)
  - `PARTIAL_ONLY`: **538** (Token / incomplete payment)
  - `TOTAL_DEFAULT`: **1,690** (Paid ₹0)

---

## 5. Multi-Modal Feature Engineering Engine

To model credibility accurately, features were extracted across four distinct modalities:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           FEATURE EXTRACTION MATRIX                         │
├──────────────────────┬──────────────────────┬───────────────────────────────┤
│ 1. Conversational    │ 2. Acoustic & Timing │ 3. Account Context            │
│ • Multi-lingual      │ • Turn latency       │ • Salary alignment (days)     │
│   hedging regex      │   (pause_before_ms)  │ • Prior broken PTP ratio      │
│ • Hardship distress  │ • ASR confidence     │ • Overdue-to-debt ratio       │
│   keywords           │   degradation        │ • Bounce reason category      │
│ • Customer talk      │ • Total call talk    │ • Bureau score band           │
│   duration share     │   duration           │ • Paid other lenders flag     │
└──────────────────────┴──────────────────────┴───────────────────────────────┘
```

### Key Domain Signals from `accounts.csv`, `payments.csv` & `dial_attempts.csv`:
1. **Salary Cycle Alignment (Cash Timing)**:
   - `salary_credit_day`: The exact day of the month the borrower receives salary.
   - `days_from_salary` = $|\text{Promised Day} - \text{Salary Day}|$
   - `is_salary_window`: Boolean (1 if promised within 0–5 days after salary credit). **Strongest positive feasibility predictor**.
   - `is_pre_salary_hazard`: Boolean (1 if promised 1–4 days *before* payday when borrower bank balance is at its monthly low). Highly predictive of **broken/escape promises**.
2. **Historical Settlement Latency ("Days to Settle Prior Payment")**:
   - `days_since_last_payment`: Days elapsed between previous payment and this PTP capture date.
     - Borrowers settling within 1–5 days prior are actively curing in tranches $\rightarrow$ High credibility.
     - Borrowers with 60+ days or never paid (-1.0) signal entrenched delinquency.
   - `last_payment_amount`: Amount of the previous payment.
3. **Telephony Avoidance Intensity (Dodged Calls)**:
   - `prior_unanswered_calls`: Count of prior `no_answer`, `call_rejected`, and `switched_off` dials before picking up.
   - High avoidance intensity ($>10$ dodged calls) indicates the borrower picked up under extreme fatigue, heavily triggering **Escape Promises**.
4. **Broken Promise Velocity & Debt Strain**:
   - `broken_ptp_ratio` = $\frac{\text{prev\_ptp\_broken}}{\text{prev\_ptp\_count} + 1}$. Primary predictor of `repeat_promiser`.
   - `overdue_ratio` = $\frac{\text{overdue\_start}}{\text{outstanding}}$. Measures debt solvency distress.
   - `promised_to_emi_ratio` = $\frac{\text{promised\_amount}}{\text{emi\_amount}}$. Identifies full installments vs. token amounts.
5. **Liquidity Prioritization**:
   - `paid_other_lenders_30d`: If true, borrower had liquidity but prioritized other lenders over this debt.
6. **Bounce Reason Diagnosis**:
   - `insufficient_funds` (liquidity strain) vs. `stop_payment` (customer dispute/refusal).

---

## 6. The 6-Class PTP Taxonomy & Operational Actions

| PTP Operational Type | Core Psychological Reality | Optimal In-Call & Post-Call Action |
| :--- | :--- | :--- |
| **`genuine_feasible`** | Borrower intends to pay and has cash flow. | Park until promised date; send 1 WhatsApp reminder 24h prior. |
| **`genuine_infeasible`** | Sincere borrower facing severe hardship/cash mismatch. | **Do not pressure.** Offer restructuring, split EMIs, or align date to salary. |
| **`escape`** | Agreed solely to hang up the phone. | In-call prompt: *"Ask for ₹1,500 token payment right now via UPI link."* Shorten parking to 24–48h. |
| **`third_party`** | Family member/colleague promised on borrower's behalf. | Do not park account; schedule an evening verification call directly with borrower. |
| **`repeat_promiser`** | Chronic broken promise history. | Park for 24h max; escalate to supervisor or early field visit. |
| **`agent_recorded_or_pushed`** | Agent forced or fabricated promise to hit daily targets. | Route to Quality/Integrity review; call borrower to verify; audit agent. |

---

## 7. Iterative Curriculum Self-Training Pipeline

### Why Not Unsupervised Clustering (K-Means)?
Unsupervised clustering groups points by Euclidean distances in feature space (e.g., loan balance), mixing evasive borrowers with genuine hardship borrowers simply because their debt amounts were similar.

### The Self-Training Architecture
We implemented an **Iterative Curriculum Self-Training Pipeline**:
1. **Round 0**: Initialized with the **200 Gold Benchmark Seeds**, applying sample weights (`high`: 1.0, `medium`: 0.7, `low`: 0.3) to down-weight annotator noise.
2. **Rounds 1–14 ($P \ge 0.80$)**: Trained LightGBM and iteratively added only predictions meeting strict **$\ge 80\%$ confidence**.
   - Round 1 added +1,661 rows.
   - Round 2 added +779 rows.
   - Round 3 added +314 rows.
   - By Round 14, **3,352 rows (90.7% of the entire dataset!)** were labeled with $\ge 80\%$ certainty.
3. **Curriculum Relaxation**: Gradually relaxed the confidence threshold for the remaining borderline cases ($0.75 \rightarrow 0.70 \rightarrow \dots$) until **100% of all 3,696 rows were labeled**.

### Final 100% Labeled Distribution:
| Category | Total Count | % of Dataset | Label Quality Tier Breakdown |
| :--- | :--- | :--- | :--- |
| **`third_party`** | **991** | 26.8% | `gold_annotated`: **200** (5.4%) |
| **`genuine_feasible`** | **911** | 24.6% | `pseudo_high_conf_ge_80`: **3,152** (85.3%) |
| **`genuine_infeasible`** | **571** | 15.5% | `pseudo_medium_conf_ge_60`: **271** (7.3%) |
| **`repeat_promiser`** | **503** | 13.6% | `pseudo_low_conf`: **73** (2.0%) |
| **`escape`** | **477** | 12.9% | |
| **`agent_recorded_or_pushed`** | **243** | 6.6% | |

---

## 8. Compliance, Governance & Business Value

1. **RBI Fair Practices Code Safeguards**:
   - The model features an **asymmetric loss penalty**: misclassifying `genuine_infeasible` (hardship) as `escape` is penalized $5\times$ more heavily than the reverse.
   - Vulnerable borrowers are routed to restructuring, never subjected to punitive collection pressure.
2. **DPDP Act (Data Protection) Compliance**:
   - Acoustic hesitation features (`pause_before_ms`) and ASR confidence are processed ephemeral-only for live inference; raw biometrics are not permanently retained.
3. **Causal Measurement via Randomized Controlled Trial (RCT)**:
   - Because in-call prompts actively change borrower behavior, standard offline accuracy on historical passive data is subject to policy intervention bias.
   - Evaluation is measured via an A/B test (Control: callers without prompts vs. Treatment: callers receiving real-time prompts) measuring **Net Rupee Recovery Uplift** and **Wasted Parking Days Saved**.

---

## 9. Inventory of Artifacts & Execution Scripts

| File Name | Location | Description |
| :--- | :--- | :--- |
| **`generate_phase1_labels.py`** | Root | Script that generates multi-horizon payment labels. |
| **`team_a_final_labels.csv`** | Root | Master Phase 1 deliverable with binary and continuous targets. |
| **`execute_iterative_self_training.py`** | Root | Complete script implementing the $P \ge 0.80$ curriculum self-training loop. |
| **`team_a_final_labels_full_pseudolabeled.csv`** | Root | Final dataset with 100% of rows labeled across the 6 categories with confidence scores and quality tiers. |
| **`PHASE_1_README.md`** | Root | Detailed Phase 1 parameter and banking justification document. |
| **`COMPLETE_PS1_EXECUTION_README.md`** | Root | This comprehensive master documentation. |
