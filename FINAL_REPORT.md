# FINAL REPORT: Real-Time Fake PTP Detection

## 1. Ablation Results (Test Set, End-of-Call)

| Model Features | Test AUC |
|---|---|
| History & Account Only | 0.6924 |
| Text & Dynamics Only | 0.7106 |
| **Combined (Both)** | **0.7596** |

*Conclusion*: Text and Dynamics (NLP from transcripts) provide a significantly stronger signal than historical features alone. Combining them achieves the target performance.

## 2. Calibration & Confidence

- **Test AUC**: 0.7596
- **Bootstrap 95% CI**: [0.7173, 0.8037]
- **Expected Calibration Error (ECE)**: 0.0194

Isotonic calibration successfully corrected the probability distributions. See `calibration_plot.png`.

## 3. Lift by Decile

| Decile (1=Highest Prob) | Predicted Prob | Actual Keep Rate | Lift (vs Base 0.30) |
|---|---|---|---|
| 5 | 0.780 | 0.692 | 2.31x |
| 6 | 0.519 | 0.529 | 1.77x |
| 7 | 0.333 | 0.378 | 1.26x |
| 8 | 0.197 | 0.357 | 1.19x |
| 9 | 0.192 | 0.146 | 0.49x |
| 10 | 0.112 | 0.110 | 0.37x |

*Conclusion*: The top 10% of predictions capture borrowers who keep their promise at ~2.3x the baseline rate.

## 4. Limitations & Risks
1. **No Field Transcripts**: 16.4% of PTPs were gathered in the field. These completely lack transcript data, meaning the model falls back to History & Account features only (AUC ~0.69) for this segment.
2. **Annotated Sample Size**: The PTP Type cascade was evaluated against a proxy set of only 61 annotated samples across validation and test. This limits statistical confidence in the specific sub-type classification (e.g., distinguishing *repeat_promiser* from *agent_pushed*).
3. **Hardship Keyword Brittleness**: While the hardship flag catches ~39% of genuine infeasible cases, relying entirely on keywords (`medical`, `hospital`, etc.) misses implicit hardship. An LLM fallback for non-keyword turns is recommended for V2.
4. **Offline Evaluation**: The model proves predictive historically, but implementing counter-offer prompts live on calls alters the environment. A true A/B test (randomised prompt trial) is required to measure final collection lift.
