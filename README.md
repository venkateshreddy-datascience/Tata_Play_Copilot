# Tata Play Subscriber Retention & Support Copilot

## Overview

A reproducible, end-to-end synthetic-data project covering data quality, SQL, churn prediction, customer segmentation, next-cycle spend prediction, ticket automation and policy-grounded retention briefs. All records and policy documents are fictional and are not actual Tata Play data, pricing or policy. All currency values are INR.

## Reproduce

Use Python 3.11 or 3.12. From the repository root, run these commands in order:

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pip freeze > requirements.txt
python generate_data.py
python part_a.py
python part_b.py
python part_c.py
python part_d.py
python copilot.py
python finalize_readme.py
python submission_check.py
```

The generator's final line must be `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`. `generate_data.py` and `mock_llm.py` are reconstructed from the source code embedded in the supplied PDF, preserving the deterministic generator and mock behaviour. If your programme also supplied separate original `.py` files, replace these reconstructed copies with those originals before submission, as the brief requires the supplied files to be committed unmodified. Part D uses Chroma's built-in `ONNXMiniLM_L6_V2` embedding function to avoid the large PyTorch dependency; its model downloads once on first run. The default LLM mode is offline `mock_llm.py`; optional live mode is configuration-only (`LLM_MODE=live`, `LLM_API_KEY`, optional `LLM_URL`) and is never used for grading.

## Part A

The raw exports contain duplicate records, inconsistent city/auto-renew/status spellings, missing values, invalid ages, non-numeric recharge amounts and recharge rows for unknown subscribers. The pipeline audits both raw tables, removes exact duplicates, standardises the seven cities and Yes/No auto-renew values, sets ages outside 10–100 to missing, removes orphan recharges, lowercases statuses, parses dates and rebuilds non-numeric recharge amounts from the subscriber's monthly recharge value. It copies plans unchanged. No missing values are imputed in Part A: imputation belongs inside the training-only Part B pipeline to prevent test-data information leaking into model fitting.

The script writes clean CSVs, a SQLite database with `subscribers`, `recharges` and `plans`, and the four requested SQL queries. It prints the audit summaries and query results. The SQL uses successful recharges for revenue calculations; Q2 uses a LEFT JOIN to retain subscribers with no successful recharge; Q3 demonstrates RANK, DENSE_RANK and ROW_NUMBER; Q4 computes a windowed running total.

### Measured Part A results

Raw subscribers shape: **(2415, 17)**; raw recharges shape: **(13055, 6)**. Exact duplicate rows: subscribers 15, recharges 60. Distinct IDs: 2400 subscribers and 12995 recharge IDs. Raw non-plain-numeric recharge amounts: 366; raw city spellings: 22; raw auto-renew spellings: 6; raw status spellings: 6; age values outside 10–100: 6.

**Raw subscribers audit**

| column | dtype | missing | missing_pct |
| --- | --- | --- | --- |
| subscriber_id | object | 0 | 0.0 |
| city | object | 0 | 0.0 |
| plan_id | object | 0 | 0.0 |
| tenure_months | int64 | 0 | 0.0 |
| age | float64 | 99 | 4.1 |
| payment_mode | object | 116 | 4.8 |
| auto_renew | object | 0 | 0.0 |
| add_on_count | int64 | 0 | 0.0 |
| monthly_recharge_inr | int64 | 0 | 0.0 |
| hours_watched_per_week | float64 | 0 | 0.0 |
| hd_hours_per_week | float64 | 0 | 0.0 |
| sports_hours_per_week | float64 | 0 | 0.0 |
| channels_watched | int64 | 0 | 0.0 |
| support_calls_90d | int64 | 0 | 0.0 |
| closure_request_logged | object | 0 | 0.0 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.0 |

**Raw recharges audit**

| column | dtype | missing | missing_pct |
| --- | --- | --- | --- |
| recharge_id | object | 0 | 0.0 |
| subscriber_id | object | 0 | 0.0 |
| recharge_date | object | 0 | 0.0 |
| amount_inr | object | 0 | 0.0 |
| status | object | 0 | 0.0 |
| channel | object | 0 | 0.0 |

Clean subscribers: 2400 rows; cities {'Mumbai': 524, 'Delhi': 436, 'Chennai': 391, 'Bengaluru': 386, 'Hyderabad': 262, 'Pune': 245, 'Kolkata': 156}; auto-renew {'No': 1355, 'Yes': 1045}; missing age 104; missing payment_mode 114; churned 514 (21.42%). Clean recharges: 12985 rows; statuses {'success': 11442, 'failed': 1422, 'pending': 121}; rebuilt amount values: 364; successful recharge total: **INR 6,457,573**.

**Q1 — revenue by plan**

| plan_name | revenue_inr | avg_recharge_inr | subscribers |
| --- | --- | --- | --- |
| Premium | 1471199.0 | 860.35 | 339 |
| Standard | 1323622.0 | 492.6 | 559 |
| Standard HD | 1283471.0 | 645.61 | 407 |
| Premium Plus | 1262398.0 | 1075.3 | 228 |
| Basic | 782554.0 | 326.61 | 493 |
| Basic Lite | 334329.0 | 224.83 | 298 |

**Q2 — never successfully recharged:** 76 subscribers, including 68 with zero tenure. An INNER JOIN would silently remove subscribers without a matching successful recharge, so those 76 records would disappear instead of being identified.

**Q3 — subscribers with RANK() = 1 by city**

| city | rank_one_subscribers |
| --- | --- |
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

Kolkata first four:

| subscriber_id | total | rnk | dense_rnk | row_num |
| --- | --- | --- | --- | --- |
| TP00074 | 6876.0 | 1 | 1 | 1 |
| TP00917 | 6876.0 | 1 | 1 | 2 |
| TP00143 | 6582.0 | 3 | 2 | 3 |
| TP01355 | 6582.0 | 3 | 2 | 4 |

For “top spender per city”, use `ROW_NUMBER()` with a deterministic subscriber_id tie-breaker to return exactly one row; `RANK()` and `DENSE_RANK()` preserve ties and can return multiple rows.

**Q4 — TP00010 running total**

| recharge_id | recharge_date | amount_inr | running_total |
| --- | --- | --- | --- |
| R000053 | 2025-10-15 00:00:00 | 498.0 | 498.0 |
| R000055 | 2025-12-15 00:00:00 | 498.0 | 996.0 |
| R000056 | 2026-01-15 00:00:00 | 498.0 | 1494.0 |
| R000057 | 2026-02-15 00:00:00 | 498.0 | 1992.0 |
| R000058 | 2026-03-13 00:00:00 | 498.0 | 2490.0 |


## Part B

The target is `churned` (binary category; April 2026 cancellation). A missed churner costs INR 1,200 and an unnecessary retention offer costs INR 300. The model features are twelve numeric and four categorical predictors. `closure_request_logged` and `next_cycle_recharge_inr` are leakage columns and are used only in the explicit leakage demonstration, never in the final model.

The data is split into training, validation and test sets in that order (80/20 stratified, then 75/25 of the 80% development set). Imputers, scaler and encoder are fitted inside a Pipeline on training rows only. Cross-validation and model/threshold selection use training and validation only. The test set is used once for final evaluation and saved subscriber-level scores. The chosen threshold is the lowest-cost value on the validation cost curve, not a value copied from the brief or selected on test data. The selected fitted pipeline is saved and reloaded to verify identical predictions.

`outputs/part_b_summary.json` records the selected model, threshold and test metrics; terminal output records model comparisons and tuning results.

### Measured Part B results

Class balance: **514 / 2,400 churned (21.42%)**. Feature set: 12 numeric (tenure_months, age, add_on_count, monthly_recharge_inr, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d, n_success_6m, n_failed_6m, recency_days) and four categorical (`city`, `plan_id`, `payment_mode`, `auto_renew`). Split sizes and churners: {'train': 1440, 'validation': 480, 'test': 480} and {'train': 308, 'validation': 103, 'test': 103}.

Leakage columns excluded from final models: `closure_request_logged` and `next_cycle_recharge_inr`. Leakage experiment validation accuracy 0.983, churn F1 0.961. Majority baseline: {'accuracy': 0.7854166666666667, 'f1': 0.0}; logistic pipeline: {'accuracy': 0.8333333333333334, 'precision': 0.6455696202531646, 'recall': 0.49514563106796117, 'f1': 0.5604395604395604}. Overfit comparison: {'DecisionTree': {'train_accuracy': 1.0, 'validation_f1': 0.4594594594594595}, 'RandomForest': {'train_accuracy': 1.0, 'validation_f1': 0.5142857142857142}}.

**Decision-tree depth sweep**

| depth | train_accuracy | validation_f1 |
| --- | --- | --- |
| 1 | 0.8145833333333333 | 0.43386243386243384 |
| 2 | 0.8319444444444445 | 0.4129032258064516 |
| 3 | 0.8388888888888889 | 0.40764331210191085 |
| 4 | 0.84375 | 0.42168674698795183 |
| 5 | 0.8625 | 0.5288461538461539 |
| 6 | 0.8826388888888889 | 0.5446009389671361 |
| 7 | 0.9076388888888889 | 0.4880382775119617 |
| 8 | 0.9243055555555556 | 0.4892703862660944 |
| 9 | 0.94375 | 0.46788990825688076 |
| 10 | 0.9569444444444445 | 0.44036697247706424 |

Preprocessing: {'output_columns': 31, 'median_age': 38.0, 'scaler_mean_tenure': 22.65277777777778, 'full_mean_tenure': 22.46}. The scaler mean differs from the full-data mean because the scaler is fitted on training rows only; validation and test rows do not influence it. Logistic regression grid: best {'model__C': 100}, CV F1 0.507 (std 0.035); Random Forest grid: best {'model__max_depth': 8, 'model__max_features': 5, 'model__n_estimators': 100}, CV F1 0.439 (std 0.061). The Random Forest grid contains 45 combinations and 225 fits across five folds.

Validation cost choices: [{'model': 'logistic', 'threshold': 0.20000000000000004, 'validation_cost': 56400}, {'model': 'random_forest', 'threshold': 0.30000000000000004, 'validation_cost': 53100}]. Selected model: **random_forest**, threshold 0.30. Test confusion counts TN/FP/FN/TP: ['310', '67', '29', '74']; precision 0.525, recall 0.718, F1 0.607, total cost **INR 54,900**. No-action cost is INR 123,600; offering everybody costs INR 113,100. The selected pipeline was saved, reloaded and checked for identical test predictions. The threshold was selected on validation data; test data was used once for final evaluation.

Random Forest top features: [['num__support_calls_90d', 0.19612241003586522], ['num__recency_days', 0.09064598085253882], ['num__tenure_months', 0.08184598227173234], ['num__n_success_6m', 0.07859055738299943], ['num__hd_hours_per_week', 0.06680165501038611]]. Logistic coefficient readings: [['num__tenure_months', -0.5111594532404532], ['num__support_calls_90d', 1.0746821349127929], ['num__n_failed_6m', 0.21107427482189156]].


## Part C

K-means uses standardised tenure, weekly viewing hours and monthly recharge, with K=2…8 evaluated using inertia and silhouette score. K=4 is used for the named segment profile; cluster IDs are arbitrary labels, not an ordinal ranking. Segment names and actions are derived from profile statistics. The new-subscriber assignment is checked using scaled Euclidean centroid distances and `predict`.

The spend model is trained only on non-churned subscribers with an observed next-cycle recharge. Ridge and Lasso alpha are selected with five-fold CV on the training split. Correlated viewing variables are examined, and a coefficient-stability experiment compares ordinary least squares with Ridge. Revenue at risk is probability of churn multiplied by predicted next-cycle recharge. The top-15 list uses Part B test subscribers whose outcomes are already known; it illustrates the ranking method and is not a forward-looking evaluation.

### Measured Part C results

**K-means sweep**

| k | inertia | silhouette |
| --- | --- | --- |
| 2 | 3728.218940329595 | 0.4199240208026058 |
| 3 | 2812.95840287088 | 0.3463761200943379 |
| 4 | 2193.933175025371 | 0.3400109580284944 |
| 5 | 1781.092127878505 | 0.3433652794755344 |
| 6 | 1502.4758191592905 | 0.34402889184125757 |
| 7 | 1292.8304309709115 | 0.3638109368290012 |
| 8 | 1191.4168779480924 | 0.3355320518462635 |

Chosen K=4. Segment profile:

| segment_id | size | mean_tenure | mean_hours | mean_monthly_recharge | churn_rate | segment_name | recommended_action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 593 | 23.58347386172007 | 7.077065767284991 | 301.3254637436762 | 0.224283305227656 | Budget Subscribers | Offer affordable plan options |
| 1 | 543 | 34.16206261510129 | 22.238858195211787 | 559.7274401473296 | 0.13443830570902393 | Established Viewers | Reward loyalty and encourage renewal |
| 2 | 480 | 34.202083333333334 | 33.638958333333335 | 942.3229166666666 | 0.10625 | Premium | Protect with priority service and relevant premium add-ons |
| 3 | 784 | 6.316326530612245 | 14.85076530612245 | 513.5076530612245 | 0.3278061224489796 | At-Risk | Proactive outreach and tailored retention offer |

New subscriber (4 months, 15 hours/week, INR 520): nearest segment **At-Risk**, distances by cluster ID [1.708266475802958, 2.09366501097796, 3.1170353547743073, 0.1529471858536735]; hand-computed nearest centroid agrees with `predict`.

Correlation matrix:

| feature | hours_watched_per_week | hd_hours_per_week | sports_hours_per_week | channels_watched |
| --- | --- | --- | --- | --- |
| hours_watched_per_week | 1.0 | 0.9788028063238217 | 0.9469007133701174 | 0.9378396051698829 |
| hd_hours_per_week | 0.9788028063238217 | 1.0 | 0.9266893059580039 | 0.9208447778701108 |
| sports_hours_per_week | 0.9469007133701174 | 0.9266893059580039 | 1.0 | 0.8913728774497703 |
| channels_watched | 0.9378396051698829 | 0.9208447778701108 | 0.8913728774497703 | 1.0 |

Regression test results:

| model | test_r2 | mae | rmse |
| --- | --- | --- | --- |
| LinearRegression | 0.9929951843387628 | 20.156735059801782 | 24.701480538036588 |
| Ridge | 0.9929954387100552 | 20.15635710103173 | 24.70103203197464 |
| Lasso | 0.9930250563326836 | 20.113493930121134 | 24.648754608626472 |

Regularization CV: {'Ridge': {'best_alpha': 0.01, 'cv_r2': 0.9941145214761355}, 'Lasso': {'best_alpha': 0.1, 'cv_r2': 0.9941211630059918}}. Lasso zero coefficients: ['tenure_months', 'hours_watched_per_week', 'channels_watched']. Coefficient stability (population standard deviation, ddof=0): {'LinearRegression': 1.9451437152262965, 'Ridge': 0.895521672000723}.

Top-15 revenue-at-risk total: **INR 8,716.53**; actual churners in the list: **12 of 15**.

## Part D — Support Copilot

### 1. Ticket Classification

Three classification approaches were evaluated:

| Approach | Valid Outputs | Correct Predictions | Accuracy |
|---|---:|---:|---:|
| Weak classifier | 0 | 0 | Not measurable |
| Zero-shot | 146 | 123 | 84.25% |
| Few-shot | 146 | 142 | 97.26% |

The weak classifier failed to produce valid outputs. Zero-shot classification achieved 84.25% accuracy, while few-shot examples improved accuracy to 97.26%.

Four few-shot predictions were incorrect:

| Ticket ID | Actual Category |
|---|---|
| T0041 | plan_change |
| T0094 | cancellation |
| T0110 | signal |
| T0136 | signal |

This demonstrates that few-shot examples improve classification, but ambiguous tickets can still require human review.

### 2. LLM Client Demonstrations

The client demonstrations tested:

- Missing authentication returned HTTP 401.
- An incorrect endpoint returned HTTP 404.
- Token-limit handling returned `finish_reason=length`.
- Without conversation history, the client did not know the user's name.
- With conversation history, it correctly recalled the name Asha.
- Rate-limit recovery was demonstrated successfully, with three recovered rate limits in the client demonstration.

The generated summary recorded 254 total POST calls.

### 3. Structured Extraction and Pydantic Validation

Ticket extraction used structured output validation.

The first extraction attempt produced:

| First-Attempt Failure | Count |
|---|---:|
| Invalid JSON | 16 |
| Schema validation error | 16 |

The extraction recovery results were:

| Extraction Status | Count |
|---|---:|
| Valid on first attempt | 118 |
| Valid after retry | 28 |
| Manual review required | 4 |
| Total tickets | 150 |

Additional extraction findings:

- 31 records indicated a refund request.
- 75 records had a null subscriber ID.
- 146 extractions were valid after recovery.
- 4 records remained for manual review.

Pydantic validation demonstrations included an urgency value exceeding its permitted upper limit and an invalid category value. These demonstrate how schema validation catches invalid structured responses.

### 4. Policy RAG Evaluation

The policy retrieval system used five policy documents and generated 13 chunks using a 400-character chunk size and 60-character overlap.

The evaluation contained 16 questions.

**Main Chunking Results**

| Metric | Result |
|---|---:|
| Evaluation questions | 16 |
| Top-1 expected-file hits | 12 |
| Top-3 expected-file hits | 12 |
| Grounded expected facts | 12 |
| Unanswerable fallbacks | 4 |
| Unique ungrounded answers | 1 |
| Keyword baseline top-1 correct | 9 |

The keyword baseline retrieved the correct top-1 result for 9 of 16 questions (56.25%).

**Similarity Observations**

| Question Type | Minimum Similarity | Maximum Similarity |
|---|---:|---:|
| Answerable | 0.3340 | 0.6366 |
| Unanswerable | -0.0466 | 0.3037 |

The observed similarity ranges show separation between answerable and unanswerable questions in this evaluation set. A retrieval rejection threshold should be selected using validation evidence rather than assumed to generalise to all future questions.

**Small-Chunk Comparison**

A second experiment used 25 smaller chunks.

| Metric | Result |
|---|---:|
| Chunk count | 25 |
| Top-3 expected-file hits | 12 |
| Top-3 fact hits | 11 |
| Grounded fact hits | 8 |

Although smaller chunks increased the number of chunks from 13 to 25, they did not improve the expected-file top-3 hit count. The grounded-fact results also show that retrieving a relevant document does not automatically guarantee a fully grounded answer.

### 5. Retention Briefs

The copilot generated 15 valid retention briefs.

| Risk Band | Count |
|---|---:|
| High | 14 |
| Medium | 1 |
| Total | 15 |

Recommended actions:

| Retention Action | Count |
|---|---:|
| Free add-on pack for 2 months | 6 |
| Auto-renew setup call and 7-day grace extension | 4 |
| 15% loyalty discount on the next three recharges | 4 |
| No offer; continue monitoring | 1 |

The project uses a deterministic mock LLM client for reproducible offline testing. These results demonstrate the workflow and validation logic, not the real-world performance of a production language model.

## Limitations and Next Steps

- The data and policy documents are synthetic and cannot establish real-world Tata Play performance or policy compliance.
- The churn label covers one observation window and one following month; temporal generalisation is not established.
- The mock language model is deterministic and does not represent the quality, latency or failure modes of a production hosted model.
- The revenue-at-risk priority list is calculated from test subscribers whose outcomes are already known, so it is illustrative rather than a prospective business evaluation.
- The retrieval rejection threshold sits near the boundary between answerable and unanswerable similarity scores and may move with embedding-library versions.
- Before production, validate on real consented data, monitor drift and calibration, run a prospective retention experiment, and add human review for ambiguous tickets and policy responses.
