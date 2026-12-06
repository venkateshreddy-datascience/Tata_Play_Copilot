
# Tata Play Subscriber Retention & Support Copilot

## Overview

A reproducible, end-to-end synthetic-data project covering data quality, SQL, churn prediction, customer segmentation, next-cycle spend prediction, ticket automation, policy-grounded question answering, and retention briefs.

All records and policy documents used in this project are fictional. They are not actual Tata Play data, pricing, or policies. All monetary values are in Indian Rupees (INR).

The project brings together four connected components:

- **Part A:** Data auditing, cleaning, SQLite storage, and SQL analysis.
- **Part B:** Churn prediction, leakage prevention, model comparison, and cost-based threshold selection.
- **Part C:** Customer segmentation, next-cycle recharge prediction, and revenue-at-risk prioritisation.
- **Part D:** Ticket classification, structured extraction, policy retrieval, and retention brief generation.

## Reproduce

Use Python 3.11 or 3.12. From the repository root, run the following commands in order.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the project scripts in order:

```bash
python generate_data.py
python part_a.py
python part_b.py
python part_c.py
python part_d.py
python copilot.py
python submission_check.py
```

The generator's final output line should be:

```text
generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
```

Part D uses Chroma's built-in `ONNXMiniLM_L6_V2` embedding function to avoid the large PyTorch dependency. The embedding model downloads once on the first run.

The default LLM mode uses the deterministic offline mock client in `mock_llm.py`. Optional live mode is configuration-based and uses `LLM_MODE=live`, `LLM_API_KEY`, and an optional `LLM_URL`. Live mode is not required to reproduce the project.

---

## Part A

### Data Foundation: Audit, Clean, Store, and Query

The raw exports contain duplicate records, inconsistent city and auto-renew spellings, missing values, invalid ages, non-numeric recharge amounts, and recharge records for unknown subscribers.

The data-cleaning pipeline:

- Audits the raw subscriber and recharge tables.
- Removes exact duplicate records.
- Standardises city names and Yes/No auto-renew values.
- Converts ages outside the 10–100 range to missing values.
- Removes recharge records belonging to unknown subscribers.
- Standardises recharge statuses.
- Parses recharge dates.
- Rebuilds non-numeric recharge amounts using the subscriber's monthly recharge value.
- Preserves the plans table.

Missing values are not imputed in Part A. Imputation is performed inside the Part B training pipeline to prevent information from validation or test data influencing model fitting.

The pipeline creates three clean CSV files and a SQLite database containing the `subscribers`, `recharges`, and `plans` tables.

The SQL queries demonstrate:

- Revenue by plan.
- Identification of subscribers who never completed a successful recharge.
- `RANK()`, `DENSE_RANK()`, and `ROW_NUMBER()` window functions.
- Running totals using window functions.

### Measured Part A Results

**Raw table dimensions**

| Table | Rows | Columns |
|---|---:|---:|
| Subscribers | 2,415 | 17 |
| Recharges | 13,055 | 6 |

**Raw data quality findings**

| Finding | Result |
|---|---:|
| Duplicate subscriber rows | 15 |
| Duplicate recharge rows | 60 |
| Distinct subscriber IDs | 2,400 |
| Distinct recharge IDs | 12,995 |
| Non-numeric recharge amounts | 366 |
| Distinct raw city spellings | 22 |
| Distinct raw auto-renew spellings | 6 |
| Distinct raw status spellings | 6 |
| Age values outside 10–100 | 6 |

**Raw subscribers audit**

| Column | Data type | Missing | Missing % |
|---|---|---:|---:|
| subscriber_id | object | 0 | 0.00 |
| city | object | 0 | 0.00 |
| plan_id | object | 0 | 0.00 |
| tenure_months | int64 | 0 | 0.00 |
| age | float64 | 99 | 4.10 |
| payment_mode | object | 116 | 4.80 |
| auto_renew | object | 0 | 0.00 |
| add_on_count | int64 | 0 | 0.00 |
| monthly_recharge_inr | int64 | 0 | 0.00 |
| hours_watched_per_week | float64 | 0 | 0.00 |
| hd_hours_per_week | float64 | 0 | 0.00 |
| sports_hours_per_week | float64 | 0 | 0.00 |
| channels_watched | int64 | 0 | 0.00 |
| support_calls_90d | int64 | 0 | 0.00 |
| closure_request_logged | object | 0 | 0.00 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.00 |

**Raw recharges audit**

| Column | Data type | Missing | Missing % |
|---|---|---:|---:|
| recharge_id | object | 0 | 0.00 |
| subscriber_id | object | 0 | 0.00 |
| recharge_date | object | 0 | 0.00 |
| amount_inr | object | 0 | 0.00 |
| status | object | 0 | 0.00 |
| channel | object | 0 | 0.00 |

**Cleaned data results**

| Metric | Result |
|---|---:|
| Clean subscribers | 2,400 |
| Clean recharges | 12,985 |
| Rebuilt recharge amounts | 364 |
| Missing age after cleaning | 104 |
| Missing payment mode after cleaning | 114 |
| Churned subscribers | 514 |
| Churn rate | 21.42% |
| Successful recharge total | INR 6,457,573 |

**City distribution**

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

**Auto-renew distribution**

| Auto-renew | Subscribers |
|---|---:|
| No | 1,355 |
| Yes | 1,045 |

**Recharge status distribution**

| Status | Records |
|---|---:|
| Success | 11,442 |
| Failed | 1,422 |
| Pending | 121 |

### SQL Query Results

**Q1 — Revenue by plan**

| Plan | Revenue (INR) | Average recharge (INR) | Subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

**Q2 — Subscribers who never successfully recharged**

A total of **76 subscribers** had no successful recharge, including 68 subscribers with zero tenure.

A `LEFT JOIN` is used to retain subscribers even when they have no matching successful recharge. An `INNER JOIN` would remove these records.

**Q3 — Subscribers with RANK() = 1 by city**

| City | Rank 1 subscribers |
|---|---:|
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

Kolkata's first four records demonstrate how ranking functions handle ties.

| Subscriber ID | Total | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

`RANK()` and `DENSE_RANK()` preserve ties. `ROW_NUMBER()` assigns a unique position, using a deterministic subscriber ID tie-breaker.

**Q4 — TP00010 running recharge total**

| Recharge ID | Recharge date | Amount (INR) | Running total (INR) |
|---|---|---:|---:|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

---

## Part B

### Churn Prediction

The objective is to predict whether a subscriber will churn.

The target variable is `churned`, a binary classification target representing cancellation in the following month.

The business cost assumptions are:

- Missed churner: INR 1,200.
- Unnecessary retention offer: INR 300.

Two columns, `closure_request_logged` and `next_cycle_recharge_inr`, are excluded from the final model because they contain information that would not be appropriate to use as predictive inputs.

The data is divided into training, validation, and test sets using stratified splitting.

Preprocessing is performed inside a scikit-learn Pipeline. Imputers, the scaler, and the encoder are fitted using training data only.

Model selection and threshold selection use training and validation data. The test set is reserved for final evaluation.

The selected fitted pipeline is saved and reloaded to verify that predictions remain identical.

### Measured Part B Results

**Class distribution**

| Metric | Result |
|---|---:|
| Total subscribers | 2,400 |
| Churned subscribers | 514 |
| Churn rate | 21.42% |

**Data split**

| Dataset | Total rows | Churners |
|---|---:|---:|
| Training | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

**Feature set**

The final model uses 12 numeric and 4 categorical features.

Numeric features:

- tenure_months
- age
- add_on_count
- monthly_recharge_inr
- hours_watched_per_week
- hd_hours_per_week
- sports_hours_per_week
- channels_watched
- support_calls_90d
- n_success_6m
- n_failed_6m
- recency_days

Categorical features:

- city
- plan_id
- payment_mode
- auto_renew

**Leakage demonstration**

| Metric | Result |
|---|---:|
| Leakage experiment validation accuracy | 0.983 |
| Leakage experiment validation F1 | 0.961 |

These results demonstrate why leakage columns must be excluded from the final model.

**Baseline comparison**

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Majority baseline | 0.785 | — | — | 0.000 |
| Logistic Regression | 0.833 | 0.646 | 0.495 | 0.560 |

**Overfitting comparison**

| Model | Training accuracy | Validation F1 |
|---|---:|---:|
| Decision Tree | 1.000 | 0.459 |
| Random Forest | 1.000 | 0.514 |

**Decision tree depth experiment**

| Depth | Training accuracy | Validation F1 |
|---:|---:|---:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

**Preprocessing and tuning**

The preprocessing pipeline produced 31 output features. The training-only median age was 38, and the training-only scaler mean for tenure was approximately 22.65 months.

| Model | Best parameters | CV F1 | CV standard deviation |
|---|---|---:|---:|
| Logistic Regression | C = 100 | 0.507 | 0.035 |
| Random Forest | max_depth = 8, max_features = 5, n_estimators = 100 | 0.439 | 0.061 |

The Random Forest grid search evaluated 45 parameter combinations and completed 225 fits across five folds.

**Cost-based threshold selection**

| Model | Threshold | Validation cost |
|---|---:|---:|
| Logistic Regression | 0.20 | INR 56,400 |
| Random Forest | 0.30 | INR 53,100 |

Random Forest was selected with a threshold of **0.30**.

**Final test results**

| Metric | Result |
|---|---:|
| True negatives | 310 |
| False positives | 67 |
| False negatives | 29 |
| True positives | 74 |
| Precision | 0.525 |
| Recall | 0.718 |
| F1 score | 0.607 |
| Total test cost | INR 54,900 |
| No-action cost | INR 123,600 |
| Offer-everybody cost | INR 113,100 |

The selected threshold was chosen using validation data, not test data.

**Random Forest feature importance**

| Feature | Importance |
|---|---:|
| support_calls_90d | 0.1961 |
| recency_days | 0.0906 |
| tenure_months | 0.0818 |
| n_success_6m | 0.0786 |
| hd_hours_per_week | 0.0668 |

The results suggest that support-call frequency, recharge recency, and tenure are useful signals for identifying churn risk.

The fitted pipeline is saved as `outputs/churn_model.joblib`, and test predictions are saved in `outputs/test_scores.csv`.

---

## Part C

### Customer Segmentation and Spend Prediction

K-Means clustering is used to group subscribers based on:

- Tenure.
- Weekly viewing hours.
- Monthly recharge amount.

The features are standardised before clustering. Values of K from 2 to 8 are evaluated using inertia and silhouette score.

K=4 is selected for the named segment profiles because it provides four interpretable customer groups, even though K=2 has the highest silhouette score.

Cluster IDs are arbitrary labels, not an ordinal ranking.

A next-cycle recharge prediction model is trained using non-churned subscribers with an observed next-cycle recharge amount.

Ridge and Lasso regularisation are evaluated using five-fold cross-validation.

Revenue at risk is calculated as:

`Predicted churn probability × Predicted next-cycle recharge`

The top-15 revenue-at-risk list uses Part B test subscribers whose actual outcomes are already known. It illustrates the ranking method and is not a prospective business evaluation.

### Measured Part C Results

**K-Means evaluation**

| K | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 3728.2189 | 0.4199 |
| 3 | 2812.9584 | 0.3464 |
| 4 | 2193.9332 | 0.3400 |
| 5 | 1781.0921 | 0.3434 |
| 6 | 1502.4758 | 0.3440 |
| 7 | 1292.8304 | 0.3638 |
| 8 | 1191.4169 | 0.3355 |

**Selected segment profiles (K=4)**

| Segment | Size | Mean tenure | Mean weekly hours | Mean recharge (INR) | Churn rate |
|---|---:|---:|---:|---:|---:|
| Budget Subscribers | 593 | 23.58 | 7.08 | 301.33 | 22.43% |
| Established Viewers | 543 | 34.16 | 22.24 | 559.73 | 13.44% |
| Premium | 480 | 34.20 | 33.64 | 942.32 | 10.63% |
| At-Risk | 784 | 6.32 | 14.85 | 513.51 | 32.78% |

**Suggested segment actions**

| Segment | Suggested action |
|---|---|
| Budget Subscribers | Offer affordable plan options |
| Established Viewers | Reward loyalty and encourage renewal |
| Premium | Provide priority service and relevant premium add-ons |
| At-Risk | Proactive outreach and tailored retention offer |

**New subscriber assignment**

A new subscriber with:

- 4 months of tenure.
- 15 weekly viewing hours.
- INR 520 monthly recharge.

was assigned to the **At-Risk** segment.

The nearest-centroid calculation and the K-Means `predict()` result agreed.

Distances by cluster ID:

`[1.7083, 2.0937, 3.1170, 0.1529]`

**Viewing behaviour correlation**

| Feature | Hours watched | HD hours | Sports hours | Channels |
|---|---:|---:|---:|---:|
| Hours watched | 1.000 | 0.979 | 0.947 | 0.938 |
| HD hours | 0.979 | 1.000 | 0.927 | 0.921 |
| Sports hours | 0.947 | 0.927 | 1.000 | 0.891 |
| Channels | 0.938 | 0.921 | 0.891 | 1.000 |

The viewing variables are strongly correlated, which is relevant when interpreting regression coefficients.

**Spend prediction model comparison**

| Model | Test R² | MAE | RMSE |
|---|---:|---:|---:|
| Linear Regression | 0.9930 | 20.1567 | 24.7015 |
| Ridge | 0.9930 | 20.1564 | 24.7010 |
| Lasso | 0.9930 | 20.1135 | 24.6488 |

**Regularisation results**

| Model | Best alpha | CV R² |
|---|---:|---:|
| Ridge | 0.01 | 0.9941 |
| Lasso | 0.1 | 0.9941 |

Lasso reduced the coefficients of `tenure_months`, `hours_watched_per_week`, and `channels_watched` to zero.

The coefficient-stability experiment showed:

| Model | Coefficient standard deviation |
|---|---:|
| Linear Regression | 1.9451 |
| Ridge | 0.8955 |

**Revenue at risk**

| Metric | Result |
|---|---:|
| Top-15 revenue at risk | INR 8,716.53 |
| Actual churners in top 15 | 12 |

The priority list combines churn probability with predicted next-cycle recharge to rank subscribers by estimated revenue exposure.

---

## Part D

### Support Copilot

Part D combines language-model workflows, structured validation, policy retrieval, and retention brief generation.

The project uses a deterministic mock LLM client to support repeatable offline testing.

### 1. Ticket Classification

Three classification approaches were evaluated.

| Approach | Valid outputs | Correct predictions | Accuracy |
|---|---:|---:|---:|
| Weak classifier | 0 | 0 | Not measurable |
| Zero-shot | 146 | 123 | 84.25% |
| Few-shot | 146 | 142 | 97.26% |

Few-shot examples improved classification accuracy from 84.25% to 97.26%.

Four few-shot predictions were incorrect:

| Ticket ID | Actual category |
|---|---|
| T0041 | plan_change |
| T0094 | cancellation |
| T0110 | signal |
| T0136 | signal |

This demonstrates that examples can improve classification, but ambiguous tickets can still require human review.

### 2. LLM Client Demonstrations

The client demonstrations tested:

- Missing authentication returned HTTP 401.
- An incorrect endpoint returned HTTP 404.
- Token-limit handling returned `finish_reason=length`.
- Without conversation history, the client did not know the user's name.
- With conversation history, it correctly recalled the name Asha.
- Rate-limit recovery was demonstrated, with three recovered rate limits in the client demonstration.

The client demonstration made 33 POST calls.

### 3. Structured Extraction and Pydantic Validation

Ticket extraction uses structured output validation with Pydantic.

The first extraction attempt produced the following failures:

| First-attempt failure | Count |
|---|---:|
| Invalid JSON | 16 |
| Schema validation error | 16 |

The extraction recovery results were:

| Extraction status | Count |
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
- 23 rate limits were recovered during the extraction run.

Pydantic validation demonstrations included an urgency value exceeding its permitted upper limit and an invalid category value. These tests demonstrate how schema validation catches invalid structured responses.

### 4. Policy RAG Evaluation

The policy retrieval system uses five policy documents and generates 13 chunks using a 400-character chunk size and 60-character overlap.

The evaluation contains 16 questions.

**Main chunking results**

| Metric | Result |
|---|---:|
| Evaluation questions | 16 |
| Top-1 expected-file hits | 12 |
| Top-3 expected-file hits | 12 |
| Grounded expected facts | 12 |
| Unanswerable fallbacks | 4 |
| Unique ungrounded answers | 1 |
| Keyword baseline top-1 correct | 9 |

The keyword baseline retrieved the correct top-1 result for 9 out of 16 questions, or 56.25%.

**Similarity observations**

| Question type | Minimum similarity | Maximum similarity |
|---|---:|---:|
| Answerable | 0.3340 | 0.6366 |
| Unanswerable | -0.0466 | 0.3037 |

The observed similarity ranges show separation between answerable and unanswerable questions in this evaluation set. A retrieval rejection threshold should be selected using validation evidence rather than assumed to generalise to all future questions.

**Small-chunk comparison**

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

**Risk bands**

| Risk band | Count |
|---|---:|
| High | 14 |
| Medium | 1 |
| Total | 15 |

**Recommended actions**

| Retention action | Count |
|---|---:|
| Free add-on pack for 2 months | 6 |
| Auto-renew setup call and 7-day grace extension | 4 |
| 15% loyalty discount on the next three recharges | 4 |
| No offer; continue monitoring | 1 |

All 15 briefs passed Pydantic validation and the project's consistency checks.

The project uses a deterministic mock LLM client for reproducible offline testing. These results demonstrate the workflow and validation logic, not the real-world performance of a production language model.

---

## Limitations and Next Steps

The project demonstrates an end-to-end data and AI workflow, but several limitations should be considered:

1. **Synthetic data:** The subscriber records, recharge history, tickets, and policy documents are fictional. The results cannot establish actual Tata Play customer behaviour or policy compliance.

2. **Single observation window:** The churn label covers one observation window and one following month. Performance across different months or seasons has not been established.

3. **Deterministic mock LLM:** The mock client supports reproducible testing but does not represent the quality, latency, or failure modes of a production hosted language model.

4. **Illustrative revenue-at-risk list:** The top-15 priority list uses test subscribers whose outcomes are already known. It is not a prospective business evaluation.

5. **Retrieval threshold:** The rejection threshold is close to the boundary between answerable and unanswerable similarity scores. Its performance may change with different questions, documents, or embedding-library versions.

6. **Model generalisation:** The churn and spend models require evaluation on additional time periods and real-world data before operational use.

**Next steps**

- Validate the workflows using real, consented customer data.
- Evaluate churn model calibration and performance across multiple time periods.
- Monitor data quality, model drift, and prediction performance.
- Run a prospective retention experiment to measure the actual impact of offers.
- Improve retrieval evaluation with more policy questions and human-reviewed answers.
- Add human review for ambiguous tickets and policy responses.
- Integrate the workflows into a monitored application with appropriate access controls.
