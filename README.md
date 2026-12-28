# Customer Churn Prediction & Campaign Analytics System
 
An end-to-end machine-learning customer intelligence and churn decision-support system for understanding customer behavior, predicting churn risk, prioritizing retention opportunities, analyzing campaign performance, and quantifying customer-level economic exposure.
 
---
 
## Built With
 
Python | Pandas | NumPy | scikit-learn | Plotly | Streamlit | pytest
 
---
 
## Overview
 
This project combines customer profiles, transaction history, campaign activity, and machine-learning predictions into a single analytical application. 
 
The workflow runs from controlled CSV ingestion through validation, preprocessing, feature engineering, churn modeling, and interactive Streamlit decision support.
 
**Project Positioning**: This is a portfolio-oriented decision-support system. It is not an autonomous campaign execution platform, production deployment, or treatment-effect model.
 
---
 
## Key Capabilities
 
**Data Management**
- Controlled CSV ingestion with schema validation
- Data quality checks (types, dates, duplicates, cross-file consistency)
- Upload resource limits and file validation
**Feature Engineering**
- Customer-level behavioral features
- RFM (Recency, Frequency, Monetary) analysis
- Transaction-based metrics
- Campaign engagement features
**Churn Prediction**
- 90-day churn probability prediction
- Risk classification (Low/Medium/High/Very High)
- Confusion matrix and ROC-AUC evaluation
**Customer Segmentation**
- 7-segment RFM segmentation
- Champions, Loyal Customers, At Risk, Lost, and more
- Retention priority scoring (0-100 scale)
**Campaign Analytics**
- Sent → Delivered → Clicked → Redeemed funnel tracking
- Campaign-type performance analysis
- Customer affinity across campaign types
**Economic Intelligence**
- Customer value calculation from transaction history
- Retention cost from campaign spend
- Estimated 90-day revenue exposure proxy
- Historical campaign spending reported separately
**Model Diagnostics**
- Churn threshold sensitivity analysis
- Segment-level model performance auditing
- Feature importance reporting
- Failure mode analysis
---
 
## System Architecture
 
```
Customer CSV Data
       |
       v
   Schema Validation
   Data Quality Checks
       |
       v
   Preprocessing
   (Types, Dates, IDs)
       |
       v
   Feature Engineering
   (RFM, Behaviour, Campaign)
       |
       v
   90-Day Churn Label
       |
       v
   Machine Learning
   (Logistic Regression / Decision Tree / Random Forest / Gradient Boosting)
       |
       v
   Customer Intelligence Layer
   (Probability, Risk, Segmentation)
       |
       +-- Campaign Analytics
       |   (Funnel, Affinity)
       |
       +-- Model Diagnostics
       |   (Threshold, Audit)
       |
       +-- Economic Intelligence
           (90-day exposure, Historical Cost)
       |
       v
   Streamlit Dashboard
   (9 Functional Views)
```
 
---
 
## Data Schema
 
### Raw Input Files
 
**Customers**
```
customer_id | gender | age | city | registration_date
```
 
**Transactions**
```
transaction_id | customer_id | transaction_date | bill_amount | outlet
```
 
**Campaigns**
```
campaign_id | customer_id | campaign_date | campaign_type | reward_type
reward_value | campaign_cost | sent | delivered | clicked | redeemed
redemption_date
```
 
### Validation Controls
 
Uploaded data is checked for:
- Required and unexpected columns
- Data type correctness
- Date validity
- Missing values and duplicates
- Identifier validity
- Customer reference integrity
- Cross-file consistency
- File size limits (50 MB max)
- Row limits (500,000 per file)
- Upload count limits (4 files per upload)
---
 
## Feature Engineering
 
### RFM Metrics
 
**Recency** - Days since the customer's last purchase
 
**Frequency** - Total number of purchases made
 
**Monetary** - Total customer spending
 
 
### Customer Features
 
| Feature | Description |
|---------|-------------|
| Customer Tenure | Days since registration |
| Average Bill | Mean transaction value |
| Average Purchase Gap | Average days between purchases |
| Campaigns Sent | Number of campaigns delivered to customer |
| Campaigns Clicked | Number of campaigns clicked |
| Campaigns Redeemed | Number of campaigns redeemed |
| Delivery Rate | Percentage of campaigns delivered |
| Click Rate | Percentage of campaigns clicked |
| Redemption Rate | Percentage of campaigns redeemed |
 
 
### Churn Definition
 
```
churn = 1 → No purchase during the next 90 days
churn = 0 → At least one purchase during the next 90 days
```
 
The model estimates the probability that a customer will fail to make a purchase during the following 90 days, given information available at the observation date.
 
---
 
## Machine Learning Models
 
### Temporal evaluation

Gradient Boosting is the validation-selected default. All four models remain
available through the sidebar or `src.ml.model_bundle.resolve_model_path(name)`.
Each model was searched over 25 randomized configurations on seven expanding
temporal folds with mature labels; calibration choices and threshold selection
use development predictions only. The held-out 31 March 2026 cohort was
reported in earlier versions, so independent prospective data is still needed.

| Test metric | Gradient Boosting |
|---|---:|
| Accuracy | 75.98% |
| Precision | 50.30% |
| Recall | 79.15% |
| F1 | 61.51% |
| ROC-AUC | 0.8340 |
| Average precision | 0.7234 |
| Brier score | 0.1344 |

The operating threshold is 8.11%, selected to maximize validation precision
with at least 80% validation recall. Validation recall was 80.26%; test recall
was 79.15%, not a guaranteed minimum.

```text
TN: 494   FP: 165
FN: 44    TP: 167
```

The training workflow rebuilds as-of features from the raw CSVs, uses the
original feature table only for its quarterly observation schedule, and
excludes labels without a complete 90-day outcome window. The included
run assumes complete transaction coverage through 27 August 2026.
Verify that coverage date against your data source before retraining.

```bash
python -m src.ml.train --coverage-end 2026-08-27
```

Training and validation labels must mature before the next partition starts.
The model excludes click and delivery features because the input schema lacks
event timestamps for them. Redemptions use their recorded redemption dates.
The generated `customer_features_asof.csv` retains immature cohorts for
prediction with blank targets. Demo diagnostics read only the saved temporal
test predictions in `models/evaluation_predictions.csv`. Full metrics, source
hashes, split dates and the scikit-learn version are in
`models/evaluation_metrics.json`. Custom diagnostics require sufficient
history and a date after the training-label cutoff.

---

## Risk Classification
 
### Churn Risk Levels
 
Predicted churn probabilities are converted into four business-facing risk levels:
 
| Probability | Risk Level |
|------------|-----------|
| < 0.25 | Low |
| 0.25 – 0.50 | Medium |
| 0.50 – 0.75 | High |
| >= 0.75 | Very High |
 
These are operational classification rules, not guarantees of customer behavior.
 
---
 
## Customer Segmentation
 
### RFM Segments
 
The system classifies customers into seven behavioral segments based on Recency, Frequency, and Monetary value:
 
**Champions**
Customers with excellent engagement and high value. Best retention targets.
 
**Loyal Customers**
Consistent, valuable customers with regular purchase behavior.
 
**Potential Loyalists**
High engagement level but lower monetary value. Growth opportunity segment.
 
**Regular Customers**
Steady, moderate-value customers with consistent behavior.
 
**At Risk**
Customers showing declining engagement and decreasing purchase frequency.
 
**Inactive**
Customers with no recent purchase activity.
 
**Lost**
Customers with very limited historical engagement or activity.
 
RFM scores use within-cohort percentile ranks with average tie handling. Identical values get identical scores. Small cohorts use the same rules and scores can change with cohort composition.

Note: RFM segments describe historical behavior only. They do not replace the predictive churn model.
 
---
 
## Retention Priority Scoring
 
### Priority Score Calculation
 
Retention Priority combines predicted churn risk and customer value:
 
```
Retention Priority = (60% × Churn Probability) + (40% × Customer Value Percentile)
```
 
Score ranges from 0 to 100. These weights and thresholds are illustrative heuristics, not validated business rules. Value percentiles are calculated within each observation date.

The operating threshold is chosen on validation rather than the test cohort.
The dashboard displays threshold sensitivity for the selected model, including
its persisted operating threshold. Changing retention weights is exploratory,
not evidence of intervention success. Choose weights and capacity using independent business
validation.

 
| Score | Priority Level |
|-------|-----------------|
| < 25 | Low |
| 25 – 50 | Medium |
| 50 – 75 | High |
| >= 75 | Critical |
 
### 90-day revenue exposure proxy

The economic view combines churn probability with an estimate of the next 90
days of revenue based on trailing spending. Probabilities may be uncalibrated,
and the result is a prioritization proxy, not a reliable financial forecast.

---

## Targeting comparison backend

Sprint 1 provides a backend comparison of churn risk and estimated 90-day
revenue exposure. It returns two selected customer tables, each with ranks,
scores, thresholds, observation dates, overlap flags and explanations. It does
not add a new Streamlit page.

```python
import pandas as pd

from src.analytics.customer import build_customer_analytics
from src.analytics.targeting import Selection, compare_targeting_with_transactions
from src.ml.prepare_dataset import load_ml_dataset

features = load_ml_dataset("data/training/customer_features_asof.csv")
analytics = build_customer_analytics(features)
transactions = pd.read_csv("data/training/transactions.csv", dtype={"customer_id": "string"})

comparison = compare_targeting_with_transactions(
    analytics,
    transactions,
    risk=Selection("count", 100, minimum=50),  # minimum churn probability, percent
    exposure=Selection("percentage", 10, minimum=1000),  # 10%, minimum exposure
    segments=["At Risk", "Unknown"],  # None selects all segments
)
print(comparison["risk"]["summary"])
print(comparison["exposure"]["summary"])
print(comparison["overlap"])
```

Risk inputs are probabilities from 0 to 1. Risk thresholds and reported average
probabilities use percentages from 0 to 100. Exposure amounts use the input
currency. Each strategy applies segment and threshold filters before calculating
a percentage. Positive scores are required, thresholds are inclusive, .5 rounds
up and ties break by customer ID. If the requested count exceeds the number
eligible, the result reports the shortfall. If either strategy has no eligible
customers, the comparison raises `NoEligibleCustomers`.

Only existing snapshot records on the selected date are compared. The default
date is the latest in the supplied snapshot table. The current uploaded-data
pipeline produces a latest-date snapshot. Earlier custom dates require saved,
scored snapshots for those dates. Do not use a later-trained model's retrospective
scores as evidence of performance available on an earlier date. Revenue exposure
is a prioritization proxy and does not represent intervention savings.

---

## Retention budget simulator backend

Sprint 2 compares independent retention budget scenarios on the same saved
customer snapshot. No frontend changes or additional dependencies are needed.

```python
import pandas as pd

from src.analytics.budget_simulator import BudgetScenario, simulate_retention_budget_with_transactions
from src.analytics.customer import build_customer_analytics
from src.ml.prepare_dataset import load_ml_dataset

features = load_ml_dataset("data/training/customer_features_asof.csv")
analytics = build_customer_analytics(features)
transactions = pd.read_csv("data/training/transactions.csv", dtype={"customer_id": "string"})

result = simulate_retention_budget_with_transactions(
    analytics,
    transactions,
    [
        BudgetScenario("Risk plan", "risk", 5000),
        BudgetScenario("Exposure plan", "exposure", 5000),
        BudgetScenario("Priority plan", "retention_priority", 5000, customer_cap=30),
        BudgetScenario("Larger risk plan", "risk", 10000),
    ],
    cost_per_customer=100,
    thresholds={"risk": 50},  # optional shared minimum per strategy
    segments=None,           # or e.g. ["At Risk", "Unknown"]
    observation_date=None,   # latest available snapshot
)
print(result["observation_date"])
for name, scenario in result["scenarios"].items():
    print(name)
    if scenario["status"] == "ok":
        print(scenario["summary"])
        print(scenario["customers"].head())
    else:
        print(scenario["error"])
print(result["overlaps"])
```

The same call accepts the output of
`build_custom_customer_analytics(frames)` with `frames["transactions"]`.
Only an existing scored snapshot can be used; uploaded data currently
generates a latest-date snapshot. Historical scores must have been saved
for the requested date, and retrospectively scored snapshots are not
historical forecasts. When exposure has already been computed as of each
observation date, use `simulate_retention_budget` with that table instead of
passing transactions.

| Strategy | Ranking | Minimum threshold unit |
|---|---|---|
| `risk` | Descending churn probability | Percent (0–100) |
| `exposure` | Descending 90-day revenue exposure | Input currency |
| `retention_priority` | Existing retention priority score (60% churn, 40% relative historical monetary value) | Points (0–100) |

- All scenarios share intervention cost, snapshot date, segment filter and
  each strategy's optional inclusive minimum threshold. The original
  snapshot's priority score is preserved; segment filtering does not
  recompute monetary percentiles.
- Each scenario has a unique name (ignoring whitespace at the ends and
  case), nonnegative whole-unit budget and optional positive integer
  customer cap. The fixed, nonnegative whole-unit intervention cost is a
  planning assumption, not historical campaign spend.
- Select the highest-ranked eligible customers, limited by the budget
  (floor of budget divided by cost) and cap. With zero cost the budget
  does not limit selection, even when the budget is zero. Scores of zero
  are excluded; ties break by customer ID. Missing exposure excludes a
  customer only from the exposure strategy, not from other strategies.
- When there are no eligible customers or not enough budget for even one
  customer (positive cost), the scenario returns an error and the others
  continue. Invalid shared inputs or duplicate scenario names raise an
  error for the entire comparison.
- Each successful scenario returns counts, cost, spend, remaining budget,
  average churn probability, known exposure and exposure coverage,
  threshold, stop reasons, and a ranked selected-customer table with
  selection explanations. An exposure total is unavailable (`None`) if
  every selected customer lacks an estimate; zero is not substituted.
- Stop reasons are `all_eligible_selected` when everyone eligible fits;
  otherwise report `budget_limit`, `customer_cap`, or both when both
  constraints prevent further selections.
- Pairwise overlaps compare successful scenarios only. Scenarios are
  alternatives, so budgets and selected counts must not be added as
  though they were one portfolio. Revenue exposure is a prioritization
  proxy, not expected savings or campaign ROI.

Run the simulator and targeting regression tests:

```bash
python -m pytest tests/test_budget_simulator.py tests/test_targeting.py -v
```

---

## Campaign affinity recommendations backend

Sprint 3 extends the existing descriptive campaign affinity analysis with
segment-level category suggestions. It does not modify the customer-level
affinity dashboard, model scores or intervention budgets.

```python
import pandas as pd
from src.analytics.campaign_recommendations import recommend_campaigns
from src.analytics.customer import build_customer_analytics
from src.ml.prepare_dataset import load_ml_dataset

analytics = build_customer_analytics(
    load_ml_dataset("data/training/customer_features_asof.csv")
)
outcomes = pd.read_csv(
    "data/analytics/campaign_outcomes.csv",
    dtype={"customer_id": "string", "campaign_id": "string"},
)

# Retrospective DEMO ONLY: assume the synthetic exposure file is complete
# through 2026-08-31 and that delivery status belongs to campaign_date.
# These are demonstration assumptions, not documented export provenance.
result = recommend_campaigns(
    analytics,
    outcomes,
    outcomes_as_of="2026-08-31",
    delivery_at_campaign_date=True,
    objective="purchase",
    min_deliveries=30,
    lookback_days=90,
    purchase_window=30,
)
print(result["segments"].to_string(index=False))
print(result["recommendations"].to_string(index=False))
print(result["preliminary"].head())
```

The observation date defaults to the latest saved segment snapshot. An
explicit historical date must exist in the supplied observations table.
Customers are grouped by their segment at the chosen observation date.
Missing and blank segment names become Unknown; campaigns belonging to
customers absent from that snapshot cannot be assigned to a segment and
are excluded.

### Ranking and samples

| Objective | Primary rate | Secondary rates (in order) |
|---|---|---|
| `purchase` | Purchase | Redemption, click |
| `redemption` | Redemption | Purchase, click |
| `engagement` | Click | Purchase, redemption |

- Three recommendations at most per segment. Ties after comparing all
  available rates break by number of deliveries, then campaign name.
- Minimum deliveries default to 30 and must be a positive integer.
  Insufficient evidence returns a segment status instead of an overall
  fallback. Rates of zero are valid observed rates, not missing values.
- Each delivered campaign observation contributes equally. Unique
  customer counts indicate repeated contact. Rates are fractions from 0
  to 1; multiply by 100 for percentage presentation.
- Lookback values are 30, 90, 180 and 365 days. A campaign's age must be
  between zero and the selected lookback, inclusive. Supported purchase
  windows are 7, 14 and 30 days. Only completed windows are ranked, for
  every objective. Immature observations are reported separately.
- Unknown outcomes on any delivered record make that category's metric
  unavailable. An unavailable primary rate disqualifies a category;
  unavailable secondary rates sort last. Unknown delivery status prevents
  ranking the affected category. The completed and preliminary tables show
  known delivery counts, unknown delivery records and known-response counts.
- Purchase indicators are used only on delivered records. An undelivered
  customer's later organic purchase can exist in the source, so it neither
  counts as campaign response nor invalidates the source.

### Snapshot contract and data limitations

The API expects one unique `campaign_id` per customer/exposure, plus
`customer_id`, `campaign_type`, `campaign_date` and binary `delivered`.
Optional response columns are binary `clicked`, `redeemed`,
`purchase_7d`, `purchase_14d`, and `purchase_30d`. Purchase flags
must represent fixed, cumulative windows from campaign date.
It does not create purchase outcomes from transaction records.

`outcomes_as_of` is the verified date through which the supplied
campaign data is complete. It must cover the chosen customer observation
date. It must not be inferred from the most recent campaign date. On an
earlier observation date, raw undated click and redemption flags are
suppressed. When reliable `delivery_date`, `click_date` or
`redemption_date` columns are supplied, their corresponding historical
flags can be reconstructed as of the selected date from the complete
extract. Undated positive events remain unknown. A source that documents
delivery status as being known on campaign date can explicitly set
`delivery_at_campaign_date=True`; otherwise historical delivery requires
a date or an exact-date extract. Complete bounded purchase outcome flags
can be used once their window has closed. Incomplete purchase windows
never enter ranking, and the preliminary purchase rate is unavailable
unless an exact-date extract explicitly supplies binary
`purchase_to_date` outcomes for those exposures.

Click-based conversion needs linked outcomes, such as binary
`purchase_after_click_30d` (or 7d/14d) and `redeemed_after_click`.
These flags must represent actual linked responses. They are evaluated
only when the corresponding delivery-based rates are known and the
clicked exposures have complete linked outcomes. The demo export has
no such fields, so these conversion rates are unavailable.
Do not divide all purchases or redemptions by clicks.

For uploaded data, call the same function with the output of
`build_custom_customer_analytics(frames)` and the uploaded campaign
table, using the verified extract date. If purchase flags are absent,
purchase recommendations are unavailable, but engagement and redemption
recommendations remain possible when their metrics are verifiable.
The two demo campaign files were reconciled on IDs and all shared exposure
fields, recovering 701 recorded redemption dates. Click and delivery timestamps
and linked conversion outcomes remain unavailable. Coverage dates are declared
demo assumptions, not verified extract completeness; see data/coverage_metadata.json.

Results include segment statuses, qualifying ranked recommendations,
all completed category summaries (including exclusions), preliminary
summaries, ranking settings, explanations and limitations. No campaign
eligibility or portfolio allocation is performed. Historical associations
do not establish causal effectiveness or forecast retention uplift.

```bash
python -m pytest tests/test_campaign_recommendations.py -v
```

---

## Campaign Performance
 
### Funnel Metrics
 
Current analytical dataset performance:
 
| Stage | Count | Rate |
|-------|-------|------|
| Sent | 8,000 | 100% |
| Delivered | 7,311 | 91.39% |
| Clicked | 2,236 | 30.58% |
| Redeemed | 701 | 9.59% |
 
 
### Campaign Analytics
 
The system tracks the complete campaign funnel:
 
**Sent** → Customers who received a campaign offer
 
**Delivered** → Campaigns successfully delivered
 
**Clicked** → Customers who clicked on the campaign
 
**Redeemed** → Customers who completed the campaign redemption
 
Campaign performance can be examined by campaign type and customer segment.
 
### Campaign Affinity
 
Campaign Affinity analyzes observed customer response patterns across different campaign types.
 
Current analysis includes:
- 4,421 customer-campaign type interactions
- 999 unique customers
- 6 different campaign types
- 7,311 delivered exposures
- 2,236 total clicks
Note: Campaign Affinity is descriptive analysis. It does not establish causal campaign effectiveness or individual customer preferences.
 
---
 
## Economic Intelligence
 
### Revenue exposure and campaign spending

```text
90-day exposure proxy = predicted churn probability × estimated 90-day revenue
```

The estimate uses 90-day historical spending when at least two transactions
are available, otherwise it uses a 365-day rate. Sparse history is marked and
no-history estimates remain unavailable. Historical revenue and campaign costs
are counted only through the observation date. Past campaign spending is
shown separately and is not subtracted from the exposure proxy.

The economic helper API uses `future_value_estimate_90d`,
`revenue_exposure_90d` and `historical_campaign_cost`. Its previous
`customer_value`, `expected_value_at_risk`, `net_value_at_risk` and
retention-cost subtraction interfaces have been retired. External scripts
using those fields must migrate to the 90-day values and separate cost field.
Unknown 90-day estimates are left unranked.

The model's 31 March 2026 held-out cohort has Brier score 0.1454, mean predicted
probability 12.92% and observed churn 24.25%. Probabilities are not guaranteed
to be calibrated and results should be used for ranking, not financial forecasts.

---

## Streamlit Dashboard
 
The application includes 9 functional views plus a home page.
 
### Data & Upload
 
- CSV upload workflow
- Schema validation
- Data quality reporting
- Active dataset management
### Customer Search
 
- Customer profile lookup
- Behavior exploration
- Transaction history
- Campaign history
### Model Diagnostics
 
- Churn threshold sensitivity analysis
- Precision/Recall/F1 across different thresholds
- Segment-level model performance
- Model calibration assessment
### Data Quality
 
- Dataset validation results
- Missing value analysis
- Duplicate detection
- Cross-file consistency checks
### Customer Intelligence
 
- Customer behavior analysis
- Segmentation overview
- Engagement metrics
- RFM distributions
### Retention & Model Insights
 
- Churn risk distribution
- Retention priority ranking
- Feature importance
- Customer risk profiles
### Campaign Performance
 
- Campaign funnel visualization
- Channel performance
- Campaign-type analysis
- Delivery rates and engagement
### Campaign Affinity
 
- Customer response by campaign type
- Click and redemption rates
- Segment affinity analysis
- Campaign type effectiveness
### Economic Intelligence
 
- Estimated 90-day exposure ranking
- Historical campaign spending
- Spend-history status
---
 
## Visual Design
 
The dashboard uses a unified visual system:
 
- Dark-blue application shell
- Cream-colored information cards
- Warm brown accents
- Consistent KPI and metric cards
- Plotly-based analytical charts
- Responsive layouts for different screen sizes
---
 
## Project Structure
 
```
Customer-Churn-Prediction/
 
.streamlit/
└── config.toml
 
app/
├── app.py                          (Main Streamlit application)
├── dashboard_components.py
├── dashboard_data.py
├── campaign_pages.py
├── economic_intelligence_page.py
├── campaign_affinity_page.py
├── customer_search_page.py
├── data_quality_page.py
├── data_upload_page.py
├── economic_pages.py
└── model_diagnostics_page.py
 
data/
├── analytics/
│   ├── campaign_outcomes.csv
│   └── synthetic_campaign_experiment.csv
└── training/
    ├── campaigns.csv
    ├── customer_features.csv
    ├── customers.csv
    └── transactions.csv
 
models/
├── decision_tree.joblib
├── logistic_regression.joblib
└── random_forest.joblib
 
src/
├── analytics/
│   ├── campaign.py
│   ├── campaign_affinity.py
│   ├── churn_threshold.py
│   ├── customer.py
│   ├── customer_search.py
│   ├── customer_value.py
│   ├── custom_model_evaluation.py
│   ├── data_quality.py
│   ├── economic_priority.py
│   ├── economic_value.py
│   ├── failure_modes.py
│   ├── model_calibration.py
│   ├── retention.py
│   ├── retention_cost.py
│   ├── segment_model_audit.py
│   └── segmentation.py
│
├── data/
│   ├── analytics_loader.py
│   ├── custom_pipeline.py
│   ├── loader.py
│   ├── schema.py
│   ├── templates.py
│   ├── upload.py
│   └── validator.py
│
├── features/
│   ├── churn_label.py
│   └── feature_engineering.py
│
├── ml/
│   ├── evaluate.py
│   ├── feature_importance.py
│   ├── predict.py
│   ├── prepare_dataset.py
│   ├── risk.py
│   └── train.py
│
├── preprocessing/
│   └── preprocessing.py
│
└── visualization/
    └── charts.py
 
tests/
└── (Comprehensive pytest suite)
 
.gitignore
config.py
requirements.txt
requirements-dev.txt
README.md
```
 
---
 
## Testing
 
The repository includes a comprehensive automated test suite covering all major components:
 
**Data Pipeline**
- Schema validation
- Data quality checks
- Upload validation
- Resource limit enforcement
- Date and type conversion
- Missing value handling
- Duplicate detection
- Customer reference validation
**Feature Engineering**
- RFM feature calculation
- Campaign features
- Customer tenure
- Redemption tracking
- Feature generation
**Machine Learning**
- Model training
- Model evaluation
- Model persistence
- Prediction accuracy
- Risk classification
- Feature importance
**Analytics**
- Customer segmentation
- Retention priority scoring
- Customer value calculation
- Retention cost analysis
- 90-day revenue exposure proxy
- Economic priority ranking
- Campaign analytics
- Campaign affinity analysis
**Dashboard**
- Streamlit page behavior
- Visualization rendering
- Data loading and caching
The automated test count changes as tests are added or retired. Run the suite to see the current result.
 
Install the development dependencies and run the complete test suite:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

GitHub Actions runs the suite on Python 3.10 and 3.12 on Linux and
Python 3.10 on Windows. It also runs a training and inference smoke check
on Python 3.12 after changes are pushed.
 
---
 
## Installation & Setup
 
### 1. Clone the Repository
 
```bash
git clone https://github.com/Ayush-Sarkar-04/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
```
 
### 2. Create a Virtual Environment
 
```bash
python -m venv .venv
```
 
### 3. Activate the Virtual Environment
 
On Windows PowerShell:
```bash
.venv\Scripts\Activate.ps1
```
 
On macOS/Linux:
```bash
source .venv/bin/activate
```
 
### 4. Install Dependencies
 
```bash
pip install -r requirements.txt
```
 
### 5. Run the Streamlit Application
 
```bash
streamlit run app/app.py
```
 
The application will automatically open in your default browser.
 
---
 
## Analytical Limitations & Disclaimers
 
### Churn Prediction
 
Predicted churn probabilities are model outputs based on historical customer behavior. They are not guarantees of future customer behavior. A customer's predicted churn probability represents what the model learned from past patterns, which may not perfectly reflect real-world outcomes.
 
### Probability Interpretation
 
Predicted probabilities should not automatically be interpreted as perfectly calibrated real-world probabilities. Treat them as relative risk rankings.
 
### Feature Importance
 
Selected-model feature importance describes the contribution of features to model behavior. It does not establish causal drivers of churn. Important features are correlated with churn, not necessarily causal.
 
### RFM Segmentation
 
RFM segments describe historical customer behavior patterns. They do not represent immutable customer identities or guaranteed future outcomes. A customer may move between segments as behavior changes.
 
### Retention Priority
 
Retention Priority is a business scoring framework based on churn probability and relative customer value. It is a prioritization tool for focusing retention resources. It is not a prediction of intervention success or guaranteed retention outcome.
 
### Revenue exposure proxy

The exposure proxy uses estimated future revenue and an uncalibrated churn
score. It does not estimate causal loss, campaign ROI or retention benefit.

### Retention Cost
 
Historical campaign cost is an observed cost measure from past campaigns. It should not automatically be interpreted as the cost of a future retention intervention, which may differ substantially.
 
### Campaign Analysis
 
Observed campaign response patterns are descriptive. They do not establish:
- Causal campaign effectiveness
- Individual customer preferences
- Guaranteed future response rates
- Incremental revenue from specific campaigns
Synthetic campaign experiment data is generated analytical data. It must not be presented as real customer evidence or real-world causal evidence.
 
### Intervention Impact
 
This project does not estimate:
- Treatment effects
- Uplift from retention actions
- Guaranteed incremental revenue
- ROI of specific interventions
---
 
## Documentation

The file `docs/PROJECT DOCUMENTATION.docx` contains historical
implementation notes and screenshots. Some sections predate the current
model and economics. Use this README and the source code for current behavior.

---
 
## GitHub Repository
 
Repository: https://github.com/Ayush-Sarkar-04/Customer-Churn-Prediction
 
---
 
## Project Summary
 
Customer Churn Prediction & Campaign Analytics System demonstrates how a churn model can be extended beyond simple prediction into a comprehensive decision-support system.
 
```
Customer Data
+ Transaction Behaviour
+ Campaign Activity
+ Machine Learning
+ RFM Segmentation
+ Retention Prioritization
+ Campaign Analytics
+ Economic Intelligence
= Holistic Customer Intelligence Platform
```
 
The system provides decision-makers with multiple analytical lenses to understand customer behavior, assess retention risk, prioritize resources, and evaluate campaign effectiveness.
 
---


## Integrated backend (Sprint 4)

`src.analytics.pipeline.build_analytics_snapshot` validates core inputs and
builds a single exact-date scored economic snapshot. Pass saved features for
historical demo dates, or omit them to score the latest custom data. Reuse it
with `plan_snapshot` for targeting, budget scenarios and campaign recommendations.
Optional campaign outcomes require an explicitly confirmed coverage date; a
missing outcome table does not prevent targeting or budgeting. Custom historical
model diagnostics likewise require a confirmed complete transaction coverage end.

The default 90-day revenue estimator uses trailing 180-day spending, selected
on earlier mature cohorts. See `models/revenue_evaluation.json` for competing
estimators, errors, bias and segment results. Estimates are not guarantees of
future revenue or savings. No exposure is imputed for customers without eligible
history. The legacy adaptive estimator is available via `estimator="adaptive"`.

The model manifest contains per-model validation and test metrics, calibration
comparisons, search settings, native importance, permutation importance and
segment reliability flags. Test metrics are descriptive, not tuning inputs.
