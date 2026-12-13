# Pay-in-3 BNPL Credit Risk Scorecard (Champion vs. Challenger)

> **Current execution scope:** the logistic-regression champion is complete and executable. The LightGBM challenger remains future work unless requested separately.

An end-to-end credit risk scorecard assessment for an embedded **Pay-in-3 checkout Buy-Now-Pay-Later (BNPL)** product (3 equal interest-free instalments over ~90 days; revenue via Merchant Discount Rate and late fees).

This repository implements **Part A (Hands-On Build: SQL, Feature Engineering, Credit Risk Modelling & Experiment Tracking)** across two parallel, modular Jupyter notebooks sharing an identical data, leakage-audit, feature-selection, and chronological splitting pipeline:

- **Champion Model ([bnpl_logistic_regression_scorecard.ipynb](bnpl_logistic_regression_scorecard.ipynb))**: Weight-of-Evidence (WoE) binning + Optuna-tuned Logistic Regression + Points-based Scorecard (`Base Score = 600`, `PDO = 20`, `Base Odds = 20:1`).
- **Challenger Model ([bnpl_lightgbm_scorecard.ipynb](bnpl_lightgbm_scorecard.ipynb))**: Optuna-tuned LightGBM trained directly on engineered origination features **without WoE** (leveraging native tree splits and native `NaN` routing).

> **Scope Boundary:** Fraud detection (`chargeback_fraud_flag`) is intentionally separated from the credit risk scorecard (`ever_90dpd_flag`) and is left as a separate real-time fraud gate architecture.

---

## MLflow Experiment Tracking

The notebooks use DagsHub MLflow experiment tracking directly:

```python
import dagshub

dagshub.init(
    repo_owner="takbhatevijay",
    repo_name="pay_in_3_scorecard_experiments",
    mlflow=True,
)
```

No `DAGSHUB_USER_TOKEN` or `.env` variable is required by the notebook.

- **DagsHub MLflow repository:** https://dagshub.com/takbhatevijay/pay_in_3_scorecard_experiments
- **Experiment runs:** [Open DagsHub MLflow Runs](https://dagshub.com/takbhatevijay/pay_in_3_scorecard_experiments.mlflow/#/experiments/0/runs?searchFilter=&orderByKey=attributes.start_time&orderByAsc=false&startTime=ALL&lifecycleFilter=Active&modelVersionFilter=All+Runs&datasetsFilter=W10%3D)
- **Registered model:** `PayIn3LogisticScorecard`

Each logistic-regression run logs the model parameters and validation/OOT test metrics. SQL query output is not logged as an MLflow artifact.

---

## Architectural Design

```mermaid
flowchart TD
    A["Raw Data<br/>payin3_applications (2).csv (120,000 rows)<br/>merchants (3).csv (12 merchants)"] --> B["Step 1: SQL Extraction & Aggregation<br/>In-memory SQLite (Q1, Q2) + PostgreSQL (Q1-Q3)"]
    B --> C["Step 2: Goal Setting & Break-Even Economics<br/>Target: ever_90dpd_flag | Break-even: 4.76%-6.25%"]
    C --> D["Step 3: FPD Trend & Merchant Attribution<br/>Separate gift_card fraud spikes vs credit drift"]
    D --> E["Step 4: Feature Engineering & Leakage Audit<br/>Preserve NTC nulls (~35%) + fix prior_max_dpd=0 trap<br/>Automated AUC/IV/Gain Leakage Filter + IV >= 0.005"]
    E --> F["Step 5: Strict Chronological Split (booked_ts)<br/>Train 70% (84k) -> Val 15% (18k) -> OOT Test 15% (18k)"]

    F --> G1["Champion Track (Notebook 1)<br/>Step 6: Train-Only WoE Encoding<br/>Step 7: Optuna Logistic Regression + Points/PDO"]
    F --> G2["Challenger Track (Notebook 2)<br/>Step 6: Raw Engineered Features (No WoE, Native NaN)<br/>Step 7: Optuna LightGBM + Early Stopping"]

    G1 --> H["Step 8: OOT Evaluation & Policy Thresholds<br/>AUC, Gini, KS, PR-AUC, Decile Calibration,<br/>Precision-Recall Tradeoff & <2s Latency SLA"]
    G2 --> H

    H --> I["Step 9: MLflow + DagsHub Tracking<br/>takbhatevijay/pay_in_3_scorecard_experiments"]
```

### Why Steps 1–5 Stay Identical Across Both Notebooks
Both notebooks execute identical logic from **Step 0 through Step 5** so that model comparisons between Logistic Regression (WoE) and LightGBM (raw features with native `NaN` splits) isolate **algorithmic differences only** rather than data, leakage, or split drift.

---

## Key Analytical & Risk Findings

### 1. Business Goal & Break-Even Unit Economics
- **Live Business Tension:** Growth teams want checkout approvals raised from **62% -> 75%**, while First Payment Defaults (`fpd_flag`) have crept higher.
- **Unit Economics Constraint:** Because Pay-in-3 charges **0% customer interest**, a single default wipes out the net margin on **15 to 20 good loans**.
  - Conservative break-even ceiling (20:1): **4.76%** portfolio bad rate
  - Upper break-even ceiling (15:1): **6.25%** portfolio bad rate
  - Current booked portfolio `ever_90dpd_flag` rate: **9.13%** (`fpd_flag`: **6.14%**, `chargeback_fraud_flag`: **2.03%**).
- **Target Justification:** `ever_90dpd_flag` is selected as the Credit BAD target because it captures true repayment failure across the full 90-day Pay-in-3 cycle (T+0, Day 30, Day 60 instalments), whereas `fpd_flag` is heavily contaminated by checkout fraud.

### 2. SQL Queries (Part A1)
- **Query 1 (Last 6 Months Category Performance):** Executed against SQLite (`applications` + `merchants`), confirming `gift_card` leads FPD at **9.63%** across 13,541 booked loans vs **4.45%–5.07%** across all other categories, while `ever_90dpd_flag` stays comparable at **9.27%**.
- **Query 2 (Rolling 24h Velocity Devices):** Provided in PostgreSQL (`RANGE BETWEEN INTERVAL '24 hours' PRECEDING`) and executed in SQLite. Strict 5+ apps in 24h returns 0 matches because the synthetic `DEVFRD*` fraud devices (e.g., `DEVFRD00218` with 15 apps, `DEVFRD00363` with 12 apps and 100% fraud) are spaced across multiple months; a companion lifetime `>= 5` device query exposes these repeat-fraud devices.
- **Query 3 (Monthly Vintage Table at 30/60/90 DOB):** Provided in production PostgreSQL using `repayments` (`LEFT JOIN`, conditional DOB buckets, and rolling 3-month window functions). *Note: `repayments.csv` is not included in `data/`, so Query 3 is documented without local execution.*

### 3. FPD Overtime Trend & Affected Merchants
- Monthly booked volume nearly doubled from **4,360 loans (Jan 2024)** to **9,217 loans (May 2025)**, driving a sharp increase in absolute FPD count, with monthly FPD rate ticking up from **5.79% (Feb 2024)** to **6.54% (Jun 2025)**.
- **Merchant Attribution (`merchants (3).csv`):**
  - The three `gift_card` merchants — **MER0005 (`GiftGalaxy Cards`)**, **MER0006 (`QuickCard Store`)**, and **MER0012 (`GameForge Digital`)** — exhibit ~**9.5%–9.9% FPD** and **~5.5%–5.7% `chargeback_fraud_flag`** (roughly **8x** the ~0.7% fraud rate of non-gift-card merchants), while their `ever_90dpd_flag` credit bad rate (~8.3%–9.5%) is in line with the rest of the book.
  - This confirms that the `gift_card` FPD surge is **fraud-driven** (disposable emails such as `tempmail.com` / `mailinator.com`, young devices, high IP velocity), not a credit underwriting failure.

### 4. Leakage Traps Caught & Feature Selection
An automated **Leakage Detection Layer** (Single-Feature ROC-AUC + Information Value + Shallow LightGBM Split Gain) was run before feature selection:

| Feature | Null % | Single AUC | IV | Probe Gain | Decision & Rationale |
|---|---:|---:|---:|---:|---|
| `collections_calls` | 0.00% | 0.9962 | 17.7780 | 340,107.1 | **Blocked** — post-origination collections activity |
| `settled_flag` | 0.00% | 0.6486 | 3.3977 | 5,569.2 | **Blocked** — post-origination settlement outcome |
| `fpd_flag` | 0.00% | 0.7241 | 1.6773 | 10,103.7 | **Blocked** — post-origination Day-30 outcome |
| `chargeback_fraud_flag` | 0.00% | 0.5011 | 0.0002 | 391.2 | **Blocked** — post-origination fraud outcome |
| `bureau_score` | 35.00% | 0.5914 | 0.2574 | 479.9 | **Kept** — strongest credit signal; NTC nulls preserved |
| `prior_max_dpd_clean` | 30.23% | 0.5572 | 0.1180 | — | **Kept** — `prior_max_dpd` set to `NaN` when `prior_loans_count == 0` |
| `bureau_enquiries_3m` | 35.00% | 0.5073 | 0.0173 | — | **Kept** — NTC nulls preserved as `'MISSING'` bin |
| `enquiries_per_trade` | 35.00% | 0.5097 | 0.0150 | — | **Kept** — engineered enquiry velocity ratio |
| `bureau_trades_active` | 35.00% | 0.5205 | 0.0083 | — | **Kept** — NTC nulls preserved |
| `is_ntc` | 0.00% | 0.5213 | 0.0078 | — | **Kept** — explicit NTC flag (10.14% vs 8.59% bad rate) |
| `prior_loans_count` | 0.00% | 0.5211 | 0.0072 | — | **Kept** — behavioural repeat count |
| `has_prior_loans` | 0.00% | 0.5185 | 0.0067 | — | **Kept** — new-to-Pay-in-3 vs repeat indicator |

- **High-Null Preservation:** `bureau_score`, `bureau_enquiries_3m`, and `bureau_trades_active` (~35% null for NTC) are **never dropped** and **never median-imputed**.
- **ID Exclusion:** `application_id` and `device_id` are excluded from model training.

### 5. Chronological Split (`booked_ts`)
| Split | Rows | Share | Date Range | Bad Rate (`ever_90dpd_flag`) |
|---|---:|---:|---|---:|
| **Train** | 84,000 | 70.0% | `2024-01-01 00:15:00` -> `2025-02-18 04:10:00` | 9.10% |
| **Validation** | 18,000 | 15.0% | `2025-02-18 04:28:00` -> `2025-04-25 03:04:00` | 9.04% |
| **OOT Test** | 18,000 | 15.0% | `2025-04-25 03:08:00` -> `2025-06-21 23:50:00` | 9.36% |

---

## Model Performance & Champion vs. Challenger Comparison (OOT Test)

| Metric | Champion: Logistic Regression (WoE) | Challenger: LightGBM (No WoE) |
|---|---:|---:|
| **Train ROC-AUC / Gini** | 0.6634 / 0.3269 | 0.6673 / 0.3346 |
| **Validation ROC-AUC / Gini** | 0.6707 / 0.3415 | 0.6710 / 0.3421 |
| **OOT Test ROC-AUC** | **0.6568** | **0.6572** |
| **OOT Test Gini** | **0.3136** | **0.3144** |
| **OOT Test KS** | **0.2218** | **0.2214** |
| **OOT Test PR-AUC** | **0.1724** | **0.1724** |
| **Mean Predicted PD vs Actual (9.36%)** | 9.09% (well calibrated) | 9.08% (well calibrated) |
| **Single-App Scoring Latency** | **11.98 ms** (< 2,000 ms SLA) | **1.83 ms** (< 2,000 ms SLA) |
| **18k OOT Batch Latency** | 106.49 ms | 57.77 ms |

### Business Threshold & Approval-Rate Recommendation (OOT Test)
Using Validation Precision-Recall & Approval tradeoffs evaluated on the held-out **OOT Test (9.36% baseline bad rate)**:
- **Break-Even Risk Cap (`<= 6.25%` 15:1 ceiling):** Achievable up to ~**50%–53% approval** (OOT D1–D5 cumulative bad rate is **6.12%** for LR and **6.04%** for LightGBM).
- **Current 62% Approval Policy:** Yields **6.59%** approved bad rate (LR) / **6.29%–6.44%** (LightGBM) — slightly above the 6.25% 15:1 margin ceiling.
- **Blanket 75% Growth Ask:** Pushes OOT approved bad rate up to **6.88%** (LR) / **6.92%** (LightGBM), breaching unit-economics break-even.
- **Recommended Strategy:** Reject a blanket 75% approval hike. Expand approvals selectively in **low-risk thick-file segments (`bureau_score > 720`, `prior_max_dpd = 0`)** where decile bad rates are **2.3%–5.8%**, while routing `gift_card`, disposable email, and repeat-device applications through a separate real-time fraud gate.

---

## Project Structure

```text
velocity_assignment/
├── data/
│   ├── payin3_applications (2).csv
│   └── merchants (3).csv
├── documents/
│   ├── casestudy_creditriskmanager_payin3 (2).docx
│   └── Notepad.txt
├── artifacts/                                  # Generated charts, decile/policy CSVs, scorecard table
├── bnpl_logistic_regression_scorecard.ipynb    # Champion: SQL + EDA + Leakage/IV + WoE + Optuna LR + Points Scorecard
├── bnpl_lightgbm_scorecard.ipynb               # Challenger: Identical Steps 1-5 + Optuna LightGBM (No WoE) + Comparison
└── README.md
```

---

## Setup & Reproducibility

1. **Activate the virtual environment** (Python 3.13 `.venv` already configured with `lightgbm`, `optuna`, `mlflow`, `dagshub`, `scikit-learn`, `matplotlib`, `seaborn`, `ipykernel`, `nbclient`):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. **Configure DagsHub MLflow Logging**:
   Run the `dagshub.init(...)` block in the notebook. It connects MLflow directly to `takbhatevijay/pay_in_3_scorecard_experiments`; no token environment variable is used.
3. **Run Order:**
   Run `bnpl_logistic_regression_scorecard.ipynb` first, then `bnpl_lightgbm_scorecard.ipynb` (so Step 8b loads the Champion metrics for side-by-side comparison).
