# 🚆 Indian Railways Train Delay Prediction Engine (PySpark & Streamlit)

An end-to-end, ready-to-run distributed machine learning project that predicts train delays (on-time vs. delayed) using railway operational, environmental, and schedule data. Powered by **Apache Spark 3.5 MLlib** and accompanied by a lightweight, interactive **Streamlit GUI**.

---

## 📁 Project Folder Structure

```text
INT315/
├── data/
│   ├── ir_train.csv             # Training dataset (~1.5M rows)
│   └── ir_test.csv              # Testing dataset (~375K rows)
├── outputs/                     # Generated automatically during pipeline execution
│   ├── delay_by_route.png       # Delay frequency by top 15 routes / railway zones
│   ├── delay_by_month.png       # Seasonal monthly delay frequency trend
│   ├── route_vs_month_heatmap.png # Route vs month delay rate heatmap (%)
│   ├── metrics.json             # Persisted evaluation metrics & confusion matrix
│   └── spark_rf_model/          # Persisted Spark MLlib PipelineModel directory
├── pipeline.py                  # Standalone, reusable PySpark pipeline module
├── main.py                      # CLI runner with formatted terminal tables
├── app.py                       # Interactive Streamlit Web GUI
├── requirements.txt             # Project dependencies
└── README.md                    # Project documentation, results, & setup guide
```

---

## ⚡ Prerequisites & Setup

### 1. Requirements
- **Python**: 3.10+
- **Java**: Java 8, 11, or 17 (required for Apache Spark / PySpark local mode)
- **PySpark**: 3.5+

### 2. Installation
Install all required Python packages:

```bash
pip install -r requirements.txt
```

*(If using Python 3.10 directly: `python3 -m pip install -r requirements.txt`)*

---

## 🚀 How to Run

### Option A: Command-Line Runner (CLI)
Execute the end-to-end pipeline directly from your terminal:

```bash
python main.py
```

Optional CLI flags:
```bash
python main.py --train data/ir_train.csv --test data/ir_test.csv --output-dir outputs
```

**What it does:**
1. Loads `ir_train.csv` and `ir_test.csv` into Spark DataFrames.
2. Auto-detects column names using case-insensitive keyword matching and builds a `CONFIG` dictionary.
3. Cleans both files (exact dedup, `(train_id, time)` dedup, missing times, median/category imputation).
4. Handles class imbalance via dynamic class weights.
5. Fits a Spark ML Pipeline (`StringIndexer` + `VectorAssembler` + `RandomForestClassifier`).
6. Evaluates accuracy, weighted F1, precision, recall, confusion matrix, and ranked feature importances.
7. Generates aggregated charts in `outputs/` and writes `outputs/metrics.json` and `outputs/spark_rf_model`.

---

### Option B: Interactive Web GUI (Streamlit)
Launch the interactive web application:

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

**GUI Features:**
- **Sidebar**: Select or upload custom CSV datasets and click **"Run PySpark Pipeline"**.
- **Tab 1: Data**: Inspect inferred schemas, preview first 10 rows, and view row counts before/after cleaning.
- **Tab 2: Metrics**: Visual KPI cards for Accuracy, F1-Score, Precision, Recall, and an annotated Confusion Matrix heatmap.
- **Tab 3: Feature Importance**: Ranked bar chart of the top 15 delay predictors.
- **Tab 4: Delay Analysis**: Spatial and seasonal delay trends (by-route, by-month, and heatmap).
- **Tab 5: Interactive Predictor**: Form with sliders for route, date, weather risks, distance, and congestion. Evaluates in real time using a 1-row PySpark DataFrame.

---

## 🛠️ Pipeline Design & Engineering Decisions

1. **Auto-Mapping Column Detection**:
   - The pipeline inspects column headers case-insensitively using pattern dictionaries for train identifiers, routes, distances, schedule times, delays, and environmental risks.
   - If direct weather columns (`temperature`, `rainfall`, `humidity`, `wind`) are missing from the raw CSV, the pipeline gracefully leverages available environmental and weather indicators (`is_monsoon_season`, `is_fog_risk`, `fog_risk_score`, `zone_fog_index`, `season_severity_score`) without crashing.
   - Mapping is exposed in `CONFIG` and easily overridden.

2. **Strict Leakage Prevention**:
   - Actual arrival times (`actual_arrival`, `act_arr`), post-event delay duration (`delay_minutes`), and post-hoc causes (`primary_delay_cause`) are **strictly excluded** from model features.
   - Only pre-departure operational and environmental factors are fed to the model.

3. **Data Cleaning & Deduplication**:
   - Both train and test sets pass through the exact same cleaning function (`clean_dataset`).
   - Imputation medians are strictly computed on the **training set only** to prevent data snooping/leakage, then applied to both sets.
   - Missing categoricals are standardized to `"Unknown"`.

4. **Class Imbalance Handling**:
   - The dataset exhibits delay imbalance (~71.9% delayed vs ~28.1% on-time).
   - Dynamic sample weights are computed in Spark:
     $$\text{Weight}(y) = \frac{N}{2 \times N_y}$$
   - Applied directly to `RandomForestClassifier(weightCol="weight")`.

5. **Random Forest Hyperparameters**:
   - `numTrees = 30`: Balances ensemble stability and execution speed on local hardware.
   - `maxDepth = 8`: Captures multi-variable interactions (e.g., fog risk combined with high congestion) while preventing overfitting.
   - `maxBins = 64`: Safely accommodates categorical features (railway zones, train categories) without binning bottlenecks.

6. **Spark Laptop Optimization**:
   - Master set to `local[*]`.
   - `spark.sql.shuffle.partitions = 4` prevents excessive partition overhead on multicore laptops.
   - `-XX:ReservedCodeCacheSize=512m` prevents JVM JIT compiler exhaustion during iterative ML operations.

---

## 📊 Model Evaluation Results

Summary of performance on held-out evaluation data (20% validation split, ~300K records):

| Metric | Score | Description |
| :--- | :---: | :--- |
| **Accuracy** | **79.83%** | Overall correct classification rate |
| **Weighted F1-Score** | **0.8063** | Harmonic mean of precision and recall accounting for class balance |
| **Weighted Precision**| **0.8329** | Reliability of positive delay predictions |
| **Weighted Recall** | **0.7983** | Ability to capture actual train delays |

### Top 5 Predictive Features
1. `season`: Seasonal weather regime (Winter fog & Monsoon).
2. `route_historical_ontime_pct`: Historical punctuality reliability of the corridor.
3. `late_incoming_rake`: Turnaround delay propagation from previous trips.
4. `season_severity_score`: Extreme weather index score.
5. `is_monsoon_season`: Waterlogging and speed caution restrictions.

---

## 📸 Demo Screenshots Section

Below is a walkthrough of the Streamlit GUI tabs when running `streamlit run app.py`:

```text
+-----------------------------------------------------------------------------------------+
| [🚆 Indian Railways Train Delay Prediction Engine]                                       |
| Scalable distributed Machine Learning pipeline built with Apache Spark 3.5 & Streamlit  |
+-----------------------------------------------------------------------------------------+
| [Tabs: 1. Data & Cleaning | 2. Metrics | 3. Feature Importance | 4. Delay Analysis | 5. Predict]
|                                                                                         |
| TAB 1: DATA & CLEANING                                                                  |
|   - Initial Training Rows: 1,500,000 | Cleaned Training Rows: 1,493,733                 |
|   - Initial Testing Rows:    375,000 | Cleaned Testing Rows:    374,612                 |
|   - Cleaning Audit Trail Table (Exact Dedup, Key Dedup, Null Handling, Imputation)     |
|   - Class Balance: 1,073,952 Delayed (71.90%) vs 419,781 On-Time (28.10%)               |
|                                                                                         |
| TAB 2: METRICS                                                                          |
|   [ Accuracy: 79.83% ] [ F1-Score: 0.8063 ] [ Precision: 0.8329 ] [ Recall: 0.7983 ]  |
|   [ Annotated Confusion Matrix Heatmap (238,425 True Positives & True Negatives) ]       |
|                                                                                         |
| TAB 3: FEATURE IMPORTANCE                                                               |
|   [ Ranked horizontal bar chart displaying Gini importance weights ]                    |
|                                                                                         |
| TAB 4: DELAY ANALYSIS                                                                   |
|   [ Top 15 Routes by Delay % ]  [ Seasonal Monthly Delay Rate Trend ]                   |
|   [ Route vs Month Delay Rate Heatmap (%) ]                                             |
|                                                                                         |
| TAB 5: REAL-TIME INTERACTIVE PREDICTOR                                                  |
|   [ Sliders: Distance, Zone Congestion, Fog Score, Late Incoming Rake Toggle ]          |
|   -> Result: ⚠️ PREDICTION: DELAYED (Estimated Delay Probability: 84.2%)                 |
+-----------------------------------------------------------------------------------------+
```

---

## ⚠️ Limitations & Production Next Steps

1. **Unlabelled Test Files**: When `ir_test.csv` does not supply ground-truth target columns, the pipeline automatically evaluates metrics using an internal 80/20 train/validation split and produces inference predictions for `ir_test.csv`.
2. **Dynamic Live Telemetry**: In production, integrating live GPS feeds (e.g. National Train Enquiry System / NTES APIs) can update congestion scores dynamically at each signal checkpoint.
3. **Hyperparameter Tuning**: For cluster deployment (AWS EMR or Databricks), grid search using `CrossValidator` across 100+ trees with `maxDepth` up to 12 can be enabled.
