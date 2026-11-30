"""
Train Delay Prediction Web Application (app.py)
================================================
Interactive Streamlit GUI for running the PySpark train delay prediction pipeline,
inspecting data quality and cleaning steps, analyzing delay distributions,
evaluating Random Forest classification metrics, and performing real-time inference.
"""

import os
import tempfile
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, DoubleType

import pipeline

# ---------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="Train Delay Prediction | PySpark ML",
    page_icon="🚆",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for rich aesthetics and clean typography
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    .main-header {
        background: linear-gradient(135deg, #0F2027 0%, #203A43 50%, #2C5364 100%);
        color: white;
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.15);
    }
    
    .main-header h1 {
        margin: 0;
        font-size: 2.2rem;
        font-weight: 800;
        color: #FFFFFF;
        letter-spacing: -0.5px;
    }
    
    .main-header p {
        margin-top: 0.5rem;
        margin-bottom: 0;
        color: #E0E7FF;
        font-size: 1.05rem;
    }
    
    .kpi-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1.25rem;
        text-align: center;
        box-shadow: 0 2px 6px rgba(0,0,0,0.04);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 14px rgba(0,0,0,0.08);
    }
    
    .pred-box-delayed {
        background: linear-gradient(135deg, #FEF2F2 0%, #FEE2E2 100%);
        border: 2px solid #EF4444;
        border-radius: 12px;
        padding: 1.5rem;
        color: #991B1B;
        margin-top: 1rem;
    }
    
    .pred-box-ontime {
        background: linear-gradient(135deg, #F0FDF4 0%, #DCFCE7 100%);
        border: 2px solid #22C55E;
        border-radius: 12px;
        padding: 1.5rem;
        color: #166534;
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# SparkSession Retrieval
# ---------------------------------------------------------
def get_live_spark():
    """Initializes or retrieves an active SparkSession, recovering from interrupted JVM connections."""
    return pipeline.get_spark_session("TrainDelayStreamlitApp")


spark = get_live_spark()

# ---------------------------------------------------------
# Header Section
# ---------------------------------------------------------
st.markdown("""
<div class="main-header">
    <h1>🚆 Indian Railways Train Delay Prediction Engine</h1>
    <p>Scalable distributed Machine Learning pipeline built with <strong>Apache Spark 3.5</strong> & <strong>Streamlit</strong>. Predicts real-time schedule adherence using route telemetry, weather indicators, and historical operational patterns.</p>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# Sidebar Controls & File Uploaders
# ---------------------------------------------------------
st.sidebar.header("⚙️ Data & Model Settings")
st.sidebar.markdown("Configure dataset sources and run the distributed training workflow.")

# Defaults check both data/ and root directory
default_train = "data/ir_train.csv" if os.path.exists("data/ir_train.csv") else "ir_train.csv"
default_test = "data/ir_test.csv" if os.path.exists("data/ir_test.csv") else "ir_test.csv"

train_path_input = st.sidebar.text_input("Training CSV Path", value=default_train)
test_path_input = st.sidebar.text_input("Testing CSV Path", value=default_test)

st.sidebar.markdown("---")
st.sidebar.subheader("📤 Optional File Uploads")
uploaded_train = st.sidebar.file_uploader("Upload Train CSV (Overrides path)", type=["csv"], key="upload_train")
uploaded_test = st.sidebar.file_uploader("Upload Test CSV (Overrides path)", type=["csv"], key="upload_test")

effective_train_path = train_path_input
effective_test_path = test_path_input

# Handle uploaded files by writing to temporary directory if provided
if uploaded_train is not None:
    temp_dir = tempfile.gettempdir()
    temp_train_path = os.path.join(temp_dir, f"uploaded_{uploaded_train.name}")
    with open(temp_train_path, "wb") as f:
        f.write(uploaded_train.getbuffer())
    effective_train_path = temp_train_path
    st.sidebar.success(f"Loaded: {uploaded_train.name}")

if uploaded_test is not None:
    temp_dir = tempfile.gettempdir()
    temp_test_path = os.path.join(temp_dir, f"uploaded_{uploaded_test.name}")
    with open(temp_test_path, "wb") as f:
        f.write(uploaded_test.getbuffer())
    effective_test_path = temp_test_path
    st.sidebar.success(f"Loaded: {uploaded_test.name}")

st.sidebar.markdown("---")
run_pipeline_btn = st.sidebar.button("🚀 Run PySpark Pipeline", type="primary", use_container_width=True)

# ---------------------------------------------------------
# Pipeline Execution Handler
# ---------------------------------------------------------
if run_pipeline_btn:
    progress_bar = st.progress(0.0)
    status_text = st.empty()

    def st_progress(pct: float, msg: str):
        progress_bar.progress(min(max(pct, 0.0), 1.0))
        status_text.info(f"⏳ **{int(pct * 100)}%** - {msg}")

    try:
        if not os.path.exists(effective_train_path):
            st.error(f"❌ Training dataset not found at: `{effective_train_path}`")
        elif not os.path.exists(effective_test_path):
            st.error(f"❌ Testing dataset not found at: `{effective_test_path}`")
        else:
            with st.spinner("Executing PySpark distributed ML pipeline..."):
                results = pipeline.run_pipeline(
                    train_path=effective_train_path,
                    test_path=effective_test_path,
                    progress_callback=st_progress,
                    output_dir="outputs"
                )
                st.session_state["pipeline_results"] = results
            progress_bar.progress(1.0)
            status_text.success("✅ **PySpark ML Pipeline Execution Completed Successfully!**")
    except Exception as e:
        status_text.empty()
        st.error(f"❌ Pipeline Execution Error: {str(e)}")
        import traceback
        st.code(traceback.format_exc(), language="python")

# ---------------------------------------------------------
# Results Tabs Display
# ---------------------------------------------------------
if "pipeline_results" in st.session_state:
    res = st.session_state["pipeline_results"]

    tabs = st.tabs([
        "📊 1. Data & Cleaning",
        "🎯 2. Performance Metrics",
        "🌟 3. Feature Importance",
        "📈 4. Delay Analysis",
        "🔮 5. Interactive Predictor"
    ])

    # -----------------------------------------------------
    # TAB 1: DATA & CLEANING
    # -----------------------------------------------------
    with tabs[0]:
        st.subheader("Data Inspection & Cleaning Pipeline")
        st.markdown("Automated schema inference, duplicate handling, missing value imputation, and class distribution.")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"**Training Set Initial Count:** `{res['row_counts']['train_initial']:,}` records")
            st.markdown(f"**Training Set Cleaned Count:** `{res['row_counts']['train_final']:,}` records")
        with col2:
            st.markdown(f"**Testing Set Initial Count:** `{res['row_counts']['test_initial']:,}` records")
            st.markdown(f"**Testing Set Cleaned Count:** `{res['row_counts']['test_final']:,}` records")

        st.markdown("#### Cleaning & Deduplication Audit Trail")
        clean_df = pd.DataFrame(res["cleaning_table"])
        st.dataframe(clean_df, use_container_width=True, hide_index=True)

        st.markdown("#### Target Class Balance")
        train_bal = res["class_balance"]["train"]
        if train_bal:
            b_col1, b_col2, b_col3 = st.columns(3)
            b_col1.metric("Total Training Trips", f"{train_bal['total']:,}")
            b_col2.metric("Delayed Trips (>15m)", f"{train_bal['1 (Delayed)']:,}", f"{train_bal['delayed_pct']}% of total")
            b_col3.metric("On-Time Trips (<=15m)", f"{train_bal['0 (On-Time)']:,}", f"{100 - train_bal['delayed_pct']:.2f}% of total")

        st.markdown("#### Sample Records (First 10 Rows)")
        with st.expander("🔍 View Training Data Sample (ir_train.csv)", expanded=False):
            st.dataframe(pd.DataFrame(res["first_rows"]["train"]), use_container_width=True)

        with st.expander("🔍 View Testing Data Sample (ir_test.csv)", expanded=False):
            st.dataframe(pd.DataFrame(res["first_rows"]["test"]), use_container_width=True)

        with st.expander("📑 View Inferred Spark Schema", expanded=False):
            c_s1, c_s2 = st.columns(2)
            with c_s1:
                st.markdown("**Train Schema Tree**")
                st.code(res["schemas"]["train"], language="text")
            with c_s2:
                st.markdown("**Test Schema Tree**")
                st.code(res["schemas"]["test"], language="text")

    # -----------------------------------------------------
    # TAB 2: PERFORMANCE METRICS
    # -----------------------------------------------------
    with tabs[1]:
        st.subheader("Model Evaluation Metrics")
        st.caption(f"Evaluated on: **{res['metrics'].get('eval_source', 'Test Split')}**")

        m = res["metrics"]
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        kpi1.metric("Overall Accuracy", f"{m['accuracy'] * 100:.2f}%")
        kpi2.metric("Weighted F1-Score", f"{m['f1_score']:.4f}")
        kpi3.metric("Weighted Precision", f"{m['precision']:.4f}")
        kpi4.metric("Weighted Recall", f"{m['recall']:.4f}")

        st.markdown("---")
        st.subheader("Confusion Matrix")

        cm = np.array(m["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Predicted On-Time", "Predicted Delayed"],
            yticklabels=["Actual On-Time", "Actual Delayed"],
            cbar=False,
            ax=ax,
            annot_kws={"size": 13, "weight": "bold"}
        )
        ax.set_ylabel("Actual Ground Truth", fontsize=11, fontweight="bold")
        ax.set_xlabel("Pipeline Prediction", fontsize=11, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # -----------------------------------------------------
    # TAB 3: FEATURE IMPORTANCE
    # -----------------------------------------------------
    with tabs[2]:
        st.subheader("Feature Importance Analysis (Random Forest)")
        st.markdown("Gini feature importances derived from all decision trees in the PySpark ensemble.")

        fi_df = pd.DataFrame(res["feature_importances"])
        if not fi_df.empty:
            top_fi = fi_df.head(15).sort_values("importance", ascending=True)

            fig, ax = plt.subplots(figsize=(9, 6.5))
            bars = ax.barh(top_fi["feature"], top_fi["importance"], color="#2B6CB0", edgecolor="#1A365D")
            ax.set_xlabel("Relative Importance Weight", fontsize=11, fontweight="bold")
            ax.set_title("Top 15 Most Influential Delay Predictors", fontsize=13, fontweight="bold", pad=12)

            for bar in bars:
                w = bar.get_width()
                ax.text(w + 0.002, bar.get_y() + bar.get_height() / 2, f"{w:.4f}",
                        va="center", ha="left", fontsize=9, fontweight="bold", color="#1A202C")

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            with st.expander("📋 Full Ranked Feature Importance Table"):
                fi_display = fi_df.copy()
                fi_display["Percentage Share"] = (fi_display["importance"] * 100).round(2).astype(str) + "%"
                st.dataframe(fi_display, use_container_width=True, hide_index=True)

    # -----------------------------------------------------
    # TAB 4: DELAY ANALYSIS
    # -----------------------------------------------------
    with tabs[3]:
        st.subheader("Operational & Spatial Delay Analysis")
        st.markdown("Exploratory insights aggregated directly in Apache Spark across millions of train journeys.")

        c1, c2 = st.columns(2)
        with c1:
            if res["chart_paths"].get("by_route") and os.path.exists(res["chart_paths"]["by_route"]):
                st.image(res["chart_paths"]["by_route"], caption="Top 15 Routes / Zones by Delay Frequency (%)", use_column_width=True)
            else:
                st.info("Route delay chart not generated.")

        with c2:
            if res["chart_paths"].get("by_month") and os.path.exists(res["chart_paths"]["by_month"]):
                st.image(res["chart_paths"]["by_month"], caption="Seasonal Monthly Delay Frequency (%)", use_column_width=True)
            else:
                st.info("Monthly delay chart not generated.")

        st.markdown("---")
        if res["chart_paths"].get("heatmap") and os.path.exists(res["chart_paths"]["heatmap"]):
            st.image(res["chart_paths"]["heatmap"], caption="Route vs Month Delay Heatmap (%)", use_column_width=True)

    # -----------------------------------------------------
    # TAB 5: INTERACTIVE PREDICTOR
    # -----------------------------------------------------
    with tabs[4]:
        st.subheader("Interactive Real-Time Train Delay Predictor")
        st.markdown("Configure operational parameters and evaluate predicted schedule punctuality using the trained PySpark model.")

        model = res.get("model")
        routes = res.get("routes_list") or ["NR", "WR", "CR", "ER", "SR", "SCR", "SER", "NWR", "NCR"]
        train_types = ["Superfast Express", "Mail/Express", "Vande Bharat Express", "Rajdhani Express", "Shatabdi Express", "Passenger / MEMU", "Garib Rath Express"]

        with st.form("delay_prediction_form"):
            f_col1, f_col2, f_col3 = st.columns(3)

            with f_col1:
                selected_route = st.selectbox("Railway Zone / Route", options=routes)
                selected_train_type = st.selectbox("Train Category", options=train_types)
                selected_season = st.selectbox("Season", options=["Winter/Fog", "Monsoon", "Summer", "Autumn", "Spring"])
                travel_date = st.date_input("Travel Date")
                departure_hour = st.slider("Departure Hour (24h)", min_value=0, max_value=23, value=8)

            with f_col2:
                distance_km = st.slider("Distance (km)", min_value=50, max_value=3500, value=650, step=25)
                scheduled_hours = st.slider("Scheduled Travel Time (Hours)", min_value=1.0, max_value=50.0, value=10.5, step=0.5)
                num_stops = st.slider("Number of Scheduled Stops", min_value=1, max_value=50, value=12)
                hist_ontime = st.slider("Route Historical On-Time %", min_value=10.0, max_value=100.0, value=75.0, step=1.0)
                seat_util = st.slider("Seat Utilisation %", min_value=10.0, max_value=150.0, value=85.0, step=1.0)

            with f_col3:
                fog_risk = st.slider("Fog Risk Score (0 = None, 1 = Dense)", min_value=0.0, max_value=1.0, value=0.1, step=0.05)
                zone_congestion = st.slider("Zone Congestion Index", min_value=0.0, max_value=1.0, value=0.6, step=0.05)
                season_severity = st.slider("Season Severity Score", min_value=0.0, max_value=1.0, value=0.3, step=0.05)
                late_incoming = st.checkbox("Late Incoming Rake from Prior Trip?", value=False)
                is_monsoon = st.checkbox("Active Monsoon Weather Alert?", value=False)
                is_overloaded = st.checkbox("Train Overloaded Beyond Capacity?", value=False)

            predict_submit = st.form_submit_button("⚡ Predict Train Delay Probability", type="primary", use_container_width=True)

        if predict_submit:
            # Map date features
            dep_month = travel_date.month
            dep_dow = travel_date.weekday() + 1
            dep_is_weekend = 1 if dep_dow in (1, 7) else 0

            # Build single-row input matching pipeline schema
            row_dict = {
                # Categorical
                "train_type": str(selected_train_type),
                "zone_abbr": str(selected_route),
                "season": str(selected_season),
                "traction_type": "Electric (25kV AC)",
                "source_station_category": "A",
                "destination_station_category": "B",
                # Numeric
                "day_of_week": float(dep_dow),
                "month": float(dep_month),
                "departure_hour": float(departure_hour),
                "is_weekend": float(dep_is_weekend),
                "is_night_departure": 1.0 if departure_hour >= 22 or departure_hour <= 5 else 0.0,
                "is_peak_hour": 1.0 if (7 <= departure_hour <= 10 or 17 <= departure_hour <= 20) else 0.0,
                "is_festival_season": 0.0,
                "distance_km": float(distance_km),
                "num_scheduled_stops": float(num_stops),
                "scheduled_travel_hours": float(scheduled_hours),
                "track_doubled": 1.0,
                "is_hdn_route": 1.0 if distance_km > 500 else 0.0,
                "is_electrified": 1.0,
                "psr_count": 2.0,
                "is_circular_route": 0.0,
                "is_monsoon_season": 1.0 if is_monsoon else 0.0,
                "is_fog_risk": 1.0 if fog_risk > 0.4 else 0.0,
                "fog_risk_score": float(fog_risk),
                "zone_fog_index": float(fog_risk * 0.8),
                "zone_congestion_index": float(zone_congestion),
                "season_severity_score": float(season_severity),
                "loco_age_years": 12.0,
                "coach_age_years": 8.0,
                "has_lhb_coaches": 1.0,
                "is_rake_shared": 1.0,
                "maintenance_score": 6.5,
                "seat_utilisation_pct": float(seat_util),
                "is_overloaded": 1.0 if is_overloaded else 0.0,
                "late_incoming_rake": 1.0 if late_incoming else 0.0,
                "is_special_train": 0.0,
                "route_historical_ontime_pct": float(hist_ontime),
            }

            # Fill any additional medians expected by VectorAssembler
            medians = res["feature_metadata"]["medians"]
            for col_name, med_val in medians.items():
                if col_name not in row_dict:
                    row_dict[col_name] = float(med_val)

            # Convert to 1-row Spark DataFrame
            input_pd = pd.DataFrame([row_dict])
            active_spark = get_live_spark()
            single_spark_df = active_spark.createDataFrame(input_pd)

            # Run PipelineModel transformation
            pred_df = model.transform(single_spark_df)
            pred_row = pred_df.select("prediction", "probability").collect()[0]
            pred_class = int(pred_row["prediction"])
            probs = pred_row["probability"].toArray()
            prob_ontime = float(probs[0]) * 100.0
            prob_delayed = float(probs[1]) * 100.0

            if pred_class == 1:
                st.markdown(f"""
                <div class="pred-box-delayed">
                    <h2 style="margin: 0; color: #DC2626;">⚠️ PREDICTION: DELAYED (>15 Minutes)</h2>
                    <h3 style="margin: 0.5rem 0 0 0; color: #991B1B;">Estimated Delay Probability: <strong>{prob_delayed:.1f}%</strong></h3>
                    <p style="margin-top: 0.5rem; color: #7F1D1D; font-size: 0.95rem;">
                        Contributing Risk Factors: Congestion index ({zone_congestion:.2f}), fog score ({fog_risk:.2f}), late incoming rake ({'Yes' if late_incoming else 'No'}), route historical punctuality ({hist_ontime:.0f}%).
                    </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="pred-box-ontime">
                    <h2 style="margin: 0; color: #16A34A;">✅ PREDICTION: ON-TIME (≤15 Minutes)</h2>
                    <h3 style="margin: 0.5rem 0 0 0; color: #166534;">Estimated On-Time Probability: <strong>{prob_ontime:.1f}%</strong></h3>
                    <p style="margin-top: 0.5rem; color: #14532D; font-size: 0.95rem;">
                        High operational reliability on this corridor. Low congestion and stable scheduling parameters favor on-time arrival.
                    </p>
                </div>
                """, unsafe_allow_html=True)

            st.progress(float(prob_delayed / 100.0))
            p_col1, p_col2 = st.columns(2)
            p_col1.caption(f"On-Time Probability: **{prob_ontime:.1f}%**")
            p_col2.caption(f"Delay Probability: **{prob_delayed:.1f}%**")

else:
    st.info("👈 Click **'Run PySpark Pipeline'** in the sidebar to load the data, train the Random Forest model, and unlock the interactive dashboard.")
