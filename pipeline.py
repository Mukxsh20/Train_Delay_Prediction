"""
Train Delay Prediction Pipeline with PySpark ML
================================================
A production-ready PySpark pipeline module for train delay prediction.
Provides automatic column schema detection, robust data cleaning,
feature engineering without data leakage, class imbalance mitigation,
Random Forest model training, evaluation, and visualization generation.
"""

import os
import json
import logging
import re
from typing import Dict, Any, Tuple, Optional, Callable, List

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import (
    col, when, lit, lower, trim, count, avg, sum as spark_sum,
    to_date, month, dayofweek, hour
)
from pyspark.sql.types import (
    NumericType, StringType, IntegerType, DoubleType
)
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier, RandomForestClassificationModel
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TrainDelayPipeline")

# Default column mapping configuration dictionary
DEFAULT_CONFIG: Dict[str, Any] = {
    "train_id_col": None,
    "route_col": None,
    "origin_col": None,
    "destination_col": None,
    "distance_col": None,
    "sched_dep_col": None,
    "act_dep_col": None,
    "sched_arr_col": None,
    "act_arr_col": None,
    "delay_col": None,
    "date_col": None,
    "temp_col": None,
    "rainfall_col": None,
    "wind_col": None,
    "humidity_col": None,
    "extra_numeric_features": [],
    "extra_categorical_features": []
}


def get_spark_session(app_name: str = "TrainDelayPipeline") -> SparkSession:
    """
    Initializes or retrieves an optimized local SparkSession suitable for laptops.
    Configures memory and shuffle partitions to ensure fast, stable execution.
    Gracefully detects and recovers from interrupted or stopped JVM contexts.
    """
    try:
        active = SparkSession.getActiveSession()
        if active is not None and active.sparkContext._jsc is not None:
            if not active.sparkContext._jsc.sc().isStopped():
                return active
    except Exception:
        pass

    spark = SparkSession.builder \
        .appName(app_name) \
        .master("local[*]") \
        .config("spark.driver.host", "127.0.0.1") \
        .config("spark.driver.memory", "4g") \
        .config("spark.driver.extraJavaOptions", "-XX:ReservedCodeCacheSize=1024m") \
        .config("spark.sql.shuffle.partitions", "4") \
        .config("spark.default.parallelism", "4") \
        .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
        .config("spark.sql.debug.maxToStringFields", "100") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def detect_column_mapping(columns: List[str], overrides: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """
    Detects column roles automatically using case-insensitive keyword and token matching.
    Populates and returns a CONFIG dictionary, allowing user overrides.
    """
    config = dict(DEFAULT_CONFIG)
    cols_lower = {c.lower(): c for c in columns}

    keyword_patterns = {
        "train_id_col": ["train_number", "train_no", "train_id", "journey_id"],
        "route_col": ["zone_abbr", "zone", "route", "origin_destination", "route_id"],
        "origin_col": ["source_station_category", "source", "origin", "from_station"],
        "destination_col": ["destination_station_category", "destination", "dest", "to_station"],
        "distance_col": ["distance_km", "distance", "dist", "route_length"],
        "sched_dep_col": ["departure_hour", "scheduled_departure", "dep_time", "sched_dep", "departure_time"],
        "act_dep_col": ["actual_departure", "act_dep", "actual_dep_time"],
        "sched_arr_col": ["scheduled_travel_hours", "scheduled_arrival", "sched_arr"],
        "act_arr_col": ["actual_arrival", "act_arr"],
        "delay_col": ["is_delayed", "delay_minutes", "delay", "status", "is_delay", "arrival_delay"],
        "date_col": ["departure_date", "date", "journey_date", "departure_datetime", "timestamp"],
        "temp_col": ["temperature", "temp", "avg_temp"],
        "rainfall_col": ["rainfall", "rain", "precipitation", "precip"],
        "wind_col": ["wind_speed", "wind", "windspeed"],
        "humidity_col": ["humidity", "relative_humidity"]
    }

    # Match each role by checking list of candidate keywords with token isolation
    for role, patterns in keyword_patterns.items():
        for pat in patterns:
            for col_lower, original_col in cols_lower.items():
                tokens = col_lower.split("_")
                # Exact match or token match to avoid substrings like 'rain' in 'train_number'
                if pat == col_lower or pat in tokens:
                    config[role] = original_col
                    break
            if config[role] is not None:
                break

    # Apply manual overrides if provided
    if overrides:
        for k, v in overrides.items():
            if k in config and v in columns:
                config[k] = v

    logger.info("Auto-detected Column Mapping:")
    for k, v in config.items():
        if v is not None and not isinstance(v, list):
            logger.info(f"  {k}: {v}")

    # Check for missing weather indicators and log informative message
    weather_found = any(config[k] for k in ["temp_col", "rainfall_col", "wind_col", "humidity_col"])
    if not weather_found:
        logger.info("[INFO] Weather columns (temperature, rainfall, wind, humidity) not explicitly found in dataset.")
        logger.info("[INFO] Will utilize available environmental and risk columns: is_monsoon_season, is_fog_risk, fog_risk_score, zone_fog_index, season_severity_score.")

    return config


def load_dataset(spark: SparkSession, path: str) -> DataFrame:
    """
    Loads CSV file into a Spark DataFrame with schema inference.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input file not found at: {path}")
    logger.info(f"Loading CSV from: {path}")
    df = spark.read.csv(path, header=True, inferSchema=True)
    return df


def clean_dataset(
    df: DataFrame,
    is_train: bool = True,
    train_medians: Optional[Dict[str, float]] = None,
    config: Optional[Dict[str, Any]] = None
) -> Tuple[DataFrame, Dict[str, int], Dict[str, float]]:
    """
    Cleans data consistently across both train and test sets:
    1. Removes exact duplicate rows.
    2. Removes duplicates on (train id, scheduled time/date).
    3. Handles missing arrival/departure times or critical keys.
    4. Fills missing numeric values with median (computed from TRAIN set only).
    5. Fills missing categorical values with 'Unknown'.
    Returns cleaned DataFrame, row counts before/after each step, and medians dict.
    """
    step_counts: Dict[str, int] = {}
    config = config or {}

    # Step 1: Initial count
    cnt_initial = df.count()
    step_counts["initial"] = cnt_initial

    # Step 2: Remove exact duplicate rows
    df = df.dropDuplicates()
    cnt_after_exact = df.count()
    step_counts["after_exact_dedup"] = cnt_after_exact

    # Step 3: Remove duplicate rows on (train id, scheduled time/date)
    train_id = config.get("train_id_col")
    date_col = config.get("date_col")
    sched_dep = config.get("sched_dep_col")
    candidate_key_cols = [c for c in [train_id, date_col, sched_dep] if c and c in df.columns]

    if candidate_key_cols:
        df = df.dropDuplicates(subset=candidate_key_cols)
    cnt_after_key = df.count()
    step_counts["after_key_dedup"] = cnt_after_key

    # Step 4: Handle missing critical schedule times
    critical_time_cols = [c for c in [config.get("sched_dep_col"), config.get("date_col")] if c and c in df.columns]
    if critical_time_cols:
        df = df.dropna(subset=critical_time_cols)
    cnt_after_drop = df.count()
    step_counts["after_null_time_drop"] = cnt_after_drop

    # Step 5: Imputation
    numeric_cols = [
        f.name for f in df.schema.fields
        if isinstance(f.dataType, (NumericType, IntegerType, DoubleType))
        and f.name not in ["is_delayed", "delay_minutes", "label", "weight"]
    ]
    string_cols = [
        f.name for f in df.schema.fields
        if isinstance(f.dataType, StringType)
        and f.name not in ["is_delayed", "delay_minutes", "journey_id", "primary_delay_cause"]
    ]

    # Compute medians on train set only using multi-column approxQuantile
    if is_train:
        train_medians = {}
        if numeric_cols:
            try:
                quantiles = df.approxQuantile(numeric_cols, [0.5], 0.05)
                for c, q in zip(numeric_cols, quantiles):
                    train_medians[c] = float(q[0]) if q else 0.0
            except Exception as e:
                logger.warning(f"Error computing medians: {e}. Falling back to 0.0.")
                for c in numeric_cols:
                    train_medians[c] = 0.0
    else:
        train_medians = train_medians or {}

    # Fill numeric columns
    if train_medians:
        fill_dict = {k: v for k, v in train_medians.items() if k in df.columns}
        df = df.fillna(fill_dict)

    # Fill categorical columns with 'Unknown'
    if string_cols:
        cat_fill_dict = {c: "Unknown" for c in string_cols if c in df.columns}
        df = df.fillna(cat_fill_dict)

    step_counts["final"] = cnt_after_drop
    return df, step_counts, train_medians


def process_target_and_features(
    df: DataFrame,
    config: Dict[str, Any],
    is_train: bool = True
) -> Tuple[DataFrame, List[str], List[str], Optional[Dict[str, Any]]]:
    """
    Parses date/time features, extracts target variable, and selects features without data leakage.
    Target:
      - Uses existing delay/status column (0 = on-time, 1 = delayed).
      - If missing but actual & scheduled arrival exist, derives delay_minutes > 15.
      - Returns class balance stats.
    Features:
      - day_of_week, month, hour, is_weekend, distance, and environmental/weather columns.
      - Strictly excludes actual arrival, delay_minutes, and primary delay cause to avoid leakage.
    """
    date_col = config.get("date_col")
    delay_col = config.get("delay_col")
    act_arr_col = config.get("act_arr_col")
    sched_arr_col = config.get("sched_arr_col")

    # 1. Date and Time parsing
    if date_col and date_col in df.columns:
        df = df.withColumn("parsed_date", to_date(col(date_col)))
        if "month" not in df.columns:
            df = df.withColumn("month", month(col("parsed_date")))
        if "day_of_week" not in df.columns:
            df = df.withColumn("day_of_week", dayofweek(col("parsed_date")))
        if "is_weekend" not in df.columns:
            df = df.withColumn("is_weekend", when(col("day_of_week").isin([1, 7]), 1).otherwise(0))

    if "departure_hour" not in df.columns:
        sched_dep = config.get("sched_dep_col")
        if sched_dep and sched_dep in df.columns:
            df = df.withColumn("departure_hour", hour(col(sched_dep)))
        else:
            df = df.withColumn("departure_hour", lit(12))

    # 2. Target extraction
    class_balance = None
    has_target = False

    if delay_col and delay_col in df.columns:
        dtype = dict(df.dtypes)[delay_col]
        if dtype in ["int", "bigint", "double", "float"]:
            df = df.withColumn("label", when(col(delay_col) > 0, 1.0).otherwise(0.0))
            has_target = True
        else:
            df = df.withColumn(
                "label",
                when(lower(trim(col(delay_col))).isin(["1", "delayed", "late", "true", "yes", "y"]), 1.0)
                .otherwise(0.0)
            )
            has_target = True
    elif act_arr_col and sched_arr_col and act_arr_col in df.columns and sched_arr_col in df.columns:
        df = df.withColumn("derived_delay_mins", col(act_arr_col) - col(sched_arr_col))
        df = df.withColumn("label", when(col("derived_delay_mins") > 15, 1.0).otherwise(0.0))
        has_target = True

    if has_target:
        counts = df.groupBy("label").count().collect()
        cnt_map = {int(r["label"]): int(r["count"]) for r in counts}
        total = sum(cnt_map.values())
        delayed_count = cnt_map.get(1, 0)
        ontime_count = cnt_map.get(0, 0)
        class_balance = {
            "0 (On-Time)": ontime_count,
            "1 (Delayed)": delayed_count,
            "total": total,
            "delayed_pct": round(100.0 * delayed_count / max(total, 1), 2)
        }

    # 3. Feature Selection without data leakage
    prohibited_cols = {
        "delay_minutes", "primary_delay_cause", "is_delayed", "derived_delay_mins",
        "actual_arrival", "actual_departure", "act_arr", "act_dep",
        "journey_id", "train_number", "departure_date", "parsed_date",
        "label", "weight", "features", "rawPrediction", "probability", "prediction"
    }

    potential_cat_cols = [
        "train_type", "zone_abbr", "season", "traction_type",
        "source_station_category", "destination_station_category"
    ]
    cat_cols = [c for c in potential_cat_cols if c in df.columns and c not in prohibited_cols]

    potential_num_cols = [
        "day_of_week", "month", "departure_hour", "is_weekend",
        "is_night_departure", "is_peak_hour", "is_festival_season",
        "distance_km", "num_scheduled_stops", "scheduled_travel_hours",
        "track_doubled", "is_hdn_route", "is_electrified", "psr_count",
        "is_circular_route", "is_monsoon_season", "is_fog_risk", "fog_risk_score",
        "zone_fog_index", "zone_congestion_index", "season_severity_score",
        "loco_age_years", "coach_age_years", "has_lhb_coaches", "is_rake_shared",
        "maintenance_score", "seat_utilisation_pct", "is_overloaded",
        "late_incoming_rake", "is_special_train", "route_historical_ontime_pct"
    ]

    for extra_col in [config.get("distance_col"), config.get("temp_col"), config.get("rainfall_col"), config.get("wind_col"), config.get("humidity_col")]:
        if extra_col and extra_col in df.columns and extra_col not in potential_num_cols and extra_col not in prohibited_cols:
            potential_num_cols.append(extra_col)

    num_cols = [
        c for c in potential_num_cols
        if c in df.columns and c not in prohibited_cols
    ]

    for c in num_cols:
        df = df.withColumn(c, col(c).cast("double"))
    for c in cat_cols:
        df = df.withColumn(c, col(c).cast("string"))

    return df, cat_cols, num_cols, class_balance


def build_and_train_model(
    train_df: DataFrame,
    cat_cols: List[str],
    num_cols: List[str]
) -> Tuple[PipelineModel, List[str]]:
    """
    Constructs and fits a Spark ML Pipeline:
    StringIndexer (handleInvalid='keep') + VectorAssembler + RandomForestClassifier
    Uses sample weighting to handle class imbalance.
    """
    logger.info("Computing class weights for class imbalance mitigation...")
    counts = train_df.groupBy("label").count().collect()
    cnt_map = {row["label"]: row["count"] for row in counts}
    total = sum(cnt_map.values())
    w0 = total / (2.0 * max(cnt_map.get(0.0, 1), 1))
    w1 = total / (2.0 * max(cnt_map.get(1.0, 1), 1))

    train_weighted = train_df.withColumn("weight", when(col("label") == 0.0, lit(w0)).otherwise(lit(w1)))

    indexers = [
        StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
        for c in cat_cols
    ]

    indexed_cat_cols = [f"{c}_idx" for c in cat_cols]
    all_feature_cols = indexed_cat_cols + num_cols

    assembler = VectorAssembler(
        inputCols=all_feature_cols,
        outputCol="features",
        handleInvalid="keep"
    )

    rf = RandomForestClassifier(
        featuresCol="features",
        labelCol="label",
        weightCol="weight",
        numTrees=25,
        maxDepth=7,
        maxBins=64,
        seed=42
    )

    stages = indexers + [assembler, rf]
    pipeline = Pipeline(stages=stages)

    logger.info("Fitting Spark ML Pipeline with RandomForestClassifier...")
    fitted_model = pipeline.fit(train_weighted)
    logger.info("Model training complete.")

    human_feature_names = [f"{c} (categorical)" for c in cat_cols] + num_cols
    return fitted_model, human_feature_names


def evaluate_model(
    model: PipelineModel,
    eval_df: DataFrame,
    feature_names: List[str]
) -> Tuple[Dict[str, Any], DataFrame]:
    """
    Evaluates model performance: accuracy, weighted F1, precision, recall,
    confusion matrix, and ranked feature importances.
    """
    logger.info("Transforming evaluation DataFrame with fitted pipeline...")
    predictions = model.transform(eval_df)

    evaluator_acc = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
    evaluator_f1 = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")
    evaluator_prec = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedPrecision")
    evaluator_rec = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedRecall")

    accuracy = float(evaluator_acc.evaluate(predictions))
    f1_score = float(evaluator_f1.evaluate(predictions))
    precision = float(evaluator_prec.evaluate(predictions))
    recall = float(evaluator_rec.evaluate(predictions))

    cm_rows = predictions.groupBy("label", "prediction").count().collect()
    cm_dict = {(int(r["label"]), int(r["prediction"])): int(r["count"]) for r in cm_rows}
    tn = cm_dict.get((0, 0), 0)
    fp = cm_dict.get((0, 1), 0)
    fn = cm_dict.get((1, 0), 0)
    tp = cm_dict.get((1, 1), 0)
    confusion_matrix = [[tn, fp], [fn, tp]]

    rf_model: RandomForestClassificationModel = model.stages[-1]
    importances = rf_model.featureImportances.toArray()

    ranked_importances = sorted(
        [{"feature": name, "importance": round(float(imp), 4)} for name, imp in zip(feature_names, importances)],
        key=lambda x: x["importance"],
        reverse=True
    )

    metrics = {
        "accuracy": round(accuracy, 4),
        "f1_score": round(f1_score, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "confusion_matrix": confusion_matrix,
        "feature_importances": ranked_importances
    }

    return metrics, predictions


def generate_delay_charts(df: DataFrame, config: Dict[str, Any], output_dir: str = "outputs") -> Dict[str, str]:
    """
    Generates Matplotlib/Seaborn visualization charts:
    1. Top 15 routes by delay frequency.
    2. Delay frequency by month.
    3. Route vs Month delay rate heatmap.
    Aggregates first in Spark, then transfers small resulting tables to Pandas.
    Saves PNGs in output_dir.
    """
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid", font="sans-serif")
    chart_paths = {}

    route_col = config.get("route_col") or "zone_abbr"
    if route_col not in df.columns:
        route_col = "zone" if "zone" in df.columns else None

    # Chart 1: Delay frequency by route (top 15)
    if route_col and route_col in df.columns:
        logger.info(f"Aggregating delay frequency by route column: '{route_col}'...")
        route_agg = df.filter(col(route_col).isNotNull()).groupBy(route_col).agg(
            count("*").alias("total_trips"),
            spark_sum(when(col("label") == 1.0, 1).otherwise(0)).alias("delayed_trips"),
            avg(when(col("label") == 1.0, 1.0).otherwise(0.0)).alias("delay_rate")
        ).orderBy(col("total_trips").desc()).limit(15).toPandas()

        route_agg["delay_pct"] = route_agg["delay_rate"] * 100.0
        route_agg = route_agg.sort_values("delay_pct", ascending=True)

        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.barh(route_agg[route_col], route_agg["delay_pct"], color="#E63946", edgecolor="#333333", alpha=0.85)
        ax.set_xlabel("Delay Rate (%)", fontsize=12, fontweight="bold")
        ax.set_ylabel("Route / Railway Zone", fontsize=12, fontweight="bold")
        ax.set_title("Top 15 Routes / Zones by Delay Frequency", fontsize=14, fontweight="bold", pad=15)
        ax.set_xlim(0, 100)

        for bar in bars:
            width = bar.get_width()
            ax.text(width + 1.0, bar.get_y() + bar.get_height() / 2, f"{width:.1f}%",
                    va="center", ha="left", fontsize=10, fontweight="bold", color="#1D3557")

        plt.tight_layout()
        route_chart_path = os.path.join(output_dir, "delay_by_route.png")
        plt.savefig(route_chart_path, dpi=300)
        plt.close(fig)
        chart_paths["by_route"] = route_chart_path
    else:
        chart_paths["by_route"] = None

    # Chart 2: Delay frequency by month
    if "month" in df.columns:
        logger.info("Aggregating delay frequency by month...")
        month_agg = df.filter(col("month").isNotNull()).groupBy("month").agg(
            count("*").alias("total_trips"),
            avg(when(col("label") == 1.0, 1.0).otherwise(0.0)).alias("delay_rate")
        ).orderBy(col("month").asc()).toPandas()

        month_agg["delay_pct"] = month_agg["delay_rate"] * 100.0
        month_names = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
                       7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}
        month_agg["month_name"] = month_agg["month"].map(month_names)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(month_agg["month_name"], month_agg["delay_pct"], marker="o", linewidth=2.5,
                markersize=8, color="#457B9D", label="Delay Rate (%)")
        ax.fill_between(month_agg["month_name"], month_agg["delay_pct"], color="#A8DADC", alpha=0.4)
        ax.set_xlabel("Month of the Year", fontsize=12, fontweight="bold")
        ax.set_ylabel("Delay Rate (%)", fontsize=12, fontweight="bold")
        ax.set_title("Seasonal Delay Frequency by Month", fontsize=14, fontweight="bold", pad=15)
        ax.set_ylim(0, 100)

        for x, y in zip(month_agg["month_name"], month_agg["delay_pct"]):
            ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 10),
                        ha="center", fontsize=9, fontweight="bold", color="#1D3557")

        plt.tight_layout()
        month_chart_path = os.path.join(output_dir, "delay_by_month.png")
        plt.savefig(month_chart_path, dpi=300)
        plt.close(fig)
        chart_paths["by_month"] = month_chart_path
    else:
        chart_paths["by_month"] = None

    # Chart 3: Route vs Month Heatmap
    if route_col and route_col in df.columns and "month" in df.columns:
        logger.info("Aggregating Route vs Month Heatmap...")
        top_routes = [r[0] for r in df.filter(col(route_col).isNotNull()).groupBy(route_col).count().orderBy(col("count").desc()).limit(10).collect()]

        heat_agg = df.filter(col(route_col).isin(top_routes) & col("month").isNotNull()).groupBy(
            route_col, "month"
        ).agg(
            avg(when(col("label") == 1.0, 1.0).otherwise(0.0)).alias("delay_rate")
        ).toPandas()

        heat_agg["delay_pct"] = heat_agg["delay_rate"] * 100.0
        pivot_table = heat_agg.pivot(index=route_col, columns="month", values="delay_pct")
        pivot_table = pivot_table.rename(columns={1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
                                                  7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"})

        fig, ax = plt.subplots(figsize=(11, 7))
        sns.heatmap(pivot_table, annot=True, fmt=".1f", cmap="YlOrRd", cbar_kws={"label": "Delay Rate (%)"}, ax=ax, linewidths=0.5)
        ax.set_title("Route / Zone vs Month Delay Rate Heatmap (%)", fontsize=14, fontweight="bold", pad=15)
        ax.set_xlabel("Month", fontsize=12, fontweight="bold")
        ax.set_ylabel("Route / Railway Zone", fontsize=12, fontweight="bold")

        plt.tight_layout()
        heatmap_chart_path = os.path.join(output_dir, "route_vs_month_heatmap.png")
        plt.savefig(heatmap_chart_path, dpi=300)
        plt.close(fig)
        chart_paths["heatmap"] = heatmap_chart_path
    else:
        chart_paths["heatmap"] = None

    return chart_paths


def run_pipeline(
    train_path: str = "data/ir_train.csv",
    test_path: str = "data/ir_test.csv",
    progress_callback: Optional[Callable[[float, str], None]] = None,
    output_dir: str = "outputs"
) -> Dict[str, Any]:
    """
    Main entry point for running the end-to-end PySpark ML pipeline.
    Returns a unified results dictionary containing all outputs.
    """
    os.makedirs(output_dir, exist_ok=True)
    spark = get_spark_session()

    def update_progress(pct: float, msg: str):
        logger.info(f"[{int(pct * 100)}%] {msg}")
        if progress_callback:
            progress_callback(pct, msg)

    # 1. Load Data
    update_progress(0.05, f"Loading train dataset from: {train_path}")
    train_raw = load_dataset(spark, train_path)
    update_progress(0.12, f"Loading test dataset from: {test_path}")
    test_raw = load_dataset(spark, test_path)

    # Inspect and detect column mapping
    train_cols = train_raw.columns
    config = detect_column_mapping(train_cols)

    # Collect schemas and sample rows
    train_schema_str = train_raw._jdf.schema().treeString()
    test_schema_str = test_raw._jdf.schema().treeString()

    train_sample_rows = train_raw.limit(10).toPandas().to_dict(orient="records")
    test_sample_rows = test_raw.limit(10).toPandas().to_dict(orient="records")

    # 2. Clean Datasets
    update_progress(0.25, "Cleaning training dataset and computing imputation medians...")
    train_clean, train_step_counts, train_medians = clean_dataset(
        train_raw, is_train=True, config=config
    )

    update_progress(0.35, "Cleaning test dataset with train medians...")
    test_clean, test_step_counts, _ = clean_dataset(
        test_raw, is_train=False, train_medians=train_medians, config=config
    )

    cleaning_table = [
        {"Step": "Initial Loaded Rows", "Train Rows": train_step_counts["initial"], "Test Rows": test_step_counts["initial"]},
        {"Step": "After Removing Exact Duplicates", "Train Rows": train_step_counts["after_exact_dedup"], "Test Rows": test_step_counts["after_exact_dedup"]},
        {"Step": "After Removing (Train ID, Sched Time) Duplicates", "Train Rows": train_step_counts["after_key_dedup"], "Test Rows": test_step_counts["after_key_dedup"]},
        {"Step": "After Dropping Missing Critical Times", "Train Rows": train_step_counts["after_null_time_drop"], "Test Rows": test_step_counts["after_null_time_drop"]},
        {"Step": "After Median & Category Imputation (Final Clean)", "Train Rows": train_step_counts["final"], "Test Rows": test_step_counts["final"]},
    ]

    # 3. Process Target & Features
    update_progress(0.45, "Processing targets and engineering features (no leakage)...")
    train_df, cat_cols, num_cols, train_balance = process_target_and_features(
        train_clean, config=config, is_train=True
    )
    test_df, _, _, test_balance = process_target_and_features(
        test_clean, config=config, is_train=False
    )

    # Determine evaluation strategy based on whether test has target labels
    has_test_labels = "label" in test_df.columns

    if has_test_labels:
        eval_source = "Test Set (ir_test.csv)"
        fit_df = train_df
        eval_df = test_df
    else:
        eval_source = "Train Holdout Validation Split (20% of ir_train.csv)"
        logger.info("[INFO] Test CSV is unlabelled. Creating 80/20 train/validation split for evaluation.")
        fit_df, eval_df = train_df.randomSplit([0.8, 0.2], seed=42)

    # 4. Model Training
    update_progress(0.60, "Training Spark ML Pipeline (StringIndexer + VectorAssembler + RandomForest)...")
    model, human_feature_names = build_and_train_model(fit_df, cat_cols, num_cols)

    # 5. Model Evaluation
    update_progress(0.75, f"Evaluating model performance on {eval_source}...")
    metrics, predictions = evaluate_model(model, eval_df, human_feature_names)
    metrics["eval_source"] = eval_source

    # 6. Delay Analysis Charts
    update_progress(0.85, "Generating delay analysis visualizations with Spark aggregates...")
    chart_paths = generate_delay_charts(train_df, config=config, output_dir=output_dir)

    # 7. Save Model and Metrics
    update_progress(0.92, "Persisting trained model and metrics.json...")
    model_save_path = os.path.join(output_dir, "spark_rf_model")
    try:
        model.write().overwrite().save(model_save_path)
    except Exception as e:
        logger.warning(f"Could not persist model directory: {e}")

    metrics_save_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_save_path, "w") as f:
        json.dump(metrics, f, indent=4)

    # Extract distinct route choices for interactive predictions
    route_col = config.get("route_col") or "zone_abbr"
    routes_list = []
    if route_col and route_col in train_clean.columns:
        routes_list = [r[0] for r in train_clean.select(route_col).distinct().filter(col(route_col).isNotNull()).collect() if r[0]]
        routes_list.sort()

    update_progress(1.0, "Pipeline completed successfully!")

    results = {
        "config": config,
        "schemas": {"train": train_schema_str, "test": test_schema_str},
        "first_rows": {"train": train_sample_rows, "test": test_sample_rows},
        "row_counts": {
            "train_initial": train_step_counts["initial"],
            "test_initial": test_step_counts["initial"],
            "train_final": train_step_counts["final"],
            "test_final": test_step_counts["final"]
        },
        "cleaning_table": cleaning_table,
        "class_balance": {
            "train": train_balance,
            "test": test_balance or {"Note": "Unlabelled test set without target column"}
        },
        "metrics": metrics,
        "feature_importances": metrics["feature_importances"],
        "chart_paths": chart_paths,
        "model_path": model_save_path,
        "metrics_path": metrics_save_path,
        "model": model,
        "routes_list": routes_list,
        "feature_metadata": {
            "cat_cols": cat_cols,
            "num_cols": num_cols,
            "medians": train_medians
        }
    }

    return results
