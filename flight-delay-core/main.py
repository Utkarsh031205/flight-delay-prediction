"""
flight-delay-core: Master Orchestrator Script
Module: main.py
Project: Predictive Analytics University Course Project
"""

import sys
import os
from pipeline import load_flight_data, preprocess_flight_data, prepare_features
from classification import (
    chronological_train_test_split,
    balance_training_data_with_smote,
    fit_logistic_regression,
    print_statistical_inference_report
)
from validation import evaluate_test_set, plot_confusion_matrix, plot_roc_curve


def run_flight_delay_project(dataset_path: str = "flights.csv") -> None:
    """
    Executes the complete predictive analytics lifecycle:
      1. Preprocessing & Feature Engineering (Cyclic time, Imputation, Target definition)
      2. Chronological Train-Test Split (80/20 out-of-time partition)
      3. Training-Fold Resampling via SMOTE
      4. Inferential Binary Logistic Regression via statsmodels Logit
      5. Evaluation on untouched holdout test partition & metric visualization
    """
    print("\n" + "#" * 80)
    print(" " * 15 + "UNIVERSITY COURSE PROJECT: FLIGHT-DELAY-CORE")
    print(" " * 12 + "Predictive Analytics & Econometric Inference Engine")
    print("#" * 80 + "\n")

    # Step 1: Preprocessing & Feature Engineering
    print(">>> STAGE 1: DATA PREPROCESSING & FEATURE ENGINEERING")
    raw_df = load_flight_data(filepath=dataset_path)
    cleaned_df = preprocess_flight_data(raw_df)
    X, y = prepare_features(cleaned_df)

    # Step 2: Chronological Train-Test Split
    print("\n>>> STAGE 2: CHRONOLOGICAL TEMPORAL PARTITION")
    X_train, X_test, y_train, y_test = chronological_train_test_split(
        X, y, train_ratio=0.80
    )

    # Step 3: Imbalance Handling via SMOTE (Training fold only)
    print("\n>>> STAGE 3: CLASS IMBALANCE MITIGATION (SMOTE)")
    X_train_resampled, y_train_resampled = balance_training_data_with_smote(
        X_train, y_train, random_state=42
    )

    # Step 4: Binary Logistic Regression & Statistical Inference
    print("\n>>> STAGE 4: STATISTICAL LOGISTIC REGRESSION & INFERENCE")
    model, scaler, inference_table = fit_logistic_regression(
        X_train_resampled, y_train_resampled, scale_features=True
    )
    print_statistical_inference_report(model, inference_table)

    # Step 5: Validation & Performance Evaluation
    print("\n>>> STAGE 5: HOLDOUT TEST SET VALIDATION & VISUALIZATION")
    eval_metrics = evaluate_test_set(
        fitted_model=model,
        scaler=scaler,
        X_test=X_test,
        y_test=y_test,
        decision_threshold=0.50
    )

    # Generate and save publication-quality diagnostic plots
    plot_confusion_matrix(eval_metrics["confusion_matrix"], output_path="confusion_matrix.png")
    plot_roc_curve(y_test, eval_metrics["y_prob"], output_path="roc_curve.png")

    print("\n" + "=" * 80)
    print("[SUCCESS] End-to-end predictive analytics pipeline completed successfully.")
    print("Artifacts generated:")
    print("  - confusion_matrix.png (Test set confusion matrix)")
    print("  - roc_curve.png        (Test set AUC-ROC diagnostic curve)")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    # Check if running in an interactive notebook or standard terminal
    # In Jupyter, sys.argv contains ['...ipykernel_launcher.py', '-f', '/.../kernel-123.json']
    # If we filter '-f', the second argument ('/.../kernel-123.json') was mistakenly loaded!
    filtered_args = [
        arg for arg in sys.argv[1:] 
        if not arg.startswith("-") and not arg.endswith(".json") and "ipykernel" not in arg
    ]
    
    filepath = filtered_args[0] if filtered_args else "flights.csv"
    run_flight_delay_project(dataset_path=filepath)
