"""
flight-delay-core: Model Validation & Evaluation Module
Module: validation.py
Author: Principal Machine Learning Engineer
Frameworks: Scikit-Learn, Statsmodels, Matplotlib, Seaborn, NumPy, Pandas
"""

from typing import Dict, Any, Optional
import os
import numpy as np
import pandas as pd
import matplotlib
# Use Agg backend for non-interactive / headless environment rendering
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    classification_report
)


def evaluate_test_set(
    fitted_model: Any,
    scaler: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    decision_threshold: float = 0.50
) -> Dict[str, Any]:
    """
    Evaluates the trained logistic regression model on the untouched 20% holdout test set.
    
    CRITICAL EVALUATION PRINCIPLE:
    ------------------------------
    The test set remains unscaled until transform-time (using ONLY parameters fitted on train data),
    and strictly unresampled (maintaining natural ground-truth prevalence).
    
    Because arrival delays exhibit severe class imbalance (~18-20% delayed vs. ~80-82% on-time),
    standard Accuracy is statistically deceptive (a naive zero-rule classifier predicting 'never delayed'
    would score ~80% accuracy with 0.0 recall). Robust evaluation requires:
      - Precision: Reliability of delay alerts (TP / (TP + FP))
      - Recall (Sensitivity): Capture rate of actual delays (TP / (TP + FN))
      - F1-Score: Harmonic mean balancing false alerts against missed disruptions
      - ROC-AUC: Discrimination ability across all decision thresholds
      - Average Precision (PR-AUC): Area under Precision-Recall curve, highly sensitive to minority class
    """
    print(f"\n[validation.py] Generating out-of-time predictions on {len(X_test):,} holdout test flights...")
    
    # 1. Transform features with the training scaler (preventing distribution leakage)
    if scaler is not None:
        X_test_scaled = scaler.transform(X_test)
        X_test_proc = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
    else:
        X_test_proc = X_test.copy()
        
    # 2. Add constant for statsmodels
    X_test_sm = sm.add_constant(X_test_proc, has_constant="add")
    
    # 3. Predict posterior delay probabilities
    y_prob = fitted_model.predict(X_test_sm)
    y_pred = (y_prob >= decision_threshold).astype(int)
    
    # 4. Metric Computation
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)
    
    results = {
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": cm,
        "y_prob": y_prob,
        "y_pred": y_pred,
        "threshold": decision_threshold
    }
    
    # 5. Output formatted evaluation report
    print("=" * 80)
    print("HOLDOUT TEST SET EVALUATION METRICS (ROBUST TO CLASS IMBALANCE)")
    print("=" * 80)
    print(f"Decision Threshold:          {decision_threshold:.2f}")
    print(f"Precision (PPV):             {precision:.4f}  (Purity of positive delay flags)")
    print(f"Recall (Sensitivity / TPR):   {recall:.4f}  (Proportion of actual delays detected)")
    print(f"F1-Score:                    {f1:.4f}  (Harmonic mean of Precision & Recall)")
    print(f"AUC-ROC:                     {roc_auc:.4f}  (Threshold-agnostic rank ordering)")
    print(f"Average Precision (PR-AUC):  {pr_auc:.4f}  (Minority-focused detection curve)")
    print("-" * 80)
    print("\nDetailed Scikit-Learn Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["On-Time (0)", "Delayed (1)"]))
    
    return results


def plot_confusion_matrix(
    cm: np.ndarray, 
    output_path: str = "confusion_matrix.png",
    threshold: float = 0.50
) -> None:
    """
    Renders and saves a normalized and count-annotated Confusion Matrix using Seaborn and Matplotlib.
    """
    plt.figure(figsize=(7, 6))
    
    # Calculate percentages for cell annotations
    total = np.sum(cm)
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
    
    labels = np.array([
        [f"True Neg (TN)\n{cm[0, 0]:,}\n({cm_norm[0, 0]:.1%})", 
         f"False Pos (FP)\n{cm[0, 1]:,}\n({cm_norm[0, 1]:.1%})"],
        [f"False Neg (FN)\n{cm[1, 0]:,}\n({cm_norm[1, 0]:.1%})", 
         f"True Pos (TP)\n{cm[1, 1]:,}\n({cm_norm[1, 1]:.1%})"]
    ])
    
    sns.heatmap(
        cm, 
        annot=labels, 
        fmt="", 
        cmap="Blues", 
        cbar=True,
        xticklabels=["Predicted On-Time", "Predicted Delayed"],
        yticklabels=["Actual On-Time", "Actual Delayed"]
    )
    
    plt.title(f"Flight Delay Confusion Matrix (Threshold = {threshold:.2f})", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Predicted Class", fontsize=12, labelpad=8)
    plt.ylabel("Actual Ground Truth", fontsize=12, labelpad=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[validation.py] Saved confusion matrix visualization to '{output_path}'.")


def plot_roc_curve(
    y_test: pd.Series, 
    y_prob: np.ndarray, 
    output_path: str = "roc_curve.png"
) -> None:
    """
    Renders and saves the Receiver Operating Characteristic (ROC) curve with AUC annotation.
    """
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_score = roc_auc_score(y_test, y_prob)
    
    plt.figure(figsize=(7.5, 6))
    plt.plot(fpr, tpr, color="#1f77b4", lw=2.5, label=f"Logit + SMOTE (AUC = {auc_score:.4f})")
    plt.plot([0, 1], [0, 1], color="#7f7f7f", lw=1.5, linestyle="--", label="Random Chance (AUC = 0.5000)")
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=12, labelpad=8)
    plt.ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=12, labelpad=8)
    plt.title("Holdout Test Set AUC-ROC Curve: Flight Delay Classification", fontsize=14, fontweight="bold", pad=12)
    plt.legend(loc="lower right", frameon=True, fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[validation.py] Saved AUC-ROC curve visualization to '{output_path}'.")


if __name__ == "__main__":
    from pipeline import load_flight_data, preprocess_flight_data, prepare_features
    from classification import chronological_train_test_split, balance_training_data_with_smote, fit_logistic_regression
    
    print("=" * 70)
    print("FLIGHT-DELAY-CORE: Validation & Performance Evaluation Test")
    print("=" * 70)
    
    # 1. Pipeline
    raw = load_flight_data("flights.csv")
    cleaned = preprocess_flight_data(raw)
    X, y = prepare_features(cleaned)
    
    # 2. Chronological Split & SMOTE
    X_train, X_test, y_train, y_test = chronological_train_test_split(X, y, train_ratio=0.80)
    X_train_res, y_train_res = balance_training_data_with_smote(X_train, y_train)
    
    # 3. Model Fit
    model, scaler, _ = fit_logistic_regression(X_train_res, y_train_res)
    
    # 4. Evaluation & Visualizations
    eval_results = evaluate_test_set(model, scaler, X_test, y_test, decision_threshold=0.50)
    plot_confusion_matrix(eval_results["confusion_matrix"], output_path="confusion_matrix.png")
    plot_roc_curve(y_test, eval_results["y_prob"], output_path="roc_curve.png")
