"""
flight-delay-core: Binary Logistic Regression & Statistical Inference
Module: classification.py
Author: Principal Machine Learning Engineer
Frameworks: Statsmodels, Imbalanced-Learn (imblearn), Scikit-Learn, Pandas, NumPy
"""

from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd
import statsmodels.api as sm
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler


def chronological_train_test_split(
    X: pd.DataFrame, 
    y: pd.Series, 
    train_ratio: float = 0.80
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Splits feature matrix X and target y into train and test sets strictly based on chronological order.
    
    STATISTICAL & MACHINE LEARNING RATIONALE:
    -----------------------------------------
    1. Temporal Data Leakage Prevention:
       Flight delays are fundamentally non-stationary time-series processes influenced by seasonal
       weather patterns (e.g., summer convective thunderstorms vs. winter jet stream freezes),
       systemic air-traffic congestion, and cascading carrier delays across multi-leg turnarounds.
       If we were to use standard randomized K-Fold Cross-Validation or random shuffle splits,
       observations from November or December would be placed in the training set while trying
       to predict October flights in the test set. Future shock waves, weather states, and carrier
       network states would thus contaminate the model's past training data ('lookahead bias').
    
    2. Real-World Deployment Fidelity:
       In production aviation analytics, flight prediction systems are evaluated forward in time:
       the model is trained on historical data up to time T and deployed to forecast flights from
       time T forward. The 80/20 chronological partition enforces this genuine out-of-time (OOT)
       generalization boundary.
    """
    n_samples = len(X)
    split_idx = int(n_samples * train_ratio)
    
    X_train = X.iloc[:split_idx].copy()
    X_test = X.iloc[split_idx:].copy()
    y_train = y.iloc[:split_idx].copy()
    y_test = y.iloc[split_idx:].copy()
    
    print(f"[classification.py] Chronological split applied at index {split_idx:,}:")
    print(f"  - Training Fold (OOT Past):   {len(X_train):,} samples ({train_ratio:.0%})")
    print(f"  - Holdout Test Fold (OOT Future): {len(X_test):,} samples ({(1 - train_ratio):.0%})")
    print(f"  - Train Delay Prevalence: {y_train.mean():.2%}")
    print(f"  - Test Delay Prevalence:  {y_test.mean():.2%}")
    
    return X_train, X_test, y_train, y_test


def balance_training_data_with_smote(
    X_train: pd.DataFrame, 
    y_train: pd.Series, 
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Addresses severe minority class imbalance by applying Synthetic Minority Over-sampling Technique
    (SMOTE) STRICTLY and EXCLUSIVELY to the training fold.
    
    STATISTICAL & MACHINE LEARNING RATIONALE:
    -----------------------------------------
    1. Prevention of Synthetic Data Leakage into Validation:
       SMOTE constructs synthetic instances along the feature-space line segments connecting
       k-nearest neighbors of the minority class. If SMOTE is executed on the entire dataset
       prior to splitting, synthetic points created from future/holdout observations will end up
       in the training fold, while holdout points will sit dangerously close to synthetic training
       neighbors. This inflates evaluation metrics (ROC-AUC, Precision, Recall) with phantom performance.
       
    2. Preservation of Empirical Real-World Prior Prevalence:
       The true operational baseline delay rate in U.S. aviation is typically 18% to 22%.
       The evaluation/test set must faithfully reflect the true population distribution to measure
       how the decision boundary performs under actual production class priors. Artificially
       balancing the test set would corrupt Bayesian calibration, precision calculations, and
       risk estimates. Resampling is strictly an inductive training mechanism to adjust the loss gradient.
    """
    print("[classification.py] Applying SMOTE strictly to the training partition...")
    pre_smote_counts = y_train.value_counts().to_dict()
    print(f"  - Pre-SMOTE Train Classes:  0 (On-Time): {pre_smote_counts.get(0, 0):,}, 1 (Delayed): {pre_smote_counts.get(1, 0):,}")
    
    smote = SMOTE(random_state=random_state)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    
    # Re-cast back to clean DataFrame/Series with preserved column schema
    X_train_resampled = pd.DataFrame(X_train_resampled, columns=X_train.columns)
    y_train_resampled = pd.Series(y_train_resampled, name=y_train.name)
    
    post_smote_counts = y_train_resampled.value_counts().to_dict()
    print(f"  - Post-SMOTE Train Classes: 0 (On-Time): {post_smote_counts.get(0, 0):,}, 1 (Delayed): {post_smote_counts.get(1, 0):,}")
    
    return X_train_resampled, y_train_resampled


def fit_logistic_regression(
    X_train: pd.DataFrame, 
    y_train: pd.Series, 
    scale_features: bool = True
) -> Tuple[Any, Any, pd.DataFrame]:
    """
    Fits an inferential Binary Logistic Regression model using statsmodels Logit.
    
    Features are standardized (Z-score) prior to estimation so that continuous features
    (e.g., DISTANCE in thousands of miles vs. cyclic features bounded [-1, 1]) are on comparable
    scales, ensuring numerical convergence and directly comparable beta weights.
    
    Returns:
      - fitted_model: The statsmodels BinaryResultsWrapper
      - scaler: Fitted StandardScaler instance (or None)
      - inference_df: Tabular statistical summary containing Coefficients (Beta),
                      Odds Ratios exp(Beta), 95% Confidence Intervals, z-statistics, and p-values.
    """
    print("[classification.py] Standardizing features for stable maximum likelihood estimation (MLE)...")
    scaler = None
    X_train_processed = X_train.copy()
    
    if scale_features:
        scaler = StandardScaler()
        scaled_values = scaler.fit_transform(X_train_processed)
        X_train_processed = pd.DataFrame(scaled_values, columns=X_train.columns, index=X_train.index)
        
    # statsmodels requires an explicit intercept column
    X_train_sm = sm.add_constant(X_train_processed)
    
    print("[classification.py] Fitting statsmodels Logit (Maximum Likelihood Estimation)...")
    logit_model = sm.Logit(y_train, X_train_sm)
    fitted_model = logit_model.fit(disp=False, maxiter=200)
    
    # --------------------------------------------------------------------------
    # Statistical Inference & Odds Ratio Extraction
    # --------------------------------------------------------------------------
    # Odds Ratio = exp(beta). For a 1-unit increase in feature X (standardized):
    # OR > 1 implies increased odds of flight arrival delay.
    # OR < 1 implies reduced odds of delay (protective/on-time factor).
    conf = fitted_model.conf_int()
    conf.columns = ["95% CI Lower", "95% CI Upper"]
    
    inference_df = pd.DataFrame({
        "Beta (Log-Odds)": fitted_model.params,
        "Std. Error": fitted_model.bse,
        "z-statistic": fitted_model.tvalues,
        "p-value": fitted_model.pvalues,
        "Odds Ratio [exp(Beta)]": np.exp(fitted_model.params),
        "OR 95% CI Lower": np.exp(conf["95% CI Lower"]),
        "OR 95% CI Upper": np.exp(conf["95% CI Upper"])
    })
    
    # Format p-values with scientific notation or threshold indicators
    inference_df["Significance"] = np.where(
        inference_df["p-value"] < 0.001, "***",
        np.where(inference_df["p-value"] < 0.01, "**",
        np.where(inference_df["p-value"] < 0.05, "*", "ns"))
    )
    
    return fitted_model, scaler, inference_df


def print_statistical_inference_report(fitted_model: Any, inference_df: pd.DataFrame) -> None:
    """
    Renders the rigorous econometric & statistical summary to standard output.
    """
    print("\n" + "=" * 80)
    print("BINARY LOGISTIC REGRESSION: MAXIMUM LIKELIHOOD ESTIMATION SUMMARY")
    print("=" * 80)
    print(fitted_model.summary())
    
    print("\n" + "-" * 80)
    print("INFERENTIAL PARAMETER SUMMARY & ODDS RATIOS (exp(Beta)):")
    print("-" * 80)
    formatted_table = inference_df[[
        "Beta (Log-Odds)", 
        "Odds Ratio [exp(Beta)]", 
        "OR 95% CI Lower", 
        "OR 95% CI Upper", 
        "p-value", 
        "Significance"
    ]].copy()
    
    print(formatted_table.to_string())
    print("\nSignificance codes: '***' p < 0.001, '**' p < 0.01, '*' p < 0.05, 'ns' not significant")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    from pipeline import load_flight_data, preprocess_flight_data, prepare_features
    
    print("=" * 70)
    print("FLIGHT-DELAY-CORE: Classification & Statistical Inference Test")
    print("=" * 70)
    raw = load_flight_data("flights.csv")
    cleaned = preprocess_flight_data(raw)
    X, y = prepare_features(cleaned)
    
    # 1. Chronological Partition
    X_train, X_test, y_train, y_test = chronological_train_test_split(X, y, train_ratio=0.80)
    
    # 2. SMOTE on Training Set Only
    X_train_res, y_train_res = balance_training_data_with_smote(X_train, y_train)
    
    # 3. Logistic Regression & Statistical Inference
    model, scaler, summary_table = fit_logistic_regression(X_train_res, y_train_res)
    print_statistical_inference_report(model, summary_table)
