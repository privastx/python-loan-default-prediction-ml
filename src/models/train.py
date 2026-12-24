"""Model training module for loan default prediction."""

import json
import datetime
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV
import joblib
from pathlib import Path

from src.config import ARTIFACTS_DIR, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, TARGET_PREVALENCE
from src.data.load_data import load_dataset, split_data, TARGET_COL, NUMERICAL_COLS, CATEGORICAL_COLS
from src.features.preprocessing import (
    build_preprocessing_pipeline,
    build_xgboost_preprocessing_pipeline,
    fit_transform_data,
    fit_transform_data_xgboost,
)
from src.models.evaluate import (
    evaluate_model, print_evaluation_report,
    adjust_probabilities_for_prevalence,
    evaluate_prevalence_adjustment,
    print_prevalence_adjustment_report,
    evaluate_calibration,
    print_calibration_report,
    PrevalenceAdjustedClassifier,
)


def train_baseline(X_train: np.ndarray, y_train: np.ndarray,
                   X_val: np.ndarray = None, y_val: np.ndarray = None) -> dict:
    """Train Logistic Regression baseline model.

    Args:
        X_train: Training features.
        y_train: Training targets.
        X_val: Validation features. If None, skipped.
        y_val: Validation targets. If None, skipped.

    Returns:
        Dictionary with model and validation metrics.
    """
    model = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)

    results = {
        'model': model,
        'name': 'Logistic Regression',
    }

    if X_val is not None and y_val is not None:
        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]
        results['val_predictions'] = y_pred
        results['val_probabilities'] = y_proba
        results['val_metrics'] = evaluate_model(y_val, y_proba)

    return results


def train_xgboost(X_train: np.ndarray, y_train: np.ndarray,
                  X_val: np.ndarray = None, y_val: np.ndarray = None,
                  calibrated: bool = True) -> dict:
    """Train XGBoost classifier with optional calibration.

    Args:
        X_train: Training features.
        y_train: Training targets.
        X_val: Validation features. If None, skipped.
        y_val: Validation targets. If None, skipped.
        calibrated: Whether to apply probability calibration.

    Returns:
        Dictionary with model and validation metrics.
    """
    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        scale_pos_weight=(len(y_train) - y_train.sum()) / max(y_train.sum(), 1),
        random_state=42,
        eval_metric='logloss',
        n_jobs=-1,
    )

    if calibrated:
        model = CalibratedClassifierCV(
            estimator=model,
            method='sigmoid',
            cv=5,
        )

    model.fit(X_train, y_train)

    results = {
        'model': model,
        'name': f'XGBoost {"(Calibrated)" if calibrated else "(Uncalibrated)"}',
    }

    if X_val is not None and y_val is not None:
        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]
        results['val_predictions'] = y_pred
        results['val_probabilities'] = y_proba
        results['val_metrics'] = evaluate_model(y_val, y_proba)

    return results


def compare_calibration(y_val: np.ndarray, y_proba_uncalibrated: np.ndarray,
                        y_proba_calibrated: np.ndarray) -> None:
    """Compare Brier scores of calibrated vs uncalibrated models on validation data.

    Using validation data (not test data) for calibration selection prevents
    leaking test-set information into model development decisions. The test set
    remains reserved for final, unbiased evaluation.

    NOTE: The calibrated model uses CalibratedClassifierCV with internal
    cross-validation, while the uncalibrated model trains on the full training
    set. This means the comparison evaluates two different training procedures,
    not just the effect of calibration. The calibrated model has an advantage
    because its internal CV provides implicit regularization.

    Args:
        y_val: True validation labels.
        y_proba_uncalibrated: Probabilities from uncalibrated model.
        y_proba_calibrated: Probabilities from calibrated model.
    """
    from sklearn.metrics import brier_score_loss

    brier_uncal = brier_score_loss(y_val, y_proba_uncalibrated)
    brier_cal = brier_score_loss(y_val, y_proba_calibrated)

    print("\n" + "=" * 50)
    print("CALIBRATION COMPARISON (validation set)")
    print("=" * 50)
    print(f"  Uncalibrated Brier Score: {brier_uncal:.4f}")
    print(f"  Calibrated Brier Score:   {brier_cal:.4f}")
    print(f"  Improvement:              {brier_uncal - brier_cal:+.4f}")

    if brier_cal < brier_uncal:
        print("  -> Calibration improves probability quality on validation data.")
    else:
        print("  -> Calibration does not improve Brier score on validation data.")


def train_models() -> tuple[dict, dict, dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, object, np.ndarray, np.ndarray]:
    """Train both baseline and XGBoost models.

    Trains each model on training data and evaluates on validation data only.
    Model selection uses validation ROC-AUC. The test set is reserved for
    final evaluation of the selected model only.

    Returns:
        Tuple of (baseline_results, xgboost_results, best_results, train_df, 
        val_df, test_df, preprocessor, X_test, y_test).
    """
    print("Loading dataset...")
    df = load_dataset()
    print(f"Dataset loaded: {df.shape[0]} records, {df.shape[1]} features")
    print(f"Default rate: {df[TARGET_COL].mean():.2%}")

    print("\nSplitting data ({:.0%}/{:.0%}/{:.0%}):".format(TRAIN_RATIO, VAL_RATIO, TEST_RATIO))
    test_size = TEST_RATIO + VAL_RATIO
    train_df, remaining_df = split_data(df, test_size=test_size, random_state=42)
    val_size = VAL_RATIO / (1 - TEST_RATIO) if (TEST_RATIO + VAL_RATIO) < 1 else 0.5
    val_df, test_df = split_data(remaining_df, test_size=val_size, random_state=42)
    print(f"Train: {len(train_df)}, Validation: {len(val_df)}, Test: {len(test_df)}")
    print(f"Stratification verified: split_data uses target column for all splits")
    print(f"  Train default rate: {train_df[TARGET_COL].mean():.2%}")
    print(f"  Val default rate:   {val_df[TARGET_COL].mean():.2%}")
    print(f"  Test default rate:  {test_df[TARGET_COL].mean():.2%}")

    print("\nPreprocessing (separate pipelines per model)...")
    
    # LR uses scaling pipeline
    X_train_lr, preprocessor_lr = fit_transform_data(train_df)
    X_val_lr = preprocessor_lr.transform(
        val_df.drop(TARGET_COL, axis=1) if TARGET_COL in val_df.columns else val_df
    )
    X_test_lr = preprocessor_lr.transform(
        test_df.drop(TARGET_COL, axis=1) if TARGET_COL in test_df.columns else test_df
    )
    
    # XGBoost uses no-scaling pipeline
    X_train_xgb, preprocessor_xgb = fit_transform_data_xgboost(train_df)
    X_val_xgb = preprocessor_xgb.transform(
        val_df.drop(TARGET_COL, axis=1) if TARGET_COL in val_df.columns else val_df
    )
    X_test_xgb = preprocessor_xgb.transform(
        test_df.drop(TARGET_COL, axis=1) if TARGET_COL in test_df.columns else test_df
    )
    
    y_train = train_df[TARGET_COL].values
    y_val = val_df[TARGET_COL].values
    y_test = test_df[TARGET_COL].values

    print(f"LR feature matrix shape: {X_train_lr.shape} (with scaling)")
    print(f"XGBoost feature matrix shape: {X_train_xgb.shape} (no scaling)")

    print("\n" + "=" * 50)
    print("Training Logistic Regression (Baseline)...")
    print("=" * 50)
    baseline_results = train_baseline(X_train_lr, y_train, X_val_lr, y_val)
    print(f"ROC-AUC (Val): {baseline_results['val_metrics']['roc_auc']:.4f}")
    print_evaluation_report(baseline_results['val_metrics'], "Logistic Regression (Validation)")

    print("\n" + "=" * 50)
    print("Training XGBoost (Calibrated)...")
    print("=" * 50)
    xgboost_results = train_xgboost(X_train_xgb, y_train, X_val_xgb, y_val, calibrated=True)
    print(f"ROC-AUC (Val): {xgboost_results['val_metrics']['roc_auc']:.4f}")
    print_evaluation_report(xgboost_results['val_metrics'], "XGBoost Calibrated (Validation)")

    print("\n" + "=" * 50)
    print("Training XGBoost (Uncalibrated) for calibration comparison...")
    print("=" * 50)
    xgboost_uncal = train_xgboost(X_train_xgb, y_train, X_val_xgb, y_val, calibrated=False)
    print(f"ROC-AUC (Val): {xgboost_uncal['val_metrics']['roc_auc']:.4f}")

    compare_calibration(
        y_val,
        xgboost_uncal['val_probabilities'],
        xgboost_results['val_probabilities'],
    )

    print("\n" + "=" * 50)
    print("MODEL COMPARISON (using Validation ROC-AUC)")
    print("=" * 50)
    print(f"{'Model':<30} {'ROC-AUC (Val)':<18} {'F1-Score (Val)':<16}")
    print("-" * 64)
    print(f"{'Logistic Regression':<30} {baseline_results['val_metrics']['roc_auc']:<18.4f} "
          f"{baseline_results['val_metrics']['f1_score']:<16.4f}")
    print(f"{'XGBoost (Calibrated)':<30} {xgboost_results['val_metrics']['roc_auc']:<18.4f} "
          f"{xgboost_results['val_metrics']['f1_score']:<16.4f}")
    print(f"{'XGBoost (Uncalibrated)':<30} {xgboost_uncal['val_metrics']['roc_auc']:<18.4f} "
          f"{xgboost_uncal['val_metrics']['f1_score']:<16.4f}")

    val_auc_baseline = baseline_results['val_metrics']['roc_auc']
    val_auc_xgboost_cal = xgboost_results['val_metrics']['roc_auc']
    val_auc_xgboost_uncal = xgboost_uncal['val_metrics']['roc_auc']

    # Select best model based on validation ROC-AUC across all candidates
    val_aucs = {
        'Logistic Regression': val_auc_baseline,
        'XGBoost (Calibrated)': val_auc_xgboost_cal,
        'XGBoost (Uncalibrated)': val_auc_xgboost_uncal,
    }
    best_model_name = max(val_aucs, key=val_aucs.get)
    
    print(f"\nValidation ROC-AUC scores:")
    for name, auc in sorted(val_aucs.items(), key=lambda x: x[1], reverse=True):
        print(f"  {name}: {auc:.4f}")

    if best_model_name == 'XGBoost (Calibrated)':
        best_results = xgboost_results
        print(f"\nSelected model: XGBoost (Calibrated) (highest validation ROC-AUC: {val_auc_xgboost_cal:.4f})")
    elif best_model_name == 'XGBoost (Uncalibrated)':
        best_results = xgboost_uncal
        print(f"\nSelected model: XGBoost (Uncalibrated) (highest validation ROC-AUC: {val_auc_xgboost_uncal:.4f})")
    else:
        best_results = baseline_results
        print(f"\nSelected model: Logistic Regression (highest validation ROC-AUC: {val_auc_baseline:.4f})")

    return baseline_results, xgboost_results, best_results, train_df, val_df, test_df, preprocessor_xgb, X_test_xgb, y_test


def save_artifacts(preprocessor, model, model_name: str, metrics: dict,
                   feature_names: list, calibrated: bool = False,
                   n_samples: int = 0) -> tuple[Path, Path]:
    """Save model pipeline and metadata as artifacts.

    Args:
        preprocessor: Fitted preprocessing pipeline.
        model: Trained model.
        model_name: Name of the model.
        metrics: Evaluation metrics dictionary.
        feature_names: List of feature names.
        calibrated: Whether the model is calibrated.
        n_samples: Number of training samples.

    Returns:
        Tuple of (pipeline_path, metadata_path).
    """
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    full_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', model),
    ])

    pipeline_path = ARTIFACTS_DIR / "pipeline.joblib"
    joblib.dump(full_pipeline, pipeline_path)
    print(f"\nModel pipeline saved to: {pipeline_path}")

    metadata = {
        'model_version': '1.0.0',
        'model_name': model_name,
        'training_date': datetime.datetime.now().isoformat(),
        'features': feature_names,
        'n_features': len(feature_names),
        'n_samples': n_samples,
        'metrics': {k: float(v) if isinstance(v, (np.float32, np.float64)) else v
                    for k, v in metrics.items()},
        'calibrated': calibrated,
        'target_class': 1,
        'target_label': 'default',
    }

    metadata_path = ARTIFACTS_DIR / "metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to: {metadata_path}")

    return pipeline_path, metadata_path


def train_and_save():
    """Main function to train models and save artifacts."""
    (baseline_results, xgboost_results, best_results, train_df, val_df, test_df,
     preprocessor, X_test, y_test) = train_models()
    
    feature_names = preprocessor.get_feature_names_out().tolist()
    model_prevalence = train_df[TARGET_COL].mean()
    
    # Evaluate calibration on validation set before applying prevalence adjustment
    print("\n" + "=" * 50)
    print("CALIBRATION EVALUATION (Validation Set)")
    print("=" * 50)
    
    X_val_df = val_df.drop(TARGET_COL, axis=1) if TARGET_COL in val_df.columns else val_df
    X_val = preprocessor.transform(X_val_df)
    y_proba_val = best_results['model'].predict_proba(X_val)[:, 1]
    
    val_calibration = evaluate_calibration(val_df[TARGET_COL].values, y_proba_val)
    print_calibration_report(val_calibration, best_results['name'])
    
    # Evaluate prevalence adjustment if TARGET_PREVALENCE is set
    adjusted_proba = None
    if TARGET_PREVALENCE is not None:
        print("\n" + "=" * 50)
        print("PREVALENCE ADJUSTMENT EVALUATION")
        print("=" * 50)
        
        adjustment_result = evaluate_prevalence_adjustment(
            val_df[TARGET_COL].values, y_proba_val,
            model_prevalence, TARGET_PREVALENCE
        )
        print_prevalence_adjustment_report(adjustment_result)
        
        print(f"\nNOTE: {adjustment_result['recommendation']}")
        print("The decision to use prevalence adjustment should be based on "
              "the above validation results and business requirements.")
    
    print("\n" + "=" * 50)
    print("FINAL EVALUATION (Test Set - Unseen)")
    print("=" * 50)
    y_proba_test = best_results['model'].predict_proba(X_test)[:, 1]
    
    if TARGET_PREVALENCE is not None:
        adjusted_proba = adjust_probabilities_for_prevalence(
            y_proba_test, model_prevalence, TARGET_PREVALENCE
        )
        print(f"\nProbabilities adjusted for prevalence {model_prevalence:.2%} -> {TARGET_PREVALENCE:.2%}")
        print(f"  Original mean: {y_proba_test.mean():.4f}")
        print(f"  Adjusted mean: {adjusted_proba.mean():.4f}")
        
        if adjusted_proba is not None:
            test_metrics = evaluate_model(y_test, adjusted_proba)
        else:
            test_metrics = evaluate_model(y_test, y_proba_test)
    else:
        test_metrics = evaluate_model(y_test, y_proba_test)
    
    print_evaluation_report(test_metrics, "Selected Model (Test)")
    
    # Determine the model to save
    model_to_save = best_results['model']
    model_name_to_save = best_results['name']
    calibrated_flag = 'Calibrated' in best_results['name']
    
    if TARGET_PREVALENCE is not None:
        # Wrap the model with prevalence adjustment to ensure
        # saved pipeline produces adjusted probabilities consistent
        # with the reported test metrics
        model_to_save = PrevalenceAdjustedClassifier(
            best_results['model'], model_prevalence, TARGET_PREVALENCE
        )
        model_name_to_save = f"{best_results['name']} + Prevalence Adjustment"
        calibrated_flag = True
        print(f"\nModel wrapped with prevalence adjustment (target: {TARGET_PREVALENCE:.2%})")
        print("The saved pipeline will apply prevalence adjustment at inference time.")
    
    save_artifacts(
        preprocessor=preprocessor,
        model=model_to_save,
        model_name=model_name_to_save,
        metrics=test_metrics,
        feature_names=feature_names,
        calibrated=calibrated_flag,
        n_samples=len(train_df),
    )

    print("\n" + "=" * 50)
    print("TRAINING COMPLETE")
    print("=" * 50)
    print(f"Best model: {best_results['name']}")
    print(f"Test ROC-AUC: {test_metrics['roc_auc']:.4f}")
    print(f"Test F1-Score: {test_metrics['f1_score']:.4f}")
    print(f"Training samples: {len(train_df)}")
    print(f"Test samples: {len(test_df)}")
    print(f"Pipeline: {ARTIFACTS_DIR / 'pipeline.joblib'}")
    print(f"Metadata: {ARTIFACTS_DIR / 'metadata.json'}")


if __name__ == "__main__":
    train_and_save()
