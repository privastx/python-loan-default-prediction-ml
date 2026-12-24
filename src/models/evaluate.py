"""Model evaluation module for loan default prediction."""

from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    average_precision_score, confusion_matrix, brier_score_loss,
    precision_recall_curve, log_loss,
)
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt
import seaborn as sns


class PrevalenceAdjustedClassifier(BaseEstimator, TransformerMixin):
    """Wrapper that applies prevalence adjustment to model predictions.

    This wrapper takes a trained classifier and applies prevalence adjustment
    to its predicted probabilities at inference time. This ensures that the
    saved pipeline produces adjusted probabilities consistent with the
    reported evaluation metrics.

    The adjustment uses Bayes' theorem to shift probabilities from the
    model's training prevalence to a target prevalence.
    """

    def __init__(self, estimator, model_prevalence: float, target_prevalence: float):
        """Initialize the prevalence-adjusted classifier.

        Args:
            estimator: A trained classifier with predict_proba method.
            model_prevalence: Default rate in the training data.
            target_prevalence: Desired default rate for the target population.
        """
        self.estimator = estimator
        self.model_prevalence = model_prevalence
        self.target_prevalence = target_prevalence
        self.classes_ = estimator.classes_

    def fit(self, X, y=None):
        """Pass-through fit for sklearn pipeline compatibility.

        The underlying estimator is already trained, so this is a no-op
        that returns self for pipeline compatibility.

        Args:
            X: Feature array (unused).
            y: Target array (unused).

        Returns:
            self
        """
        return self

    def predict_proba(self, X):
        """Predict class probabilities with prevalence adjustment.

        Args:
            X: Feature array.

        Returns:
            Adjusted probability array.
        """
        raw_proba = self.estimator.predict_proba(X)[:, 1]
        return adjust_probabilities_for_prevalence(
            raw_proba, self.model_prevalence, self.target_prevalence
        )

    def predict(self, X):
        """Predict class labels with prevalence adjustment.

        Args:
            X: Feature array.

        Returns:
            Predicted class labels.
        """
        proba = self.predict_proba(X)
        return (proba >= 0.5).astype(int)

    @property
    def feature_names_in_(self):
        """Forward feature_names_in_ from estimator."""
        return getattr(self.estimator, 'feature_names_in_', None)


def adjust_probabilities_for_prevalence(y_proba: np.ndarray,
                                        model_prevalence: float,
                                        target_prevalence: float) -> np.ndarray:
    """Adjust predicted probabilities to reflect a different population prevalence.

    Uses Bayes' theorem to recalibrate probabilities from the training distribution
    to a target population prevalence. This corrects for class weighting that shifts
    predicted probabilities away from true population default rates.

    WARNING: This function assumes prior probability shift — that the class-conditional
    feature distributions P(X|Y) remain stable between the model's training population
    and the target population. If this assumption does not hold (e.g., if the target
    population has different risk characteristics), the adjustment may produce
    misleading probabilities.

    Always validate calibration on a representative validation dataset before
    relying on prevalence-adjusted probabilities for decision-making.

    Formula: P(true|pred) = (P(pred|true) × P(true)) / P(pred)
    Simplified: P_adjusted = (P_model × p_target × (1-p_model_orig)) /
                            (P_model × p_target × (1-p_model_orig) +
                             (1-P_model) × (1-p_target) × p_model_orig)

    Args:
        y_proba: Model predicted probabilities for positive class.
        model_prevalence: Default rate in the training/model data.
        target_prevalence: Desired default rate for the target population.

    Returns:
        Adjusted probabilities calibrated to target prevalence.
    """
    p = np.clip(y_proba, 1e-10, 1 - 1e-10)
    prior_odds_model = model_prevalence / (1 - model_prevalence)
    prior_odds_target = target_prevalence / (1 - target_prevalence)

    log_odds_model = np.log(p / (1 - p))
    log_odds_adjusted = log_odds_model + np.log(prior_odds_target / prior_odds_model)
    p_adjusted = 1 / (1 + np.exp(-log_odds_adjusted))

    return np.clip(p_adjusted, 0, 1)


def evaluate_calibration(y_true: np.ndarray, y_proba: np.ndarray,
                         n_bins: int = 10) -> dict:
    """Evaluate model calibration on a validation set.

    Computes calibration error metrics to assess whether predicted probabilities
    match observed frequencies. This is important before applying prevalence
    adjustment, as calibration quality determines whether adjustment is needed.

    Args:
        y_true: True labels.
        y_proba: Predicted probabilities for positive class.
        n_bins: Number of bins for calibration curve.

    Returns:
        Dictionary with calibration metrics.
    """
    prob_true, prob_pred = calibration_curve(y_true, y_proba, n_bins=n_bins, strategy='uniform')

    # Expected calibration error (weighted average deviation)
    bin_counts = np.histogram(y_true, bins=np.linspace(0, 1, n_bins + 1))[0].astype(float)
    bin_counts = np.maximum(bin_counts, 1)  # Avoid division by zero
    ece = np.sum(bin_counts * np.abs(prob_true - prob_pred)) / len(y_true)

    # Best-case calibration error (how close to perfect calibration)
    bce = np.mean(np.abs(prob_true - prob_pred))

    model_prevalence = y_proba.mean()
    true_prevalence = y_true.mean()

    return {
        'ece': ece,
        'bce': bce,
        'model_prevalence': model_prevalence,
        'true_prevalence': true_prevalence,
        'prevalence_drift': abs(model_prevalence - true_prevalence),
        'calibration_curve': {'x': prob_pred.tolist(), 'y': prob_true.tolist()},
    }


def evaluate_prevalence_adjustment(y_true: np.ndarray, y_proba: np.ndarray,
                                   model_prevalence: float,
                                   target_prevalence: float) -> dict:
    """Evaluate the effect of prevalence adjustment on calibration.

    Compares calibration metrics before and after prevalence adjustment
    to determine whether the adjustment improves or worsens probability
    quality on the validation set.

    Args:
        y_true: True labels.
        y_proba: Original predicted probabilities.
        model_prevalence: Default rate in the training/model data.
        target_prevalence: Target prevalence for adjustment.

    Returns:
        Dictionary with before/after calibration comparison.
    """
    adjusted_proba = adjust_probabilities_for_prevalence(
        y_proba, model_prevalence, target_prevalence
    )

    before = evaluate_calibration(y_true, y_proba)
    after = evaluate_calibration(y_true, adjusted_proba)

    return {
        'before_adjustment': {
            'ece': before['ece'],
            'bce': before['bce'],
            'brier_score': brier_score_loss(y_true, y_proba),
            'mean_probability': y_proba.mean(),
        },
        'after_adjustment': {
            'ece': after['ece'],
            'bce': after['bce'],
            'brier_score': brier_score_loss(y_true, adjusted_proba),
            'mean_probability': adjusted_proba.mean(),
        },
        'recommendation': _get_prevalence_recommendation(before, after, target_prevalence),
    }


def _get_prevalence_recommendation(before: dict, after: dict,
                                   target_prevalence: float) -> str:
    """Generate a recommendation on whether to use prevalence adjustment.

    Args:
        before: Calibration metrics before adjustment.
        after: Calibration metrics after adjustment.
        target_prevalence: The target prevalence used for adjustment.

    Returns:
        Recommendation string.
    """
    brier_improved = after['brier_score'] < before['brier_score']
    ece_improved = after['ece'] < before['ece']
    mean_close = abs(after['mean_probability'] - target_prevalence) < 0.02

    if brier_improved and ece_improved and mean_close:
        return ("Prevalence adjustment improves calibration on validation data. "
                "The adjusted probabilities are closer to the target prevalence.")
    elif brier_improved or ece_improved:
        return ("Prevalence adjustment shows mixed results on validation data. "
                "Consider whether the target prevalence is representative of your "
                "actual deployment population before using adjusted probabilities.")
    else:
        return ("Prevalence adjustment worsens calibration on validation data. "
                "The model's original probabilities are better calibrated. "
                "Consider using unadjusted probabilities or re-evaluating the "
                "target prevalence assumption.")


def evaluate_model(y_true: np.ndarray, y_proba: np.ndarray,
                   threshold: float = 0.5) -> dict:
    """Evaluate model performance with multiple metrics.

    Predictions are derived from probabilities using the specified threshold,
    ensuring metrics correspond to that threshold.

    Args:
        y_true: True labels.
        y_proba: Predicted probabilities for positive class.
        threshold: Classification threshold for deriving predictions.

    Returns:
        Dictionary of evaluation metrics.
    """
    y_pred = (y_proba >= threshold).astype(int)

    metrics = {
        'roc_auc': roc_auc_score(y_true, y_proba),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0),
        'brier_score': brier_score_loss(y_true, y_proba),
        'log_loss': log_loss(y_true, y_proba),
        'confusion_matrix': confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        'pr_auc': average_precision_score(y_true, y_proba),
        'threshold': threshold,
    }

    return metrics


def threshold_analysis(y_true: np.ndarray, y_proba: np.ndarray) -> pd.DataFrame:
    """Evaluate model performance across different classification thresholds.

    Args:
        y_true: True labels.
        y_proba: Predicted probabilities.

    Returns:
        DataFrame with precision, recall, F1, and accuracy for each threshold.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)

    results = []
    for prec, rec, thresh in zip(precisions, recalls, thresholds):
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        y_pred = (y_proba >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        accuracy = (tn + tp) / (tn + tp + fp + fn) if (tn + tp + fp + fn) > 0 else 0
        ll = log_loss(y_true, y_proba, labels=[0, 1])
        results.append({
            'threshold': thresh,
            'precision': prec,
            'recall': rec,
            'f1_score': f1,
            'accuracy': accuracy,
            'log_loss': ll,
        })

    return pd.DataFrame(results)


def print_threshold_analysis(y_true: np.ndarray, y_proba: np.ndarray) -> None:
    """Print threshold analysis report.

    Args:
        y_true: True labels.
        y_proba: Predicted probabilities.
    """
    df = threshold_analysis(y_true, y_proba)

    print("\n" + "=" * 50)
    print("THRESHOLD ANALYSIS")
    print("=" * 50)
    print(f"{'Threshold':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Accuracy':<12} {'Log Loss':<12}")
    print("-" * 72)

    for _, row in df.iterrows():
        print(f"{row['threshold']:<12.3f} {row['precision']:<12.4f} "
              f"{row['recall']:<12.4f} {row['f1_score']:<12.4f} "
              f"{row['accuracy']:<12.4f} {row['log_loss']:<12.4f}")

    best_f1_idx = df['f1_score'].idxmax()
    best_f1_row = df.loc[best_f1_idx]
    print(f"\nBest F1 threshold: {best_f1_row['threshold']:.3f} "
          f"(F1={best_f1_row['f1_score']:.4f})")


def print_evaluation_report(metrics: dict, model_name: str = "Model") -> None:
    """Print a formatted evaluation report.

    Args:
        metrics: Dictionary of evaluation metrics.
        model_name: Name of the model for the report header.
    """
    print("\n" + "=" * 50)
    print(f"EVALUATION REPORT: {model_name}")
    print("=" * 50)
    print(f"  ROC-AUC:      {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC:       {metrics['pr_auc']:.4f}")
    print(f"  Precision:    {metrics['precision']:.4f}")
    print(f"  Recall:       {metrics['recall']:.4f}")
    print(f"  F1-Score:     {metrics['f1_score']:.4f}")
    print(f"  Brier Score:  {metrics['brier_score']:.4f}")
    print(f"  Log Loss:     {metrics['log_loss']:.4f}")
    print(f"  Threshold:    {metrics.get('threshold', 0.5):.3f}")
    print(f"\n  Confusion Matrix:")
    cm = np.array(metrics['confusion_matrix'])
    print(f"                 Predicted Non-Default  Predicted Default")
    print(f"  Actual Non-Default      {cm[0][0]:>10}      {cm[0][1]:>17}")
    print(f"  Actual Default          {cm[1][0]:>10}      {cm[1][1]:>17}")


def print_calibration_report(calibration: dict, model_name: str = "Model") -> None:
    """Print a formatted calibration report.

    Args:
        calibration: Dictionary of calibration metrics from evaluate_calibration.
        model_name: Name of the model for the report header.
    """
    print("\n" + "=" * 50)
    print(f"CALIBRATION REPORT: {model_name}")
    print("=" * 50)
    print(f"  Expected Calibration Error:  {calibration['ece']:.4f}")
    print(f"  Best-case Calibration Error: {calibration['bce']:.4f}")
    print(f"  Model Prevalence:            {calibration['model_prevalence']:.2%}")
    print(f"  True Prevalence:             {calibration['true_prevalence']:.2%}")
    print(f"  Prevalence Drift:            {calibration['prevalence_drift']:.2%}")


def print_prevalence_adjustment_report(adjustment: dict) -> None:
    """Print a formatted prevalence adjustment evaluation report.

    Args:
        adjustment: Dictionary from evaluate_prevalence_adjustment.
    """
    print("\n" + "=" * 50)
    print("PREVALENCE ADJUSTMENT EVALUATION")
    print("=" * 50)

    before = adjustment['before_adjustment']
    after = adjustment['after_adjustment']

    print(f"\n  Before Adjustment:")
    print(f"    Brier Score:     {before['brier_score']:.4f}")
    print(f"    ECE:             {before['ece']:.4f}")
    print(f"    Mean Probability:{before['mean_probability']:.4f}")

    print(f"\n  After Adjustment:")
    print(f"    Brier Score:     {after['brier_score']:.4f}")
    print(f"    ECE:             {after['ece']:.4f}")
    print(f"    Mean Probability:{after['mean_probability']:.4f}")

    print(f"\n  Recommendation:")
    print(f"    {adjustment['recommendation']}")


def plot_reliability_diagram(y_true: np.ndarray, y_proba: np.ndarray,
                             model_name: str = "Model") -> None:
    """Plot reliability diagram (calibration curve).

    Args:
        y_true: True labels.
        y_proba: Predicted probabilities.
        model_name: Name of the model.
    """
    prob_true, prob_pred = calibration_curve(y_true, y_proba, n_bins=10)

    plt.figure(figsize=(8, 6))
    plt.plot(prob_pred, prob_true, marker='o', label=model_name)
    plt.plot([0, 1], [0, 1], 'k--', label='Perfectly calibrated')
    plt.xlabel('Predicted Probability')
    plt.ylabel('Observed Frequency')
    plt.title(f'Reliability Diagram - {model_name}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_roc_curve(y_true: np.ndarray, y_proba: np.ndarray,
                   model_name: str = "Model") -> None:
    """Plot ROC curve.

    Args:
        y_true: True labels.
        y_proba: Predicted probabilities.
        model_name: Name of the model.
    """
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = roc_auc_score(y_true, y_proba)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(cm: list, model_name: str = "Model") -> None:
    """Plot confusion matrix heatmap.

    Args:
        cm: Confusion matrix as list of lists.
        model_name: Name of the model.
    """
    cm_array = np.array(cm)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_array, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Non-Default', 'Default'],
                yticklabels=['Non-Default', 'Default'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.tight_layout()
    plt.show()
