"""
Model Evaluation Module
=======================
Comprehensive evaluation metrics and reporting for trained models.

Why These Metrics?
------------------
- Accuracy: Overall correctness (can be misleading with imbalanced data)
- Precision: Of predicted positives, how many are correct? (avoid false alarms)
- Recall: Of actual positives, how many did we catch? (miss no malware)
- F1-Score: Harmonic mean of precision and recall (balanced metric)
- Confusion Matrix: Shows true/false positives and negatives

For malware detection, we typically prioritize:
1. HIGH RECALL: Don't miss any malware (false negatives are dangerous)
2. Reasonable Precision: Minimize false alarms (too many = user fatigue)
"""

import logging
import json
from pathlib import Path
from typing import Union, Dict, List, Optional, Any, Tuple
from datetime import datetime
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve
)

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Comprehensive model evaluation for malware classifiers.
    
    Computes multiple metrics, generates reports, and saves results.
    
    Example:
        >>> evaluator = ModelEvaluator()
        >>> metrics = evaluator.evaluate(model, X_test, y_test)
        >>> evaluator.save_report("models/model_metrics/", "random_forest")
    """
    
    def __init__(self, positive_label: int = 1):
        """
        Initialize evaluator.
        
        Args:
            positive_label: Label for positive class (1 = malware)
        """
        self.positive_label = positive_label
        self.results = {}
        self.last_y_true = None
        self.last_y_pred = None
        self.last_y_prob = None
    
    def evaluate(
        self,
        model: Any,
        X_test: np.ndarray,
        y_test: np.ndarray,
        model_name: str = "model"
    ) -> Dict[str, Any]:
        """
        Evaluate a model on test data.
        
        Args:
            model: Trained model (must have predict method)
            X_test: Test features
            y_test: True labels
            model_name: Name for this evaluation
            
        Returns:
            Dictionary of evaluation metrics
        """
        logger.info(f"Evaluating: {model_name}")
        
        # Get predictions
        y_pred = model.predict(X_test)
        
        # Get probabilities if available
        y_prob = None
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, self.positive_label]
        elif hasattr(model, "decision_function"):
            y_prob = model.decision_function(X_test)
        
        # Store for later use
        self.last_y_true = y_test
        self.last_y_pred = y_pred
        self.last_y_prob = y_prob
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_test, y_pred, y_prob)
        
        # Store results
        self.results[model_name] = {
            "metrics": metrics,
            "timestamp": datetime.now().isoformat()
        }
        
        logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"  Precision: {metrics['precision']:.4f}")
        logger.info(f"  Recall: {metrics['recall']:.4f}")
        logger.info(f"  F1-Score: {metrics['f1_score']:.4f}")
        
        return metrics
    
    def _calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """Calculate all evaluation metrics."""
        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y_true, y_pred, zero_division=0))
        }
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        metrics["confusion_matrix"] = cm.tolist()
        
        # Extract TN, FP, FN, TP
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            metrics["true_negatives"] = int(tn)
            metrics["false_positives"] = int(fp)
            metrics["false_negatives"] = int(fn)
            metrics["true_positives"] = int(tp)
            
            # Additional rates
            metrics["false_positive_rate"] = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
            metrics["false_negative_rate"] = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
        
        # ROC-AUC if probabilities available
        if y_prob is not None:
            fpr, tpr, thresholds = roc_curve(y_true, y_prob)
            metrics["roc_auc"] = float(auc(fpr, tpr))
            metrics["roc_curve"] = {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
                "thresholds": thresholds.tolist()
            }
            
            # Precision-Recall curve
            precision_arr, recall_arr, pr_thresholds = precision_recall_curve(y_true, y_prob)
            metrics["pr_auc"] = float(auc(recall_arr, precision_arr))
            metrics["pr_curve"] = {
                "precision": precision_arr.tolist(),
                "recall": recall_arr.tolist(),
                "thresholds": pr_thresholds.tolist()
            }
        
        return metrics
    
    def get_classification_report(
        self,
        model_name: Optional[str] = None
    ) -> str:
        """
        Get text classification report.
        
        Args:
            model_name: Optional specific model (uses last if not specified)
            
        Returns:
            Formatted classification report string
        """
        if self.last_y_true is None or self.last_y_pred is None:
            raise RuntimeError("No evaluation performed yet")
        
        return classification_report(
            self.last_y_true,
            self.last_y_pred,
            target_names=["Benign", "Malware"]
        )
    
    def compare_models(
        self,
        models: Dict[str, Any],
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> pd.DataFrame:
        """
        Compare multiple models on the same test set.
        
        Args:
            models: Dictionary of {name: model}
            X_test: Test features
            y_test: True labels
            
        Returns:
            DataFrame comparing model metrics
        """
        results = []
        
        for name, model in models.items():
            metrics = self.evaluate(model, X_test, y_test, name)
            results.append({
                "model": name,
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1_score": metrics["f1_score"],
                "roc_auc": metrics.get("roc_auc", 0.0)
            })
        
        df = pd.DataFrame(results).sort_values("f1_score", ascending=False)
        return df.reset_index(drop=True)
    
    def save_report(
        self,
        output_dir: Union[str, Path],
        model_name: str,
        include_plots: bool = True
    ) -> Dict[str, str]:
        """
        Save evaluation report to files.
        
        Args:
            output_dir: Directory for output files
            model_name: Name of model
            include_plots: Whether to generate plot images
            
        Returns:
            Dictionary of saved file paths
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        paths = {}
        
        # Save JSON metrics
        if model_name in self.results:
            json_path = output_dir / f"{model_name}_metrics.json"
            with open(json_path, "w") as f:
                # Filter out non-serializable fields
                metrics = self.results[model_name]["metrics"].copy()
                if "roc_curve" in metrics:
                    del metrics["roc_curve"]  # Too large for JSON
                if "pr_curve" in metrics:
                    del metrics["pr_curve"]
                json.dump(metrics, f, indent=2)
            paths["json"] = str(json_path)
        
        # Save CSV summary
        csv_path = output_dir / f"{model_name}_summary.csv"
        if model_name in self.results:
            metrics = self.results[model_name]["metrics"]
            summary = {
                "metric": ["accuracy", "precision", "recall", "f1_score", "roc_auc"],
                "value": [
                    metrics["accuracy"],
                    metrics["precision"],
                    metrics["recall"],
                    metrics["f1_score"],
                    metrics.get("roc_auc", 0.0)
                ]
            }
            pd.DataFrame(summary).to_csv(csv_path, index=False)
            paths["csv"] = str(csv_path)
        
        # Save classification report
        report_path = output_dir / f"{model_name}_classification_report.txt"
        report = self.get_classification_report()
        with open(report_path, "w") as f:
            f.write(f"Classification Report: {model_name}\n")
            f.write("=" * 50 + "\n\n")
            f.write(report)
        paths["report"] = str(report_path)
        
        # Generate plots
        if include_plots and self.last_y_prob is not None:
            try:
                plot_paths = self._generate_plots(output_dir, model_name)
                paths.update(plot_paths)
            except ImportError:
                logger.warning("matplotlib not available for plots")
        
        logger.info(f"Reports saved to: {output_dir}")
        return paths
    
    def _generate_plots(
        self,
        output_dir: Path,
        model_name: str
    ) -> Dict[str, str]:
        """Generate evaluation plots."""
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        paths = {}
        
        # Confusion Matrix Heatmap
        fig, ax = plt.subplots(figsize=(8, 6))
        cm = confusion_matrix(self.last_y_true, self.last_y_pred)
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Benign", "Malware"],
            yticklabels=["Benign", "Malware"],
            ax=ax
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix: {model_name}")
        
        cm_path = output_dir / f"{model_name}_confusion_matrix.png"
        plt.savefig(cm_path, dpi=150, bbox_inches="tight")
        plt.close()
        paths["confusion_matrix_plot"] = str(cm_path)
        
        # ROC Curve
        if self.last_y_prob is not None:
            fig, ax = plt.subplots(figsize=(8, 6))
            fpr, tpr, _ = roc_curve(self.last_y_true, self.last_y_prob)
            roc_auc = auc(fpr, tpr)
            
            ax.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC = {roc_auc:.4f})')
            ax.plot([0, 1], [0, 1], 'k--', label='Random')
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.set_title(f"ROC Curve: {model_name}")
            ax.legend(loc="lower right")
            ax.grid(True, alpha=0.3)
            
            roc_path = output_dir / f"{model_name}_roc_curve.png"
            plt.savefig(roc_path, dpi=150, bbox_inches="tight")
            plt.close()
            paths["roc_curve_plot"] = str(roc_path)
        
        return paths


def quick_evaluate(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> Dict[str, float]:
    """
    Quick evaluation returning core metrics.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: True labels
        
    Returns:
        Dictionary with accuracy, precision, recall, f1
    """
    y_pred = model.predict(X_test)
    
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0))
    }


def generate_comparison_table(
    results: Dict[str, Dict[str, float]]
) -> str:
    """
    Generate markdown comparison table of model results.
    
    Args:
        results: Dictionary of {model_name: metrics}
        
    Returns:
        Markdown table string
    """
    header = "| Model | Accuracy | Precision | Recall | F1-Score |\n"
    header += "|-------|----------|-----------|--------|----------|\n"
    
    rows = []
    for model, metrics in results.items():
        row = f"| {model} | {metrics['accuracy']:.4f} | {metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['f1_score']:.4f} |"
        rows.append(row)
    
    return header + "\n".join(rows)
