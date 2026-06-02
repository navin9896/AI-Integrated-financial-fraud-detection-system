import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from sklearn.metrics import (
    precision_score, recall_score, f1_score, confusion_matrix,
    roc_curve, auc, precision_recall_curve, average_precision_score,
    classification_report, accuracy_score
)
from pathlib import Path
from src import config

logger = logging.getLogger(__name__)

class ModelEvaluator:
    """Evaluates fraud classification performance and saves metrics and visualization plots."""
    
    @staticmethod
    def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
        """Calculate and log main metrics (Precision, Recall, F1, Accuracy, AUC).
        
        Returns:
            Dictionary of metrics.
        """
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        accuracy = accuracy_score(y_true, y_pred)
        
        # Area Under Curves
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        
        pr_precision, pr_recall, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)
        
        metrics = {
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "ROC-AUC": roc_auc,
            "PR-AUC": pr_auc
        }
        
        # Format text reports
        class_report = classification_report(y_true, y_pred, zero_division=0)
        conf_mat = confusion_matrix(y_true, y_pred)
        
        report_str = f"""========================================
MODEL PERFORMANCE EVALUATION REPORT
========================================
Accuracy:       {accuracy:.6f}
Precision:      {precision:.6f}
Recall:         {recall:.6f}
F1-Score:       {f1:.6f}
ROC-AUC:        {roc_auc:.6f}
PR-AUC:         {pr_auc:.6f}

Confusion Matrix:
{conf_mat}

Classification Report:
{class_report}
========================================
"""
        logger.info("\n" + report_str)
        
        # Save to file
        report_path = config.REPORTS_DIR / "evaluation_report.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_str)
        logger.info("Saved text evaluation report to %s", report_path)
        
        # Generate and save plots
        ModelEvaluator._plot_confusion_matrix(conf_mat)
        ModelEvaluator._plot_curves(y_true, y_prob)
        
        return metrics
        
    @staticmethod
    def _plot_confusion_matrix(conf_mat: np.ndarray):
        """Plot and save confusion matrix heatmap."""
        plt.figure(figsize=(6, 5))
        sns.heatmap(
            conf_mat, 
            annot=True, 
            fmt="d", 
            cmap="Blues", 
            xticklabels=["Legitimate", "Fraudulent"], 
            yticklabels=["Legitimate", "Fraudulent"],
            cbar=False,
            annot_kws={"size": 14}
        )
        plt.title("Confusion Matrix", fontsize=14, pad=15)
        plt.ylabel("True Class", fontsize=12)
        plt.xlabel("Predicted Class", fontsize=12)
        plt.tight_layout()
        
        plot_path = config.REPORTS_DIR / "confusion_matrix.png"
        plt.savefig(plot_path, dpi=150)
        plt.close()
        logger.info("Saved Confusion Matrix plot to %s", plot_path)
        
    @staticmethod
    def _plot_curves(y_true: np.ndarray, y_prob: np.ndarray):
        """Plot and save ROC and Precision-Recall Curves."""
        # Calculate curves
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # 1. ROC Curve
        axes[0].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.4f})')
        axes[0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        axes[0].set_xlim([0.0, 1.0])
        axes[0].set_ylim([0.0, 1.05])
        axes[0].set_xlabel('False Positive Rate')
        axes[0].set_ylabel('True Positive Rate')
        axes[0].set_title('Receiver Operating Characteristic (ROC)')
        axes[0].legend(loc="lower right")
        axes[0].grid(True, alpha=0.3)
        
        # 2. Precision-Recall Curve
        axes[1].plot(recall, precision, color='blue', lw=2, label=f'PR curve (area = {pr_auc:.4f})')
        axes[1].set_xlim([0.0, 1.0])
        axes[1].set_ylim([0.0, 1.05])
        axes[1].set_xlabel('Recall (Sensitivity)')
        axes[1].set_ylabel('Precision (Positive Predictive Value)')
        axes[1].set_title('Precision-Recall (PR) Curve')
        axes[1].legend(loc="lower left")
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = config.REPORTS_DIR / "roc_pr_curves.png"
        plt.savefig(plot_path, dpi=150)
        plt.close()
        logger.info("Saved ROC and PR curves plot to %s", plot_path)
