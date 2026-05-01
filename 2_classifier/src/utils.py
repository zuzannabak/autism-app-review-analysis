"""Shared utility functions for model training and evaluation."""

import os
import json
import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict, Any
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import (
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    auc
)
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def create_splits(
    df: pd.DataFrame,
    test_size: float = 0.1,
    val_size: float = 0.1,
    random_seed: int = 42,
    group_column: Optional[str] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split labeled data into train/val/test sets.
    
    Args:
        df: DataFrame with labeled data
        test_size: Fraction for test set
        val_size: Fraction for validation set (from remaining data)
        random_seed: Random seed for reproducibility
        group_column: Column name for group-based splitting (e.g., 'app_id')
        
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    if len(df) < 10:
        raise ValueError(f"Insufficient data for splitting: {len(df)} rows")
    
    if group_column and group_column in df.columns:
        logger.info(f"Using group-based splitting by '{group_column}'")
        return _group_split(df, test_size, val_size, random_seed, group_column)
    else:
        logger.info("Using stratified random splitting")
        return _stratified_split(df, test_size, val_size, random_seed)


def _stratified_split(
    df: pd.DataFrame,
    test_size: float,
    val_size: float,
    random_seed: int
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified random split."""
    # First split: train+val vs test
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df['informative'],
        random_state=random_seed
    )
    
    # Second split: train vs val
    val_size_adjusted = val_size / (1 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_size_adjusted,
        stratify=train_val_df['informative'],
        random_state=random_seed
    )
    
    logger.info(f"Split sizes - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    return train_df, val_df, test_df


def _group_split(
    df: pd.DataFrame,
    test_size: float,
    val_size: float,
    random_seed: int,
    group_column: str
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Group-based split to test generalization across groups."""
    groups = df[group_column].values
    unique_groups = df[group_column].nunique()
    
    logger.info(f"Found {unique_groups} unique groups in '{group_column}'")
    
    if unique_groups < 5:
        logger.warning(f"Only {unique_groups} groups - consider random split instead")
    
    # First split: train+val vs test
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_seed)
    train_val_idx, test_idx = next(gss_test.split(df, groups=groups))
    
    train_val_df = df.iloc[train_val_idx]
    test_df = df.iloc[test_idx]
    
    # Second split: train vs val
    val_size_adjusted = val_size / (1 - test_size)
    groups_train_val = train_val_df[group_column].values
    
    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_size_adjusted, random_state=random_seed)
    train_idx, val_idx = next(gss_val.split(train_val_df, groups=groups_train_val))
    
    train_df = train_val_df.iloc[train_idx]
    val_df = train_val_df.iloc[val_idx]
    
    logger.info(f"Split sizes - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    return train_df, val_df, test_df


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """
    Compute comprehensive metrics for binary classification.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities (optional, for PR-AUC)
        
    Returns:
        Dictionary with metrics
    """
    # Basic metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=[0, 1]
    )
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    
    metrics = {
        'precision_0': float(precision[0]),
        'recall_0': float(recall[0]),
        'f1_0': float(f1[0]),
        'precision_1': float(precision[1]),
        'recall_1': float(recall[1]),
        'f1_1': float(f1[1]),
        'support_0': int(support[0]),
        'support_1': int(support[1]),
        'confusion_matrix': {
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn),
            'tp': int(tp)
        },
        'accuracy': float((tp + tn) / (tp + tn + fp + fn))
    }
    
    # PR-AUC (if probabilities provided)
    if y_proba is not None:
        precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_proba)
        pr_auc = auc(recall_curve, precision_curve)
        metrics['pr_auc'] = float(pr_auc)
    
    return metrics


def tune_threshold_for_recall(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    target_recall: float = 0.85,
    positive_class: int = 1
) -> Tuple[float, Dict[str, Any]]:
    """
    Tune classification threshold to achieve target recall for positive class.
    
    Args:
        y_true: True labels
        y_proba: Predicted probabilities for positive class
        target_recall: Target recall for positive class
        positive_class: Positive class label (default: 1)
        
    Returns:
        Tuple of (best_threshold, metrics_at_threshold)
    """
    precision_curve, recall_curve, thresholds = precision_recall_curve(y_true, y_proba)
    
    # Find threshold that achieves closest to target recall
    recall_diff = np.abs(recall_curve - target_recall)
    
    # Among thresholds that meet or exceed target recall, choose the one with best precision
    valid_indices = recall_curve >= target_recall
    
    if not np.any(valid_indices):
        logger.warning(f"Cannot achieve target recall {target_recall}. Using best available.")
        best_idx = np.argmax(recall_curve)
    else:
        # Among valid thresholds, pick the one with highest precision
        valid_precisions = precision_curve[valid_indices]
        valid_idx_in_valid = np.argmax(valid_precisions)
        best_idx = np.where(valid_indices)[0][valid_idx_in_valid]
    
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    best_precision = precision_curve[best_idx]
    best_recall = recall_curve[best_idx]
    
    # Compute F1
    if best_precision + best_recall > 0:
        best_f1 = 2 * (best_precision * best_recall) / (best_precision + best_recall)
    else:
        best_f1 = 0.0
    
    metrics = {
        'threshold': float(best_threshold),
        'precision': float(best_precision),
        'recall': float(best_recall),
        'f1': float(best_f1),
        'target_recall': target_recall
    }
    
    logger.info(f"Tuned threshold: {best_threshold:.3f} -> P={best_precision:.3f}, R={best_recall:.3f}, F1={best_f1:.3f}")
    
    return float(best_threshold), metrics


def save_metrics(metrics: Dict[str, Any], output_path: str):
    """Save metrics to JSON file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    logger.info(f"Metrics saved to {output_path}")


def load_metrics(metrics_path: str) -> Dict[str, Any]:
    """Load metrics from JSON file."""
    with open(metrics_path, 'r') as f:
        metrics = json.load(f)
    
    return metrics


def print_metrics_summary(metrics: Dict[str, Any], model_name: str = "Model"):
    """Print a concise summary of metrics."""
    print(f"\n{'='*60}")
    print(f"{model_name} Performance Summary")
    print(f"{'='*60}")
    
    if 'accuracy' in metrics:
        print(f"Accuracy: {metrics['accuracy']:.3f}")
    
    print(f"\nClass 0 (Not Informative):")
    print(f"  Precision: {metrics.get('precision_0', 0):.3f}")
    print(f"  Recall:    {metrics.get('recall_0', 0):.3f}")
    print(f"  F1-Score:  {metrics.get('f1_0', 0):.3f}")
    print(f"  Support:   {metrics.get('support_0', 0)}")
    
    print(f"\nClass 1 (Informative):")
    print(f"  Precision: {metrics.get('precision_1', 0):.3f}")
    print(f"  Recall:    {metrics.get('recall_1', 0):.3f}")
    print(f"  F1-Score:  {metrics.get('f1_1', 0):.3f}")
    print(f"  Support:   {metrics.get('support_1', 0)}")
    
    if 'pr_auc' in metrics:
        print(f"\nPR-AUC: {metrics['pr_auc']:.3f}")
    
    if 'confusion_matrix' in metrics:
        cm = metrics['confusion_matrix']
        print(f"\nConfusion Matrix:")
        print(f"  TN: {cm['tn']:4d}  |  FP: {cm['fp']:4d}")
        print(f"  FN: {cm['fn']:4d}  |  TP: {cm['tp']:4d}")
    
    print(f"{'='*60}\n")

import hashlib
import re


def normalize_text(text: str) -> str:
    """
    Normalize text for stable UID generation.
    - Converts to string (handles NaN/None safely)
    - Strips leading/trailing whitespace
    - Lowercases
    - Collapses internal whitespace to single spaces
    """
    if text is None or (isinstance(text, float)):  # catches float NaN
        text = ""
    text = str(text).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def compute_uid(app_id, score, thumbs_up_count, content: str) -> str:
    """
    Deterministic UID via SHA-256 over:
        app_id + "|" + int(score) + "|" + int(thumbs_up_count) + "|" + normalize_text(content)

    Returns the first 16 hex characters (64-bit prefix). Casting score/thumbs_up_count
    to int avoids "1.0" vs "1" mismatches when merging with active_learning_labeling_sheet.
    """
    try:
        score_s = str(int(float(score)))
    except (ValueError, TypeError):
        score_s = str(score)
    try:
        tc_s = str(int(float(thumbs_up_count)))
    except (ValueError, TypeError):
        tc_s = str(thumbs_up_count)
    norm_content = normalize_text(content)
    raw = f"{app_id}|{score_s}|{tc_s}|{norm_content}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
