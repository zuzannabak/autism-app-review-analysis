"""Data loading utilities for review classification."""

import os
import pandas as pd
from typing import Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_data(file_path: str) -> pd.DataFrame:
    """
    Load data from XLSX or CSV file.
    
    Args:
        file_path: Path to data file (.xlsx or .csv)
        
    Returns:
        DataFrame with loaded data
        
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If required columns are missing
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found: {file_path}")
    
    # Auto-detect file type by extension
    file_ext = os.path.splitext(file_path)[1].lower()
    
    logger.info(f"Loading data from {file_path}")
    
    if file_ext == '.xlsx':
        df = pd.read_excel(file_path, engine='openpyxl')
    elif file_ext == '.csv':
        df = pd.read_csv(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_ext}. Use .xlsx or .csv")
    
    # Validate required columns
    required_columns = ['content']
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    
    logger.info(f"Loaded {len(df)} rows with columns: {df.columns.tolist()}")
    
    return df


def split_labeled_unlabeled(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split dataframe into labeled and unlabeled portions.
    
    Args:
        df: DataFrame with 'informative' column
        
    Returns:
        Tuple of (labeled_df, unlabeled_df)
    """
    if 'informative' not in df.columns:
        logger.warning("No 'informative' column found. Treating all rows as unlabeled.")
        return pd.DataFrame(), df.copy()
    
    # Labeled: informative is 0 or 1 (not NaN)
    labeled_mask = df['informative'].notna()
    labeled_df = df[labeled_mask].copy()
    unlabeled_df = df[~labeled_mask].copy()
    
    logger.info(f"Labeled rows: {len(labeled_df)}, Unlabeled rows: {len(unlabeled_df)}")
    
    if len(labeled_df) > 0:
        # Ensure informative is integer type
        labeled_df['informative'] = labeled_df['informative'].astype(int)
        
        # Count class distribution
        class_counts = labeled_df['informative'].value_counts()
        logger.info(f"Class distribution: {class_counts.to_dict()}")
        
        if len(class_counts) < 2:
            logger.warning("Only one class found in labeled data!")
    
    return labeled_df, unlabeled_df


def get_label_distribution(df: pd.DataFrame) -> dict:
    """
    Get detailed statistics about label distribution.
    
    Args:
        df: DataFrame with 'informative' column
        
    Returns:
        Dictionary with distribution statistics
    """
    stats = {
        'total_rows': int(len(df)),
        'labeled_rows': 0,
        'unlabeled_rows': 0,
        'informative_count': 0,
        'not_informative_count': 0,
        'positive_rate': 0.0
    }
    
    if 'informative' not in df.columns:
        stats['unlabeled_rows'] = int(len(df))
        return stats
    
    labeled_mask = df['informative'].notna()
    stats['labeled_rows'] = int(labeled_mask.sum())
    stats['unlabeled_rows'] = int((~labeled_mask).sum())
    
    if stats['labeled_rows'] > 0:
        labeled_df = df[labeled_mask]
        stats['informative_count'] = int((labeled_df['informative'] == 1).sum())
        stats['not_informative_count'] = int((labeled_df['informative'] == 0).sum())
        stats['positive_rate'] = float(stats['informative_count'] / stats['labeled_rows'])
    
    return stats
