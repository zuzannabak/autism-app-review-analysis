"""Text preprocessing and cleaning utilities."""

import re
import pandas as pd
import numpy as np
from typing import Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Language detection is optional - set to False by default
LANGUAGE_FILTER_DEFAULT = False

try:
    from langdetect import detect, LangDetectException
    LANGDETECT_AVAILABLE = True
    logger.info("langdetect is available for language filtering")
except ImportError:
    LANGDETECT_AVAILABLE = False
    logger.info("langdetect not installed - language filtering disabled")


def clean_text(text: str) -> str:
    """
    Clean and normalize text.
    
    Args:
        text: Raw text string
        
    Returns:
        Cleaned text
    """
    if pd.isna(text) or not isinstance(text, str):
        return ""
    
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    
    return text


def is_english(text: str) -> bool:
    """
    Detect if text is in English (requires langdetect).
    
    Args:
        text: Text to check
        
    Returns:
        True if English, False otherwise
    """
    if not LANGDETECT_AVAILABLE:
        return True  # If langdetect not available, assume English
    
    try:
        return detect(text) == 'en'
    except LangDetectException:
        return True  # If detection fails, keep the text


def preprocess_dataframe(
    df: pd.DataFrame,
    enable_language_filter: bool = LANGUAGE_FILTER_DEFAULT
) -> pd.DataFrame:
    """
    Preprocess dataframe by cleaning text and filtering.
    
    Args:
        df: Input DataFrame with 'content' column
        enable_language_filter: Whether to filter non-English reviews
        
    Returns:
        Cleaned DataFrame
    """
    df = df.copy()
    
    logger.info(f"Preprocessing {len(df)} rows...")
    
    # Drop rows with empty content
    initial_count = len(df)
    df = df[df['content'].notna()].copy()
    df = df[df['content'].astype(str).str.strip() != ''].copy()
    
    if len(df) < initial_count:
        logger.info(f"Removed {initial_count - len(df)} rows with empty content")
    
    # Clean text
    df['content'] = df['content'].apply(clean_text)
    
    # Remove any rows that became empty after cleaning
    df = df[df['content'] != ''].copy()
    
    # Language filtering (optional)
    if enable_language_filter:
        if not LANGDETECT_AVAILABLE:
            logger.warning(
                "Language filtering requested but langdetect not installed. "
                "Install with: pip install langdetect"
            )
        else:
            logger.info("Filtering non-English reviews...")
            initial_count = len(df)
            df['is_english'] = df['content'].apply(is_english)
            df = df[df['is_english']].copy()
            df = df.drop(columns=['is_english'])
            
            if len(df) < initial_count:
                logger.info(f"Removed {initial_count - len(df)} non-English reviews")
    
    logger.info(f"Preprocessing complete. {len(df)} rows remaining.")
    
    return df


def prepare_features_labels(df: pd.DataFrame) -> tuple:
    """
    Extract features (text) and labels from dataframe.
    
    Args:
        df: DataFrame with 'content' and 'informative' columns
        
    Returns:
        Tuple of (texts, labels) where texts is list of strings and labels is numpy array
    """
    texts = df['content'].tolist()
    labels = df['informative'].values
    
    return texts, labels
