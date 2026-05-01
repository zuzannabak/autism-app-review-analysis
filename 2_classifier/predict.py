#!/usr/bin/env python3
"""Generate predictions for all reviews using trained BERT model."""

import os
import sys
import argparse
import logging
import json
import pandas as pd
import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data_loader import load_data, get_label_distribution
from src.preprocessing import preprocess_dataframe
from src.bert_model import BERTClassifier
from src.utils import compute_uid

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Generate predictions using trained BERT model')
    parser.add_argument('--data', type=str, required=True, help='Path to data file (.xlsx or .csv)')
    parser.add_argument('--model_dir', type=str, default='outputs/model_bert', help='Directory with trained model')
    parser.add_argument('--output_dir', type=str, default='outputs/predictions', help='Output directory')
    parser.add_argument('--top_k', type=int, default=200, help='Number of top informative reviews to export')
    parser.add_argument('--uncertainty_range', type=str, default='0.45,0.55', 
                       help='Probability range for uncertain samples (e.g., "0.45,0.55")')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for inference')
    parser.add_argument('--enable_language_filter', action='store_true', help='Filter non-English reviews')
    
    args = parser.parse_args()
    
    # Parse uncertainty range
    try:
        unc_low, unc_high = map(float, args.uncertainty_range.split(','))
    except:
        logger.error(f"Invalid uncertainty_range format: {args.uncertainty_range}. Use 'low,high' (e.g., '0.45,0.55')")
        sys.exit(1)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    logger.info("="*60)
    logger.info("GENERATING PREDICTIONS")
    logger.info("="*60)
    
    # Load data
    logger.info("\n1. Loading data...")
    df_original = load_data(args.data)
    logger.info(f"Loaded {len(df_original)} total rows")
    
    # Get label distribution
    stats = get_label_distribution(df_original)
    logger.info(f"Dataset statistics: {stats}")
    
    # Preprocess (keep a copy of original for output)
    logger.info("\n2. Preprocessing...")
    df = preprocess_dataframe(df_original.copy(), enable_language_filter=args.enable_language_filter)
    
    # Create a mapping from cleaned to original indices
    # Store original index in cleaned df
    df = df.reset_index(drop=False).rename(columns={'index': 'original_index'})
    
    # Load model
    logger.info("\n3. Loading trained model...")
    if not os.path.exists(args.model_dir):
        logger.error(f"Model directory not found: {args.model_dir}")
        sys.exit(1)
    
    classifier = BERTClassifier.load(args.model_dir)
    
    # Load tuned threshold if available
    threshold_path = os.path.join(args.model_dir, 'threshold.json')
    threshold = 0.5

    if os.path.exists(threshold_path):
        try:
            with open(threshold_path, 'r') as f:
                threshold_data = json.load(f)
            threshold = float(threshold_data.get('threshold', 0.5))
            logger.info(f"Using tuned threshold: {threshold:.4f}")
        except Exception as e:
            logger.warning(f"Could not read tuned threshold from {threshold_path} ({e}). Using default: 0.5")
            threshold = 0.5
    else:
        logger.info("No tuned threshold found. Using default: 0.5")

    
    # Generate predictions
    logger.info("\n4. Generating predictions...")
    texts = df['content'].tolist()
    
    proba = classifier.predict_proba(texts, batch_size=args.batch_size)
    p_informative = proba[:, 1]  # Probability of class 1 (informative)
    
    # Add predictions to dataframe
    df['p_informative'] = p_informative
    df['pred_informative'] = (p_informative >= threshold).astype(int)
    
    # Identify labeled vs unlabeled
    if 'informative' in df.columns:
        df['is_labeled'] = df['informative'].notna()
    else:
        df['is_labeled'] = False
    
    # Export 1: All rows with scores
    logger.info("\n5. Exporting results...")
    
    # Merge back with original data to preserve all columns
    df_scored = df_original.copy()
    df_scored['p_informative'] = np.nan
    df_scored['pred_informative'] = np.nan
    
    # Map predictions back to original indices
    for idx, row in df.iterrows():
        orig_idx = row['original_index']
        df_scored.loc[orig_idx, 'p_informative'] = row['p_informative']
        df_scored.loc[orig_idx, 'pred_informative'] = row['pred_informative']

    # Add canonical uid for active-learning workflow (matches retrain_with_active_learning.py)
    uid_cols = {'app_id', 'score', 'thumbs_up_count', 'content'}
    if uid_cols.issubset(df_scored.columns) and 'uid' not in df_scored.columns:
        df_scored.insert(0, 'uid', df_scored.apply(
            lambda r: compute_uid(r['app_id'], r['score'], r['thumbs_up_count'], r['content']),
            axis=1,
        ))
        logger.info("Added uid column to scored output for active-learning compatibility.")

    output_all = os.path.join(args.output_dir, 'scored_all.csv')
    df_scored.to_csv(output_all, index=False)
    logger.info(f"Saved all scored reviews to: {output_all}")
    
    # Export 2: Top-K most informative (from unlabeled)
    unlabeled_df = df[~df['is_labeled']].copy()
    
    if len(unlabeled_df) > 0:
        top_informative = unlabeled_df.nlargest(min(args.top_k, len(unlabeled_df)), 'p_informative')
        
        # Merge with original data
        top_informative_full = df_original.loc[top_informative['original_index']].copy()
        top_informative_full['p_informative'] = top_informative['p_informative'].values
        top_informative_full['pred_informative'] = top_informative['pred_informative'].values
        
        output_top = os.path.join(args.output_dir, f'top_{args.top_k}_informative.csv')
        top_informative_full.to_csv(output_top, index=False)
        logger.info(f"Saved top {len(top_informative)} informative reviews to: {output_top}")
    else:
        logger.warning("No unlabeled data found. Skipping top-K export.")
    
    # Export 3: Uncertain predictions (from unlabeled)
    if len(unlabeled_df) > 0:
        uncertain_mask = (unlabeled_df['p_informative'] >= unc_low) & (unlabeled_df['p_informative'] <= unc_high)
        uncertain_df = unlabeled_df[uncertain_mask].copy()
        
        if len(uncertain_df) > 0:
            # Merge with original data
            uncertain_full = df_original.loc[uncertain_df['original_index']].copy()
            uncertain_full['p_informative'] = uncertain_df['p_informative'].values
            uncertain_full['pred_informative'] = uncertain_df['pred_informative'].values
            
            # Sort by distance from 0.5 (most uncertain first)
            uncertain_full['distance_from_0.5'] = np.abs(uncertain_full['p_informative'] - 0.5)
            uncertain_full = uncertain_full.sort_values('distance_from_0.5')
            uncertain_full = uncertain_full.drop(columns=['distance_from_0.5'])
            
            # Take top 200 or all if fewer
            uncertain_output = uncertain_full.head(min(200, len(uncertain_full)))
            
            output_uncertain = os.path.join(args.output_dir, 'uncertain_200.csv')
            uncertain_output.to_csv(output_uncertain, index=False)
            logger.info(f"Saved {len(uncertain_output)} uncertain reviews to: {output_uncertain}")
        else:
            logger.info(f"No uncertain predictions found in range [{unc_low}, {unc_high}]")
    
    # Print summary statistics
    logger.info("\n" + "="*60)
    logger.info("PREDICTION SUMMARY")
    logger.info("="*60)
    logger.info(f"Total rows processed: {len(df)}")
    logger.info(f"Labeled rows: {df['is_labeled'].sum()}")
    logger.info(f"Unlabeled rows: {(~df['is_labeled']).sum()}")
    logger.info(f"\nPrediction statistics (all rows):")
    logger.info(f"  Mean p_informative: {df['p_informative'].mean():.3f}")
    logger.info(f"  Median p_informative: {df['p_informative'].median():.3f}")
    logger.info(f"  Std p_informative: {df['p_informative'].std():.3f}")
    logger.info(f"  Predicted informative (threshold={threshold:.3f}): {df['pred_informative'].sum()} ({df['pred_informative'].mean()*100:.1f}%)")
    
    if len(unlabeled_df) > 0:
        logger.info(f"\nPrediction statistics (unlabeled only):")
        logger.info(f"  Mean p_informative: {unlabeled_df['p_informative'].mean():.3f}")
        logger.info(f"  Median p_informative: {unlabeled_df['p_informative'].median():.3f}")
        logger.info(f"  Predicted informative: {unlabeled_df['pred_informative'].sum()} ({unlabeled_df['pred_informative'].mean()*100:.1f}%)")
    
    logger.info("\n" + "="*60)
    logger.info("PREDICTION COMPLETE")
    logger.info("="*60)
    logger.info(f"Outputs saved to: {args.output_dir}")


def predict_main(model_dir: str = None, data_path: str = None, output_dir: str = None):
    """Callable entry point for use by retrain_with_active_learning.py."""
    import sys
    argv = []
    if data_path:   argv += ['--data', data_path]
    if model_dir:   argv += ['--model_dir', model_dir]
    if output_dir:  argv += ['--output_dir', output_dir]
    sys.argv = [sys.argv[0]] + argv
    main()

if __name__ == '__main__':
    main()
