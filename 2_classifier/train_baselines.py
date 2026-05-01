#!/usr/bin/env python3
"""Train baseline models (TF-IDF + LogReg/SVM) for review classification."""

import os
import sys
import argparse
import logging

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data_loader import load_data, split_labeled_unlabeled, get_label_distribution
from src.preprocessing import preprocess_dataframe, prepare_features_labels
from src.baselines import train_baselines
from src.utils import set_seed, create_splits, save_metrics

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Train baseline models for review classification')
    parser.add_argument('--data', type=str, required=True, help='Path to data file (.xlsx or .csv)')
    parser.add_argument('--output_dir', type=str, default='outputs/baselines', help='Output directory')
    parser.add_argument('--test_size', type=float, default=0.1, help='Test set fraction')
    parser.add_argument('--val_size', type=float, default=0.1, help='Validation set fraction')
    parser.add_argument('--random_seed', type=int, default=42, help='Random seed')
    parser.add_argument('--group_split', action='store_true', help='Use app_id for group-based splitting')
    parser.add_argument('--enable_language_filter', action='store_true', help='Filter non-English reviews')
    
    args = parser.parse_args()
    
    # Set seed
    set_seed(args.random_seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    logger.info("="*60)
    logger.info("BASELINE MODEL TRAINING")
    logger.info("="*60)
    
    # Load data
    logger.info("\n1. Loading data...")
    df = load_data(args.data)
    
    # Get label distribution
    stats = get_label_distribution(df)
    logger.info(f"Dataset statistics: {stats}")
    
    # Preprocess
    logger.info("\n2. Preprocessing...")
    df = preprocess_dataframe(df, enable_language_filter=args.enable_language_filter)
    
    # Split labeled/unlabeled
    labeled_df, unlabeled_df = split_labeled_unlabeled(df)
    
    if len(labeled_df) == 0:
        logger.error("No labeled data found! Cannot train models.")
        sys.exit(1)
    
    if len(labeled_df) < 20:
        logger.error(f"Insufficient labeled data: {len(labeled_df)} rows. Need at least 20.")
        sys.exit(1)
    
    # Create splits
    logger.info("\n3. Creating train/val/test splits...")
    group_col = 'app_id' if args.group_split else None
    train_df, val_df, test_df = create_splits(
        labeled_df,
        test_size=args.test_size,
        val_size=args.val_size,
        random_seed=args.random_seed,
        group_column=group_col
    )
    
    # Prepare features and labels
    X_train, y_train = prepare_features_labels(train_df)
    X_val, y_val = prepare_features_labels(val_df)
    X_test, y_test = prepare_features_labels(test_df)
    
    # Train baseline models
    logger.info("\n4. Training baseline models...")
    results = train_baselines(X_train, y_train, X_val, y_val, random_state=args.random_seed)
    
    # Evaluate on test set and save models
    logger.info("\n5. Evaluating on test set...")
    
    all_metrics = {
        'dataset_stats': stats,
        'split_sizes': {
            'train': int(len(train_df)),
            'val': int(len(val_df)),
            'test': int(len(test_df))
        },
        'models': {}
    }
    
    for model_name, (model, val_metrics) in results.items():
        logger.info(f"\nEvaluating {model_name.upper()}...")
        
        # Test set predictions
        y_pred_test = model.predict(X_test)
        y_proba_test = model.predict_proba(X_test)[:, 1]
        
        from src.utils import compute_metrics, print_metrics_summary
        test_metrics = compute_metrics(y_test, y_pred_test, y_proba_test)
        
        print_metrics_summary(test_metrics, f"{model_name.upper()} - Test Set")
        
        # Save model
        model_path = os.path.join(args.output_dir, f'tfidf_{model_name}.pkl')
        model.save(model_path)
        
        # Store metrics
        all_metrics['models'][model_name] = {
            'validation': val_metrics,
            'test': test_metrics
        }
    
    # Save all metrics
    metrics_path = os.path.join(args.output_dir, 'metrics.json')
    save_metrics(all_metrics, metrics_path)
    
    logger.info("\n" + "="*60)
    logger.info("BASELINE TRAINING COMPLETE")
    logger.info("="*60)
    logger.info(f"Models saved to: {args.output_dir}")
    logger.info(f"Metrics saved to: {metrics_path}")


if __name__ == '__main__':
    main()
