#!/usr/bin/env python3
"""Train BERT model for review classification."""

import os
import sys
import argparse
import logging
import json

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data_loader import load_data, split_labeled_unlabeled, get_label_distribution
from src.preprocessing import preprocess_dataframe, prepare_features_labels
from src.bert_model import BERTClassifier, BERTConfig
from src.utils import (
    set_seed, create_splits, compute_metrics, tune_threshold_for_recall,
    save_metrics, print_metrics_summary
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Train BERT model for review classification')
    parser.add_argument('--data', type=str, required=True, help='Path to data file (.xlsx or .csv)')
    parser.add_argument('--output_dir', type=str, default='outputs/model_bert', help='Output directory')
    parser.add_argument('--epochs', type=int, default=4, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=2e-5, help='Learning rate')
    parser.add_argument('--max_length', type=int, default=128, help='Max token length')
    parser.add_argument('--test_size', type=float, default=0.1, help='Test set fraction')
    parser.add_argument('--val_size', type=float, default=0.1, help='Validation set fraction')
    parser.add_argument('--random_seed', type=int, default=42, help='Random seed')
    parser.add_argument('--use_class_weights', action='store_true', default=True, help='Use class weights')
    parser.add_argument('--no_class_weights', dest='use_class_weights', action='store_false')
    parser.add_argument('--group_split', action='store_true', help='Use app_id for group-based splitting')
    parser.add_argument('--enable_language_filter', action='store_true', help='Filter non-English reviews')
    parser.add_argument('--target_recall', type=float, default=0.85, help='Target recall for threshold tuning')
    
    args = parser.parse_args()
    
    # Set seed
    set_seed(args.random_seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Setup logging to file
    log_file = os.path.join(args.output_dir, 'training_log.txt')
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logging.getLogger().addHandler(file_handler)
    
    logger.info("="*60)
    logger.info("BERT MODEL TRAINING")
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
        logger.error("No labeled data found! Cannot train model.")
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
    
    # Create BERT config
    logger.info("\n4. Initializing BERT model...")
    config = BERTConfig(
        max_length=args.max_length,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_epochs=args.epochs,
        use_class_weights=args.use_class_weights
    )
    
    logger.info(f"Config: {config}")
    
    # Initialize and train model
    logger.info("\n5. Training BERT model...")
    classifier = BERTClassifier(config)
    history = classifier.train(X_train, y_train, X_val, y_val)
    
    # Evaluate on test set
    logger.info("\n6. Evaluating on test set...")
    y_pred_test = classifier.predict(X_test)
    y_proba_test = classifier.predict_proba(X_test)[:, 1]
    
    test_metrics = compute_metrics(y_test, y_pred_test, y_proba_test)
    print_metrics_summary(test_metrics, "BERT - Test Set (threshold=0.5)")
    
    # Tune threshold for high recall
    logger.info(f"\n7. Tuning threshold for target recall={args.target_recall}...")
    tuned_threshold, threshold_metrics = tune_threshold_for_recall(
        y_val, 
        classifier.predict_proba(X_val)[:, 1],
        target_recall=args.target_recall
    )
    
    # Evaluate test set with tuned threshold
    y_pred_tuned = (y_proba_test >= tuned_threshold).astype(int)
    test_metrics_tuned = compute_metrics(y_test, y_pred_tuned, y_proba_test)
    print_metrics_summary(test_metrics_tuned, f"BERT - Test Set (threshold={tuned_threshold:.3f})")
    
    # Save model
    logger.info("\n8. Saving model...")
    classifier.save(args.output_dir)
    
    # Compile all metrics
    all_metrics = {
        'dataset_stats': stats,
        'split_sizes': {
            'train': int(len(train_df)),
            'val': int(len(val_df)),
            'test': int(len(test_df))
        },
        'training_config': {
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'learning_rate': args.learning_rate,
            'max_length': args.max_length,
            'use_class_weights': args.use_class_weights
        },
        'test_metrics_default_threshold': test_metrics,
        'threshold_tuning': threshold_metrics,
        'test_metrics_tuned_threshold': test_metrics_tuned,
        'training_history': {
            'train_loss': history['train_loss'],
            'val_loss': history['val_loss']
        }
    }
    
    # Save metrics
    metrics_path = os.path.join(args.output_dir, 'metrics.json')
    save_metrics(all_metrics, metrics_path)
    
    # Save threshold separately for easy access during prediction
    threshold_path = os.path.join(args.output_dir, 'threshold.json')
    with open(threshold_path, 'w') as f:
        json.dump({'threshold': float(tuned_threshold), 'target_recall': float(args.target_recall)}, f, indent=2)

    
    logger.info("\n" + "="*60)
    logger.info("BERT TRAINING COMPLETE")
    logger.info("="*60)
    logger.info(f"Model saved to: {args.output_dir}")
    logger.info(f"Metrics saved to: {metrics_path}")
    logger.info(f"Tuned threshold: {tuned_threshold:.4f}")
    logger.info(f"Training log: {log_file}")


def train_main(data_path: str = None, model_dir: str = None):
    """Callable entry point for use by retrain_with_active_learning.py."""
    import sys
    argv = []
    if data_path:  argv += ['--data', data_path]
    if model_dir:  argv += ['--output_dir', model_dir]
    sys.argv = [sys.argv[0]] + argv  # patch argv for argparse
    main()

if __name__ == '__main__':
    main()
