"""Baseline models using TF-IDF features."""

import os
import joblib
import numpy as np
from typing import Tuple, Dict, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import Pipeline
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaselineModel:
    """Base class for TF-IDF baseline models."""
    
    def __init__(self, model_type: str = 'logreg', max_features: int = 5000, random_state: int = 42):
        """
        Initialize baseline model.
        
        Args:
            model_type: 'logreg' for Logistic Regression or 'svm' for Linear SVM
            max_features: Maximum number of TF-IDF features
            random_state: Random seed
        """
        self.model_type = model_type
        self.max_features = max_features
        self.random_state = random_state
        self.pipeline = None
        
        self._build_pipeline()
    
    def _build_pipeline(self):
        """Build sklearn pipeline with TF-IDF and classifier."""
        # TF-IDF vectorizer
        vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=(1, 2),  # Unigrams and bigrams
            min_df=2,  # Ignore terms that appear in fewer than 2 documents
            max_df=0.95,  # Ignore terms that appear in more than 95% of documents
            sublinear_tf=True  # Use log-scaled TF
        )
        
        # Classifier
        if self.model_type == 'logreg':
            classifier = LogisticRegression(
                max_iter=1000,
                class_weight='balanced',
                random_state=self.random_state,
                solver='liblinear'
            )
        elif self.model_type == 'svm':
            classifier = SGDClassifier(
                loss='hinge',  # Linear SVM
                max_iter=1000,
                class_weight='balanced',
                random_state=self.random_state,
                n_jobs=-1
            )
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")
        
        self.pipeline = Pipeline([
            ('tfidf', vectorizer),
            ('classifier', classifier)
        ])
    
    def train(self, X_train: list, y_train: np.ndarray) -> 'BaselineModel':
        """
        Train the model.
        
        Args:
            X_train: List of training texts
            y_train: Training labels
            
        Returns:
            Self for chaining
        """
        logger.info(f"Training {self.model_type.upper()} model...")
        self.pipeline.fit(X_train, y_train)
        logger.info("Training complete.")
        return self
    
    def predict(self, X: list) -> np.ndarray:
        """
        Predict class labels.
        
        Args:
            X: List of texts
            
        Returns:
            Predicted labels
        """
        return self.pipeline.predict(X)
    
    def predict_proba(self, X: list) -> np.ndarray:
        """
        Predict class probabilities.
        
        Args:
            X: List of texts
            
        Returns:
            Probability array of shape (n_samples, 2)
        """
        if hasattr(self.pipeline.named_steps['classifier'], 'predict_proba'):
            return self.pipeline.predict_proba(X)
        else:
            # For SVM, use decision_function as proxy for probabilities
            decision = self.pipeline.decision_function(X)
            # Convert to probabilities using sigmoid
            proba_pos = 1 / (1 + np.exp(-decision))
            proba_neg = 1 - proba_pos
            return np.column_stack([proba_neg, proba_pos])
    
    def save(self, output_path: str):
        """Save model to disk."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        joblib.dump(self.pipeline, output_path)
        logger.info(f"Model saved to {output_path}")
    
    @classmethod
    def load(cls, model_path: str) -> 'BaselineModel':
        """Load model from disk."""
        model = cls()
        model.pipeline = joblib.load(model_path)
        logger.info(f"Model loaded from {model_path}")
        return model


def train_baselines(
    X_train: list,
    y_train: np.ndarray,
    X_val: list,
    y_val: np.ndarray,
    random_state: int = 42
) -> Dict[str, Tuple[BaselineModel, Dict[str, Any]]]:
    """
    Train multiple baseline models.
    
    Args:
        X_train: Training texts
        y_train: Training labels
        X_val: Validation texts
        y_val: Validation labels
        random_state: Random seed
        
    Returns:
        Dictionary mapping model name to (model, metrics) tuple
    """
    from .utils import compute_metrics
    
    results = {}
    
    for model_type in ['logreg', 'svm']:
        logger.info(f"\n{'='*60}")
        logger.info(f"Training {model_type.upper()} baseline")
        logger.info(f"{'='*60}")
        
        # Train model
        model = BaselineModel(model_type=model_type, random_state=random_state)
        model.train(X_train, y_train)
        
        # Evaluate on validation set
        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]  # Probability of positive class
        
        metrics = compute_metrics(y_val, y_pred, y_proba)
        
        # Store results
        results[model_type] = (model, metrics)
        
        # Print summary
        from .utils import print_metrics_summary
        print_metrics_summary(metrics, f"{model_type.upper()} Baseline")
    
    return results
