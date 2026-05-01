"""BERT-based model for review classification using HuggingFace Transformers."""

import os
import torch
import numpy as np
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
from tqdm.auto import tqdm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ReviewDataset(Dataset):
    """PyTorch dataset for review classification."""
    
    def __init__(self, texts: List[str], labels: Optional[np.ndarray], tokenizer, max_length: int = 128):
        """
        Initialize dataset.
        
        Args:
            texts: List of review texts
            labels: Array of labels (can be None for inference)
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        item = {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten()
        }
        
        if self.labels is not None:
            item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return item


@dataclass
class BERTConfig:
    """Configuration for BERT model training."""
    model_name: str = 'distilbert-base-uncased'
    max_length: int = 128
    batch_size: int = 16
    learning_rate: float = 2e-5
    num_epochs: int = 4
    warmup_steps: int = 0
    use_class_weights: bool = True
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'


class BERTClassifier:
    """BERT-based classifier for review classification."""
    
    def __init__(self, config: BERTConfig):
        """
        Initialize BERT classifier.
        
        Args:
            config: BERTConfig object
        """
        self.config = config
        self.device = torch.device(config.device)
        
        logger.info(f"Using device: {self.device}")
        
        # Initialize tokenizer and model
        self.tokenizer = DistilBertTokenizer.from_pretrained(config.model_name)
        self.model = DistilBertForSequenceClassification.from_pretrained(
            config.model_name,
            num_labels=2
        )
        self.model.to(self.device)
        
        self.best_val_metric = 0.0
    
    def _create_dataloader(
        self,
        texts: List[str],
        labels: Optional[np.ndarray],
        shuffle: bool = False,
        use_sampler: bool = False
    ) -> DataLoader:
        """Create DataLoader for texts and labels."""
        dataset = ReviewDataset(texts, labels, self.tokenizer, self.config.max_length)
        
        sampler = None
        if use_sampler and labels is not None:
            # Weighted sampling for class imbalance
            class_counts = np.bincount(labels)
            class_weights = 1.0 / class_counts
            sample_weights = class_weights[labels]
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(sample_weights),
                replacement=True
            )
            shuffle = False  # Don't shuffle when using sampler
        
        dataloader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=shuffle,
            sampler=sampler
        )
        
        return dataloader
    
    def train(
        self,
        X_train: List[str],
        y_train: np.ndarray,
        X_val: List[str],
        y_val: np.ndarray
    ) -> Dict[str, Any]:
        """
        Train the BERT model.
        
        Args:
            X_train: Training texts
            y_train: Training labels
            X_val: Validation texts
            y_val: Validation labels
            
        Returns:
            Training history
        """
        logger.info("Preparing data loaders...")
        
        # Create data loaders
        train_loader = self._create_dataloader(
            X_train, y_train, shuffle=True, use_sampler=self.config.use_class_weights
        )
        val_loader = self._create_dataloader(X_val, y_val, shuffle=False)
        
        # Optimizer and scheduler
        optimizer = AdamW(self.model.parameters(), lr=self.config.learning_rate)
        
        total_steps = len(train_loader) * self.config.num_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self.config.warmup_steps,
            num_training_steps=total_steps
        )
        
        # Class weights for loss function
        if self.config.use_class_weights:
            class_counts = np.bincount(y_train)
            class_weights = torch.tensor(
                [1.0 / c for c in class_counts],
                dtype=torch.float
            ).to(self.device)
            logger.info(f"Using class weights: {class_weights.cpu().numpy()}")
        else:
            class_weights = None
        
        # Training history
        history = {
            'train_loss': [],
            'val_loss': [],
            'val_metrics': []
        }
        
        logger.info(f"Starting training for {self.config.num_epochs} epochs...")
        
        for epoch in range(self.config.num_epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            
            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.config.num_epochs}")
            
            for batch in progress_bar:
                optimizer.zero_grad()
                
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                
                # Apply class weights if provided
                if class_weights is not None:
                    # Re-weight loss (simple approach)
                    weight = class_weights[labels].mean()
                    loss = loss * weight
                
                loss.backward()
                optimizer.step()
                scheduler.step()
                
                train_loss += loss.item()
                progress_bar.set_postfix({'loss': loss.item()})
            
            avg_train_loss = train_loss / len(train_loader)
            history['train_loss'].append(avg_train_loss)
            
            # Validation phase
            val_loss, val_metrics = self._evaluate(val_loader, class_weights)
            history['val_loss'].append(val_loss)
            history['val_metrics'].append(val_metrics)
            
            logger.info(
                f"Epoch {epoch+1}: "
                f"Train Loss={avg_train_loss:.4f}, "
                f"Val Loss={val_loss:.4f}, "
                f"Val F1={val_metrics['f1_1']:.4f}, "
                f"Val PR-AUC={val_metrics.get('pr_auc', 0):.4f}"
            )
            
            # Save best model based on PR-AUC or F1
            val_metric = val_metrics.get('pr_auc', val_metrics['f1_1'])
            if val_metric > self.best_val_metric:
                self.best_val_metric = val_metric
                logger.info(f"New best model! Metric: {val_metric:.4f}")
        
        return history
    
    def _evaluate(self, dataloader: DataLoader, class_weights: Optional[torch.Tensor] = None) -> tuple:
        """Evaluate model on dataloader."""
        from .utils import compute_metrics
        
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                if class_weights is not None:
                    weight = class_weights[labels].mean()
                    loss = loss * weight
                
                total_loss += loss.item()
                
                logits = outputs.logits
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(logits, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of positive class
        
        avg_loss = total_loss / len(dataloader)
        metrics = compute_metrics(
            np.array(all_labels),
            np.array(all_preds),
            np.array(all_probs)
        )
        
        return avg_loss, metrics
    
    def predict(self, texts: List[str], batch_size: Optional[int] = None) -> np.ndarray:
        """
        Predict class labels.
        
        Args:
            texts: List of texts to classify
            batch_size: Batch size (defaults to config batch_size)
            
        Returns:
            Array of predicted labels
        """
        probs = self.predict_proba(texts, batch_size)
        return (probs[:, 1] >= 0.5).astype(int)
    
    def predict_proba(self, texts: List[str], batch_size: Optional[int] = None) -> np.ndarray:
        """
        Predict class probabilities.
        
        Args:
            texts: List of texts to classify
            batch_size: Batch size (defaults to config batch_size)
            
        Returns:
            Array of shape (n_samples, 2) with class probabilities
        """
        if batch_size is None:
            batch_size = self.config.batch_size
        
        # Temporarily update batch size
        original_batch_size = self.config.batch_size
        self.config.batch_size = batch_size
        
        dataloader = self._create_dataloader(texts, labels=None, shuffle=False)
        
        self.model.eval()
        all_probs = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Predicting"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=1)
                
                all_probs.extend(probs.cpu().numpy())
        
        # Restore original batch size
        self.config.batch_size = original_batch_size
        
        return np.array(all_probs)
    
    def save(self, output_dir: str):
        """Save model and tokenizer to directory."""
        os.makedirs(output_dir, exist_ok=True)
        
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        
        # Save config
        import json
        config_dict = {
            'model_name': self.config.model_name,
            'max_length': self.config.max_length,
            'batch_size': self.config.batch_size,
            'learning_rate': self.config.learning_rate,
            'num_epochs': self.config.num_epochs,
            'use_class_weights': self.config.use_class_weights
        }
        
        with open(os.path.join(output_dir, 'training_config.json'), 'w') as f:
            json.dump(config_dict, f, indent=2)
        
        logger.info(f"Model saved to {output_dir}")
    
    @classmethod
    def load(cls, model_dir: str, device: Optional[str] = None) -> 'BERTClassifier':
        """Load model from directory."""
        import json
        
        # Load config
        config_path = os.path.join(model_dir, 'training_config.json')
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
        
        # Create config
        config = BERTConfig(**config_dict)
        if device is not None:
            config.device = device
        
        # Create classifier
        classifier = cls(config)
        
        # Load model
        classifier.model = DistilBertForSequenceClassification.from_pretrained(model_dir)
        classifier.model.to(classifier.device)
        
        logger.info(f"Model loaded from {model_dir}")
        
        return classifier
