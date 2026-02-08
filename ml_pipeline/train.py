"""
Model Training Module
=====================
Multi-model training pipeline for malware classification.

Why Multiple Models?
--------------------
Different algorithms have different strengths:
- Logistic Regression: Fast, interpretable, good baseline
- Decision Tree: Interpretable rules, but prone to overfitting
- Random Forest: Robust ensemble, handles high-dimensional data well
- SVM: Effective in high-dimensional spaces, good for binary classification

Random Forest typically performs best for malware detection because:
1. Handles many features without feature selection
2. Resistant to overfitting
3. Provides feature importance rankings
4. Works well with imbalanced datasets (when weighted)

This differs from signature-based antivirus which uses pattern matching.
ML-based detection can identify previously unseen malware variants.
"""

import logging
import json
from pathlib import Path
from typing import Union, Dict, List, Optional, Any, Tuple
from datetime import datetime
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, GridSearchCV
import joblib

logger = logging.getLogger(__name__)


# Model configurations with hyperparameters
MODEL_CONFIGS = {
    "logistic_regression": {
        "class": LogisticRegression,
        "params": {
            "max_iter": 1000,
            "random_state": 42,
            "class_weight": "balanced"
        },
        "description": "Linear model - fast, interpretable baseline"
    },
    "decision_tree": {
        "class": DecisionTreeClassifier,
        "params": {
            "max_depth": 10,
            "min_samples_split": 5,
            "random_state": 42,
            "class_weight": "balanced"
        },
        "description": "Tree-based - interpretable decision rules"
    },
    "random_forest": {
        "class": RandomForestClassifier,
        "params": {
            "n_estimators": 100,
            "max_depth": 15,
            "min_samples_split": 5,
            "random_state": 42,
            "class_weight": "balanced",
            "n_jobs": -1
        },
        "description": "Ensemble method - robust, best overall performance"
    },
    "svm": {
        "class": SVC,
        "params": {
            "kernel": "rbf",
            "probability": True,  # Enable probability estimates
            "random_state": 42,
            "class_weight": "balanced"
        },
        "description": "Support Vector Machine - effective in high dimensions"
    }
}


class ModelTrainer:
    """
    Multi-model training manager for malware classification.
    
    Trains multiple models, performs cross-validation, and selects
    the best performer based on F1 score.
    
    Example:
        >>> trainer = ModelTrainer(models=["random_forest", "svm"])
        >>> trainer.train(X_train, y_train)
        >>> best_model = trainer.get_best_model()
        >>> trainer.save_all_models("models/trained_models/")
    """
    
    def __init__(
        self,
        models: Optional[List[str]] = None,
        cv_folds: int = 5
    ):
        """
        Initialize trainer with model selection.
        
        Args:
            models: List of model names to train (None = all models)
            cv_folds: Number of cross-validation folds
        """
        if models is None:
            models = list(MODEL_CONFIGS.keys())
        
        # Validate model names
        for model in models:
            if model not in MODEL_CONFIGS:
                raise ValueError(f"Unknown model: {model}. Available: {list(MODEL_CONFIGS.keys())}")
        
        self.model_names = models
        self.cv_folds = cv_folds
        self.trained_models = {}
        self.cv_scores = {}
        self.training_metadata = {}
        
        logger.info(f"Trainer initialized with models: {models}")
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        perform_cv: bool = True
    ) -> Dict[str, Any]:
        """
        Train all configured models.
        
        Args:
            X_train: Training features (scaled)
            y_train: Training labels
            perform_cv: Whether to perform cross-validation
            
        Returns:
            Dictionary with training results for each model
        """
        logger.info(f"Training {len(self.model_names)} models on {len(X_train)} samples")
        
        results = {}
        
        for model_name in self.model_names:
            logger.info(f"Training: {model_name}")
            
            # Create model instance
            config = MODEL_CONFIGS[model_name]
            model = config["class"](**config["params"])
            
            # Train
            start_time = datetime.now()
            model.fit(X_train, y_train)
            training_time = (datetime.now() - start_time).total_seconds()
            
            # Store trained model
            self.trained_models[model_name] = model
            
            # Cross-validation
            cv_score = 0.0
            if perform_cv:
                cv_scores = cross_val_score(
                    model, X_train, y_train,
                    cv=self.cv_folds,
                    scoring="f1"
                )
                cv_score = cv_scores.mean()
                self.cv_scores[model_name] = {
                    "mean": cv_score,
                    "std": cv_scores.std(),
                    "scores": cv_scores.tolist()
                }
            
            # Store metadata
            self.training_metadata[model_name] = {
                "training_time": training_time,
                "n_samples": len(X_train),
                "n_features": X_train.shape[1],
                "cv_f1_mean": cv_score,
                "timestamp": datetime.now().isoformat()
            }
            
            results[model_name] = {
                "cv_f1_score": cv_score,
                "training_time": training_time
            }
            
            logger.info(f"  {model_name}: CV F1 = {cv_score:.4f}, Time = {training_time:.2f}s")
        
        return results
    
    def train_with_hyperparameter_tuning(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        model_name: str = "random_forest"
    ) -> Any:
        """
        Train a model with GridSearch hyperparameter tuning.
        
        Only used when time permits and you want to optimize performance.
        
        Args:
            X_train: Training features
            y_train: Training labels
            model_name: Model to tune
            
        Returns:
            Best trained model
        """
        logger.info(f"Hyperparameter tuning: {model_name}")
        
        # Define parameter grids
        param_grids = {
            "random_forest": {
                "n_estimators": [50, 100, 200],
                "max_depth": [10, 15, 20, None],
                "min_samples_split": [2, 5, 10]
            },
            "svm": {
                "C": [0.1, 1, 10],
                "kernel": ["rbf", "linear"],
                "gamma": ["scale", "auto"]
            },
            "decision_tree": {
                "max_depth": [5, 10, 15, 20],
                "min_samples_split": [2, 5, 10]
            },
            "logistic_regression": {
                "C": [0.1, 1, 10],
                "solver": ["lbfgs", "liblinear"]
            }
        }
        
        config = MODEL_CONFIGS[model_name]
        base_params = {k: v for k, v in config["params"].items() 
                       if k not in param_grids.get(model_name, {})}
        
        model = config["class"](**base_params)
        
        grid_search = GridSearchCV(
            model,
            param_grids.get(model_name, {}),
            cv=self.cv_folds,
            scoring="f1",
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        logger.info(f"Best params: {grid_search.best_params_}")
        logger.info(f"Best CV F1: {grid_search.best_score_:.4f}")
        
        self.trained_models[f"{model_name}_tuned"] = grid_search.best_estimator_
        self.cv_scores[f"{model_name}_tuned"] = {
            "mean": grid_search.best_score_,
            "best_params": grid_search.best_params_
        }
        
        return grid_search.best_estimator_
    
    def get_best_model(self) -> Tuple[str, Any]:
        """
        Get the model with highest cross-validation score.
        
        Returns:
            Tuple of (model_name, model_instance)
        """
        if not self.cv_scores:
            raise RuntimeError("No models trained yet")
        
        best_name = max(self.cv_scores, key=lambda x: self.cv_scores[x]["mean"])
        return best_name, self.trained_models[best_name]
    
    def get_model(self, name: str) -> Any:
        """
        Get a specific trained model.
        
        Args:
            name: Model name
            
        Returns:
            Trained model instance
        """
        if name not in self.trained_models:
            raise KeyError(f"Model not found: {name}")
        return self.trained_models[name]
    
    def get_feature_importance(
        self,
        model_name: str = "random_forest",
        feature_names: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Get feature importance rankings for tree-based models.
        
        Args:
            model_name: Model to get importance from
            feature_names: Optional list of feature names
            
        Returns:
            DataFrame with feature importance rankings
        """
        model = self.trained_models.get(model_name)
        
        if model is None:
            raise KeyError(f"Model not found: {model_name}")
        
        if not hasattr(model, "feature_importances_"):
            raise ValueError(f"{model_name} doesn't support feature importance")
        
        importance = model.feature_importances_
        
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(len(importance))]
        
        df = pd.DataFrame({
            "feature": feature_names,
            "importance": importance
        }).sort_values("importance", ascending=False)
        
        return df.reset_index(drop=True)
    
    def save_model(
        self,
        model_name: str,
        output_dir: Union[str, Path]
    ) -> str:
        """
        Save a single model to disk.
        
        Args:
            model_name: Name of model to save
            output_dir: Directory to save to
            
        Returns:
            Path to saved model
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        model = self.trained_models.get(model_name)
        if model is None:
            raise KeyError(f"Model not found: {model_name}")
        
        # Save model
        model_path = output_dir / f"{model_name}.joblib"
        joblib.dump(model, model_path)
        
        # Save metadata
        meta_path = output_dir / f"{model_name}_meta.json"
        with open(meta_path, "w") as f:
            json.dump(self.training_metadata.get(model_name, {}), f, indent=2)
        
        logger.info(f"Model saved: {model_path}")
        return str(model_path)
    
    def save_all_models(
        self,
        output_dir: Union[str, Path]
    ) -> Dict[str, str]:
        """
        Save all trained models to disk.
        
        Args:
            output_dir: Directory to save to
            
        Returns:
            Dictionary mapping model names to saved paths
        """
        paths = {}
        for name in self.trained_models:
            paths[name] = self.save_model(name, output_dir)
        
        # Save comparison summary
        summary_path = Path(output_dir) / "training_summary.json"
        summary = {
            "models": list(self.trained_models.keys()),
            "cv_scores": self.cv_scores,
            "metadata": self.training_metadata
        }
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"All {len(paths)} models saved to: {output_dir}")
        return paths


def load_model(model_path: Union[str, Path]) -> Any:
    """
    Load a trained model from disk.
    
    Args:
        model_path: Path to saved model
        
    Returns:
        Loaded model instance
    """
    model = joblib.load(model_path)
    logger.info(f"Model loaded: {model_path}")
    return model


def quick_train(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model_type: str = "random_forest"
) -> Any:
    """
    Quick training of a single model.
    
    Convenience function for simple training without full pipeline.
    
    Args:
        X_train: Training features
        y_train: Training labels
        model_type: Model to train
        
    Returns:
        Trained model
    """
    trainer = ModelTrainer(models=[model_type])
    trainer.train(X_train, y_train, perform_cv=False)
    return trainer.get_model(model_type)
