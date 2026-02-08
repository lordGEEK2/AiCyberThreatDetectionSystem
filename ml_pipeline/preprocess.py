"""
Data Preprocessing Module
=========================
Handles data loading, cleaning, scaling, and splitting for ML pipeline.

Why Preprocessing is Critical:
------------------------------
1. Feature scaling ensures all features contribute equally to learning
2. Train/test splitting prevents overfitting and evaluates generalization
3. Label encoding converts categorical labels to numerical format
4. Missing value handling ensures robust model training

This module bridges raw extracted features and the training pipeline.
"""

import logging
import json
from pathlib import Path
from typing import Union, Tuple, Optional, List, Dict, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
import joblib

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Comprehensive data preprocessing for malware classification.
    
    Handles:
    - Loading data from CSV or directories
    - Feature scaling (StandardScaler by default)
    - Train/test/validation splits
    - Label encoding
    - Missing value imputation
    
    Example:
        >>> preprocessor = DataPreprocessor()
        >>> X_train, X_test, y_train, y_test = preprocessor.prepare_data("features.csv")
        >>> preprocessor.save("models/preprocessor.joblib")
    """
    
    def __init__(
        self,
        scaler_type: str = "standard",
        test_size: float = 0.2,
        validation_size: float = 0.0,
        random_state: int = 42
    ):
        """
        Initialize preprocessor with configuration.
        
        Args:
            scaler_type: "standard" (zero mean, unit variance) or "minmax" (0-1 range)
            test_size: Proportion of data for testing
            validation_size: Proportion of training data for validation (0 = no validation set)
            random_state: Random seed for reproducibility
        """
        self.scaler_type = scaler_type
        self.test_size = test_size
        self.validation_size = validation_size
        self.random_state = random_state
        
        # Initialize scaler
        if scaler_type == "standard":
            self.scaler = StandardScaler()
        elif scaler_type == "minmax":
            self.scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unknown scaler type: {scaler_type}")
        
        self.label_encoder = LabelEncoder()
        self.feature_columns = None
        self.is_fitted = False
        
        logger.info(f"Preprocessor initialized - scaler: {scaler_type}, test_size: {test_size}")
    
    def load_data(
        self,
        data_source: Union[str, Path, pd.DataFrame],
        label_column: str = "label",
        exclude_columns: Optional[List[str]] = None
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Load data from various sources.
        
        Args:
            data_source: CSV path, directory, or DataFrame
            label_column: Name of the label column
            exclude_columns: Columns to exclude (e.g., metadata)
            
        Returns:
            Tuple of (features DataFrame, labels Series)
        """
        if exclude_columns is None:
            exclude_columns = ["_filename", "_filepath"]
        
        # Load data based on source type
        if isinstance(data_source, pd.DataFrame):
            df = data_source
        elif Path(data_source).suffix == ".csv":
            df = pd.read_csv(data_source)
            logger.info(f"Loaded {len(df)} samples from CSV")
        else:
            raise ValueError(f"Unsupported data source: {data_source}")
        
        # Separate labels
        if label_column not in df.columns:
            raise ValueError(f"Label column '{label_column}' not found")
        
        labels = df[label_column]
        
        # Remove label and excluded columns from features
        feature_columns = [c for c in df.columns 
                          if c != label_column and c not in exclude_columns]
        features = df[feature_columns]
        
        self.feature_columns = feature_columns
        
        logger.info(f"Data loaded - {len(features)} samples, {len(feature_columns)} features")
        return features, labels
    
    def handle_missing_values(
        self,
        df: pd.DataFrame,
        strategy: str = "zero"
    ) -> pd.DataFrame:
        """
        Handle missing values in feature data.
        
        Args:
            df: Feature DataFrame
            strategy: "zero", "mean", or "median"
            
        Returns:
            DataFrame with missing values handled
        """
        missing_count = df.isnull().sum().sum()
        
        if missing_count == 0:
            return df
        
        logger.warning(f"Found {missing_count} missing values")
        
        if strategy == "zero":
            return df.fillna(0)
        elif strategy == "mean":
            return df.fillna(df.mean())
        elif strategy == "median":
            return df.fillna(df.median())
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
    
    def fit_transform(
        self,
        X: Union[pd.DataFrame, np.ndarray]
    ) -> np.ndarray:
        """
        Fit scaler on data and transform.
        
        Use this on training data only.
        
        Args:
            X: Feature data
            
        Returns:
            Scaled feature array
        """
        X_processed = self.handle_missing_values(X) if isinstance(X, pd.DataFrame) else X
        X_scaled = self.scaler.fit_transform(X_processed)
        self.is_fitted = True
        logger.info("Scaler fitted on training data")
        return X_scaled
    
    def transform(
        self,
        X: Union[pd.DataFrame, np.ndarray]
    ) -> np.ndarray:
        """
        Transform data using fitted scaler.
        
        Use this on test/validation/new data.
        
        Args:
            X: Feature data
            
        Returns:
            Scaled feature array
        """
        if not self.is_fitted:
            raise RuntimeError("Scaler not fitted. Call fit_transform first.")
        
        X_processed = self.handle_missing_values(X) if isinstance(X, pd.DataFrame) else X
        return self.scaler.transform(X_processed)
    
    def prepare_data(
        self,
        data_source: Union[str, Path, pd.DataFrame],
        label_column: str = "label"
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Complete data preparation pipeline.
        
        Loads, scales, and splits data into train/test sets.
        
        Args:
            data_source: CSV path or DataFrame
            label_column: Name of label column
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        # Load data
        X, y = self.load_data(data_source, label_column)
        
        # Handle missing values
        X = self.handle_missing_values(X)
        
        # Convert to numpy
        X = X.values if isinstance(X, pd.DataFrame) else X
        y = y.values if isinstance(y, pd.Series) else y
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y
        )
        
        logger.info(f"Split: {len(X_train)} train, {len(X_test)} test")
        
        # Scale features
        X_train = self.fit_transform(X_train)
        X_test = self.transform(X_test)
        
        return X_train, X_test, y_train, y_test
    
    def prepare_data_with_validation(
        self,
        data_source: Union[str, Path, pd.DataFrame],
        label_column: str = "label"
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare data with train/validation/test split.
        
        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        # Load data
        X, y = self.load_data(data_source, label_column)
        X = self.handle_missing_values(X)
        
        X = X.values if isinstance(X, pd.DataFrame) else X
        y = y.values if isinstance(y, pd.Series) else y
        
        # First split: train+val vs test
        X_trainval, X_test, y_trainval, y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y
        )
        
        # Second split: train vs val
        if self.validation_size > 0:
            val_ratio = self.validation_size / (1 - self.test_size)
            X_train, X_val, y_train, y_val = train_test_split(
                X_trainval, y_trainval,
                test_size=val_ratio,
                random_state=self.random_state,
                stratify=y_trainval
            )
        else:
            X_train, y_train = X_trainval, y_trainval
            X_val, y_val = np.array([]), np.array([])
        
        logger.info(f"Split: {len(X_train)} train, {len(X_val)} val, {len(X_test)} test")
        
        # Scale features
        X_train = self.fit_transform(X_train)
        X_val = self.transform(X_val) if len(X_val) > 0 else X_val
        X_test = self.transform(X_test)
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def save(self, path: Union[str, Path]) -> None:
        """
        Save preprocessor state to disk.
        
        Args:
            path: Path to save file
        """
        state = {
            "scaler": self.scaler,
            "label_encoder": self.label_encoder,
            "feature_columns": self.feature_columns,
            "scaler_type": self.scaler_type,
            "test_size": self.test_size,
            "validation_size": self.validation_size,
            "random_state": self.random_state,
            "is_fitted": self.is_fitted
        }
        
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(state, path)
        logger.info(f"Preprocessor saved to: {path}")
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> "DataPreprocessor":
        """
        Load preprocessor from disk.
        
        Args:
            path: Path to saved preprocessor
            
        Returns:
            Loaded DataPreprocessor instance
        """
        state = joblib.load(path)
        
        preprocessor = cls(
            scaler_type=state["scaler_type"],
            test_size=state["test_size"],
            validation_size=state["validation_size"],
            random_state=state["random_state"]
        )
        preprocessor.scaler = state["scaler"]
        preprocessor.label_encoder = state["label_encoder"]
        preprocessor.feature_columns = state["feature_columns"]
        preprocessor.is_fitted = state["is_fitted"]
        
        logger.info(f"Preprocessor loaded from: {path}")
        return preprocessor


def create_sample_dataset(
    output_path: Union[str, Path],
    n_samples: int = 100
) -> None:
    """
    Create a synthetic sample dataset for testing.
    
    This generates random feature values - only for pipeline testing,
    not for actual malware detection.
    
    Args:
        output_path: Path to save CSV
        n_samples: Number of samples to generate
    """
    from feature_extraction.extractor import FEATURE_COLUMNS
    
    np.random.seed(42)
    
    data = {}
    for col in FEATURE_COLUMNS:
        if "ratio" in col or "entropy" in col:
            data[col] = np.random.uniform(0, 1, n_samples)
        elif "count" in col or "size" in col or "num" in col:
            data[col] = np.random.randint(0, 1000, n_samples)
        else:
            data[col] = np.random.uniform(0, 100, n_samples)
    
    # Labels: roughly 50-50 split
    data["label"] = np.random.choice([0, 1], n_samples)
    
    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)
    logger.info(f"Sample dataset created: {output_path} ({n_samples} samples)")
