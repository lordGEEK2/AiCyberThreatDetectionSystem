"""
ML Pipeline Tests
=================
Unit tests for preprocessing, training, evaluation, and prediction.
"""

import pytest
import tempfile
import os
import numpy as np
import pandas as pd
from pathlib import Path

# Add project root to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestPreprocessor:
    """Tests for data preprocessing module."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample dataset for testing."""
        np.random.seed(42)
        n = 100
        
        data = {
            "feature_1": np.random.randn(n),
            "feature_2": np.random.randn(n),
            "feature_3": np.random.randn(n),
            "label": np.random.choice([0, 1], n)
        }
        
        return pd.DataFrame(data)
    
    def test_preprocessor_init(self):
        """Preprocessor should initialize with correct defaults."""
        from ml_pipeline.preprocess import DataPreprocessor
        
        preprocessor = DataPreprocessor()
        
        assert preprocessor.scaler_type == "standard"
        assert preprocessor.test_size == 0.2
        assert not preprocessor.is_fitted
    
    def test_load_data(self, sample_data, tmp_path):
        """Data loading should separate features and labels."""
        from ml_pipeline.preprocess import DataPreprocessor
        
        csv_path = tmp_path / "test.csv"
        sample_data.to_csv(csv_path, index=False)
        
        preprocessor = DataPreprocessor()
        X, y = preprocessor.load_data(csv_path)
        
        assert len(X) == len(sample_data)
        assert len(y) == len(sample_data)
        assert "label" not in X.columns
    
    def test_handle_missing_values(self, sample_data):
        """Missing value handling should fill NaN values."""
        from ml_pipeline.preprocess import DataPreprocessor
        
        # Add some NaN values
        sample_data.loc[0, "feature_1"] = np.nan
        sample_data.loc[5, "feature_2"] = np.nan
        
        preprocessor = DataPreprocessor()
        result = preprocessor.handle_missing_values(sample_data[["feature_1", "feature_2", "feature_3"]])
        
        assert not result.isnull().any().any()
    
    def test_fit_transform(self):
        """Fit transform should scale data correctly."""
        from ml_pipeline.preprocess import DataPreprocessor
        
        X = np.array([[1, 2], [3, 4], [5, 6]])
        
        preprocessor = DataPreprocessor()
        X_scaled = preprocessor.fit_transform(X)
        
        assert preprocessor.is_fitted
        assert X_scaled.shape == X.shape
        # Standard scaling should give ~ zero mean
        assert abs(X_scaled.mean()) < 0.1
    
    def test_prepare_data(self, sample_data, tmp_path):
        """Prepare data should return train/test splits."""
        from ml_pipeline.preprocess import DataPreprocessor
        
        csv_path = tmp_path / "test.csv"
        sample_data.to_csv(csv_path, index=False)
        
        preprocessor = DataPreprocessor(test_size=0.2)
        X_train, X_test, y_train, y_test = preprocessor.prepare_data(csv_path)
        
        assert len(X_train) == 80
        assert len(X_test) == 20
        assert len(y_train) == 80
        assert len(y_test) == 20
    
    def test_save_load(self, tmp_path):
        """Preprocessor should save and load correctly."""
        from ml_pipeline.preprocess import DataPreprocessor
        
        preprocessor = DataPreprocessor(scaler_type="minmax")
        
        # Fit with dummy data
        X = np.random.randn(50, 5)
        preprocessor.fit_transform(X)
        
        save_path = tmp_path / "preprocessor.joblib"
        preprocessor.save(save_path)
        
        loaded = DataPreprocessor.load(save_path)
        
        assert loaded.scaler_type == "minmax"
        assert loaded.is_fitted


class TestTrainer:
    """Tests for model training module."""
    
    @pytest.fixture
    def training_data(self):
        """Create training data."""
        np.random.seed(42)
        X = np.random.randn(100, 10)
        y = np.random.choice([0, 1], 100)
        return X, y
    
    def test_trainer_init(self):
        """Trainer should initialize with specified models."""
        from ml_pipeline.train import ModelTrainer
        
        trainer = ModelTrainer(models=["random_forest", "logistic_regression"])
        
        assert len(trainer.model_names) == 2
        assert "random_forest" in trainer.model_names
    
    def test_trainer_invalid_model(self):
        """Trainer should raise error for invalid model."""
        from ml_pipeline.train import ModelTrainer
        
        with pytest.raises(ValueError):
            ModelTrainer(models=["invalid_model"])
    
    def test_train(self, training_data):
        """Training should produce trained models."""
        from ml_pipeline.train import ModelTrainer
        
        X, y = training_data
        trainer = ModelTrainer(models=["logistic_regression"])
        
        results = trainer.train(X, y, perform_cv=False)
        
        assert "logistic_regression" in trainer.trained_models
        assert trainer.trained_models["logistic_regression"] is not None
    
    def test_train_with_cv(self, training_data):
        """Training with CV should produce scores."""
        from ml_pipeline.train import ModelTrainer
        
        X, y = training_data
        trainer = ModelTrainer(models=["decision_tree"], cv_folds=3)
        
        results = trainer.train(X, y, perform_cv=True)
        
        assert "decision_tree" in trainer.cv_scores
        assert "mean" in trainer.cv_scores["decision_tree"]
    
    def test_get_best_model(self, training_data):
        """Get best model should return model with highest CV score."""
        from ml_pipeline.train import ModelTrainer
        
        X, y = training_data
        trainer = ModelTrainer(models=["logistic_regression", "decision_tree"])
        trainer.train(X, y)
        
        name, model = trainer.get_best_model()
        
        assert name in ["logistic_regression", "decision_tree"]
        assert model is not None
    
    def test_save_model(self, training_data, tmp_path):
        """Model saving should create file."""
        from ml_pipeline.train import ModelTrainer
        
        X, y = training_data
        trainer = ModelTrainer(models=["logistic_regression"])
        trainer.train(X, y, perform_cv=False)
        
        path = trainer.save_model("logistic_regression", tmp_path)
        
        assert Path(path).exists()


class TestEvaluator:
    """Tests for model evaluation module."""
    
    def test_evaluate(self):
        """Evaluation should compute metrics."""
        from ml_pipeline.evaluate import ModelEvaluator
        from sklearn.linear_model import LogisticRegression
        
        # Create simple model
        X = np.random.randn(100, 5)
        y = np.random.choice([0, 1], 100)
        
        model = LogisticRegression()
        model.fit(X, y)
        
        evaluator = ModelEvaluator()
        metrics = evaluator.evaluate(model, X, y, "test_model")
        
        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1_score" in metrics
        assert "confusion_matrix" in metrics
    
    def test_quick_evaluate(self):
        """Quick evaluate should return basic metrics."""
        from ml_pipeline.evaluate import quick_evaluate
        from sklearn.tree import DecisionTreeClassifier
        
        X = np.random.randn(50, 3)
        y = np.random.choice([0, 1], 50)
        
        model = DecisionTreeClassifier()
        model.fit(X, y)
        
        metrics = quick_evaluate(model, X, y)
        
        assert all(k in metrics for k in ["accuracy", "precision", "recall", "f1_score"])
    
    def test_compare_models(self):
        """Compare models should return DataFrame."""
        from ml_pipeline.evaluate import ModelEvaluator
        from sklearn.linear_model import LogisticRegression
        from sklearn.tree import DecisionTreeClassifier
        
        X = np.random.randn(100, 5)
        y = np.random.choice([0, 1], 100)
        
        models = {
            "lr": LogisticRegression().fit(X, y),
            "dt": DecisionTreeClassifier().fit(X, y)
        }
        
        evaluator = ModelEvaluator()
        comparison = evaluator.compare_models(models, X, y)
        
        assert isinstance(comparison, pd.DataFrame)
        assert len(comparison) == 2


class TestPredictor:
    """Tests for prediction module."""
    
    @pytest.fixture
    def trained_model(self, tmp_path):
        """Create and save a trained model."""
        from sklearn.ensemble import RandomForestClassifier
        import joblib
        
        X = np.random.randn(100, 53)  # 53 features to match extractor
        y = np.random.choice([0, 1], 100)
        
        model = RandomForestClassifier(n_estimators=10)
        model.fit(X, y)
        
        model_path = tmp_path / "test_model.joblib"
        joblib.dump(model, model_path)
        
        return model_path
    
    def test_predictor_init(self):
        """Predictor should initialize with threshold."""
        from ml_pipeline.predict import MalwarePredictor
        
        predictor = MalwarePredictor(malware_threshold=0.7)
        
        assert predictor.malware_threshold == 0.7
        assert predictor.model is None
    
    def test_load_model(self, trained_model):
        """Predictor should load model from disk."""
        from ml_pipeline.predict import MalwarePredictor
        
        predictor = MalwarePredictor()
        predictor.load_model(trained_model)
        
        assert predictor.model is not None
    
    def test_set_threshold(self):
        """Setting threshold should update value."""
        from ml_pipeline.predict import MalwarePredictor
        
        predictor = MalwarePredictor()
        predictor.set_threshold(0.8)
        
        assert predictor.malware_threshold == 0.8
    
    def test_set_threshold_invalid(self):
        """Setting invalid threshold should raise error."""
        from ml_pipeline.predict import MalwarePredictor
        
        predictor = MalwarePredictor()
        
        with pytest.raises(ValueError):
            predictor.set_threshold(1.5)
        
        with pytest.raises(ValueError):
            predictor.set_threshold(-0.1)


class TestDatabase:
    """Tests for database module."""
    
    @pytest.fixture
    def db_path(self, tmp_path):
        """Create temporary database path."""
        return tmp_path / "test.db"
    
    def test_init_database(self, db_path):
        """Database initialization should create tables."""
        from backend.database import init_database
        
        init_database(db_path)
        
        assert db_path.exists()
    
    def test_save_prediction(self, db_path):
        """Saving prediction should insert record."""
        from backend.database import PredictionRepository
        
        repo = PredictionRepository(db_path)
        
        pred_id = repo.save_prediction(
            file_hash="abc123",
            filename="test.exe",
            prediction="BENIGN",
            confidence=0.85,
            is_malware=False
        )
        
        assert pred_id is not None
        assert pred_id > 0
    
    def test_get_prediction_by_hash(self, db_path):
        """Getting prediction by hash should find record."""
        from backend.database import PredictionRepository
        
        repo = PredictionRepository(db_path)
        
        repo.save_prediction(
            file_hash="def456",
            filename="malware.exe",
            prediction="MALWARE",
            confidence=0.95,
            is_malware=True
        )
        
        result = repo.get_prediction_by_hash("def456")
        
        assert result is not None
        assert result["prediction"] == "MALWARE"
    
    def test_get_statistics(self, db_path):
        """Statistics should return counts."""
        from backend.database import PredictionRepository
        
        repo = PredictionRepository(db_path)
        
        # Add some predictions
        repo.save_prediction("h1", "f1.exe", "BENIGN", 0.8, False)
        repo.save_prediction("h2", "f2.exe", "MALWARE", 0.9, True)
        
        stats = repo.get_statistics()
        
        assert stats["total_scans"] == 2
        assert stats["total_malware"] == 1
        assert stats["total_benign"] == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
