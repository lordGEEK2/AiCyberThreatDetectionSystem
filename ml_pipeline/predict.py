"""
Prediction Engine Module
========================
Handles model loading and predictions for new executable files.

This is the core component used by the API for real-time malware detection.
It loads pre-trained models and preprocessors, then applies them to
new file submissions.

The prediction confidence is key - it tells users how sure the model is.
High confidence malware predictions should trigger alerts.
"""

import logging
import json
from pathlib import Path
from typing import Union, Dict, Optional, Any, Tuple, List
from datetime import datetime
import numpy as np
import joblib

logger = logging.getLogger(__name__)


class MalwarePredictor:
    """
    Production-ready prediction engine for malware classification.
    
    Loads trained model and preprocessor, handles feature extraction,
    and returns predictions with confidence scores.
    
    Example:
        >>> predictor = MalwarePredictor("models/trained_models/random_forest.joblib")
        >>> result = predictor.predict("suspicious.exe")
        >>> print(result["prediction"], result["confidence"])
        MALWARE 0.95
    """
    
    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        preprocessor_path: Optional[Union[str, Path]] = None,
        malware_threshold: float = 0.5
    ):
        """
        Initialize predictor with model and preprocessor.
        
        Args:
            model_path: Path to trained model file (.joblib)
            preprocessor_path: Path to preprocessor file (.joblib)
            malware_threshold: Confidence threshold for malware classification
        """
        self.model = None
        self.preprocessor = None
        self.malware_threshold = malware_threshold
        self.model_name = "unknown"
        
        if model_path:
            self.load_model(model_path)
        
        if preprocessor_path:
            self.load_preprocessor(preprocessor_path)
        
        logger.info(f"Predictor initialized - threshold: {malware_threshold}")
    
    def load_model(self, model_path: Union[str, Path]) -> None:
        """
        Load trained model from disk.
        
        Args:
            model_path: Path to .joblib model file
        """
        model_path = Path(model_path)
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        self.model = joblib.load(model_path)
        self.model_name = model_path.stem
        
        logger.info(f"Model loaded: {model_path}")
    
    def load_preprocessor(self, preprocessor_path: Union[str, Path]) -> None:
        """
        Load preprocessor from disk.
        
        Args:
            preprocessor_path: Path to .joblib preprocessor file
        """
        preprocessor_path = Path(preprocessor_path)
        
        if not preprocessor_path.exists():
            raise FileNotFoundError(f"Preprocessor not found: {preprocessor_path}")
        
        self.preprocessor = joblib.load(preprocessor_path)
        logger.info(f"Preprocessor loaded: {preprocessor_path}")
    
    def predict(
        self,
        file_path: Union[str, Path],
        return_features: bool = False
    ) -> Dict[str, Any]:
        """
        Predict if a file is malware or benign.
        
        Args:
            file_path: Path to executable file
            return_features: Whether to include extracted features in result
            
        Returns:
            Dictionary containing:
            - prediction: "MALWARE" or "BENIGN"
            - confidence: Probability score (0.0 to 1.0)
            - label: Numeric label (1 = malware, 0 = benign)
            - is_malware: Boolean
            - features: (if requested) extracted features
        """
        if self.model is None:
            raise RuntimeError("No model loaded. Call load_model first.")
        
        file_path = Path(file_path)
        logger.info(f"Predicting: {file_path.name}")
        
        # Import here to avoid circular imports
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from feature_extraction.extractor import extract_features, get_feature_vector, FEATURE_COLUMNS
        from utils.hash_utils import compute_sha256
        
        # Extract features
        try:
            features = extract_features(file_path)
        except Exception as e:
            logger.error(f"Feature extraction failed: {e}")
            raise ValueError(f"Could not extract features: {e}")
        
        # Create feature vector
        feature_vector = np.array([get_feature_vector(features)])
        
        # Apply preprocessing if available
        if self.preprocessor is not None:
            if hasattr(self.preprocessor, "scaler"):
                feature_vector = self.preprocessor.scaler.transform(feature_vector)
            elif hasattr(self.preprocessor, "transform"):
                feature_vector = self.preprocessor.transform(feature_vector)
        
        # Get prediction
        y_pred = self.model.predict(feature_vector)[0]
        
        # Get probability if available
        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(feature_vector)[0]
            confidence = float(probabilities[1])  # Probability of malware
        elif hasattr(self.model, "decision_function"):
            # SVM decision function - convert to pseudo-probability
            decision = self.model.decision_function(feature_vector)[0]
            confidence = 1 / (1 + np.exp(-decision))  # Sigmoid
        else:
            confidence = 1.0 if y_pred == 1 else 0.0
        
        # Apply threshold
        if confidence >= self.malware_threshold:
            prediction = "MALWARE"
            label = 1
        else:
            prediction = "BENIGN"
            label = 0
        
        result = {
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "label": label,
            "is_malware": label == 1,
            "file_hash": compute_sha256(file_path),
            "filename": file_path.name,
            "model_used": self.model_name,
            "threshold": self.malware_threshold,
            "timestamp": datetime.now().isoformat()
        }
        
        if return_features:
            result["features"] = features
        
        logger.info(f"Prediction: {prediction} (confidence: {confidence:.4f})")
        
        return result
    
    def predict_batch(
        self,
        file_paths: List[Union[str, Path]],
        continue_on_error: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Predict multiple files.
        
        Args:
            file_paths: List of file paths
            continue_on_error: If True, skip files that fail
            
        Returns:
            List of prediction results
        """
        results = []
        
        for file_path in file_paths:
            try:
                result = self.predict(file_path)
                results.append(result)
            except Exception as e:
                if continue_on_error:
                    logger.error(f"Failed: {file_path} - {e}")
                    results.append({
                        "prediction": "ERROR",
                        "confidence": 0.0,
                        "filename": Path(file_path).name,
                        "error": str(e)
                    })
                else:
                    raise
        
        return results
    
    def predict_from_features(
        self,
        features: Dict[str, float]
    ) -> Dict[str, Any]:
        """
        Predict from pre-extracted features.
        
        Useful when features are already extracted (e.g., from API).
        
        Args:
            features: Feature dictionary
            
        Returns:
            Prediction result
        """
        if self.model is None:
            raise RuntimeError("No model loaded")
        
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from feature_extraction.extractor import get_feature_vector
        
        feature_vector = np.array([get_feature_vector(features)])
        
        if self.preprocessor is not None:
            if hasattr(self.preprocessor, "scaler"):
                feature_vector = self.preprocessor.scaler.transform(feature_vector)
        
        y_pred = self.model.predict(feature_vector)[0]
        
        if hasattr(self.model, "predict_proba"):
            confidence = float(self.model.predict_proba(feature_vector)[0][1])
        else:
            confidence = 1.0 if y_pred == 1 else 0.0
        
        if confidence >= self.malware_threshold:
            prediction = "MALWARE"
            label = 1
        else:
            prediction = "BENIGN"
            label = 0
        
        return {
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "label": label,
            "is_malware": label == 1
        }
    
    def set_threshold(self, threshold: float) -> None:
        """
        Update malware classification threshold.
        
        Lower threshold = more aggressive (more false positives)
        Higher threshold = more conservative (more false negatives)
        
        Args:
            threshold: New threshold (0.0 to 1.0)
        """
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Threshold must be between 0.0 and 1.0")
        
        self.malware_threshold = threshold
        logger.info(f"Threshold updated to: {threshold}")


# Global predictor instance (lazy-loaded)
_default_predictor: Optional[MalwarePredictor] = None


def get_predictor(
    model_path: Optional[str] = None,
    force_reload: bool = False
) -> MalwarePredictor:
    """
    Get or create the default predictor instance.
    
    Uses singleton pattern for efficiency.
    
    Args:
        model_path: Path to model (uses default if None)
        force_reload: Force reloading the model
        
    Returns:
        MalwarePredictor instance
    """
    global _default_predictor
    
    if _default_predictor is None or force_reload:
        if model_path is None:
            # Try to find default model
            default_paths = [
                Path(__file__).parent.parent / "models" / "trained_models" / "random_forest.joblib",
                Path(__file__).parent.parent / "models" / "trained_models" / "best_model.joblib"
            ]
            
            model_path = None
            for path in default_paths:
                if path.exists():
                    model_path = str(path)
                    break
            
            if model_path is None:
                logger.warning("No default model found. Predictor not initialized.")
                return MalwarePredictor()
        
        _default_predictor = MalwarePredictor(model_path=model_path)
    
    return _default_predictor


def quick_predict(file_path: Union[str, Path]) -> Tuple[str, float]:
    """
    Quick prediction for a single file.
    
    Args:
        file_path: Path to executable
        
    Returns:
        Tuple of (prediction, confidence)
    """
    predictor = get_predictor()
    result = predictor.predict(file_path)
    return result["prediction"], result["confidence"]
