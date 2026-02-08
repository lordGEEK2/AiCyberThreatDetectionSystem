"""
Pydantic Schemas Module
=======================
Request/response validation schemas for the API.

Why Pydantic?
-------------
1. Automatic validation - catches invalid input early
2. Automatic documentation - generates OpenAPI schemas
3. Type hints - IDE support and static analysis
4. Serialization - easy JSON conversion

These schemas define the contract between frontend and backend.
"""

from pydantic import BaseModel, Field, validator
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum


class PredictionResult(str, Enum):
    """Prediction classification result."""
    MALWARE = "MALWARE"
    BENIGN = "BENIGN"


class ThreatLevel(str, Enum):
    """Threat severity level for alerts."""
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


# ===== Request Schemas =====

class PredictRequest(BaseModel):
    """
    Request schema for prediction from pre-extracted features.
    
    Used when features are already extracted client-side.
    """
    features: Dict[str, float] = Field(
        ...,
        description="Dictionary of feature name to value"
    )
    filename: Optional[str] = Field(
        None,
        description="Original filename for logging"
    )


class ThresholdUpdateRequest(BaseModel):
    """Request to update malware detection threshold."""
    threshold: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="New threshold value (0.0 to 1.0)"
    )


class AlertAcknowledgeRequest(BaseModel):
    """Request to acknowledge an alert."""
    alert_id: int = Field(..., description="Alert ID to acknowledge")


# ===== Response Schemas =====

class PredictionResponse(BaseModel):
    """
    Response schema for file prediction.
    
    Contains the classification result and metadata.
    """
    prediction: PredictionResult = Field(
        ...,
        description="Classification result"
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score (0.0 to 1.0)"
    )
    label: int = Field(
        ...,
        description="Numeric label (0=benign, 1=malware)"
    )
    is_malware: bool = Field(
        ...,
        description="Boolean malware flag"
    )
    file_hash: str = Field(
        ...,
        description="SHA-256 hash of analyzed file"
    )
    filename: str = Field(
        ...,
        description="Original filename"
    )
    model_used: str = Field(
        ...,
        description="Name of ML model used"
    )
    threshold: float = Field(
        ...,
        description="Current classification threshold"
    )
    timestamp: str = Field(
        ...,
        description="Analysis timestamp (ISO format)"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "prediction": "MALWARE",
                "confidence": 0.9523,
                "label": 1,
                "is_malware": True,
                "file_hash": "a1b2c3d4e5f6...",
                "filename": "suspicious.exe",
                "model_used": "random_forest",
                "threshold": 0.5,
                "timestamp": "2024-01-15T14:30:00"
            }
        }


class PredictionHistoryItem(BaseModel):
    """Single item in prediction history."""
    id: int
    file_hash: str
    filename: str
    prediction: str
    confidence: float
    is_malware: bool
    model_used: Optional[str]
    created_at: str


class PredictionHistoryResponse(BaseModel):
    """Response with list of predictions."""
    predictions: List[PredictionHistoryItem]
    total: int


class AlertItem(BaseModel):
    """Single alert item."""
    id: int
    prediction_id: int
    file_hash: str
    filename: str
    confidence: float
    threat_level: ThreatLevel
    acknowledged: bool
    created_at: str


class AlertsResponse(BaseModel):
    """Response with list of alerts."""
    alerts: List[AlertItem]
    total: int
    pending_count: int


class DailyStatItem(BaseModel):
    """Daily statistics item."""
    date: str
    total_scans: int
    malware_detected: int
    benign_detected: int


class StatisticsResponse(BaseModel):
    """Dashboard statistics response."""
    total_scans: int = Field(..., description="Total files analyzed")
    total_malware: int = Field(..., description="Total malware detected")
    total_benign: int = Field(..., description="Total benign files")
    pending_alerts: int = Field(..., description="Unacknowledged alerts")
    detection_rate: float = Field(..., description="Malware detection rate (%)")
    daily_stats: List[DailyStatItem] = Field(
        ...,
        description="Statistics for last 7 days"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "total_scans": 1523,
                "total_malware": 342,
                "total_benign": 1181,
                "pending_alerts": 5,
                "detection_rate": 22.46,
                "daily_stats": [
                    {"date": "2024-01-15", "total_scans": 45, "malware_detected": 12, "benign_detected": 33}
                ]
            }
        }


class ModelMetricsItem(BaseModel):
    """Single model's evaluation metrics."""
    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: Optional[float]
    training_samples: Optional[int]
    created_at: Optional[str]


class ModelMetricsResponse(BaseModel):
    """Response with model evaluation metrics."""
    models: List[ModelMetricsItem]
    best_model: str = Field(..., description="Model with highest F1 score")


class HealthResponse(BaseModel):
    """API health check response."""
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    model_loaded: bool = Field(..., description="Whether ML model is loaded")
    database_connected: bool = Field(..., description="Database connection status")
    timestamp: str = Field(..., description="Current server time")
    
    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "version": "1.0.0",
                "model_loaded": True,
                "database_connected": True,
                "timestamp": "2024-01-15T14:30:00"
            }
        }


class ErrorResponse(BaseModel):
    """Standard error response."""
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error description")
    details: Optional[Dict[str, Any]] = Field(
        None,
        description="Additional error details"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "error": "ValidationError",
                "message": "Invalid file type. Only .exe files are accepted.",
                "details": {"file_type": "application/pdf"}
            }
        }


class FileUploadResponse(BaseModel):
    """Response after successful file upload (before prediction)."""
    message: str
    file_hash: str
    filename: str
    file_size: int
