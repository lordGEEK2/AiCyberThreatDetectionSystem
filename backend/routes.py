"""
API Routes Module
=================
REST API endpoints for the threat detection system.

Endpoints:
- POST /api/upload - Upload and analyze file
- GET /api/predictions - Get prediction history
- GET /api/alerts - Get security alerts
- GET /api/metrics - Get model metrics
- GET /api/stats - Get dashboard statistics
- GET /api/health - Health check
"""

import logging
import os
import shutil
from pathlib import Path
from typing import Optional
from datetime import datetime

from fastapi import APIRouter, UploadFile, File, HTTPException, Query, BackgroundTasks
from fastapi.responses import JSONResponse

from .schemas import (
    PredictionResponse,
    PredictionHistoryResponse,
    PredictionHistoryItem,
    AlertsResponse,
    AlertItem,
    AlertAcknowledgeRequest,
    StatisticsResponse,
    DailyStatItem,
    ModelMetricsResponse,
    ModelMetricsItem,
    HealthResponse,
    ErrorResponse,
    ThresholdUpdateRequest
)
from .database import PredictionRepository, ModelMetricsRepository

logger = logging.getLogger(__name__)

# Create router
router = APIRouter(prefix="/api", tags=["Threat Detection"])

# Directories
UPLOAD_DIR = Path(__file__).parent.parent / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Repositories
prediction_repo = PredictionRepository()
metrics_repo = ModelMetricsRepository()

# Predictor (lazy loaded)
_predictor = None


def get_predictor():
    """Get or create predictor instance."""
    global _predictor
    
    if _predictor is None:
        from ml_pipeline.predict import MalwarePredictor
        model_path = Path(__file__).parent.parent / "models" / "trained_models" / "random_forest.joblib"
        preprocessor_path = Path(__file__).parent.parent / "models" / "trained_models" / "preprocessor.joblib"
        
        _predictor = MalwarePredictor()
        
        if model_path.exists():
            _predictor.load_model(model_path)
            logger.info(f"Model loaded from: {model_path}")
        
        if preprocessor_path.exists():
            _predictor.load_preprocessor(preprocessor_path)
    
    return _predictor


# ===== File Upload & Prediction =====

@router.post(
    "/upload",
    response_model=PredictionResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    },
    summary="Upload and analyze executable file",
    description="""
    Upload a Windows executable (.exe) file for malware analysis.
    
    The system will:
    1. Validate the file type
    2. Extract features (entropy, PE structure, opcodes)
    3. Run ML prediction
    4. Return classification with confidence score
    5. Log the prediction and create alerts if malicious
    """
)
async def upload_and_predict(
    file: UploadFile = File(..., description="Windows executable file (.exe)")
):
    """
    Upload and analyze an executable file for malware detection.
    """
    # Validate file type
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")
    
    if not file.filename.lower().endswith(".exe"):
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Only .exe files are accepted."
        )
    
    # Check file size (max 50MB)
    MAX_SIZE = 50 * 1024 * 1024
    contents = await file.read()
    
    if len(contents) > MAX_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size is {MAX_SIZE // (1024*1024)}MB"
        )
    
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Empty file")
    
    # Save uploaded file
    safe_filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{file.filename}"
    upload_path = UPLOAD_DIR / safe_filename
    
    try:
        with open(upload_path, "wb") as f:
            f.write(contents)
        
        logger.info(f"File saved: {upload_path}")
        
        # Get predictor
        predictor = get_predictor()
        
        if predictor.model is None:
            # No model loaded - return demo response
            logger.warning("No ML model loaded - returning demo prediction")
            
            from utils.hash_utils import compute_sha256
            file_hash = compute_sha256(upload_path)
            
            return PredictionResponse(
                prediction="BENIGN",
                confidence=0.5,
                label=0,
                is_malware=False,
                file_hash=file_hash,
                filename=file.filename,
                model_used="demo_mode",
                threshold=0.5,
                timestamp=datetime.now().isoformat()
            )
        
        # Run prediction
        result = predictor.predict(upload_path)
        
        # Save to database
        prediction_repo.save_prediction(
            file_hash=result["file_hash"],
            filename=file.filename,
            prediction=result["prediction"],
            confidence=result["confidence"],
            is_malware=result["is_malware"],
            model_used=result.get("model_used", "unknown")
        )
        
        # Log the prediction
        from utils.logger import log_prediction
        log_prediction(
            file_hash=result["file_hash"],
            prediction=result["prediction"],
            confidence=result["confidence"],
            file_name=file.filename
        )
        
        return PredictionResponse(**result)
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    
    finally:
        # Clean up uploaded file
        if upload_path.exists():
            os.remove(upload_path)


# ===== Prediction History =====

@router.get(
    "/predictions",
    response_model=PredictionHistoryResponse,
    summary="Get prediction history",
    description="Retrieve recent file analysis predictions"
)
async def get_predictions(
    limit: int = Query(50, ge=1, le=200, description="Maximum results to return")
):
    """Get recent prediction history."""
    predictions = prediction_repo.get_recent_predictions(limit=limit)
    
    items = [
        PredictionHistoryItem(
            id=p["id"],
            file_hash=p["file_hash"],
            filename=p["filename"],
            prediction=p["prediction"],
            confidence=p["confidence"],
            is_malware=bool(p["is_malware"]),
            model_used=p.get("model_used"),
            created_at=str(p["created_at"])
        )
        for p in predictions
    ]
    
    return PredictionHistoryResponse(
        predictions=items,
        total=len(items)
    )


# ===== Alerts =====

@router.get(
    "/alerts",
    response_model=AlertsResponse,
    summary="Get security alerts",
    description="Retrieve malware detection alerts"
)
async def get_alerts(
    acknowledged: Optional[bool] = Query(
        None,
        description="Filter by acknowledgement status"
    ),
    limit: int = Query(50, ge=1, le=200)
):
    """Get security alerts for high-confidence malware detections."""
    alerts = prediction_repo.get_alerts(acknowledged=acknowledged, limit=limit)
    
    items = [
        AlertItem(
            id=a["id"],
            prediction_id=a["prediction_id"],
            file_hash=a["file_hash"],
            filename=a["filename"],
            confidence=a["confidence"],
            threat_level=a["threat_level"],
            acknowledged=bool(a["acknowledged"]),
            created_at=str(a["created_at"])
        )
        for a in alerts
    ]
    
    pending_count = sum(1 for a in items if not a.acknowledged)
    
    return AlertsResponse(
        alerts=items,
        total=len(items),
        pending_count=pending_count
    )


@router.post(
    "/alerts/acknowledge",
    summary="Acknowledge an alert",
    description="Mark an alert as acknowledged/reviewed"
)
async def acknowledge_alert(request: AlertAcknowledgeRequest):
    """Acknowledge a security alert."""
    success = prediction_repo.acknowledge_alert(request.alert_id)
    
    if not success:
        raise HTTPException(status_code=404, detail="Alert not found")
    
    return {"message": "Alert acknowledged", "alert_id": request.alert_id}


# ===== Statistics =====

@router.get(
    "/stats",
    response_model=StatisticsResponse,
    summary="Get dashboard statistics",
    description="Retrieve aggregate statistics for the dashboard"
)
async def get_statistics():
    """Get aggregate statistics for dashboard display."""
    stats = prediction_repo.get_statistics()
    
    daily_items = [
        DailyStatItem(
            date=d["date"],
            total_scans=d["total_scans"],
            malware_detected=d["malware_detected"],
            benign_detected=d["benign_detected"]
        )
        for d in stats.get("daily_stats", [])
    ]
    
    return StatisticsResponse(
        total_scans=stats["total_scans"],
        total_malware=stats["total_malware"],
        total_benign=stats["total_benign"],
        pending_alerts=stats["pending_alerts"],
        detection_rate=stats["detection_rate"],
        daily_stats=daily_items
    )


# ===== Model Metrics =====

@router.get(
    "/metrics",
    response_model=ModelMetricsResponse,
    summary="Get model evaluation metrics",
    description="Retrieve performance metrics for all trained models"
)
async def get_model_metrics():
    """Get evaluation metrics for all trained models."""
    metrics = metrics_repo.get_latest_metrics()
    
    if not metrics:
        # Return empty metrics if no training has been done
        return ModelMetricsResponse(
            models=[],
            best_model="none"
        )
    
    items = [
        ModelMetricsItem(
            model_name=m["model_name"],
            accuracy=m["accuracy"],
            precision=m["precision"],
            recall=m["recall"],
            f1_score=m["f1_score"],
            roc_auc=m.get("roc_auc"),
            training_samples=m.get("training_samples"),
            created_at=str(m["created_at"]) if m.get("created_at") else None
        )
        for m in metrics
    ]
    
    best_model = max(metrics, key=lambda m: m["f1_score"])["model_name"]
    
    return ModelMetricsResponse(
        models=items,
        best_model=best_model
    )


# ===== Configuration =====

@router.post(
    "/threshold",
    summary="Update detection threshold",
    description="Adjust the malware classification threshold"
)
async def update_threshold(request: ThresholdUpdateRequest):
    """Update the malware detection threshold."""
    predictor = get_predictor()
    predictor.set_threshold(request.threshold)
    
    return {
        "message": "Threshold updated",
        "new_threshold": request.threshold
    }


# ===== Health Check =====

@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Check API and component status"
)
async def health_check():
    """Check the health status of the API and its components."""
    predictor = get_predictor()
    
    # Check database
    try:
        prediction_repo.get_statistics()
        db_connected = True
    except Exception:
        db_connected = False
    
    return HealthResponse(
        status="healthy" if predictor.model and db_connected else "degraded",
        version="1.0.0",
        model_loaded=predictor.model is not None,
        database_connected=db_connected,
        timestamp=datetime.now().isoformat()
    )
