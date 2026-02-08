"""
Centralized Logging Module
==========================
Provides consistent logging configuration across the entire application.

Why use logging instead of print():
- Configurable output levels (DEBUG, INFO, WARNING, ERROR, CRITICAL)
- Automatic timestamps and formatting
- File + console output simultaneously
- Production-ready log management

This is critical for malware analysis systems where audit trails
and forensic logging are essential requirements.
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

# Base directory for logs
LOGS_DIR = Path(__file__).parent.parent / "logs"


def setup_logger(
    name: str = "threat_detection",
    log_file: Optional[str] = None,
    level: int = logging.INFO,
    console_output: bool = True
) -> logging.Logger:
    """
    Configure and return a logger instance.
    
    Creates a logger with both file and console handlers for
    comprehensive logging coverage.
    
    Args:
        name: Logger name (typically module name)
        log_file: Optional specific log file name
        level: Logging level (default: INFO)
        console_output: Whether to also log to console
        
    Returns:
        Configured logger instance
        
    Example:
        >>> logger = setup_logger("feature_extraction")
        >>> logger.info("Starting feature extraction...")
    """
    # Ensure logs directory exists
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Avoid duplicate handlers if logger already configured
    if logger.handlers:
        return logger
    
    # Formatter with detailed information
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # File handler - logs everything to file
    if log_file is None:
        log_file = f"{name}.log"
    
    file_handler = logging.FileHandler(
        LOGS_DIR / log_file,
        encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)  # Capture all levels in file
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    # Console handler - shows INFO and above
    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    return logger


def get_prediction_logger() -> logging.Logger:
    """
    Get a specialized logger for prediction events.
    
    This logger writes to a dedicated predictions.log file
    with a format optimized for audit trails.
    
    Returns:
        Logger configured for prediction logging
    """
    logger = logging.getLogger("predictions")
    
    if logger.handlers:
        return logger
    
    logger.setLevel(logging.INFO)
    
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Prediction-specific formatter
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    file_handler = logging.FileHandler(
        LOGS_DIR / "predictions.log",
        encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    return logger


def log_prediction(
    file_hash: str,
    prediction: str,
    confidence: float,
    file_name: str = "unknown"
) -> None:
    """
    Log a prediction event with standardized format.
    
    This function should be called after every prediction to maintain
    an audit trail for security compliance and analysis.
    
    Args:
        file_hash: SHA-256 hash of the analyzed file
        prediction: Classification result ("MALWARE" or "BENIGN")
        confidence: Confidence score (0.0 to 1.0)
        file_name: Original filename (for reference only)
        
    Example:
        >>> log_prediction(
        ...     file_hash="abc123...",
        ...     prediction="MALWARE",
        ...     confidence=0.95,
        ...     file_name="suspicious.exe"
        ... )
    """
    logger = get_prediction_logger()
    
    # Standardized log format for easy parsing
    log_entry = (
        f"FILE={file_name} | "
        f"HASH={file_hash[:16]}... | "
        f"PREDICTION={prediction} | "
        f"CONFIDENCE={confidence:.4f}"
    )
    
    # Use WARNING level for malware detections to stand out
    if prediction.upper() == "MALWARE":
        logger.warning(f"🚨 ALERT | {log_entry}")
    else:
        logger.info(f"✓ CLEAN | {log_entry}")


def log_alert(
    file_hash: str,
    threat_level: str,
    details: str
) -> None:
    """
    Log a security alert for high-confidence malware detections.
    
    Alerts are logged when malware confidence exceeds threshold.
    These should trigger security team notifications in production.
    
    Args:
        file_hash: SHA-256 hash of the malicious file
        threat_level: Severity level (HIGH, MEDIUM, LOW)
        details: Additional threat information
    """
    logger = get_prediction_logger()
    
    alert_entry = (
        f"🚨🚨🚨 SECURITY ALERT | "
        f"THREAT_LEVEL={threat_level} | "
        f"HASH={file_hash} | "
        f"DETAILS={details}"
    )
    
    logger.critical(alert_entry)


# Initialize default application logger on import
app_logger = setup_logger("threat_detection")
