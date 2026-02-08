"""
Database Module
===============
SQLite database connection and models for storing predictions and alerts.

Why SQLite?
-----------
1. Zero configuration - no separate database server needed
2. Portable - single file database
3. Sufficient for demo/academic project
4. Easy to migrate to PostgreSQL/MySQL later if needed

In production, you might use PostgreSQL for:
- Better concurrency handling
- Advanced querying capabilities
- Replication and high availability
"""

import logging
import sqlite3
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime
from contextlib import contextmanager

logger = logging.getLogger(__name__)

# Database file location
DB_DIR = Path(__file__).parent.parent / "data"
DB_PATH = DB_DIR / "threat_detection.db"


def init_database(db_path: Optional[Path] = None) -> None:
    """
    Initialize the database with required tables.
    
    Creates tables if they don't exist.
    
    Args:
        db_path: Optional custom database path
    """
    if db_path is None:
        db_path = DB_PATH
    
    # Ensure directory exists
    db_path.parent.mkdir(parents=True, exist_ok=True)
    
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    
    # Predictions table - stores all analysis results
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_hash TEXT NOT NULL,
            filename TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence REAL NOT NULL,
            is_malware INTEGER NOT NULL,
            model_used TEXT,
            features TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # Create index on file_hash for fast lookups
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_predictions_hash 
        ON predictions(file_hash)
    """)
    
    # Alerts table - high-confidence malware detections
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id INTEGER NOT NULL,
            file_hash TEXT NOT NULL,
            filename TEXT NOT NULL,
            confidence REAL NOT NULL,
            threat_level TEXT NOT NULL,
            acknowledged INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (prediction_id) REFERENCES predictions(id)
        )
    """)
    
    # Model metrics table - stores evaluation results
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS model_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_name TEXT NOT NULL,
            accuracy REAL,
            precision REAL,
            recall REAL,
            f1_score REAL,
            roc_auc REAL,
            training_samples INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # Statistics table - aggregate stats for dashboard
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS daily_stats (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL UNIQUE,
            total_scans INTEGER DEFAULT 0,
            malware_detected INTEGER DEFAULT 0,
            benign_detected INTEGER DEFAULT 0
        )
    """)
    
    conn.commit()
    conn.close()
    
    logger.info(f"Database initialized: {db_path}")


@contextmanager
def get_db_connection(db_path: Optional[Path] = None):
    """
    Context manager for database connections.
    
    Ensures proper connection handling and cleanup.
    
    Example:
        with get_db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM predictions")
    """
    if db_path is None:
        db_path = DB_PATH
    
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row  # Enable dict-like access
    
    try:
        yield conn
    finally:
        conn.close()


class PredictionRepository:
    """
    Data access layer for predictions.
    
    Handles all CRUD operations for prediction records.
    """
    
    def __init__(self, db_path: Optional[Path] = None):
        """
        Initialize repository.
        
        Args:
            db_path: Optional custom database path
        """
        self.db_path = db_path or DB_PATH
        init_database(self.db_path)
    
    def save_prediction(
        self,
        file_hash: str,
        filename: str,
        prediction: str,
        confidence: float,
        is_malware: bool,
        model_used: str = "",
        features: Optional[Dict] = None
    ) -> int:
        """
        Save a new prediction to the database.
        
        Args:
            file_hash: SHA-256 hash of analyzed file
            filename: Original filename
            prediction: "MALWARE" or "BENIGN"
            confidence: Confidence score (0.0 to 1.0)
            is_malware: Boolean flag
            model_used: Name of ML model
            features: Optional feature dictionary
            
        Returns:
            ID of inserted record
        """
        import json
        
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            
            features_json = json.dumps(features) if features else None
            
            cursor.execute("""
                INSERT INTO predictions 
                (file_hash, filename, prediction, confidence, is_malware, model_used, features)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (file_hash, filename, prediction, confidence, 
                  1 if is_malware else 0, model_used, features_json))
            
            conn.commit()
            prediction_id = cursor.lastrowid
            
            # Update daily stats
            self._update_daily_stats(conn, is_malware)
            
            # Create alert if malware with high confidence
            if is_malware and confidence >= 0.7:
                self._create_alert(conn, prediction_id, file_hash, filename, confidence)
            
            logger.info(f"Prediction saved: {prediction_id}")
            return prediction_id
    
    def _update_daily_stats(self, conn: sqlite3.Connection, is_malware: bool) -> None:
        """Update daily statistics."""
        today = datetime.now().strftime("%Y-%m-%d")
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO daily_stats (date, total_scans, malware_detected, benign_detected)
            VALUES (?, 1, ?, ?)
            ON CONFLICT(date) DO UPDATE SET
                total_scans = total_scans + 1,
                malware_detected = malware_detected + ?,
                benign_detected = benign_detected + ?
        """, (today, 1 if is_malware else 0, 0 if is_malware else 1,
              1 if is_malware else 0, 0 if is_malware else 1))
        
        conn.commit()
    
    def _create_alert(
        self,
        conn: sqlite3.Connection,
        prediction_id: int,
        file_hash: str,
        filename: str,
        confidence: float
    ) -> None:
        """Create an alert for high-confidence malware."""
        cursor = conn.cursor()
        
        threat_level = "HIGH" if confidence >= 0.9 else "MEDIUM"
        
        cursor.execute("""
            INSERT INTO alerts (prediction_id, file_hash, filename, confidence, threat_level)
            VALUES (?, ?, ?, ?, ?)
        """, (prediction_id, file_hash, filename, confidence, threat_level))
        
        conn.commit()
        logger.warning(f"🚨 Alert created: {filename} - {threat_level}")
    
    def get_prediction_by_hash(self, file_hash: str) -> Optional[Dict[str, Any]]:
        """
        Get prediction by file hash.
        
        Useful for checking if a file was already analyzed.
        
        Args:
            file_hash: SHA-256 hash
            
        Returns:
            Prediction record or None
        """
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM predictions 
                WHERE file_hash = ?
                ORDER BY created_at DESC
                LIMIT 1
            """, (file_hash,))
            
            row = cursor.fetchone()
            return dict(row) if row else None
    
    def get_recent_predictions(self, limit: int = 50) -> List[Dict[str, Any]]:
        """
        Get recent predictions for dashboard.
        
        Args:
            limit: Maximum number to return
            
        Returns:
            List of prediction records
        """
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, file_hash, filename, prediction, confidence, 
                       is_malware, model_used, created_at
                FROM predictions
                ORDER BY created_at DESC
                LIMIT ?
            """, (limit,))
            
            return [dict(row) for row in cursor.fetchall()]
    
    def get_alerts(
        self,
        acknowledged: Optional[bool] = None,
        limit: int = 50
    ) -> List[Dict[str, Any]]:
        """
        Get alerts for review.
        
        Args:
            acknowledged: Filter by acknowledgement status (None = all)
            limit: Maximum number to return
            
        Returns:
            List of alert records
        """
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            
            if acknowledged is not None:
                cursor.execute("""
                    SELECT * FROM alerts
                    WHERE acknowledged = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                """, (1 if acknowledged else 0, limit))
            else:
                cursor.execute("""
                    SELECT * FROM alerts
                    ORDER BY created_at DESC
                    LIMIT ?
                """, (limit,))
            
            return [dict(row) for row in cursor.fetchall()]
    
    def acknowledge_alert(self, alert_id: int) -> bool:
        """
        Mark an alert as acknowledged.
        
        Args:
            alert_id: Alert ID
            
        Returns:
            True if updated, False if not found
        """
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE alerts
                SET acknowledged = 1
                WHERE id = ?
            """, (alert_id,))
            
            conn.commit()
            return cursor.rowcount > 0
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get aggregate statistics for dashboard.
        
        Returns:
            Dictionary with statistics
        """
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Total counts
            cursor.execute("SELECT COUNT(*) FROM predictions")
            total_scans = cursor.fetchone()[0]
            
            cursor.execute("SELECT COUNT(*) FROM predictions WHERE is_malware = 1")
            total_malware = cursor.fetchone()[0]
            
            cursor.execute("SELECT COUNT(*) FROM alerts WHERE acknowledged = 0")
            pending_alerts = cursor.fetchone()[0]
            
            # Detection rate
            detection_rate = (total_malware / total_scans * 100) if total_scans > 0 else 0
            
            # Recent 7 days stats
            cursor.execute("""
                SELECT date, total_scans, malware_detected, benign_detected
                FROM daily_stats
                ORDER BY date DESC
                LIMIT 7
            """)
            daily_stats = [dict(row) for row in cursor.fetchall()]
            
            return {
                "total_scans": total_scans,
                "total_malware": total_malware,
                "total_benign": total_scans - total_malware,
                "pending_alerts": pending_alerts,
                "detection_rate": round(detection_rate, 2),
                "daily_stats": daily_stats
            }


class ModelMetricsRepository:
    """
    Data access layer for model metrics.
    """
    
    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or DB_PATH
        init_database(self.db_path)
    
    def save_metrics(
        self,
        model_name: str,
        accuracy: float,
        precision: float,
        recall: float,
        f1_score: float,
        roc_auc: float = 0.0,
        training_samples: int = 0
    ) -> int:
        """Save model evaluation metrics."""
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT INTO model_metrics 
                (model_name, accuracy, precision, recall, f1_score, roc_auc, training_samples)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (model_name, accuracy, precision, recall, f1_score, roc_auc, training_samples))
            
            conn.commit()
            return cursor.lastrowid
    
    def get_latest_metrics(self) -> List[Dict[str, Any]]:
        """Get latest metrics for all models."""
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT model_name, accuracy, precision, recall, f1_score, roc_auc, 
                       training_samples, created_at
                FROM model_metrics
                WHERE created_at = (
                    SELECT MAX(created_at) 
                    FROM model_metrics m2 
                    WHERE m2.model_name = model_metrics.model_name
                )
                ORDER BY f1_score DESC
            """)
            
            return [dict(row) for row in cursor.fetchall()]
