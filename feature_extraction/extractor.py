"""
Feature Extractor Orchestrator
==============================
Main module that combines all feature extraction components into a unified
pipeline for generating ML-ready feature vectors.

This module is the central coordinator for:
1. Entropy-based features (entropy.py)
2. PE structure features (pe_analysis.py)
3. Opcode/byte pattern features (opcode_analysis.py)

The output is a consistent numerical feature vector that can be directly
fed into the ML pipeline for training and prediction.
"""

import logging
import json
from pathlib import Path
from typing import Union, Dict, List, Optional, Any
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

# Import feature extraction modules
from .entropy import analyze_entropy_features, is_likely_packed
from .pe_analysis import get_pe_feature_vector, analyze_pe_file
from .opcode_analysis import extract_opcode_features

# Import utilities
import sys
sys.path.append(str(Path(__file__).parent.parent))
from utils.hash_utils import compute_all_hashes
from utils.logger import setup_logger

logger = setup_logger(__name__)


# Define the complete feature set for consistency
FEATURE_COLUMNS = [
    # Entropy features (6)
    "overall_entropy", "max_chunk_entropy", "min_chunk_entropy",
    "mean_chunk_entropy", "std_chunk_entropy", "high_entropy_ratio",
    
    # PE features (29)
    "num_sections", "is_dll", "is_executable", "is_64bit",
    "size_of_code", "size_of_image", "num_executable_sections",
    "num_writable_sections", "total_raw_size", "weighted_entropy",
    "has_suspicious_section", "total_imports", "suspicious_imports",
    "suspicious_import_ratio", "total_exports", "has_exports",
    "has_tls", "has_resources", "num_resources", "has_debug",
    "pe_warnings", "imports_process_injection", "imports_keylogging",
    "imports_anti_debug", "imports_persistence", "imports_networking",
    "imports_file_operations", "imports_privilege_escalation", "imports_crypto",
    
    # Opcode features (18)
    "push_count", "pop_count", "nop_count", "call_count", "jmp_count",
    "ret_count", "int3_count", "conditional_jump_ratio",
    "byte_mean", "byte_std", "byte_variance", "unique_byte_ratio",
    "printable_ratio", "nop_sled_count", "int3_sled_count",
    "null_padding_count", "file_size", "file_size_log"
]


def extract_features(file_path: Union[str, Path]) -> Dict[str, float]:
    """
    Extract all features from a single executable file.
    
    This is the main entry point for feature extraction. It combines
    features from all analysis modules into a single vector.
    
    Args:
        file_path: Path to the executable file
        
    Returns:
        Dictionary of features ready for ML model
        
    Raises:
        FileNotFoundError: If file doesn't exist
        
    Example:
        >>> features = extract_features("malware.exe")
        >>> print(features['overall_entropy'])
        7.234
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    logger.info(f"Starting feature extraction for: {file_path.name}")
    
    features = {}
    
    # 1. Entropy features
    try:
        entropy_features = analyze_entropy_features(file_path)
        features.update(entropy_features)
    except Exception as e:
        logger.error(f"Entropy extraction failed: {e}")
        features.update(_get_empty_feature_subset("entropy"))
    
    # 2. PE analysis features
    try:
        pe_features = get_pe_feature_vector(file_path)
        features.update(pe_features)
    except Exception as e:
        logger.error(f"PE analysis failed: {e}")
        features.update(_get_empty_feature_subset("pe"))
    
    # 3. Opcode/byte pattern features
    try:
        opcode_features = extract_opcode_features(file_path)
        features.update(opcode_features)
    except Exception as e:
        logger.error(f"Opcode analysis failed: {e}")
        features.update(_get_empty_feature_subset("opcode"))
    
    # Ensure all expected features are present
    for col in FEATURE_COLUMNS:
        if col not in features:
            features[col] = 0.0
    
    logger.info(f"Feature extraction complete - {len(features)} features")
    return features


def extract_features_with_metadata(
    file_path: Union[str, Path]
) -> Dict[str, Any]:
    """
    Extract features along with file metadata.
    
    Includes file hashes and analysis metadata for logging purposes.
    
    Args:
        file_path: Path to the executable file
        
    Returns:
        Dictionary containing:
        - features: ML-ready feature dictionary
        - metadata: File identification info
    """
    file_path = Path(file_path)
    
    # Get file hashes
    hashes = compute_all_hashes(file_path)
    
    # Check if likely packed
    is_packed, entropy = is_likely_packed(file_path)
    
    # Extract features
    features = extract_features(file_path)
    
    return {
        "features": features,
        "metadata": {
            "filename": file_path.name,
            "filepath": str(file_path),
            "md5": hashes["md5"],
            "sha1": hashes["sha1"],
            "sha256": hashes["sha256"],
            "file_size": file_path.stat().st_size,
            "is_likely_packed": is_packed,
            "overall_entropy": entropy
        }
    }


def extract_features_batch(
    file_paths: List[Union[str, Path]],
    max_workers: int = 4,
    output_file: Optional[str] = None
) -> pd.DataFrame:
    """
    Extract features from multiple files in parallel.
    
    Used for processing datasets during training pipeline.
    
    Args:
        file_paths: List of file paths to analyze
        max_workers: Number of parallel workers
        output_file: Optional path to save CSV output
        
    Returns:
        DataFrame with features for all files
    """
    logger.info(f"Batch extraction starting - {len(file_paths)} files")
    
    results = []
    errors = []
    
    def process_file(fp):
        try:
            features = extract_features(fp)
            features["_filename"] = Path(fp).name
            features["_filepath"] = str(fp)
            return features
        except Exception as e:
            logger.error(f"Failed to process {fp}: {e}")
            return None
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for result in executor.map(process_file, file_paths):
            if result is not None:
                results.append(result)
    
    df = pd.DataFrame(results)
    
    if output_file:
        df.to_csv(output_file, index=False)
        logger.info(f"Features saved to: {output_file}")
    
    logger.info(f"Batch extraction complete - {len(results)}/{len(file_paths)} successful")
    return df


def extract_dataset_features(
    dataset_dir: Union[str, Path],
    output_file: Optional[str] = None,
    include_label: bool = True
) -> pd.DataFrame:
    """
    Extract features from an organized dataset directory.
    
    Expects structure:
        dataset_dir/
            malware/
                sample1.exe
                sample2.exe
            benign/
                sample3.exe
                sample4.exe
    
    Args:
        dataset_dir: Path to dataset root
        output_file: Optional path to save CSV
        include_label: Whether to include 'label' column
        
    Returns:
        DataFrame with features and labels
    """
    dataset_dir = Path(dataset_dir)
    
    malware_dir = dataset_dir / "malware"
    benign_dir = dataset_dir / "benign"
    
    files_and_labels = []
    
    # Collect malware samples
    if malware_dir.exists():
        for f in malware_dir.glob("*.exe"):
            files_and_labels.append((f, 1))  # 1 = malware
        logger.info(f"Found {len([f for f, _ in files_and_labels if _ == 1])} malware samples")
    
    # Collect benign samples
    if benign_dir.exists():
        for f in benign_dir.glob("*.exe"):
            files_and_labels.append((f, 0))  # 0 = benign
        logger.info(f"Found {len([f for f, _ in files_and_labels if _ == 0])} benign samples")
    
    if not files_and_labels:
        logger.warning("No samples found in dataset directory")
        return pd.DataFrame()
    
    # Extract features
    results = []
    for file_path, label in files_and_labels:
        try:
            features = extract_features(file_path)
            if include_label:
                features["label"] = label
            features["_filename"] = file_path.name
            results.append(features)
        except Exception as e:
            logger.error(f"Failed: {file_path.name} - {e}")
    
    df = pd.DataFrame(results)
    
    if output_file:
        df.to_csv(output_file, index=False)
        logger.info(f"Dataset features saved to: {output_file}")
    
    return df


def get_feature_vector(features: Dict[str, float]) -> List[float]:
    """
    Convert feature dictionary to ordered vector for model input.
    
    Ensures consistent feature ordering across training and prediction.
    
    Args:
        features: Feature dictionary
        
    Returns:
        List of feature values in standard order
    """
    return [features.get(col, 0.0) for col in FEATURE_COLUMNS]


def get_feature_columns() -> List[str]:
    """
    Get the list of feature column names.
    
    Returns:
        List of feature names in standard order
    """
    return FEATURE_COLUMNS.copy()


def _get_empty_feature_subset(subset_type: str) -> Dict[str, float]:
    """Get empty features for a specific subset when extraction fails."""
    subsets = {
        "entropy": [
            "overall_entropy", "max_chunk_entropy", "min_chunk_entropy",
            "mean_chunk_entropy", "std_chunk_entropy", "high_entropy_ratio"
        ],
        "pe": [
            "num_sections", "is_dll", "is_executable", "is_64bit",
            "size_of_code", "size_of_image", "num_executable_sections",
            "num_writable_sections", "total_raw_size", "weighted_entropy",
            "has_suspicious_section", "total_imports", "suspicious_imports",
            "suspicious_import_ratio", "total_exports", "has_exports",
            "has_tls", "has_resources", "num_resources", "has_debug",
            "pe_warnings", "imports_process_injection", "imports_keylogging",
            "imports_anti_debug", "imports_persistence", "imports_networking",
            "imports_file_operations", "imports_privilege_escalation", "imports_crypto"
        ],
        "opcode": [
            "push_count", "pop_count", "nop_count", "call_count", "jmp_count",
            "ret_count", "int3_count", "conditional_jump_ratio",
            "byte_mean", "byte_std", "byte_variance", "unique_byte_ratio",
            "printable_ratio", "nop_sled_count", "int3_sled_count",
            "null_padding_count", "file_size", "file_size_log"
        ]
    }
    
    return {col: 0.0 for col in subsets.get(subset_type, [])}


def save_features_json(
    features: Dict[str, float],
    output_path: Union[str, Path]
) -> None:
    """
    Save features to JSON file for inspection or storage.
    
    Args:
        features: Feature dictionary
        output_path: Path to save JSON
    """
    with open(output_path, "w") as f:
        json.dump(features, f, indent=2)
    logger.info(f"Features saved to: {output_path}")
