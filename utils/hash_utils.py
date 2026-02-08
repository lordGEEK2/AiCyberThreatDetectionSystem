"""
Hash Utilities Module
=====================
Provides cryptographic hash functions for file identification and deduplication.

This module is essential for:
- Creating unique identifiers for analyzed files
- Detecting duplicate submissions
- Maintaining audit trails in logs

Why hashing matters in malware detection:
- Signature-based antivirus relies heavily on file hashes
- Hashes provide tamper-evident file identification
- Enables correlation with threat intelligence feeds (VirusTotal, etc.)
"""

import hashlib
import logging
from pathlib import Path
from typing import Union, Dict

logger = logging.getLogger(__name__)


def compute_md5(file_path: Union[str, Path]) -> str:
    """
    Compute MD5 hash of a file.
    
    MD5 is fast but cryptographically broken - use only for identification,
    not security purposes. Still widely used in malware databases for
    backward compatibility.
    
    Args:
        file_path: Path to the file to hash
        
    Returns:
        Hexadecimal MD5 hash string
        
    Raises:
        FileNotFoundError: If file doesn't exist
        PermissionError: If file can't be read
    """
    logger.debug(f"Computing MD5 for: {file_path}")
    hash_md5 = hashlib.md5()
    
    with open(file_path, "rb") as f:
        # Read in chunks to handle large files efficiently
        for chunk in iter(lambda: f.read(8192), b""):
            hash_md5.update(chunk)
    
    result = hash_md5.hexdigest()
    logger.debug(f"MD5: {result}")
    return result


def compute_sha1(file_path: Union[str, Path]) -> str:
    """
    Compute SHA-1 hash of a file.
    
    SHA-1 is deprecated for security but still used in many malware
    databases and VirusTotal lookups.
    
    Args:
        file_path: Path to the file to hash
        
    Returns:
        Hexadecimal SHA-1 hash string
    """
    logger.debug(f"Computing SHA-1 for: {file_path}")
    hash_sha1 = hashlib.sha1()
    
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_sha1.update(chunk)
    
    result = hash_sha1.hexdigest()
    logger.debug(f"SHA-1: {result}")
    return result


def compute_sha256(file_path: Union[str, Path]) -> str:
    """
    Compute SHA-256 hash of a file.
    
    SHA-256 is the current industry standard for secure file hashing.
    Recommended for all new malware identification systems.
    
    Args:
        file_path: Path to the file to hash
        
    Returns:
        Hexadecimal SHA-256 hash string
    """
    logger.debug(f"Computing SHA-256 for: {file_path}")
    hash_sha256 = hashlib.sha256()
    
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_sha256.update(chunk)
    
    result = hash_sha256.hexdigest()
    logger.debug(f"SHA-256: {result}")
    return result


def compute_all_hashes(file_path: Union[str, Path]) -> Dict[str, str]:
    """
    Compute all three hash types for a file in a single pass.
    
    More efficient than calling individual functions when all
    hashes are needed (common in malware analysis).
    
    Args:
        file_path: Path to the file to hash
        
    Returns:
        Dictionary with 'md5', 'sha1', and 'sha256' keys
        
    Example:
        >>> hashes = compute_all_hashes("malware.exe")
        >>> print(hashes['sha256'])
        'a1b2c3...'
    """
    logger.info(f"Computing all hashes for: {file_path}")
    
    hash_md5 = hashlib.md5()
    hash_sha1 = hashlib.sha1()
    hash_sha256 = hashlib.sha256()
    
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_md5.update(chunk)
            hash_sha1.update(chunk)
            hash_sha256.update(chunk)
    
    result = {
        "md5": hash_md5.hexdigest(),
        "sha1": hash_sha1.hexdigest(),
        "sha256": hash_sha256.hexdigest()
    }
    
    logger.info(f"Hashes computed - SHA256: {result['sha256'][:16]}...")
    return result


def compute_hash_from_bytes(data: bytes, algorithm: str = "sha256") -> str:
    """
    Compute hash from raw bytes (useful for in-memory analysis).
    
    Args:
        data: Raw bytes to hash
        algorithm: Hash algorithm ('md5', 'sha1', 'sha256')
        
    Returns:
        Hexadecimal hash string
        
    Raises:
        ValueError: If unsupported algorithm specified
    """
    algorithms = {
        "md5": hashlib.md5,
        "sha1": hashlib.sha1,
        "sha256": hashlib.sha256
    }
    
    if algorithm not in algorithms:
        raise ValueError(f"Unsupported algorithm: {algorithm}. Use: {list(algorithms.keys())}")
    
    hasher = algorithms[algorithm]()
    hasher.update(data)
    return hasher.hexdigest()
