"""
Entropy Analysis Module
=======================
Calculates byte entropy to detect packed, encrypted, or obfuscated executables.

What is Entropy?
----------------
Entropy is a measure of randomness/disorder in data. In cybersecurity:
- Low entropy (0-4): Plain text, predictable patterns
- Medium entropy (4-6): Normal compiled code
- High entropy (6-8): Compressed/encrypted data

Why Entropy Matters for Malware Detection:
------------------------------------------
1. Packed malware uses compression to hide code (high entropy)
2. Encrypted payloads show near-maximum entropy
3. Legitimate executables have moderate, consistent entropy
4. Entropy anomalies indicate suspicious obfuscation attempts

This approach differs from signature-based detection because it
analyzes structural properties rather than known patterns.
"""

import math
import logging
from pathlib import Path
from typing import Union, List, Dict, Tuple
from collections import Counter

logger = logging.getLogger(__name__)


def calculate_byte_entropy(data: bytes) -> float:
    """
    Calculate Shannon entropy of a byte sequence.
    
    Shannon entropy formula: H(X) = -Σ p(x) * log2(p(x))
    
    Args:
        data: Raw bytes to analyze
        
    Returns:
        Entropy value between 0.0 (perfectly uniform) and 8.0 (maximum randomness)
        
    Example:
        >>> calculate_byte_entropy(b"AAAA")  # Low entropy
        0.0
        >>> calculate_byte_entropy(os.urandom(1000))  # High entropy
        ~7.9
    """
    if not data:
        return 0.0
    
    # Count frequency of each byte value (0-255)
    byte_counts = Counter(data)
    total_bytes = len(data)
    
    # Calculate probability and entropy for each byte
    entropy = 0.0
    for count in byte_counts.values():
        if count > 0:
            probability = count / total_bytes
            entropy -= probability * math.log2(probability)
    
    return entropy


def calculate_file_entropy(file_path: Union[str, Path]) -> float:
    """
    Calculate overall entropy of an entire file.
    
    Args:
        file_path: Path to file to analyze
        
    Returns:
        File entropy (0.0 to 8.0)
        
    Raises:
        FileNotFoundError: If file doesn't exist
    """
    logger.debug(f"Calculating file entropy: {file_path}")
    
    with open(file_path, "rb") as f:
        data = f.read()
    
    entropy = calculate_byte_entropy(data)
    logger.debug(f"File entropy: {entropy:.4f}")
    
    return entropy


def calculate_chunk_entropies(
    data: bytes,
    chunk_size: int = 256
) -> List[float]:
    """
    Calculate entropy for each chunk of data.
    
    Useful for detecting sections with abnormal entropy (encrypted
    payloads hidden within normal code).
    
    Args:
        data: Raw bytes to analyze
        chunk_size: Size of each chunk in bytes
        
    Returns:
        List of entropy values for each chunk
    """
    entropies = []
    
    for i in range(0, len(data), chunk_size):
        chunk = data[i:i + chunk_size]
        if len(chunk) >= chunk_size // 2:  # Ignore tiny trailing chunks
            entropies.append(calculate_byte_entropy(chunk))
    
    return entropies


def get_entropy_histogram(
    data: bytes,
    chunk_size: int = 256,
    bins: int = 10
) -> Dict[str, int]:
    """
    Create histogram of entropy distribution across chunks.
    
    This reveals the entropy profile of the file - malware often
    has distinctive patterns (e.g., concentrated high entropy).
    
    Args:
        data: Raw bytes to analyze
        chunk_size: Size of each chunk
        bins: Number of histogram bins
        
    Returns:
        Dictionary mapping entropy ranges to counts
    """
    entropies = calculate_chunk_entropies(data, chunk_size)
    
    if not entropies:
        return {}
    
    # Create bins from 0 to 8
    bin_width = 8.0 / bins
    histogram = {f"{i*bin_width:.1f}-{(i+1)*bin_width:.1f}": 0 for i in range(bins)}
    
    for entropy in entropies:
        bin_index = min(int(entropy / bin_width), bins - 1)
        bin_key = f"{bin_index*bin_width:.1f}-{(bin_index+1)*bin_width:.1f}"
        histogram[bin_key] += 1
    
    return histogram


def analyze_entropy_features(file_path: Union[str, Path]) -> Dict[str, float]:
    """
    Extract comprehensive entropy-based features from a file.
    
    These features form part of the ML feature vector for classification.
    
    Args:
        file_path: Path to file to analyze
        
    Returns:
        Dictionary of entropy features:
        - overall_entropy: Full file entropy
        - max_chunk_entropy: Maximum chunk entropy
        - min_chunk_entropy: Minimum chunk entropy
        - mean_chunk_entropy: Average chunk entropy
        - std_chunk_entropy: Standard deviation of chunk entropies
        - high_entropy_ratio: Proportion of high-entropy chunks (>7.0)
    """
    logger.info(f"Extracting entropy features: {file_path}")
    
    with open(file_path, "rb") as f:
        data = f.read()
    
    if not data:
        return {
            "overall_entropy": 0.0,
            "max_chunk_entropy": 0.0,
            "min_chunk_entropy": 0.0,
            "mean_chunk_entropy": 0.0,
            "std_chunk_entropy": 0.0,
            "high_entropy_ratio": 0.0
        }
    
    # Overall entropy
    overall_entropy = calculate_byte_entropy(data)
    
    # Chunk-based analysis
    chunk_entropies = calculate_chunk_entropies(data, chunk_size=256)
    
    if chunk_entropies:
        max_entropy = max(chunk_entropies)
        min_entropy = min(chunk_entropies)
        mean_entropy = sum(chunk_entropies) / len(chunk_entropies)
        
        # Standard deviation
        variance = sum((e - mean_entropy) ** 2 for e in chunk_entropies) / len(chunk_entropies)
        std_entropy = math.sqrt(variance)
        
        # High entropy ratio (chunks above 7.0 - typical for encryption)
        high_entropy_chunks = sum(1 for e in chunk_entropies if e > 7.0)
        high_entropy_ratio = high_entropy_chunks / len(chunk_entropies)
    else:
        max_entropy = min_entropy = mean_entropy = std_entropy = overall_entropy
        high_entropy_ratio = 1.0 if overall_entropy > 7.0 else 0.0
    
    features = {
        "overall_entropy": round(overall_entropy, 6),
        "max_chunk_entropy": round(max_entropy, 6),
        "min_chunk_entropy": round(min_entropy, 6),
        "mean_chunk_entropy": round(mean_entropy, 6),
        "std_chunk_entropy": round(std_entropy, 6),
        "high_entropy_ratio": round(high_entropy_ratio, 6)
    }
    
    logger.info(f"Entropy features extracted - Overall: {overall_entropy:.4f}")
    return features


def is_likely_packed(file_path: Union[str, Path], threshold: float = 7.0) -> Tuple[bool, float]:
    """
    Determine if a file is likely packed/encrypted based on entropy.
    
    Packing is a technique used by both legitimate software (for size)
    and malware (to evade detection). High entropy alone doesn't mean
    malicious, but it's a strong indicator for further analysis.
    
    Args:
        file_path: Path to file to analyze
        threshold: Entropy threshold for packed detection
        
    Returns:
        Tuple of (is_packed, entropy_value)
    """
    entropy = calculate_file_entropy(file_path)
    is_packed = entropy >= threshold
    
    if is_packed:
        logger.warning(f"File appears packed/encrypted (entropy: {entropy:.4f})")
    
    return is_packed, entropy
