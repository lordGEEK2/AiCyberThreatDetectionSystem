"""
Opcode and Byte Pattern Analysis Module
========================================
Analyzes byte-level patterns and opcode frequencies in executable files.

What are Opcodes?
-----------------
Opcodes (operation codes) are the machine-level instructions that the CPU
executes. Different programs have different opcode frequency distributions
based on what they do.

Why Opcode Analysis for Malware Detection:
------------------------------------------
1. Malware often uses unusual instruction patterns
2. Packers/crypters create distinctive opcode distributions  
3. Shellcode has recognizable patterns (many NOPs, jumps)
4. Obfuscation techniques alter normal instruction flow

This is a statistical approach that doesn't require disassembly -
we analyze raw byte patterns which often correspond to instructions.
"""

import logging
from pathlib import Path
from typing import Union, Dict, List, Tuple
from collections import Counter
import math

logger = logging.getLogger(__name__)


# Common x86/x64 opcodes and their typical meanings
# These are single-byte opcodes that are commonly analyzed
COMMON_OPCODES = {
    0x00: "ADD",
    0x50: "PUSH EAX",
    0x51: "PUSH ECX",
    0x52: "PUSH EDX",
    0x53: "PUSH EBX",
    0x55: "PUSH EBP",
    0x58: "POP EAX",
    0x5D: "POP EBP",
    0x74: "JZ",
    0x75: "JNZ",
    0x89: "MOV",
    0x8B: "MOV",
    0x90: "NOP",
    0xB8: "MOV EAX",
    0xC3: "RET",
    0xC9: "LEAVE",
    0xCC: "INT3 (breakpoint)",
    0xE8: "CALL",
    0xE9: "JMP",
    0xEB: "JMP short",
    0xFF: "CALL/JMP indirect"
}

# Suspicious byte patterns often found in malware/shellcode
SUSPICIOUS_PATTERNS = [
    b"\x90\x90\x90\x90",  # NOP sled
    b"\xCC\xCC\xCC\xCC",  # INT3 sled (anti-debug)
    b"\x00\x00\x00\x00",  # Null padding
    b"\xFF\xFF\xFF\xFF",  # Common in packing
]


def get_byte_frequencies(data: bytes) -> Dict[int, float]:
    """
    Calculate frequency distribution of all byte values.
    
    Args:
        data: Raw bytes to analyze
        
    Returns:
        Dictionary mapping byte values (0-255) to frequencies (0.0-1.0)
    """
    if not data:
        return {i: 0.0 for i in range(256)}
    
    counts = Counter(data)
    total = len(data)
    
    return {i: counts.get(i, 0) / total for i in range(256)}


def get_byte_ngram_frequencies(
    data: bytes,
    n: int = 2
) -> Dict[bytes, int]:
    """
    Calculate n-gram frequencies in byte data.
    
    N-grams capture instruction patterns without full disassembly.
    Common n-gram values: 2 (bigrams), 3 (trigrams), 4 (quadgrams)
    
    Args:
        data: Raw bytes to analyze
        n: Size of n-grams
        
    Returns:
        Dictionary mapping n-grams to counts
    """
    if len(data) < n:
        return {}
    
    ngrams = Counter()
    for i in range(len(data) - n + 1):
        ngram = data[i:i + n]
        ngrams[ngram] += 1
    
    return dict(ngrams)


def analyze_opcode_distribution(data: bytes) -> Dict[str, float]:
    """
    Analyze distribution of common opcodes in binary data.
    
    This provides insight into the types of operations the code performs.
    
    Args:
        data: Raw bytes (executable code)
        
    Returns:
        Dictionary of opcode-related features
    """
    if not data:
        return _get_empty_opcode_features()
    
    byte_counts = Counter(data)
    total = len(data)
    
    features = {}
    
    # Count specific opcodes
    features["push_count"] = sum(
        byte_counts.get(i, 0) for i in range(0x50, 0x58)
    ) / total
    
    features["pop_count"] = sum(
        byte_counts.get(i, 0) for i in range(0x58, 0x60)
    ) / total
    
    features["nop_count"] = byte_counts.get(0x90, 0) / total
    features["call_count"] = byte_counts.get(0xE8, 0) / total
    features["jmp_count"] = (byte_counts.get(0xE9, 0) + byte_counts.get(0xEB, 0)) / total
    features["ret_count"] = byte_counts.get(0xC3, 0) / total
    features["int3_count"] = byte_counts.get(0xCC, 0) / total  # Debug breakpoint
    
    # Conditional jump ratio
    cond_jumps = sum(
        byte_counts.get(i, 0) for i in range(0x70, 0x80)
    )
    features["conditional_jump_ratio"] = cond_jumps / total
    
    return features


def detect_suspicious_patterns(data: bytes) -> Dict[str, int]:
    """
    Detect known suspicious byte patterns in data.
    
    Args:
        data: Raw bytes to analyze
        
    Returns:
        Dictionary counting occurrences of suspicious patterns
    """
    results = {
        "nop_sleds": 0,
        "int3_sleds": 0,
        "null_padding": 0,
        "high_entropy_blocks": 0
    }
    
    # Count NOP sleds (sequences of 4+ NOPs)
    nop_sled = b"\x90" * 4
    pos = 0
    while True:
        pos = data.find(nop_sled, pos)
        if pos == -1:
            break
        results["nop_sleds"] += 1
        pos += 4
    
    # Count INT3 sleds
    int3_sled = b"\xCC" * 4
    pos = 0
    while True:
        pos = data.find(int3_sled, pos)
        if pos == -1:
            break
        results["int3_sleds"] += 1
        pos += 4
    
    # Count null padding regions
    null_pad = b"\x00" * 8
    pos = 0
    while True:
        pos = data.find(null_pad, pos)
        if pos == -1:
            break
        results["null_padding"] += 1
        pos += 8
    
    return results


def get_printable_ratio(data: bytes) -> float:
    """
    Calculate ratio of printable ASCII characters.
    
    Low printable ratios indicate binary/encoded data.
    High printable ratios might indicate text sections or string data.
    
    Args:
        data: Raw bytes to analyze
        
    Returns:
        Ratio of printable characters (0.0 to 1.0)
    """
    if not data:
        return 0.0
    
    printable_count = sum(
        1 for b in data if 0x20 <= b <= 0x7E
    )
    
    return printable_count / len(data)


def analyze_byte_statistics(data: bytes) -> Dict[str, float]:
    """
    Calculate statistical features from byte distribution.
    
    These features help identify anomalies in the data distribution
    that may indicate packing, encryption, or obfuscation.
    
    Args:
        data: Raw bytes to analyze
        
    Returns:
        Dictionary of statistical features
    """
    if not data:
        return {
            "byte_mean": 0.0,
            "byte_std": 0.0,
            "byte_variance": 0.0,
            "unique_byte_ratio": 0.0,
            "printable_ratio": 0.0
        }
    
    byte_values = list(data)
    n = len(byte_values)
    
    # Mean
    byte_mean = sum(byte_values) / n
    
    # Variance and standard deviation
    variance = sum((b - byte_mean) ** 2 for b in byte_values) / n
    byte_std = math.sqrt(variance)
    
    # Unique byte ratio (how many unique values out of 256 possible)
    unique_bytes = len(set(byte_values))
    unique_ratio = unique_bytes / 256.0
    
    # Printable ratio
    printable_ratio = get_printable_ratio(data)
    
    return {
        "byte_mean": round(byte_mean, 6),
        "byte_std": round(byte_std, 6),
        "byte_variance": round(variance, 6),
        "unique_byte_ratio": round(unique_ratio, 6),
        "printable_ratio": round(printable_ratio, 6)
    }


def extract_opcode_features(file_path: Union[str, Path]) -> Dict[str, float]:
    """
    Extract all opcode and byte pattern features from a file.
    
    This is the main entry point for opcode-based feature extraction.
    
    Args:
        file_path: Path to file to analyze
        
    Returns:
        Dictionary of all opcode-related features for ML pipeline
    """
    logger.info(f"Extracting opcode features: {file_path}")
    
    with open(file_path, "rb") as f:
        data = f.read()
    
    if not data:
        logger.warning(f"Empty file: {file_path}")
        return _get_empty_opcode_features()
    
    features = {}
    
    # Opcode distribution
    opcode_features = analyze_opcode_distribution(data)
    features.update(opcode_features)
    
    # Byte statistics
    byte_stats = analyze_byte_statistics(data)
    features.update(byte_stats)
    
    # Suspicious patterns
    suspicious = detect_suspicious_patterns(data)
    features["nop_sled_count"] = suspicious["nop_sleds"]
    features["int3_sled_count"] = suspicious["int3_sleds"]
    features["null_padding_count"] = suspicious["null_padding"]
    
    # File size feature
    features["file_size"] = len(data)
    features["file_size_log"] = math.log10(len(data) + 1)
    
    logger.info(f"Opcode features extracted - {len(features)} features")
    return features


def _get_empty_opcode_features() -> Dict[str, float]:
    """Return empty feature vector."""
    return {
        "push_count": 0.0,
        "pop_count": 0.0,
        "nop_count": 0.0,
        "call_count": 0.0,
        "jmp_count": 0.0,
        "ret_count": 0.0,
        "int3_count": 0.0,
        "conditional_jump_ratio": 0.0,
        "byte_mean": 0.0,
        "byte_std": 0.0,
        "byte_variance": 0.0,
        "unique_byte_ratio": 0.0,
        "printable_ratio": 0.0,
        "nop_sled_count": 0.0,
        "int3_sled_count": 0.0,
        "null_padding_count": 0.0,
        "file_size": 0.0,
        "file_size_log": 0.0
    }


def get_top_ngrams(
    data: bytes,
    n: int = 2,
    top_k: int = 20
) -> List[Tuple[bytes, int]]:
    """
    Get the most frequent n-grams for analysis.
    
    Useful for manual inspection and identifying common patterns.
    
    Args:
        data: Raw bytes to analyze
        n: N-gram size
        top_k: Number of top n-grams to return
        
    Returns:
        List of (n-gram, count) tuples sorted by frequency
    """
    ngram_counts = get_byte_ngram_frequencies(data, n)
    sorted_ngrams = sorted(
        ngram_counts.items(),
        key=lambda x: x[1],
        reverse=True
    )
    return sorted_ngrams[:top_k]
