"""
Feature Extraction Tests
========================
Unit tests for the feature extraction module.
"""

import pytest
import tempfile
import os
from pathlib import Path

# Add project root to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestEntropy:
    """Tests for entropy calculation module."""
    
    def test_calculate_byte_entropy_empty(self):
        """Empty data should return 0 entropy."""
        from feature_extraction.entropy import calculate_byte_entropy
        assert calculate_byte_entropy(b"") == 0.0
    
    def test_calculate_byte_entropy_uniform(self):
        """Uniform data (single byte) should return 0 entropy."""
        from feature_extraction.entropy import calculate_byte_entropy
        assert calculate_byte_entropy(b"AAAAAAAAAA") == 0.0
    
    def test_calculate_byte_entropy_varied(self):
        """Varied data should have positive entropy."""
        from feature_extraction.entropy import calculate_byte_entropy
        data = bytes(range(256))  # All byte values
        entropy = calculate_byte_entropy(data)
        assert 7.9 < entropy <= 8.0  # Near maximum entropy
    
    def test_calculate_byte_entropy_range(self):
        """Entropy should be between 0 and 8."""
        from feature_extraction.entropy import calculate_byte_entropy
        import os
        
        # Random data
        random_data = os.urandom(1000)
        entropy = calculate_byte_entropy(random_data)
        
        assert 0.0 <= entropy <= 8.0
    
    def test_analyze_entropy_features(self):
        """Entropy feature extraction should return expected keys."""
        from feature_extraction.entropy import analyze_entropy_features
        
        # Create temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as f:
            f.write(os.urandom(1000))
            temp_path = f.name
        
        try:
            features = analyze_entropy_features(temp_path)
            
            expected_keys = [
                "overall_entropy", "max_chunk_entropy", "min_chunk_entropy",
                "mean_chunk_entropy", "std_chunk_entropy", "high_entropy_ratio"
            ]
            
            for key in expected_keys:
                assert key in features
                assert isinstance(features[key], (int, float))
        finally:
            os.unlink(temp_path)


class TestOpcodeAnalysis:
    """Tests for opcode analysis module."""
    
    def test_get_byte_frequencies(self):
        """Byte frequencies should sum to 1.0."""
        from feature_extraction.opcode_analysis import get_byte_frequencies
        
        data = b"Hello World! This is a test."
        freqs = get_byte_frequencies(data)
        
        assert len(freqs) == 256
        assert abs(sum(freqs.values()) - 1.0) < 0.001
    
    def test_get_printable_ratio(self):
        """Printable ratio should be between 0 and 1."""
        from feature_extraction.opcode_analysis import get_printable_ratio
        
        # All printable
        assert get_printable_ratio(b"Hello") == 1.0
        
        # None printable
        assert get_printable_ratio(bytes([0, 1, 2, 3, 4])) == 0.0
        
        # Mixed
        ratio = get_printable_ratio(b"Hello\x00\x01\x02")
        assert 0.0 < ratio < 1.0
    
    def test_extract_opcode_features(self):
        """Opcode feature extraction should return expected keys."""
        from feature_extraction.opcode_analysis import extract_opcode_features
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as f:
            f.write(os.urandom(500))
            temp_path = f.name
        
        try:
            features = extract_opcode_features(temp_path)
            
            expected_keys = [
                "push_count", "pop_count", "nop_count", "call_count",
                "byte_mean", "byte_std", "printable_ratio", "file_size"
            ]
            
            for key in expected_keys:
                assert key in features
        finally:
            os.unlink(temp_path)


class TestPEAnalysis:
    """Tests for PE analysis module."""
    
    def test_suspicious_apis_defined(self):
        """Suspicious API lists should be defined."""
        from feature_extraction.pe_analysis import SUSPICIOUS_APIS, ALL_SUSPICIOUS_APIS
        
        assert len(SUSPICIOUS_APIS) > 0
        assert len(ALL_SUSPICIOUS_APIS) > 0
        assert "VirtualAllocEx" in ALL_SUSPICIOUS_APIS
        assert "GetAsyncKeyState" in ALL_SUSPICIOUS_APIS
    
    def test_empty_pe_features(self):
        """Empty PE features should be returned for non-PE files."""
        from feature_extraction.pe_analysis import _get_empty_pe_features
        
        features = _get_empty_pe_features()
        
        assert isinstance(features, dict)
        assert len(features) > 0
        assert all(v == 0.0 for v in features.values())


class TestExtractor:
    """Tests for the main extractor module."""
    
    def test_feature_columns_defined(self):
        """Feature columns should be defined."""
        from feature_extraction.extractor import FEATURE_COLUMNS
        
        assert len(FEATURE_COLUMNS) > 0
        assert "overall_entropy" in FEATURE_COLUMNS
        assert "file_size" in FEATURE_COLUMNS
    
    def test_get_feature_vector(self):
        """Feature vector should match column order."""
        from feature_extraction.extractor import get_feature_vector, FEATURE_COLUMNS
        
        # Create dummy features
        features = {col: float(i) for i, col in enumerate(FEATURE_COLUMNS)}
        
        vector = get_feature_vector(features)
        
        assert len(vector) == len(FEATURE_COLUMNS)
        for i, col in enumerate(FEATURE_COLUMNS):
            assert vector[i] == float(i)
    
    def test_get_feature_columns(self):
        """get_feature_columns should return a copy."""
        from feature_extraction.extractor import get_feature_columns, FEATURE_COLUMNS
        
        cols = get_feature_columns()
        
        assert cols == FEATURE_COLUMNS
        assert cols is not FEATURE_COLUMNS  # Should be a copy


class TestHashUtils:
    """Tests for hash utilities."""
    
    def test_compute_md5(self):
        """MD5 hash should be 32 hex characters."""
        from utils.hash_utils import compute_md5
        
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(b"test data")
            temp_path = f.name
        
        try:
            md5 = compute_md5(temp_path)
            assert len(md5) == 32
            assert all(c in "0123456789abcdef" for c in md5)
        finally:
            os.unlink(temp_path)
    
    def test_compute_sha256(self):
        """SHA256 hash should be 64 hex characters."""
        from utils.hash_utils import compute_sha256
        
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(b"test data")
            temp_path = f.name
        
        try:
            sha256 = compute_sha256(temp_path)
            assert len(sha256) == 64
            assert all(c in "0123456789abcdef" for c in sha256)
        finally:
            os.unlink(temp_path)
    
    def test_compute_all_hashes(self):
        """All hash computation should return all three hashes."""
        from utils.hash_utils import compute_all_hashes
        
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(b"test data")
            temp_path = f.name
        
        try:
            hashes = compute_all_hashes(temp_path)
            
            assert "md5" in hashes
            assert "sha1" in hashes
            assert "sha256" in hashes
            
            assert len(hashes["md5"]) == 32
            assert len(hashes["sha1"]) == 40
            assert len(hashes["sha256"]) == 64
        finally:
            os.unlink(temp_path)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
