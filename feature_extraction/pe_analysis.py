"""
PE (Portable Executable) Analysis Module
=========================================
Extracts structural features from Windows executable files.

What is PE Format?
------------------
PE (Portable Executable) is the standard format for Windows executables,
DLLs, and drivers. It contains:
- DOS Header (legacy compatibility)
- PE Header (signature and machine type)
- Optional Header (entry point, image base, subsystem)
- Section Table (code, data, resources)
- Import/Export Tables (API dependencies)

Why PE Analysis for Malware Detection:
--------------------------------------
1. Malware often has unusual section names or characteristics
2. Suspicious imports reveal malicious capabilities (keylogging, injection)
3. Header anomalies indicate tampering or packing
4. Entry point location can indicate malicious modifications

This is a behavioral feature extraction approach - we analyze WHAT the
file can do, not just its signature.
"""

import logging
from pathlib import Path
from typing import Union, Dict, List, Optional, Any
import math

logger = logging.getLogger(__name__)

# Attempt to import pefile
try:
    import pefile
    PEFILE_AVAILABLE = True
except ImportError:
    PEFILE_AVAILABLE = False
    logger.warning("pefile not installed. PE analysis will use fallback mode.")


# Categorized suspicious API calls - these indicate potential malicious behavior
SUSPICIOUS_APIS = {
    "process_injection": [
        "VirtualAllocEx", "WriteProcessMemory", "CreateRemoteThread",
        "NtUnmapViewOfSection", "ZwUnmapViewOfSection", "QueueUserAPC",
        "SetThreadContext", "NtQueueApcThread"
    ],
    "keylogging": [
        "GetAsyncKeyState", "GetKeyState", "SetWindowsHookEx",
        "GetKeyboardState", "MapVirtualKey"
    ],
    "anti_debug": [
        "IsDebuggerPresent", "CheckRemoteDebuggerPresent",
        "NtQueryInformationProcess", "OutputDebugString"
    ],
    "persistence": [
        "RegSetValueEx", "RegCreateKeyEx", "CreateService",
        "StartService", "CreateFileMapping"
    ],
    "networking": [
        "WSAStartup", "socket", "connect", "send", "recv",
        "InternetOpen", "InternetConnect", "HttpOpenRequest",
        "URLDownloadToFile", "WinHttpOpen"
    ],
    "file_operations": [
        "CreateFile", "WriteFile", "DeleteFile", "CopyFile",
        "MoveFile", "SetFileAttributes"
    ],
    "privilege_escalation": [
        "AdjustTokenPrivileges", "LookupPrivilegeValue",
        "OpenProcessToken", "DuplicateToken"
    ],
    "crypto": [
        "CryptEncrypt", "CryptDecrypt", "CryptCreateHash",
        "CryptAcquireContext", "CryptGenRandom"
    ]
}

# Flatten for quick lookup
ALL_SUSPICIOUS_APIS = set()
for apis in SUSPICIOUS_APIS.values():
    ALL_SUSPICIOUS_APIS.update(apis)


def analyze_pe_file(file_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Perform comprehensive PE file analysis.
    
    Args:
        file_path: Path to PE file to analyze
        
    Returns:
        Dictionary containing all PE features
        
    Raises:
        ValueError: If file is not a valid PE file
    """
    if not PEFILE_AVAILABLE:
        return _analyze_pe_fallback(file_path)
    
    logger.info(f"Analyzing PE file: {file_path}")
    
    try:
        pe = pefile.PE(str(file_path))
    except pefile.PEFormatError as e:
        logger.error(f"Invalid PE file: {e}")
        raise ValueError(f"Not a valid PE file: {e}")
    
    features = {}
    
    # Basic header information
    features.update(_extract_header_features(pe))
    
    # Section analysis
    features.update(_extract_section_features(pe))
    
    # Import analysis
    features.update(_extract_import_features(pe))
    
    # Export analysis
    features.update(_extract_export_features(pe))
    
    # Additional characteristics
    features.update(_extract_additional_features(pe))
    
    pe.close()
    
    logger.info(f"PE analysis complete - {len(features)} features extracted")
    return features


def _extract_header_features(pe) -> Dict[str, Any]:
    """Extract features from PE headers."""
    features = {}
    
    # Machine type
    features["machine_type"] = pe.FILE_HEADER.Machine
    features["is_64bit"] = 1 if pe.FILE_HEADER.Machine == 0x8664 else 0
    
    # Timestamps
    features["timestamp"] = pe.FILE_HEADER.TimeDateStamp
    
    # Number of sections
    features["num_sections"] = pe.FILE_HEADER.NumberOfSections
    
    # Characteristics
    features["is_dll"] = 1 if pe.FILE_HEADER.Characteristics & 0x2000 else 0
    features["is_executable"] = 1 if pe.FILE_HEADER.Characteristics & 0x0002 else 0
    
    # Optional header
    if hasattr(pe, "OPTIONAL_HEADER"):
        features["entry_point"] = pe.OPTIONAL_HEADER.AddressOfEntryPoint
        features["image_base"] = pe.OPTIONAL_HEADER.ImageBase
        features["size_of_code"] = pe.OPTIONAL_HEADER.SizeOfCode
        features["size_of_image"] = pe.OPTIONAL_HEADER.SizeOfImage
        features["size_of_headers"] = pe.OPTIONAL_HEADER.SizeOfHeaders
        features["subsystem"] = pe.OPTIONAL_HEADER.Subsystem
        
        # Check for suspicious subsystem values
        features["is_gui"] = 1 if pe.OPTIONAL_HEADER.Subsystem == 2 else 0
        features["is_console"] = 1 if pe.OPTIONAL_HEADER.Subsystem == 3 else 0
    
    return features


def _extract_section_features(pe) -> Dict[str, Any]:
    """Extract features from PE sections."""
    features = {}
    sections = []
    
    total_entropy = 0
    total_raw_size = 0
    total_virtual_size = 0
    executable_sections = 0
    writable_sections = 0
    
    for section in pe.sections:
        try:
            section_name = section.Name.decode('utf-8', errors='ignore').rstrip('\x00')
        except:
            section_name = "unknown"
        
        section_entropy = section.get_entropy()
        raw_size = section.SizeOfRawData
        virtual_size = section.Misc_VirtualSize
        
        # Section characteristics
        is_executable = bool(section.Characteristics & 0x20000000)
        is_writable = bool(section.Characteristics & 0x80000000)
        is_readable = bool(section.Characteristics & 0x40000000)
        
        if is_executable:
            executable_sections += 1
        if is_writable:
            writable_sections += 1
        
        total_entropy += section_entropy * raw_size
        total_raw_size += raw_size
        total_virtual_size += virtual_size
        
        sections.append({
            "name": section_name,
            "entropy": section_entropy,
            "raw_size": raw_size,
            "virtual_size": virtual_size,
            "is_executable": is_executable,
            "is_writable": is_writable
        })
    
    # Aggregate section features
    features["num_executable_sections"] = executable_sections
    features["num_writable_sections"] = writable_sections
    features["total_raw_size"] = total_raw_size
    features["total_virtual_size"] = total_virtual_size
    
    if total_raw_size > 0:
        features["weighted_entropy"] = total_entropy / total_raw_size
    else:
        features["weighted_entropy"] = 0.0
    
    # Check for suspicious section names
    suspicious_names = [".upx", ".aspack", ".packed", ".themida", "UPX0", "UPX1"]
    features["has_suspicious_section"] = any(
        any(sus in s["name"].upper() for sus in suspicious_names)
        for s in sections
    )
    features["has_suspicious_section"] = 1 if features["has_suspicious_section"] else 0
    
    return features


def _extract_import_features(pe) -> Dict[str, Any]:
    """Extract features from import table."""
    features = {}
    
    total_imports = 0
    suspicious_imports = 0
    import_categories = {cat: 0 for cat in SUSPICIOUS_APIS.keys()}
    imported_dlls = []
    
    if hasattr(pe, "DIRECTORY_ENTRY_IMPORT"):
        for entry in pe.DIRECTORY_ENTRY_IMPORT:
            try:
                dll_name = entry.dll.decode('utf-8', errors='ignore')
                imported_dlls.append(dll_name.lower())
            except:
                pass
            
            for imp in entry.imports:
                total_imports += 1
                
                if imp.name:
                    try:
                        func_name = imp.name.decode('utf-8', errors='ignore')
                    except:
                        continue
                    
                    # Check against suspicious APIs
                    if func_name in ALL_SUSPICIOUS_APIS:
                        suspicious_imports += 1
                        
                        # Categorize the import
                        for category, apis in SUSPICIOUS_APIS.items():
                            if func_name in apis:
                                import_categories[category] += 1
    
    features["total_imports"] = total_imports
    features["suspicious_imports"] = suspicious_imports
    features["num_imported_dlls"] = len(imported_dlls)
    
    # Suspicious import ratio
    if total_imports > 0:
        features["suspicious_import_ratio"] = suspicious_imports / total_imports
    else:
        features["suspicious_import_ratio"] = 0.0
    
    # Add category counts
    for category, count in import_categories.items():
        features[f"imports_{category}"] = count
    
    return features


def _extract_export_features(pe) -> Dict[str, Any]:
    """Extract features from export table."""
    features = {}
    
    total_exports = 0
    
    if hasattr(pe, "DIRECTORY_ENTRY_EXPORT"):
        for exp in pe.DIRECTORY_ENTRY_EXPORT.symbols:
            total_exports += 1
    
    features["total_exports"] = total_exports
    features["has_exports"] = 1 if total_exports > 0 else 0
    
    return features


def _extract_additional_features(pe) -> Dict[str, Any]:
    """Extract additional PE characteristics."""
    features = {}
    
    # Check for TLS callbacks (often used by malware)
    features["has_tls"] = 0
    if hasattr(pe, "DIRECTORY_ENTRY_TLS"):
        features["has_tls"] = 1
    
    # Check for resources
    features["has_resources"] = 0
    features["num_resources"] = 0
    if hasattr(pe, "DIRECTORY_ENTRY_RESOURCE"):
        features["has_resources"] = 1
        # Count resources recursively
        def count_resources(entry):
            count = 0
            if hasattr(entry, 'directory'):
                for e in entry.directory.entries:
                    count += count_resources(e)
            else:
                count = 1
            return count
        features["num_resources"] = count_resources(pe.DIRECTORY_ENTRY_RESOURCE)
    
    # Check for debug directory
    features["has_debug"] = 0
    if hasattr(pe, "DIRECTORY_ENTRY_DEBUG"):
        features["has_debug"] = 1
    
    # Check warnings generated during parsing
    features["pe_warnings"] = len(pe.get_warnings())
    
    return features


def _analyze_pe_fallback(file_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Fallback PE analysis when pefile is not available.
    Uses basic byte analysis to extract minimal features.
    """
    logger.warning("Using fallback PE analysis (limited features)")
    
    with open(file_path, "rb") as f:
        data = f.read()
    
    features = {
        "file_size": len(data),
        "is_pe": 0,
        "num_sections": 0,
        "total_imports": 0,
        "suspicious_imports": 0
    }
    
    # Check for PE signature
    if len(data) > 64:
        # DOS header "MZ"
        if data[0:2] == b"MZ":
            # Get PE header offset
            pe_offset = int.from_bytes(data[60:64], 'little')
            if pe_offset + 4 < len(data):
                # Check PE signature "PE\x00\x00"
                if data[pe_offset:pe_offset+4] == b"PE\x00\x00":
                    features["is_pe"] = 1
                    # Number of sections
                    if pe_offset + 6 < len(data):
                        features["num_sections"] = int.from_bytes(
                            data[pe_offset+6:pe_offset+8], 'little'
                        )
    
    return features


def get_pe_feature_vector(file_path: Union[str, Path]) -> Dict[str, float]:
    """
    Extract PE features suitable for ML model input.
    
    Converts all features to numerical values and normalizes as needed.
    
    Args:
        file_path: Path to PE file
        
    Returns:
        Dictionary of numerical features ready for ML pipeline
    """
    try:
        pe_features = analyze_pe_file(file_path)
    except ValueError:
        # Not a valid PE - return empty features
        logger.warning(f"Invalid PE file: {file_path}")
        return _get_empty_pe_features()
    
    # Select and normalize features for ML
    ml_features = {}
    
    # Numerical features (already numeric)
    numeric_keys = [
        "num_sections", "is_dll", "is_executable", "is_64bit",
        "size_of_code", "size_of_image", "num_executable_sections",
        "num_writable_sections", "total_raw_size", "weighted_entropy",
        "has_suspicious_section", "total_imports", "suspicious_imports",
        "suspicious_import_ratio", "total_exports", "has_exports",
        "has_tls", "has_resources", "num_resources", "has_debug",
        "pe_warnings", "imports_process_injection", "imports_keylogging",
        "imports_anti_debug", "imports_persistence", "imports_networking",
        "imports_file_operations", "imports_privilege_escalation", "imports_crypto"
    ]
    
    for key in numeric_keys:
        ml_features[key] = float(pe_features.get(key, 0))
    
    return ml_features


def _get_empty_pe_features() -> Dict[str, float]:
    """Return empty feature vector for non-PE files."""
    return {
        "num_sections": 0.0, "is_dll": 0.0, "is_executable": 0.0, "is_64bit": 0.0,
        "size_of_code": 0.0, "size_of_image": 0.0, "num_executable_sections": 0.0,
        "num_writable_sections": 0.0, "total_raw_size": 0.0, "weighted_entropy": 0.0,
        "has_suspicious_section": 0.0, "total_imports": 0.0, "suspicious_imports": 0.0,
        "suspicious_import_ratio": 0.0, "total_exports": 0.0, "has_exports": 0.0,
        "has_tls": 0.0, "has_resources": 0.0, "num_resources": 0.0, "has_debug": 0.0,
        "pe_warnings": 0.0, "imports_process_injection": 0.0, "imports_keylogging": 0.0,
        "imports_anti_debug": 0.0, "imports_persistence": 0.0, "imports_networking": 0.0,
        "imports_file_operations": 0.0, "imports_privilege_escalation": 0.0, "imports_crypto": 0.0
    }
