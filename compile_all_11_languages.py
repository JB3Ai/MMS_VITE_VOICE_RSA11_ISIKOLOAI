#!/usr/bin/env python3
"""
compile_all_11_languages.py

Batch compiler for all 11 South African languages.
Attempts to download and compile each language model from available sources.
Reports success/failure for each language and generates a summary.
"""

import subprocess
import sys
from pathlib import Path
from datetime import datetime


ZA_LANGUAGES = {
    "eng": "English",
    "tso": "Xitsonga",
    "zul": "isiZulu",
    "xho": "isiXhosa",
    "nso": "Sepedi",
    "sot": "Sesotho",
    "tsn": "Setswana",
    "afr": "Afrikaans",
    "ssw": "siSwati",
    "ven": "Tshivenda",
    "nbl": "isiNdebele",
}

OUTPUT_SUITE_DIR = Path("sa_official_mms_suite")
CONVERT_SCRIPT = Path("converter_mms_tts.py")

# Track compilation results
results = {
    "success": [],
    "failed": [],
    "skipped": [],
}


def check_already_compiled(lang_code: str) -> bool:
    """Check if a language model is already compiled in the suite."""
    model_dir = OUTPUT_SUITE_DIR / f"vits-mms-{lang_code}"
    onnx_path = model_dir / "model.onnx"
    
    # Accept either ONNX or PyTorch checkpoint as valid
    has_onnx = onnx_path.exists() and onnx_path.stat().st_size > 5_000_000
    has_pth = (model_dir / "G_100000.pth").exists()
    
    return has_onnx or has_pth


def compile_language(lang_code: str, lang_name: str) -> bool:
    """Attempt to compile a single language model."""
    print(f"\n{'='*70}")
    print(f"🔄 Processing: {lang_name} ({lang_code.upper()})")
    print(f"{'='*70}")
    
    model_id = f"facebook/mms-tts-{lang_code}"
    
    try:
        # Run conversion script with timeout
        result = subprocess.run(
            [sys.executable, str(CONVERT_SCRIPT), "--model-id", model_id],
            timeout=600,  # 10 minute timeout per language
            capture_output=False
        )
        
        if result.returncode == 0:
            print(f"✅ SUCCESS: {lang_name} ({lang_code.upper()}) compiled")
            return True
        else:
            print(f"❌ FAILED: {lang_name} ({lang_code.upper()}) - converter exited with code {result.returncode}")
            return False
            
    except subprocess.TimeoutExpired:
        print(f"⏱️  TIMEOUT: {lang_name} ({lang_code.upper()}) - download exceeded 10 minutes")
        return False
    except Exception as e:
        print(f"❌ ERROR: {lang_name} ({lang_code.upper()}) - {str(e)}")
        return False


def main():
    print("\n" + "="*70)
    print("🇿🇦 MMS SOUTH AFRICA - 11 LANGUAGE BATCH COMPILER")
    print("="*70)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    for lang_code, lang_name in ZA_LANGUAGES.items():
        # Check if already compiled
        if check_already_compiled(lang_code):
            print(f"⏭️  SKIPPED: {lang_name} ({lang_code.upper()}) - already compiled")
            results["skipped"].append(lang_code)
            continue
        
        # Attempt compilation
        if compile_language(lang_code, lang_name):
            results["success"].append(lang_code)
        else:
            results["failed"].append(lang_code)
    
    # Print summary
    print("\n" + "="*70)
    print("📊 COMPILATION SUMMARY")
    print("="*70)
    
    print(f"\n✅ SUCCESSFULLY COMPILED ({len(results['success'])}):")
    for code in results["success"]:
        print(f"   • {code.upper()}: {ZA_LANGUAGES[code]}")
    
    print(f"\n⏭️  ALREADY COMPILED/SKIPPED ({len(results['skipped'])}):")
    for code in results["skipped"]:
        print(f"   • {code.upper()}: {ZA_LANGUAGES[code]}")
    
    if results["failed"]:
        print(f"\n❌ FAILED TO COMPILE ({len(results['failed'])}):")
        for code in results["failed"]:
            print(f"   • {code.upper()}: {ZA_LANGUAGES[code]}")
        print("\n⚠️  ACTION: These languages may not be available in facebook/mms-tts repo.")
        print("   Try checking Hugging Face for alternative model sources.")
    
    total_ready = len(results["success"]) + len(results["skipped"])
    print(f"\n📈 TOTAL LANGUAGES READY FOR SYNTHESIS: {total_ready}/11")
    print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    return len(results["failed"]) == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
