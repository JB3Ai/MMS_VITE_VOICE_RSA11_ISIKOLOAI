#!/usr/bin/env python3
"""
convert_mms_tts.py

Meta MMS TTS → Sherpa-ONNX converter with resilient multi-source URL resolution.

Expected output:
    vits-mms-{iso_code}/
    ├── model.onnx
    ├── tokens.txt
    ├── config.json
    └── vocab.txt
"""

import argparse
import collections
import os
import shutil
import subprocess
import sys
import traceback
import tarfile
from pathlib import Path
from typing import Any, Dict

import onnx
import torch


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert Meta MMS TTS models to Sherpa-ONNX format"
    )
    parser.add_argument(
        "--model-id",
        type=str,
        required=True,
        help="Language code or HF-style model id. Examples: nso, zul",
    )
    parser.add_argument(
        "--keep-checkpoint",
        action="store_true",
        help="Keep G_100000.pth after successful ONNX export.",
    )
    return parser.parse_args()


def resolve_iso_code(raw_id: str) -> str:
    raw_id = raw_id.strip()
    if "/" in raw_id or raw_id.startswith("facebook/"):
        return raw_id.split("-")[-1].strip()
    return raw_id


# ---------------------------------------------------------------------
# Download helpers with Fallback Resolution
# ---------------------------------------------------------------------

def strict_download(url: str, output_path: Path) -> bool:
    """
    Attempts to download a file via curl. Returns True on success, 
    False on failure (does not crash, allowing fallback progression).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Run curl with safe exit flags
    res = subprocess.run(
        [
            "curl",
            "--http1.1",
            "-fL",
            "--retry",
            "1",
            "-#",
            url,
            "-o",
            str(output_path),
        ]
    )
    return res.returncode == 0


def download_mms_assets(iso_code: str, working_dir: Path):
    """
    Robust three-tier fallback asset downloader:
      Tier 1: Central facebook/mms-tts repo
      Tier 2: Standalone facebook/mms-tts-{iso_code} repo
      Tier 3: Meta CDN public gzip tarball extraction
    """
    targets = {
        "config.json": 1024,
        "vocab.txt": 100,
        "G_100000.pth": 10_000_000,
    }

    # Verify if we already have valid local assets
    all_present = True
    for filename, min_bytes in targets.items():
        out = working_dir / filename
        if not out.exists() or out.stat().st_size < min_bytes:
            all_present = False
            break

    if all_present:
        print(f"    ℹ️ All assets for '{iso_code}' are already present and verified.")
        return

    # Clear possible corrupted folder states
    for filename in targets.keys():
        out = working_dir / filename
        if out.exists():
            out.unlink()

    print(f"🔍 Resolving CDN sources for '{iso_code}'...")

    # TIER 1: Try Central Hugging Face Model Repository
    success_tier_1 = True
    for filename, min_bytes in targets.items():
        url = f"https://huggingface.co/facebook/mms-tts/resolve/main/models/{iso_code}/{filename}"
        out = working_dir / filename
        print(f"    👉 [Tier 1] Trying central repository for {filename}...")
        if not strict_download(url, out) or out.stat().st_size < min_bytes:
            success_tier_1 = False
            if out.exists():
                out.unlink()
            break

    if success_tier_1:
        print(f"    ✅ Successfully downloaded '{iso_code}' from HF Central Repository.")
        return

    # TIER 2: Try Standalone Hugging Face Repositories
    success_tier_2 = True
    for filename, min_bytes in targets.items():
        url = f"https://huggingface.co/facebook/mms-tts-{iso_code}/resolve/main/{filename}"
        out = working_dir / filename
        print(f"    👉 [Tier 2] Trying standalone repository for {filename}...")
        if not strict_download(url, out) or out.stat().st_size < min_bytes:
            success_tier_2 = False
            if out.exists():
                out.unlink()
            break

    if success_tier_2:
        print(f"    ✅ Successfully downloaded '{iso_code}' from HF Standalone Repository.")
        return

    # TIER 3: Fallback directly to Meta's raw CDN distribution archives
    print(f"    👉 [Tier 3] Falling back to official Meta CDN archive...")
    tar_filename = f"{iso_code}.tar.gz"
    tar_path = working_dir / tar_filename
    cdn_url = f"https://dl.fbaipublicfiles.com/mms/tts/{tar_filename}"

    if strict_download(cdn_url, tar_path) and tar_path.stat().st_size > 10_000_000:
        print(f"    📦 Extracting Meta raw checkpoint tarball for '{iso_code}'...")
        try:
            with tarfile.open(tar_path, "r:gz") as tar:
                tar.extractall(path=working_dir)
            tar_path.unlink()
            
            # Flatten structures if extraction output creates nested layout
            for root, dirs, files in os.walk(str(working_dir)):
                if "config.json" in files and Path(root) != working_dir:
                    for f in files:
                        shutil.move(os.path.join(root, f), str(working_dir / f))
            print(f"    ✅ Successfully resolved assets using Meta CDN.")
            return
        except Exception as e:
            if tar_path.exists():
                tar_path.unlink()
            raise RuntimeError(f"Meta tarball extraction failed: {e}")
    else:
        if tar_path.exists():
            tar_path.unlink()
        raise FileNotFoundError(
            f"❌ Critical Failure: Language '{iso_code}' was not found in any of the public distribution networks."
        )


# ---------------------------------------------------------------------
# MMS source + monotonic_align
# ---------------------------------------------------------------------

def ensure_mms_source_ready(project_root: Path) -> Path:
    mms_dir = project_root / "MMS_Space_Source"

    if not mms_dir.exists():
        print("📥 Cloning Meta MMS source from Hugging Face Space...")
        subprocess.run(
            [
                "git",
                "clone",
                "https://huggingface.co/spaces/mms-meta/MMS",
                str(mms_dir),
            ],
            check=True,
        )
    else:
        print(f"ℹ️ MMS source already exists: {mms_dir}")

    align_dir = mms_dir / "vits" / "monotonic_align"

    if not align_dir.exists():
        raise FileNotFoundError(
            f"monotonic_align directory not found at: {align_dir}"
        )

    core_files = list(align_dir.glob("core*.so"))

    if not core_files:
        print("🧱 Building MMS monotonic_align Cython extension...")
        subprocess.run(
            ["python3", "setup.py", "build"],
            cwd=str(align_dir),
            check=True,
        )

        built_files = list(
            align_dir.glob("build/lib*/vits/monotonic_align/core*.so")
        )

        if not built_files:
            raise RuntimeError(
                "monotonic_align build finished, but no core*.so was found."
            )

        shutil.copy2(built_files[0], align_dir / built_files[0].name)
        print(f"✅ Copied {built_files[0].name} into monotonic_align folder")
    else:
        print("✅ monotonic_align core*.so already built")

    init_file = align_dir / "__init__.py"
    if init_file.exists():
        text = init_file.read_text(encoding="utf-8")
        patched = text.replace(".monotonic_align.core", ".core")
        if patched != text:
            init_file.write_text(patched, encoding="utf-8")
            print("✅ Patched monotonic_align __init__.py import path")

    return mms_dir


def bind_mms_python_paths(mms_dir: