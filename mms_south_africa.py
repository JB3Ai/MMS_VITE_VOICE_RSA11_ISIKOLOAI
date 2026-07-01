#!/usr/bin/env python3
"""
Download the available Meta MMS TTS assets for South African languages.

The official Hugging Face source is facebook/mms-tts. At the time this script
was verified, that repo exposes MMS TTS assets for eng and tso from the South
African language list. Other requested SA language codes are reported clearly
instead of creating tiny broken placeholder files.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi


ZA_LANGUAGES = {
    "zul": "isiZulu",
    "xho": "isiXhosa",
    "nso": "Sepedi",
    "sot": "Sesotho",
    "tsn": "Setswana",
    "afr": "Afrikaans",
    "eng": "English",
    "tso": "Tsonga",
    "ssw": "siSwati",
    "ven": "Tshivenda",
    "nbl": "isiNdebele",
}

REPO_ID = "facebook/mms-tts"
OUTPUT_SUITE_DIR = Path("sa_official_mms_suite")
CONVERTER_SCRIPT = Path(__file__).with_name("converter_mms_tts.py")
REQUIRED_REMOTE_FILES = ("G_100000.pth", "config.json", "vocab.txt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download verified MMS TTS assets for South African languages."
    )
    parser.add_argument(
        "languages",
        nargs="*",
        help="Optional MMS language codes to download, for example: eng tso.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(OUTPUT_SUITE_DIR),
        help="Suite output directory. Default: sa_official_mms_suite",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Redownload files even if valid local copies already exist.",
    )
    parser.add_argument(
        "--include-discriminator",
        action="store_true",
        help="Also download D_100000.pth. Not needed for normal TTS inference.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop at the first unavailable or failed language.",
    )
    return parser.parse_args()


def get_available_language_codes() -> set[str]:
    info = HfApi().model_info(REPO_ID)
    filenames = [sibling.rfilename for sibling in info.siblings]
    available: set[str] = set()

    for name in filenames:
        parts = name.split("/")
        if len(parts) == 3 and parts[0] == "full_models":
            available.add(parts[1])

    return available


def language_codes_from_args(args: argparse.Namespace) -> list[str]:
    requested = [code.lower().strip() for code in args.languages if code.strip()]
    if not requested:
        return list(ZA_LANGUAGES)

    unknown = [code for code in requested if code not in ZA_LANGUAGES]
    if unknown:
        raise SystemExit(
            "Unknown South African MMS language code(s): "
            + ", ".join(sorted(unknown))
        )

    return requested


def has_required_local_files(target_dir: Path, include_discriminator: bool) -> bool:
    checks = {
        "G_100000.pth": 10_000_000,
        "config.json": 1000,
        "vocab.txt": 10,
        "tokens.txt": 10,
    }
    if include_discriminator:
        checks["D_100000.pth"] = 10_000_000

    return all(
        (target_dir / name).exists() and (target_dir / name).stat().st_size >= min_size
        for name, min_size in checks.items()
    )


def run_converter(iso_code: str, output_dir: Path, args: argparse.Namespace) -> bool:
    command = [
        sys.executable,
        str(CONVERTER_SCRIPT),
        "--model-id",
        iso_code,
        "--output-root",
        str(output_dir),
    ]

    if args.force:
        command.append("--force")
    if args.include_discriminator:
        command.append("--include-discriminator")

    completed = subprocess.run(command)
    return completed.returncode == 0


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not CONVERTER_SCRIPT.exists():
        print(f"ERROR: Converter script not found: {CONVERTER_SCRIPT}")
        return 2

    requested_codes = language_codes_from_args(args)

    print(f"Checking live Hugging Face file list for {REPO_ID}...")
    available_codes = get_available_language_codes()

    downloaded: list[str] = []
    skipped_existing: list[str] = []
    unavailable: list[str] = []
    failed: list[str] = []

    for iso_code in requested_codes:
        local_name = ZA_LANGUAGES[iso_code]
        target_dir = output_dir / f"vits-mms-{iso_code}"

        print("")
        print(f"Processing {local_name} ({iso_code})")

        if iso_code not in available_codes:
            print(
                f"SKIP: {REPO_ID} does not currently expose full_models/{iso_code}/."
            )
            unavailable.append(iso_code)
            if args.fail_fast:
                break
            continue

        if not args.force and has_required_local_files(target_dir, args.include_discriminator):
            print(f"OK: Existing files already verified in {target_dir}")
            skipped_existing.append(iso_code)
            continue

        if run_converter(iso_code, output_dir, args):
            downloaded.append(iso_code)
        else:
            failed.append(iso_code)
            if args.fail_fast:
                break

    print("")
    print("Summary")
    print(f"  Downloaded: {', '.join(downloaded) if downloaded else 'none'}")
    print(f"  Already OK: {', '.join(skipped_existing) if skipped_existing else 'none'}")
    print(f"  Unavailable on {REPO_ID}: {', '.join(unavailable) if unavailable else 'none'}")
    print(f"  Failed: {', '.join(failed) if failed else 'none'}")
    print(f"  Output: {output_dir.resolve()}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
