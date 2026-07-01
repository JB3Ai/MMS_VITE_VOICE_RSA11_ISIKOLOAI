#!/usr/bin/env python3
"""
Download one Meta MMS TTS language from Hugging Face.

This script downloads the official raw MMS TTS files from:

    facebook/mms-tts/full_models/{iso_code}/

It writes them into:

    sa_official_mms_suite/vits-mms-{iso_code}/

The Hugging Face repo stores the model checkpoint as G_100000.pth. It is not an
ONNX file. If an ONNX file already exists locally, this script leaves it alone.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError


REPO_ID = "facebook/mms-tts"
REQUIRED_FILES = {
    "G_100000.pth": 10_000_000,
    "config.json": 1_000,
    "vocab.txt": 10,
}
OPTIONAL_FILES = {
    "D_100000.pth": 10_000_000,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download official Meta MMS TTS assets for one language."
    )
    parser.add_argument(
        "--model-id",
        required=True,
        help="MMS code or model id, for example: tso, eng, facebook/mms-tts-tso.",
    )
    parser.add_argument(
        "--output-root",
        default="sa_official_mms_suite",
        help="Output root directory. Default: sa_official_mms_suite",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Redownload even when a valid local file already exists.",
    )
    parser.add_argument(
        "--include-discriminator",
        action="store_true",
        help="Also download D_100000.pth. Not needed for normal TTS inference.",
    )
    return parser.parse_args()


def resolve_iso_code(raw_model_id: str) -> str:
    value = raw_model_id.strip().strip("/")

    if value.startswith("facebook/mms-tts-"):
        return value.rsplit("-", 1)[-1].lower()

    if value.startswith("facebook/mms-tts/full_models/"):
        return value.split("/")[-1].lower()

    if "/" in value:
        value = value.rsplit("/", 1)[-1]

    if value.startswith("mms-tts-"):
        value = value.rsplit("-", 1)[-1]

    return value.lower()


def remote_language_exists(iso_code: str) -> bool:
    info = HfApi().model_info(REPO_ID)
    required = {
        f"full_models/{iso_code}/G_100000.pth",
        f"full_models/{iso_code}/config.json",
        f"full_models/{iso_code}/vocab.txt",
    }
    available = {sibling.rfilename for sibling in info.siblings}
    return required.issubset(available)


def valid_file(path: Path, min_size: int) -> bool:
    return path.exists() and path.stat().st_size >= min_size


def download_file(
    iso_code: str,
    filename: str,
    target_dir: Path,
    min_size: int,
    force: bool,
) -> Path:
    destination = target_dir / filename

    if not force and valid_file(destination, min_size):
        print(f"OK: {destination.name} already exists ({destination.stat().st_size} bytes)")
        return destination

    if destination.exists():
        destination.unlink()

    print(f"Downloading full_models/{iso_code}/{filename} ...")
    cached_path = Path(
        hf_hub_download(
            repo_id=REPO_ID,
            subfolder=f"full_models/{iso_code}",
            filename=filename,
            force_download=force,
        )
    )

    target_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cached_path, destination)

    if not valid_file(destination, min_size):
        if destination.exists():
            destination.unlink()
        raise RuntimeError(
            f"Downloaded {filename}, but it is smaller than expected: {min_size} bytes"
        )

    print(f"OK: saved {destination} ({destination.stat().st_size} bytes)")
    return destination


def write_tokens_from_vocab(vocab_path: Path, tokens_path: Path, force: bool) -> None:
    if not force and valid_file(tokens_path, 10):
        print(f"OK: {tokens_path.name} already exists ({tokens_path.stat().st_size} bytes)")
        return

    symbols = [
        line.strip()
        for line in vocab_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    lines: list[str] = []
    for idx, symbol in enumerate(symbols):
        lines.append(f"{symbol} {idx}")
        upper = symbol.upper()
        if upper != symbol:
            lines.append(f"{upper} {idx}")

    tokens_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"OK: generated {tokens_path} from {vocab_path.name}")


def write_manifest(target_dir: Path, iso_code: str, files: list[str]) -> None:
    manifest = {
        "source_repo": REPO_ID,
        "source_subfolder": f"full_models/{iso_code}",
        "language_code": iso_code,
        "downloaded_files": files,
        "notes": [
            "G_100000.pth is the official Meta MMS TTS checkpoint.",
            "This script does not convert the checkpoint to ONNX.",
            "tokens.txt is generated from vocab.txt for downstream tooling.",
        ],
    }
    (target_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    iso_code = resolve_iso_code(args.model_id)
    output_root = Path(args.output_root)
    target_dir = output_root / f"vits-mms-{iso_code}"

    print(f"Resolved language code: {iso_code}")
    print(f"Output directory: {target_dir}")

    try:
        if not remote_language_exists(iso_code):
            print(
                f"ERROR: {REPO_ID} does not expose required files under "
                f"full_models/{iso_code}/"
            )
            return 1

        files_to_download = dict(REQUIRED_FILES)
        if args.include_discriminator:
            files_to_download.update(OPTIONAL_FILES)

        downloaded_files: list[str] = []
        for filename, min_size in files_to_download.items():
            download_file(
                iso_code=iso_code,
                filename=filename,
                target_dir=target_dir,
                min_size=min_size,
                force=args.force,
            )
            downloaded_files.append(filename)

        write_tokens_from_vocab(
            target_dir / "vocab.txt",
            target_dir / "tokens.txt",
            force=args.force,
        )
        write_manifest(target_dir, iso_code, downloaded_files + ["tokens.txt"])

    except (EntryNotFoundError, RepositoryNotFoundError) as exc:
        print(f"ERROR: Hugging Face asset not found: {exc}")
        return 1
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 1

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
