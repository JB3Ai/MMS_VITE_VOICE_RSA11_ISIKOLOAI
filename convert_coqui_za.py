#!/usr/bin/env python3
"""
convert_coqui_za.py
Compiles the unified 11-language South African Coqui VITS checkpoint into
an optimized, hardware-agnostic Sherpa-ONNX graph and token dictionary.
"""

import collections
import json
import os
import shutil
from pathlib import Path
import onnx
import torch

def add_meta_data(filename: str, meta_data: dict):
    """Appends metadata properties to the exported ONNX graph."""
    model = onnx.load(filename)
    # Clear old tracking variables to avoid duplicates if re-running
    del model.metadata_props[:]
    for key, value in meta_data.items():
        meta = model.metadata_props.add()
        meta.key = key
        meta.value = str(value)
    onnx.save(model, filename)

def stage_config_references(config_path: Path):
    """Create the relative files that Coqui's config expects."""
    config_data = json.loads(config_path.read_text(encoding="utf-8"))

    reference_map = {
        "speakers_file": "model_speakers.pth",
        "language_ids_file": "language_ids.json",
    }

    for config_key, local_filename in reference_map.items():
        configured_path = config_data.get(config_key) or config_data.get("model_args", {}).get(config_key)
        if not configured_path:
            continue

        source = Path(local_filename)
        destination = Path(configured_path)

        if not source.exists():
            raise FileNotFoundError(f"Required local file is missing: {source}")

        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        print(f"Staged {source} -> {destination}")

def export_onnx_with_legacy_torch_path(vits, output_path: str):
    """Run Coqui's exporter while forcing PyTorch's legacy ONNX path."""
    original_export = torch.onnx.export

    def export_with_dynamo_disabled(*args, **kwargs):
        kwargs.setdefault("dynamo", False)
        return original_export(*args, **kwargs)

    torch.onnx.export = export_with_dynamo_disabled
    try:
        vits.export_onnx(output_path=output_path, verbose=False)
    finally:
        torch.onnx.export = original_export

def main():
    print("Initializing Coqui 11-ZA Production Speech Compiler...")

    # 1. Target the local working context files
    local_target_dir = Path("coqui_11_za")
    local_target_dir.mkdir(exist_ok=True)

    cache_dir = Path(r"C:\Users\jono\.cache\huggingface\hub\models--guymandude--South-African-TTS-11-Vits\snapshots\49e1597eadde5589f3eaa26d7b132110435020c1")
    
    if cache_dir.exists():
        print("Staging framework checkpoint files out of cache directory...")
        required_files = ["config.json", "language_ids.json", "model_speakers.pth", "vits_11_ZA_model.pth"]
        for filename in required_files:
            src = cache_dir / filename
            dst = local_target_dir / filename
            if src.exists() and not dst.exists():
                shutil.copy2(str(src), str(dst))

    # Shift execution scope inside the staging area to resolve implicit local dependencies
    original_cwd = os.getcwd()
    os.chdir(local_target_dir)

    try:
        from TTS.tts.configs.vits_config import VitsConfig
        from TTS.tts.models.vits import Vits
    except ImportError:
        print("ERROR: Core framework missing. Execute: pip install coqui-tts")
        os.chdir(original_cwd)
        return

    # 2. Initialize Model Architecture via Coqui Configurations
    print("Building network tracking matrix layers...")
    config = VitsConfig()
    config.load_json("config.json")
    stage_config_references(Path("config.json"))
    
    # Instantiate the architecture mapping engine
    vits = Vits.init_from_config(config)
    
    # Assert network states to ensure phoneme pipeline passes directly to character maps
    assert vits.config.use_phonemes is False, "Model must be character-driven."
    
    print("Unpacking system state tensors from vits_11_ZA_model.pth...")
    vits.load_checkpoint(config, "vits_11_ZA_model.pth", eval=True)

    # 3. Export to Hardware-Agnostic ONNX directly via Coqui's built-in exporter
    print("Running native Coqui ONNX transpilation sequence...")
    export_onnx_with_legacy_torch_path(vits, output_path="model.onnx")

    # 4. Generate the Authentic tokens.txt file directly from the active tokenizer mapping
    print("Compiling vocabulary token map structures...")
    char_to_id = vits.tokenizer.characters._char_to_id
    all_upper_tokens = [i.upper() for i in char_to_id.keys()]
    duplicate = set(
        item for item, count in collections.Counter(all_upper_tokens).items() if count > 1
    )

    with open("tokens.txt", "w", encoding="utf-8") as f_out:
        for token, idx in char_to_id.items():
            f_out.write(f"{token} {idx}\n")
            # Inject uppercase single character options safely where duplicates aren't present
            if (
                token not in ("<PAD>", "<EOS>", "<BOS>", "<BLNK>")
                and token.lower() != token.upper()
                and len(token.upper()) == 1
                and token.upper() not in duplicate
            ):
                f_out.write(f"{token.upper()} {idx}\n")

    # 5. Injection of Meta Parameters for Sherpa-ONNX Runtime Engines
    print("Applying runtime environment tracking headers...")
    meta_payload = {
        "model_type": "vits",
        "comment": "coqui",  # Tells sherpa-onnx to parse using Coqui tensor layout rules
        "frontend": "characters",
        "add_blank": int(vits.config.add_blank),
        "blank_id": vits.tokenizer.characters.blank_id,
        "n_speakers": vits.config.model_args.num_speakers,
        "use_eos_bos": int(vits.tokenizer.use_eos_bos),
        "bos_id": vits.tokenizer.characters.bos_id,
        "eos_id": vits.tokenizer.characters.eos_id,
        "pad_id": vits.tokenizer.characters.pad_id,
        "sample_rate": int(vits.ap.sample_rate),
    }
    
    print("   Meta Parameters Verified:")
    for k, v in meta_payload.items():
        print(f"     -> {k} = {v}")

    add_meta_data(filename="model.onnx", meta_data=meta_payload)
    
    # Restore file tracking directory structure
    os.chdir(original_cwd)
    print("\nSuccess! Output assets successfully compiled inside: ./coqui_11_za\n")

if __name__ == "__main__":
    main()
