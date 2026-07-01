#!/usr/bin/env python3
"""
audit_voices.py
Synthesizes a test matrix to audit voice characteristics across different speaker IDs.
"""

import os
from pathlib import Path
import soundfile as sf
from TTS.tts.configs.vits_config import VitsConfig
from TTS.tts.models.vits import Vits

def main():
    print("🎬 Initializing Audio Audit Suite...")
    
    # Target the converted workspace path context
    working_dir = Path("coqui_11_za")
    config_path = working_dir / "config.json"
    model_path = working_dir / "vits_11_ZA_model.pth"
    output_audit_dir = Path("voice_audit_samples")
    output_audit_dir.mkdir(exist_ok=True)

    # Load configuration structures
    config = VitsConfig()
    config.load_json(str(config_path))
    
    # Initialize neural network layers
    vits = Vits.init_from_config(config)
    vits.load_checkpoint(config, str(model_path), eval=True)

    # Test phrase designed to evaluate phonetics and tonal depth
    test_phrase = "Sawubona mhlaba, this is a local hardware speech test."
    
    # Audit a mix of NCHLT native slots and a few high-quality VCTK slots
    target_speakers = [0, 1, 3, 7, 10, 15, 24, 42, 88]

    print(f"🎵 Synthesizing test wave files into folder: ./{output_audit_dir}...")
    for sid in target_speakers:
        try:
            # Generate the raw audio waveforms
            wav = vits.tts(text=test_phrase, speaker_id=sid)
            
            output_file = output_audit_dir / f"speaker_profile_{sid}.wav"
            sf.write(str(output_file), wav, 16000)
            print(f"   ✅ Exported Speaker Profile {sid:3} -> {output_file.name}")
        except Exception as e:
            print(f"   ❌ Failed to synthesize Speaker ID {sid}: {e}")

    print("\n🎉 Audit matrix complete! Open the files on your machine to hear the voice characteristics.")

if __name__ == "__main__":
    main()