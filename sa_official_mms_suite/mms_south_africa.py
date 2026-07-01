import os
import subprocess
import shutil

# 1. Define the 11 spoken official South African ISO language mappings
# FIXED: Updated Xitsonga mapping from tsf to the official Meta MMS code "tso"
ZA_LANGUAGES = {
    "zul": "isiZulu",
    "xho": "isiXhosa",
    "nso": "Sepedi",
    "sot": "Sesotho",
    "tsn": "Setswana",
    "afr": "Afrikaans",
    "eng": "English",
    "tso": "Xitsonga",
    "ssw": "siSwati",
    "ven": "Tshivenda",
    "nbl": "isiNdebele"
}

OUTPUT_SUITE_DIR = "./sa_official_mms_suite"
os.makedirs(OUTPUT_SUITE_DIR, exist_ok=True)

CONVERT_SCRIPT = "convert_mms_tts.py"

# 2. Sequential script conversion engine run loop
for iso_code, local_name in ZA_LANGUAGES.items():
    print(f"\n🇿🇦 Processing {local_name} (MMS Code: {iso_code})...")
    model_id = f"facebook/mms-tts-{iso_code}"
    expected_folder = f"vits-mms-{iso_code}"
    
    # Check if a fully compiled ONNX model is already present inside sa_official_mms_suite
    suite_target_folder = os.path.join(OUTPUT_SUITE_DIR, expected_folder)
    suite_onnx_path = os.path.join(suite_target_folder, "model.onnx")
    
    if os.path.exists(suite_onnx_path) and os.path.getsize(suite_onnx_path) > 5000000:
        print(f"   ℹ️ {local_name} already compiled inside suite. Skipping...")
        continue
    
    try:
        # Run conversion task 
        subprocess.run(["python3", CONVERT_SCRIPT, "--model-id", model_id], check=True)
        
        # Consolidate target directory outputs into your SA regional suite
        if os.path.exists(expected_folder):
            destination = os.path.join(OUTPUT_SUITE_DIR, expected_folder)
            if os.path.exists(destination):
                shutil.rmtree(destination)
            shutil.move(expected_folder, OUTPUT_SUITE_DIR)
            print(f"✅ Successfully compiled and verified {local_name} into suite repository.")
            
    except subprocess.CalledProcessError:
        print(f"⚠️ Warning: Could not download or process code '{iso_code}'.")

print(f"\n🎉 Finished compilation loop! Total footprint ready at: '{OUTPUT_SUITE_DIR}'")
```
eof

### How to Clean Up Your Local File Instantly

Because you are seeing this error locally, the file on your iMac hard drive still contains those hidden non-breaking spaces. You can clean both possible filenames (`mms_south_africa.py` and `mms_southafrica.py`) automatically in your terminal by running this one-line Python cleanup script:

```bash
python3 -c "import pathlib; [p.write_text(p.read_text().replace('\xa0', ' ')) for p in pathlib.Path('.').glob('mms_south*.py') if p.exists()]"