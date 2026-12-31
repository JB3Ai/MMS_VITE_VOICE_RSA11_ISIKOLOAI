# JB³ South African MMS Text-to-Speech Research

**Python experiments and conversion scripts for South African language speech synthesis.**

## Overview
This repository collects scripts for exploring, auditing and converting text-to-speech models, including Meta MMS/VITS-related workflows. It is relevant to JB³ language and education research, including potential use by IsikoloAi.

## What's in the repository
- `compile_all_11_languages.py` — attempts batch model conversion for 11 named South African languages.
- `converter_mms_tts.py` and numbered variants — model conversion experiments.
- `audit_voices.py` — voice auditing script.
- `mms_south_africa.py` and numbered variants — additional speech model experiments.
- `coqui_11_za/` and `sa_official_mms_suite/` — project-specific subdirectories.

The batch script lists English, Xitsonga, isiZulu, isiXhosa, Sepedi, Sesotho, Setswana, Afrikaans, siSwati, Tshivenda and isiNdebele.

## Running safely
This is a **research workspace**, not a packaged, one-command speech service. Read the scripts and their model/download requirements before execution. Some operations can download substantial model files and require suitable Python dependencies, storage and compute resources.

For example, inspect the batch compiler before deciding to run it:

```bash
python -m py_compile compile_all_11_languages.py
```

Syntax compilation does not download or convert models and is not a functional test.

## Status
**Experimental / conversion results unverified.** Script names and intended language coverage do not establish that all models were converted successfully or that speech quality is acceptable.

## JB³ portfolio
JB³ speech and language research with a possible relationship to IsikoloAi and future OS³ components; no completed integration is claimed.

[JB³ project portfolio](https://github.com/JB3Ai/JB3Ai)
