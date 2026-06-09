#!/usr/bin/env bash
# Phase 2 orchestrator — runs data prep -> train -> evaluate -> handoff.
# Assumes step1_setup_env.sh has already been run once (train_venv + base model present).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
PY="./train_venv/bin/python"

echo "========== STEP 2: prepare data (validation split + kohya layout) =========="
$PY step2_prepare_data.py

echo "========== STEP 3: train LoRA =========="
bash step3_train.sh

echo "========== STEP 4: evaluate (plots, metrics, sample grids) =========="
$PY step4_evaluate.py

echo "========== STEP 5: designate chosen LoRA + write Phase-3 handoff =========="
$PY step5_handoff.py

echo "Phase 2 complete. See output/ (LoRA, stats, samples) and PHASE2_HANDOFF.md."
