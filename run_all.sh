#!/bin/bash

export PYTHONPATH=$(pwd)
PYTHON=python3  

CONFIGS=(
    "config/baseline.yaml"
    "config/more_rounds.yaml"
    "config/more_local_epochs.yaml"
    "config/lower_lr.yaml"
    "config/strong_noniid.yaml"
)

echo "=============================================="
echo " Running ALL federated learning experiments"
echo "=============================================="

# ------------------------------
# PHASE 1 — HYPERPARAMETER TESTS
# ------------------------------
for cfg in "${CONFIGS[@]}"; do
    echo ""
    echo "➡️  Starting experiment: $cfg"
    echo "----------------------------------------------"
    
    $PYTHON -m src.main --config "$cfg"

    echo "----------------------------------------------"
    echo "✔ Completed: $cfg"
done

echo ""
echo "=============================================="
echo " Phase 1 Completed — All Hyperparameters Tested"
echo "=============================================="



# ------------------------------
# PHASE 2 — LOO CONTRIBUTION TEST
# ------------------------------

echo ""
echo "=============================================="
echo " Running Phase 2 — LOO Contribution Estimation"
echo " Best hyperparameter = D_lower_lr"
echo "=============================================="
echo ""

$PYTHON -m src.loo_main

echo ""
echo "=============================================="
echo " Phase 2 Completed — LOO Scores Generated"
echo "=============================================="

echo ""
echo "🎉 All experiments finished!"
