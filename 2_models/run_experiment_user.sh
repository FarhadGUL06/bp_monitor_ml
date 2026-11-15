#!/bin/bash

# ==============================================================================
# SECTION 2: HYBRID PERSONALIZATION EXPERIMENT ORCHESTRATOR
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODELS=("rf" "xgboost" "mlp" "cnn")
NTRAINS=(1 3 5)
FOLDS=(10)
PHASES=("inflating")

# Ensure output directory exists relative to the script
mkdir -p "$SCRIPT_DIR/../results/fold_results"

echo "Starting Hybrid Personalization Experiments (Section 2)..."
echo "------------------------------------------------------------------------"

for phase in "${PHASES[@]}"; do
    for k in "${FOLDS[@]}"; do
        for n in "${NTRAINS[@]}"; do
            for model in "${MODELS[@]}"; do
                echo " [EXECUTING] Phase: $phase | K-Folds: $k | N-Calibration: $n | Model: $model"
                
                python3 "$SCRIPT_DIR/user_training_oof.py" \
                    --model "$model" \
                    --phase "$phase" \
                    --ntrain "$n" \
                    --folds "$k"
                
                echo " [COMPLETE] Result saved to $SCRIPT_DIR/../results/fold_results/"
                echo "------------------------------------------------------------------------"
            done
        done
    done
done

echo "========================================================================"
echo " EXPERIMENTS FINISHED "
echo " Check '$SCRIPT_DIR/../results/fold_results/' for all detailed results."
echo "========================================================================"
