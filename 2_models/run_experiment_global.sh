#!/bin/bash

# ==============================================================================
# SECTION 1: GLOBAL GENERALIZATION EXPERIMENT ORCHESTRATOR
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
FOLDS=(2 5 10)
PHASES=("deflating" "inflating")

# Ensure output directory exists relative to the script
mkdir -p "$SCRIPT_DIR/../results/fold_results"

echo "Starting Global Generalization Experiments (Section 1)..."
echo "------------------------------------------------------------------------"

for phase in "${PHASES[@]}"; do
    for k in "${FOLDS[@]}"; do
        echo " [EXECUTING] Phase: $phase | K-Folds: $k (All Models)"
        
        python3 "$SCRIPT_DIR/global_training_crossval.py" \
            --folds "$k" \
            --phase "$phase"
        
        echo " [COMPLETE] Result saved to $SCRIPT_DIR/../results/fold_results/"
        echo "------------------------------------------------------------------------"
    done
done

echo "========================================================================"
echo " EXPERIMENTS FINISHED "
echo " Check '$SCRIPT_DIR/../results/fold_results/' for all detailed results."
echo "========================================================================"
