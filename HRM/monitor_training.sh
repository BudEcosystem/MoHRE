#!/bin/bash

echo "Monitoring HRM training progress..."
echo "=================================="

while true; do
    # Check if process is still running
    if ! ps aux | grep -q "[p]ython pretrain.py"; then
        echo "Training process has stopped."
        break
    fi
    
    # Get current progress
    PROGRESS=$(tail -1 full_training_small.log | grep -oE '[0-9]+/[0-9]+' | head -1)
    SPEED=$(tail -1 full_training_small.log | grep -oE '[0-9]+\.[0-9]+s/it' | head -1)
    
    # Check for evaluation
    if grep -q "DEBUG] Starting evaluation" full_training_small.log | tail -10; then
        echo "[$(date '+%H:%M:%S')] EVALUATION PHASE"
        EVAL_BATCH=$(grep "DEBUG] Evaluating set" full_training_small.log | tail -1)
        echo "  $EVAL_BATCH"
    else
        echo "[$(date '+%H:%M:%S')] Progress: $PROGRESS | Speed: $SPEED"
    fi
    
    # Check for any errors
    if grep -q "Error\|Exception\|Traceback" full_training_small.log | tail -20; then
        echo "WARNING: Error detected in training log!"
    fi
    
    sleep 30
done

echo "Training completed or stopped."
echo "Final log tail:"
tail -20 full_training_small.log