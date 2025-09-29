#!/usr/bin/env bash

# Single GPU training script
# Usage: ./scripts/run_train_single_gpu.sh [GPU_ID] [other_args...]
# Example: ./scripts/run_train_single_gpu.sh 0 --dataset ISIC2018

CONFIG=config/default.yaml
GPU_ID=${1:-0}  # Default to GPU 0 if not specified

cd ..

# Shift arguments if first argument is a number (GPU ID)
if [[ $1 =~ ^[0-9]+$ ]]; then
    shift
    echo "Using single GPU: $GPU_ID"
    python -u -m trainers.train_per_dataset --config $CONFIG --single-gpu --gpu-id $GPU_ID "$@"
else
    echo "Using single GPU: 0 (default)"
    python -u -m trainers.train_per_dataset --config $CONFIG --single-gpu "$@"
fi