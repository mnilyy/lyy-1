#!/bin/bash

# Multi-GPU training script
# This script runs training with multiple GPUs (0 and 1) by default

CONFIG=${1:-config/default.yaml}

echo "Starting multi-GPU training with config: $CONFIG"
echo "Using GPUs: 0, 1"

cd ..
python -u -m trainers.train_per_dataset --config $CONFIG "$@"