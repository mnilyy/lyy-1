#!/usr/bin/env bash

# Default configuration
CONFIG=config/default.yaml

# Usage examples:
# ./scripts/run_train.sh                           # Multi-GPU training (default)
# ./scripts/run_train.sh --single-gpu              # Single GPU training (GPU 0)
# ./scripts/run_train.sh --single-gpu --gpu-id 1   # Single GPU training (GPU 1)
# ./scripts/run_train.sh --dataset ISIC2018        # Train specific dataset with multi-GPU

# Run training with train_per_dataset.py (supports multi-GPU by default)
python -u -m trainers.train_per_dataset --config $CONFIG "$@"
