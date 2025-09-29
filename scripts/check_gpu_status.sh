#!/bin/bash

# GPU Status Checker Script
# This script helps monitor GPU usage and provides recommendations for training

echo "=== GPU Status Check ==="
echo "Current time: $(date)"
echo

# Check if nvidia-smi is available
if ! command -v nvidia-smi &> /dev/null; then
    echo "Error: nvidia-smi not found. Please install NVIDIA drivers."
    exit 1
fi

# Display GPU status
echo "=== Current GPU Usage ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits

echo
echo "=== Detailed Memory Usage ==="
nvidia-smi --query-gpu=index,memory.used,memory.free,memory.total --format=csv,noheader,nounits | while IFS=, read -r gpu_id mem_used mem_free mem_total; do
    mem_used_gb=$(echo "scale=1; $mem_used / 1024" | bc)
    mem_free_gb=$(echo "scale=1; $mem_free / 1024" | bc)
    mem_total_gb=$(echo "scale=1; $mem_total / 1024" | bc)
    usage_percent=$(echo "scale=1; $mem_used * 100 / $mem_total" | bc)
    
    echo "GPU $gpu_id: ${mem_used_gb}GB used / ${mem_total_gb}GB total (${usage_percent}% used, ${mem_free_gb}GB free)"
    
    # Provide recommendations
    if (( $(echo "$mem_free_gb < 8" | bc -l) )); then
        echo "  ⚠️  Warning: Less than 8GB free memory on GPU $gpu_id"
    elif (( $(echo "$mem_free_gb < 12" | bc -l) )); then
        echo "  ⚡ Caution: Limited free memory on GPU $gpu_id (consider single-GPU training)"
    else
        echo "  ✅ Good: Sufficient free memory on GPU $gpu_id"
    fi
done

echo
echo "=== Running Processes ==="
nvidia-smi --query-compute-apps=pid,process_name,gpu_uuid,used_memory --format=csv,noheader,nounits | head -10

echo
echo "=== Training Recommendations ==="
echo "Based on current GPU status:"

# Check if both GPUs have enough memory for multi-GPU training
gpu0_free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
gpu1_free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1 2>/dev/null || echo "0")

gpu0_free_gb=$(echo "scale=1; $gpu0_free / 1024" | bc)
gpu1_free_gb=$(echo "scale=1; $gpu1_free / 1024" | bc)

if (( $(echo "$gpu0_free_gb >= 8 && $gpu1_free_gb >= 8" | bc -l) )); then
    echo "✅ Multi-GPU training recommended:"
    echo "   ./scripts/run_train_multi_gpu.sh"
elif (( $(echo "$gpu0_free_gb >= 8" | bc -l) )); then
    echo "⚡ Single-GPU training on GPU 0 recommended:"
    echo "   ./scripts/run_train_single_gpu.sh 0"
elif (( $(echo "$gpu1_free_gb >= 8" | bc -l) )); then
    echo "⚡ Single-GPU training on GPU 1 recommended:"
    echo "   ./scripts/run_train_single_gpu.sh 1"
else
    echo "⚠️  Warning: Insufficient free memory on both GPUs"
    echo "   Consider waiting or reducing batch size"
    echo "   Current free memory: GPU0=${gpu0_free_gb}GB, GPU1=${gpu1_free_gb}GB"
fi

echo
echo "=== Usage Commands ==="
echo "Check this status again: ./scripts/check_gpu_status.sh"
echo "Multi-GPU training:     ./scripts/run_train_multi_gpu.sh"
echo "Single-GPU training:    ./scripts/run_train_single_gpu.sh [GPU_ID]"
echo "Monitor continuously:   watch -n 5 nvidia-smi"