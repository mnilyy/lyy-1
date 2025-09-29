#!/usr/bin/env python3
"""
Safe Training Script
Automatically checks GPU status and selects the best training configuration
"""

import subprocess
import sys
import time
import argparse

def run_command(cmd):
    """Run shell command and return output"""
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        return result.returncode == 0, result.stdout.strip(), result.stderr.strip()
    except Exception as e:
        return False, "", str(e)

def get_gpu_memory():
    """Get GPU memory information"""
    success, output, error = run_command("nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits")
    if not success:
        print(f"Error getting GPU info: {error}")
        return {}
    
    gpu_memory = {}
    for line in output.split('\n'):
        if line.strip():
            parts = line.split(',')
            if len(parts) == 2:
                gpu_id = int(parts[0].strip())
                free_memory_mb = int(parts[1].strip())
                free_memory_gb = free_memory_mb / 1024
                gpu_memory[gpu_id] = free_memory_gb
    
    return gpu_memory

def check_training_feasibility(min_memory_gb=8):
    """Check which training mode is feasible"""
    gpu_memory = get_gpu_memory()
    
    if not gpu_memory:
        return "cpu", None, "No GPU information available"
    
    print("=== GPU Memory Status ===")
    for gpu_id, free_gb in gpu_memory.items():
        status = "✅ Good" if free_gb >= min_memory_gb else "⚠️ Insufficient"
        print(f"GPU {gpu_id}: {free_gb:.1f}GB free ({status})")
    
    # Check for multi-GPU training
    suitable_gpus = [gpu_id for gpu_id, free_gb in gpu_memory.items() if free_gb >= min_memory_gb]
    
    if len(suitable_gpus) >= 2:
        return "multi_gpu", suitable_gpus, f"Multi-GPU training available on GPUs: {suitable_gpus}"
    elif len(suitable_gpus) == 1:
        return "single_gpu", suitable_gpus[0], f"Single-GPU training available on GPU {suitable_gpus[0]}"
    else:
        return "wait", None, f"No GPU has sufficient memory (required: {min_memory_gb}GB)"

def wait_for_memory(min_memory_gb=8, check_interval=30, max_wait_time=1800):
    """Wait for sufficient GPU memory to become available"""
    print(f"Waiting for sufficient GPU memory ({min_memory_gb}GB)...")
    print(f"Will check every {check_interval} seconds (max wait: {max_wait_time/60:.1f} minutes)")
    
    start_time = time.time()
    while time.time() - start_time < max_wait_time:
        mode, device_info, message = check_training_feasibility(min_memory_gb)
        
        if mode in ["multi_gpu", "single_gpu"]:
            print(f"✅ Memory available! {message}")
            return mode, device_info
        
        elapsed = time.time() - start_time
        remaining = max_wait_time - elapsed
        print(f"⏳ Still waiting... ({elapsed/60:.1f}min elapsed, {remaining/60:.1f}min remaining)")
        time.sleep(check_interval)
    
    print("⚠️ Timeout waiting for sufficient GPU memory")
    return "timeout", None

def main():
    parser = argparse.ArgumentParser(description="Safe training with automatic GPU management")
    parser.add_argument("--config", default="config/default.yaml", help="Config file path")
    parser.add_argument("--dataset", help="Specific dataset to train on")
    parser.add_argument("--min-memory", type=float, default=8.0, help="Minimum GPU memory required (GB)")
    parser.add_argument("--wait", action="store_true", help="Wait for sufficient memory if not available")
    parser.add_argument("--max-wait", type=int, default=1800, help="Maximum wait time in seconds")
    parser.add_argument("--force-single", action="store_true", help="Force single-GPU training")
    parser.add_argument("--gpu-id", type=int, help="Specific GPU ID for single-GPU training")
    
    args = parser.parse_args()
    
    print("=== Safe Training Script ===")
    print(f"Config: {args.config}")
    print(f"Minimum memory required: {args.min_memory}GB")
    
    # Check current GPU status
    mode, device_info, message = check_training_feasibility(args.min_memory)
    print(f"\n{message}")
    
    # Handle insufficient memory
    if mode == "wait":
        if args.wait:
            mode, device_info = wait_for_memory(args.min_memory, max_wait_time=args.max_wait)
            if mode == "timeout":
                print("❌ Training aborted due to timeout")
                return 1
        else:
            print("❌ Training aborted due to insufficient memory")
            print("💡 Use --wait flag to wait for memory to become available")
            return 1
    
    # Prepare training command
    base_cmd = f"python -m trainers.train_per_dataset --config {args.config}"
    
    if args.dataset:
        base_cmd += f" --dataset {args.dataset}"
    
    # Determine training mode
    if args.force_single or mode == "single_gpu":
        gpu_id = args.gpu_id if args.gpu_id is not None else device_info
        train_cmd = f"{base_cmd} --single-gpu --gpu-id {gpu_id}"
        print(f"\n🚀 Starting single-GPU training on GPU {gpu_id}")
    elif mode == "multi_gpu":
        train_cmd = base_cmd
        print(f"\n🚀 Starting multi-GPU training on GPUs: {device_info}")
    else:
        print("❌ Unable to determine training configuration")
        return 1
    
    print(f"Command: {train_cmd}")
    
    # Execute training
    try:
        result = subprocess.run(train_cmd, shell=True)
        return result.returncode
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user")
        return 130
    except Exception as e:
        print(f"❌ Training failed: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main())