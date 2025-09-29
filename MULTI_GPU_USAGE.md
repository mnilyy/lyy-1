# Multi-GPU Training Usage Guide

## 概述

本项目支持多GPU和单GPU训练，并提供了智能的GPU资源管理功能，可以自动检测GPU显存使用情况，避免因显存不足导致的训练失败。

## GPU资源管理功能

### 自动显存检查
- 训练前自动检查每个GPU的可用显存
- 默认要求每个GPU至少有8GB可用显存
- 如果显存不足，会自动降级到单GPU训练或提示用户等待

### 智能训练模式选择
- **多GPU训练**: 当多个GPU都有足够显存时自动启用
- **单GPU训练**: 当只有一个GPU有足够显存时自动降级
- **训练中止**: 当所有GPU显存都不足时，提供明确的解决建议

## 配置文件

### config/default.yaml 关键配置

```yaml
# GPU显存管理
min_gpu_memory_gb: 8  # 最小所需GPU显存(GB)

# 多GPU配置
multi_gpu:
  enabled: true
  device_ids: [0, 1]  # 使用的GPU设备ID列表

# 单GPU配置(备用)
single_gpu:
  device_id: 0  # 单GPU训练时的默认设备ID
```

## 使用方法

### 1. 智能安全训练 (推荐)

```bash
# 自动检测最佳训练配置
./scripts/safe_train.py --config config/default.yaml

# 强制单GPU训练
./scripts/safe_train.py --config config/default.yaml --force-single --gpu-id 0

# 等待GPU显存释放后开始训练
./scripts/safe_train.py --config config/default.yaml --wait

# 指定最小显存要求
./scripts/safe_train.py --config config/default.yaml --min-memory 10.0
```

### 2. 传统训练脚本

```bash
# 多GPU训练 (使用GPU 0和1)
./scripts/run_train_multi_gpu.sh

# 单GPU训练 (使用GPU 0)
./scripts/run_train_single_gpu.sh 0

# 单GPU训练 (使用GPU 1)
./scripts/run_train_single_gpu.sh 1
```

### 3. 直接命令行训练

```bash
# 多GPU训练
python -m trainers.train_per_dataset --config config/default.yaml

# 单GPU训练
python -m trainers.train_per_dataset --config config/default.yaml --single-gpu --gpu-id 0

# 训练特定数据集
python -m trainers.train_per_dataset --config config/default.yaml --dataset bladder --single-gpu --gpu-id 1
```

## GPU状态监控

### 检查GPU状态
```bash
# 查看详细GPU状态和训练建议
./scripts/check_gpu_status.sh

# 持续监控GPU使用情况
watch -n 5 nvidia-smi
```

### GPU状态检查脚本输出示例
```
=== GPU Status Check ===
=== Current GPU Usage ===
0, NVIDIA GeForce RTX 4090, 4354, 24564, 5
1, NVIDIA GeForce RTX 4090, 19264, 24564, 79

=== Detailed Memory Usage ===
GPU 0: 4.2GB used / 23.9GB total (17.7% used, 19.3GB free)
  ✅ Good: Sufficient free memory on GPU 0
GPU 1: 18.8GB used / 23.9GB total (78.4% used, 4.8GB free)
  ⚠️  Warning: Less than 8GB free memory on GPU 1

=== Training Recommendations ===
⚡ Single-GPU training on GPU 0 recommended:
   ./scripts/run_train_single_gpu.sh 0
```

## 多用户环境下的最佳实践

### 1. 训练前检查
```bash
# 始终在训练前检查GPU状态
./scripts/check_gpu_status.sh

# 使用安全训练脚本自动处理资源冲突
./scripts/safe_train.py --config config/default.yaml
```

### 2. 资源冲突处理
- **显存不足**: 系统会自动检测并提供解决建议
- **性能竞争**: 优先使用显存充足的GPU
- **训练中断**: 提供明确的错误信息和恢复建议

### 3. 协作策略
- 使用 `./scripts/check_gpu_status.sh` 查看其他用户的GPU使用情况
- 在显存充足时优先选择多GPU训练
- 在资源紧张时使用单GPU训练
- 使用 `--wait` 参数等待资源释放

## 错误处理和故障排除

### 常见错误及解决方案

1. **显存不足错误**
   ```
   Training aborted due to insufficient GPU memory.
   Suggestions:
   1. Wait for other processes to finish and free GPU memory
   2. Reduce batch size in your config file
   3. Use a different GPU with --gpu-id parameter
   4. Run nvidia-smi to check current GPU usage
   ```

2. **GPU被其他进程占用**
   - 使用 `nvidia-smi` 查看占用进程
   - 使用 `./scripts/check_gpu_status.sh` 获取训练建议
   - 考虑使用其他GPU或等待资源释放

3. **性能下降**
   - 检查GPU利用率是否过高
   - 考虑降低batch size
   - 使用单GPU训练避免资源竞争

## 技术实现细节

### GPU检测逻辑
1. 检查每个GPU的可用显存
2. 过滤出显存充足的GPU
3. 根据可用GPU数量选择训练模式
4. 自动处理设备初始化和模型分布

### 模型处理
- **多GPU**: 使用 `torch.nn.DataParallel` 进行模型并行
- **单GPU**: 直接在指定设备上训练
- **状态保存**: 自动处理多GPU模型的状态字典

### 安全机制
- 训练前显存检查
- 自动降级机制
- 详细的错误提示
- 资源监控和建议

## 脚本说明

- `safe_train.py`: 智能安全训练脚本，自动检测和选择最佳训练配置
- `check_gpu_status.sh`: GPU状态检查和训练建议脚本
- `run_train_multi_gpu.sh`: 传统多GPU训练脚本
- `run_train_single_gpu.sh`: 传统单GPU训练脚本