#!/usr/bin/env python3
"""
Train separate models per dataset listed in config (or given on CLI).

Usage examples:
  # train all datasets from config/default.yaml (default: multi-GPU)
  python -m trainers.train_per_dataset --config config/default.yaml

  # train only one dataset (e.g. ISIC2018) with multi-GPU
  python -m trainers.train_per_dataset --config config/default.yaml --dataset ISIC2018

  # train with single GPU (GPU 0)
  python -m trainers.train_per_dataset --config config/default.yaml --single-gpu

  # train with specific single GPU
  python -m trainers.train_per_dataset --config config/default.yaml --single-gpu --gpu-id 1

  # resume training for a dataset from a checkpoint
  python -m trainers.train_per_dataset --config config/default.yaml --dataset ISIC2018 --resume checkpoints/ISIC2018/best.pth
"""
import os
import argparse
import yaml
import time
import subprocess
import re
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader

from datasets.dataset import BasenameSegDataset
from models.unet import UNet
from losses.losses import get_loss
from trainers.engine import train_one_epoch, validate_one_epoch
from trainers.gradient_accumulation import train_one_epoch_with_accumulation
from trainers.optimizations import (
    EarlyStopping, WarmupCosineScheduler, ModelEMA, 
    compile_model_if_available, setup_advanced_optimizer, log_training_info
)
from datasets.transforms import build_pipeline_from_list, A_Resize, A_HFlip, A_Normalize, A_ToTensorV2, A_VFlip

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='config/default.yaml', help='path to config yaml')
    p.add_argument('--dataset', action='append', help='dataset name to train; if omitted trains all datasets from config')
    p.add_argument('--out_root', default=None, help='root folder to save checkpoints (overrides config.train.out_dir if provided)')
    p.add_argument('--device', default=None, help="device (e.g. 'cuda' or 'cpu'). If omitted, uses CUDA if available.")
    p.add_argument('--resume', default=None, help='optional checkpoint path to resume (applied per-dataset if provided path contains {dataset})')
    p.add_argument('--max_samples', type=int, default=None, help='limit number of samples in dataset (for fast debugging)')
    p.add_argument('--num_workers', type=int, default=None, help='override num_workers from config')
    p.add_argument("--single-gpu", action="store_true",
                    help="Use single GPU instead of multi-GPU training")
    p.add_argument("--gpu-id", type=int, default=0,
                    help="GPU ID to use for single GPU training (default: 0)")
    return p.parse_args()


def get_gpu_utilization():
    """获取所有GPU的使用率和显存使用情况"""
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used,memory.total', 
                               '--format=csv,noheader,nounits'], 
                               capture_output=True, text=True, check=True)
        
        gpu_info = []
        for line in result.stdout.strip().split('\n'):
            if line.strip():
                parts = [x.strip() for x in line.split(',')]
                if len(parts) >= 4:
                    gpu_id = int(parts[0])
                    utilization = int(parts[1])
                    memory_used = int(parts[2])
                    memory_total = int(parts[3])
                    memory_free = memory_total - memory_used
                    memory_usage_percent = (memory_used / memory_total) * 100
                    
                    gpu_info.append({
                        'id': gpu_id,
                        'utilization': utilization,
                        'memory_used_mb': memory_used,
                        'memory_total_mb': memory_total,
                        'memory_free_mb': memory_free,
                        'memory_usage_percent': memory_usage_percent,
                        'memory_free_gb': memory_free / 1024
                    })
        
        return gpu_info
    except Exception as e:
        print(f"Error getting GPU utilization: {e}")
        return []


def select_optimal_gpus(required_memory_gb=8, max_utilization=80):
    """
    智能选择最优的GPU组合进行训练
    
    Args:
        required_memory_gb: 每个GPU所需的最小显存(GB)
        max_utilization: 最大可接受的GPU使用率(%)
    
    Returns:
        tuple: (best_single_gpu_id, best_multi_gpu_ids, gpu_scores)
    """
    gpu_info = get_gpu_utilization()
    if not gpu_info:
        return None, [], []
    
    # 计算每个GPU的得分 (越低越好)
    gpu_scores = []
    for gpu in gpu_info:
        # 检查显存是否足够
        if gpu['memory_free_gb'] < required_memory_gb:
            score = float('inf')  # 显存不足，得分无穷大
        else:
            # 综合考虑使用率和显存使用率
            utilization_penalty = gpu['utilization']
            memory_penalty = gpu['memory_usage_percent']
            # 使用率和显存使用率越低，得分越低（越好）
            score = utilization_penalty * 0.6 + memory_penalty * 0.4
        
        gpu_scores.append({
            'id': gpu['id'],
            'score': score,
            'utilization': gpu['utilization'],
            'memory_free_gb': gpu['memory_free_gb'],
            'suitable': score != float('inf') and gpu['utilization'] <= max_utilization
        })
    
    # 按得分排序
    gpu_scores.sort(key=lambda x: x['score'])
    
    # 选择最佳单GPU
    best_single_gpu = None
    for gpu in gpu_scores:
        if gpu['suitable']:
            best_single_gpu = gpu['id']
            break
    
    # 选择最佳多GPU组合（选择得分最低的两个合适的GPU）
    suitable_gpus = [gpu for gpu in gpu_scores if gpu['suitable']]
    best_multi_gpu_ids = []
    if len(suitable_gpus) >= 2:
        best_multi_gpu_ids = [suitable_gpus[0]['id'], suitable_gpus[1]['id']]
    
    return best_single_gpu, best_multi_gpu_ids, gpu_scores


def check_gpu_memory(device_id, required_memory_gb=8):
    """Check if GPU has enough free memory"""
    try:
        torch.cuda.set_device(device_id)
        total_memory = torch.cuda.get_device_properties(device_id).total_memory
        allocated_memory = torch.cuda.memory_allocated(device_id)
        cached_memory = torch.cuda.memory_reserved(device_id)
        free_memory = total_memory - max(allocated_memory, cached_memory)
        free_memory_gb = free_memory / (1024**3)
        
        print(f"GPU {device_id}: {free_memory_gb:.1f}GB free memory (required: {required_memory_gb}GB)")
        return free_memory_gb >= required_memory_gb
    except Exception as e:
        print(f"Error checking GPU {device_id} memory: {e}")
        return False

def setup_device_with_load_balancing(cfg, args):
    """
    智能设备配置，支持负载均衡的GPU选择
    
    Args:
        cfg: 配置字典
        args: 命令行参数
    
    Returns:
        tuple: (device, use_multi_gpu, device_ids, load_balance_info)
    """
    required_memory = cfg.get('min_gpu_memory_gb', 8)
    max_utilization = cfg.get('max_gpu_utilization', 80)  # 新增配置项
    
    print("=== GPU负载均衡分析 ===")
    
    # 获取GPU状态信息
    best_single_gpu, best_multi_gpu_ids, gpu_scores = select_optimal_gpus(
        required_memory_gb=required_memory, 
        max_utilization=max_utilization
    )
    
    # 显示GPU状态
    print("当前GPU状态:")
    for gpu in gpu_scores:
        status = "✓ 可用" if gpu['suitable'] else "✗ 不可用"
        print(f"  GPU {gpu['id']}: 使用率{gpu['utilization']}%, "
              f"可用显存{gpu['memory_free_gb']:.1f}GB, {status}")
    
    load_balance_info = {
        'gpu_scores': gpu_scores,
        'selected_strategy': None,
        'load_distribution': None
    }
    
    if args.single_gpu:
        # 单GPU模式
        if torch.cuda.is_available():
            # 如果用户指定了GPU ID，检查是否可用
            if hasattr(args, 'gpu_id') and args.gpu_id is not None:
                target_gpu = args.gpu_id
                gpu_suitable = any(gpu['id'] == target_gpu and gpu['suitable'] 
                                 for gpu in gpu_scores)
                if gpu_suitable:
                    device = torch.device(f"cuda:{target_gpu}")
                    print(f"✓ 使用用户指定的单GPU: {device}")
                    load_balance_info['selected_strategy'] = f'user_specified_single_gpu_{target_gpu}'
                    return device, False, None, load_balance_info
                else:
                    print(f"✗ 用户指定的GPU {target_gpu}不可用，自动选择最优GPU")
            
            # 自动选择最优单GPU
            if best_single_gpu is not None:
                device = torch.device(f"cuda:{best_single_gpu}")
                print(f"✓ 自动选择最优单GPU: {device}")
                load_balance_info['selected_strategy'] = f'auto_single_gpu_{best_single_gpu}'
                return device, False, None, load_balance_info
            else:
                print("✗ 没有可用的GPU满足要求")
                load_balance_info['selected_strategy'] = 'no_suitable_gpu'
                return None, False, None, load_balance_info
        else:
            device = torch.device("cpu")
            print("✓ CUDA不可用，使用CPU")
            load_balance_info['selected_strategy'] = 'cpu_fallback'
            return device, False, None, load_balance_info
    else:
        # 多GPU模式（默认）
        if torch.cuda.device_count() > 1 and len(best_multi_gpu_ids) >= 2:
            # 计算负载分配比例
            gpu1_score = next(gpu['score'] for gpu in gpu_scores if gpu['id'] == best_multi_gpu_ids[0])
            gpu2_score = next(gpu['score'] for gpu in gpu_scores if gpu['id'] == best_multi_gpu_ids[1])
            
            # 负载分配：得分越低（越好）的GPU分配更多负载
            total_inverse_score = (1/max(gpu1_score, 0.1)) + (1/max(gpu2_score, 0.1))
            gpu1_ratio = (1/max(gpu1_score, 0.1)) / total_inverse_score
            gpu2_ratio = (1/max(gpu2_score, 0.1)) / total_inverse_score
            
            device = torch.device(f"cuda:{best_multi_gpu_ids[0]}")
            print(f"✓ 智能多GPU训练: GPU {best_multi_gpu_ids}")
            print(f"  负载分配比例: GPU{best_multi_gpu_ids[0]}({gpu1_ratio:.1%}) : GPU{best_multi_gpu_ids[1]}({gpu2_ratio:.1%})")
            
            load_balance_info['selected_strategy'] = 'intelligent_multi_gpu'
            load_balance_info['load_distribution'] = {
                'gpu_ids': best_multi_gpu_ids,
                'ratios': [gpu1_ratio, gpu2_ratio]
            }
            
            return device, True, best_multi_gpu_ids, load_balance_info
        
        elif best_single_gpu is not None:
            # 降级到单GPU
            device = torch.device(f"cuda:{best_single_gpu}")
            print(f"✓ 多GPU不可用，降级到最优单GPU: {device}")
            load_balance_info['selected_strategy'] = f'fallback_single_gpu_{best_single_gpu}'
            return device, False, None, load_balance_info
        else:
            print("✗ 没有可用的GPU满足训练要求")
            print(f"需求: 每GPU至少{required_memory}GB显存，使用率不超过{max_utilization}%")
            load_balance_info['selected_strategy'] = 'no_suitable_gpu'
            return None, False, None, load_balance_info


class LoadBalancedDataParallel(nn.DataParallel):
    """
    支持负载均衡的DataParallel
    根据GPU性能动态分配batch size
    """
    def __init__(self, module, device_ids=None, output_device=None, dim=0, load_ratios=None):
        super().__init__(module, device_ids, output_device, dim)
        self.load_ratios = load_ratios or [1.0] * len(device_ids)
        print(f"LoadBalancedDataParallel初始化: 设备{device_ids}, 负载比例{self.load_ratios}")
    
    def scatter(self, inputs, kwargs, device_ids):
        """重写scatter方法，实现不均匀的batch分配"""
        if not self.load_ratios or len(self.load_ratios) != len(device_ids):
            # 如果没有负载比例信息，使用默认均匀分配
            return super().scatter(inputs, kwargs, device_ids)
        
        # 计算每个GPU应该分配的样本数量
        total_samples = inputs[0].size(0) if inputs else 0
        if total_samples == 0:
            return super().scatter(inputs, kwargs, device_ids)
        
        # 根据负载比例分配样本
        samples_per_gpu = []
        remaining_samples = total_samples
        
        for i, ratio in enumerate(self.load_ratios[:-1]):  # 除了最后一个GPU
            samples = max(1, int(total_samples * ratio))  # 至少分配1个样本
            samples = min(samples, remaining_samples - len(self.load_ratios) + i + 1)  # 确保后续GPU至少有1个样本
            samples_per_gpu.append(samples)
            remaining_samples -= samples
        
        # 最后一个GPU分配剩余的所有样本
        samples_per_gpu.append(remaining_samples)
        
        # 手动分割输入数据
        scattered_inputs = []
        scattered_kwargs = []
        
        start_idx = 0
        for i, samples in enumerate(samples_per_gpu):
            end_idx = start_idx + samples
            
            # 分割inputs
            device_inputs = []
            for inp in inputs:
                if isinstance(inp, torch.Tensor):
                    device_inputs.append(inp[start_idx:end_idx].to(device_ids[i]))
                else:
                    device_inputs.append(inp)
            scattered_inputs.append(device_inputs)
            
            # 分割kwargs (通常为空)
            device_kwargs = {}
            for key, value in kwargs.items():
                if isinstance(value, torch.Tensor):
                    device_kwargs[key] = value[start_idx:end_idx].to(device_ids[i])
                else:
                    device_kwargs[key] = value
            scattered_kwargs.append(device_kwargs)
            
            start_idx = end_idx
        
        return scattered_inputs, scattered_kwargs


def create_load_balanced_model(model, device_ids, load_ratios=None):
    """
    创建负载均衡的多GPU模型
    
    Args:
        model: 原始模型
        device_ids: GPU设备ID列表
        load_ratios: 负载分配比例列表
    
    Returns:
        LoadBalancedDataParallel模型
    """
    if load_ratios is None:
        load_ratios = [1.0 / len(device_ids)] * len(device_ids)
    
    # 确保比例总和为1
    total_ratio = sum(load_ratios)
    load_ratios = [ratio / total_ratio for ratio in load_ratios]
    
    print(f"创建负载均衡模型: GPU{device_ids}, 负载比例{[f'{r:.1%}' for r in load_ratios]}")
    
    return LoadBalancedDataParallel(
        model, 
        device_ids=device_ids, 
        output_device=device_ids[0],
        load_ratios=load_ratios
    )


def setup_device(cfg, args):
    """Setup device configuration for training with memory checking and load balancing"""
    required_memory = cfg.get('min_gpu_memory_gb', 8)  # Default 8GB minimum
    max_utilization = cfg.get('max_gpu_utilization', 80)  # Default 80% max utilization
    
    # Use the new load balancing setup
    return setup_device_with_load_balancing(cfg, args)

def load_config(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def build_dataloader_for_dataset(ds_dir, split, img_size, batch_size, num_workers, max_samples=None, shuffle=False, pipeline=None, prefetch_factor=2, persistent_workers=False):
    ds = BasenameSegDataset(ds_dir, split=split, img_size=tuple(img_size), max_samples=max_samples, pipeline=pipeline)
    
    # 优化数据加载器配置
    loader_kwargs = {
        'batch_size': batch_size,
        'shuffle': shuffle,
        'num_workers': num_workers,
        'pin_memory': True,  # 启用内存锁定以加速GPU传输
        'drop_last': (split=='train'),
        'prefetch_factor': prefetch_factor if num_workers > 0 else None,  # 预加载因子
        'persistent_workers': persistent_workers if num_workers > 0 else False  # 保持工作进程
    }
    
    # 移除None值的参数
    loader_kwargs = {k: v for k, v in loader_kwargs.items() if v is not None}
    
    loader = DataLoader(ds, **loader_kwargs)
    return ds, loader

my_custom_train_transforms = [
    A_HFlip(p=0.5),              # 水平翻转，概率0.5
    A_VFlip(p=0.5),
    A_Resize(512,512),         # 调整大小
    A_Normalize(mean=(0.0,0.0,0.0),std=(1.0,1.0,1.0)),               # 归一化
    A_ToTensorV2()              # 转为张量
]
my_custom_pipeline = build_pipeline_from_list(my_custom_train_transforms)

def main():
    args = parse_args()
    cfg = load_config(args.config)

    # Setup device configuration
    result = setup_device(cfg, args)
    
    # Handle both old and new return formats
    if len(result) == 3:
        device, use_multi_gpu, device_ids = result
        load_balancing_info = None
    else:
        device, use_multi_gpu, device_ids, load_balancing_info = result
    
    # Check if device setup failed due to insufficient memory
    if device is None:
        print("Training aborted due to insufficient GPU memory.")
        print("Suggestions:")
        print("1. Wait for other processes to finish and free GPU memory")
        print("2. Reduce batch size in your config file")
        print("3. Use a different GPU with --gpu-id parameter")
        print("4. Run nvidia-smi to check current GPU usage")
        return

    data_root = cfg['data']['root']
    cfg_datasets = cfg['data'].get('datasets', [])
    # 修复：args.dataset是一个列表，需要展开
    datasets_to_run = args.dataset if args.dataset else cfg_datasets
    if not datasets_to_run:
        raise RuntimeError("No datasets specified (either provide --dataset or set data.datasets in config).")

    img_size = tuple(cfg['data'].get('img_size')) if cfg['data'].get('img_size') else None
    train_cfg = cfg.get('train', {})
    batch_size = train_cfg.get('batch_size', 4)
    num_workers_cfg = train_cfg.get('num_workers', 4)
    num_workers = args.num_workers if args.num_workers is not None else num_workers_cfg
    epochs = train_cfg.get('epochs', 10)
    lr = train_cfg.get('lr', 1e-4)
    out_root = args.out_root if args.out_root is not None else cfg.get('out_dir', 'checkpoints')

    for ds_name in datasets_to_run:
        ds_dir = os.path.join(data_root, ds_name)
        if not os.path.isdir(ds_dir):
            print(f"[WARN] dataset folder missing: {ds_dir}  (skipping)")
            continue

        print(f"\n=== TRAINING dataset: {ds_name} ===")
        # 从配置中获取数据加载优化参数
        prefetch_factor = train_cfg.get('prefetch_factor', 2)
        persistent_workers = train_cfg.get('persistent_workers', False)
        
        # build datasets and loaders
        try:
            train_ds, train_loader = build_dataloader_for_dataset(ds_dir, 'train', img_size, batch_size, num_workers, 
                                                                max_samples=args.max_samples, shuffle=True, 
                                                                pipeline=my_custom_pipeline,
                                                                prefetch_factor=prefetch_factor,
                                                                persistent_workers=persistent_workers)
            val_ds, val_loader = build_dataloader_for_dataset(ds_dir, 'test', img_size, batch_size, num_workers, 
                                                            max_samples=None, shuffle=False,
                                                            prefetch_factor=prefetch_factor,
                                                            persistent_workers=persistent_workers)
        except FileNotFoundError as e:
            print(f"[ERROR] failed to create dataset for {ds_name}: {e}. Skipping.")
            continue

        print(f"Loaded {ds_name}: train={len(train_ds)}  val={len(val_ds)}")

        # model (fresh)
        model_cfg = cfg.get('model', {})
        model = UNet(in_channels=model_cfg.get('in_channels', 3),
                     num_classes=model_cfg.get('num_classes', 1),
                     base_c=model_cfg.get('base_c', 64),
                     bilinear=model_cfg.get('bilinear', True),
                     norm=model_cfg.get('norm', 'in'))
        model = model.to(device)
        
        # Wrap model with DataParallel for multi-GPU training FIRST
        if use_multi_gpu and device_ids:
            # Use load balanced DataParallel if load balancing info is available
            if load_balancing_info and load_balancing_info.get('load_ratios'):
                model = create_load_balanced_model(model, device_ids, load_balancing_info['load_ratios'])
                print(f"Model wrapped with LoadBalancedDataParallel on devices: {device_ids}")
                print(f"Load ratios: {[f'{r:.1%}' for r in load_balancing_info['load_ratios']]}")
            else:
                model = nn.DataParallel(model, device_ids=device_ids)
                print(f"Model wrapped with standard DataParallel on devices: {device_ids}")
        
        # 应用模型优化 (在DataParallel之后)
        if train_cfg.get('compile_model', False) and not use_multi_gpu:
            # 只在单GPU时使用torch.compile，避免与DataParallel的兼容性问题
            model = compile_model_if_available(model)
            print("使用torch.compile优化模型...")
        elif train_cfg.get('compile_model', False) and use_multi_gpu:
            print("多GPU模式下跳过torch.compile优化以避免兼容性问题")
        
        print("Model params:", model.module.num_params() if use_multi_gpu else model.num_params())

        # loss, optimizer, scheduler
        loss_cfg = cfg.get('loss', None)
        loss_fn = get_loss(loss_cfg)
        
        # 使用高级优化器
        optimizer_type = train_cfg.get('optimizer_type', 'adam')
        weight_decay = train_cfg.get('weight_decay', 1e-4)
        optimizer = setup_advanced_optimizer(model, lr=lr, weight_decay=weight_decay, optimizer_type=optimizer_type)
        print(f"使用优化器: {optimizer_type.upper()}, 权重衰减: {weight_decay}")
        
        # 设置学习率调度器
        scheduler = None
        if train_cfg.get('use_warmup_scheduler', False):
            warmup_epochs = train_cfg.get('warmup_epochs', 5)
            min_lr = train_cfg.get('min_lr', 1e-6)
            scheduler = WarmupCosineScheduler(optimizer, warmup_epochs, epochs, lr, min_lr)
            print(f"使用预热余弦调度器: 预热{warmup_epochs}轮, 最小学习率{min_lr}")
        elif train_cfg.get('scheduler', None):
            sch = train_cfg['scheduler']
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=sch.get('step_size',10), gamma=sch.get('gamma',0.1))

        # 设置早停机制
        early_stopping = None
        if train_cfg.get('use_early_stopping', False):
            patience = train_cfg.get('early_stopping_patience', 10)
            min_delta = train_cfg.get('early_stopping_min_delta', 0.001)
            early_stopping = EarlyStopping(patience=patience, min_delta=min_delta, mode='max')
            print(f"启用早停机制: 容忍{patience}轮, 最小改善{min_delta}")
        
        # 设置模型EMA
        model_ema = None
        if train_cfg.get('use_model_ema', False):
            ema_decay = train_cfg.get('ema_decay', 0.9999)
            model_ema = ModelEMA(model.module if use_multi_gpu else model, decay=ema_decay)
            print(f"启用模型EMA: 衰减系数{ema_decay}")

        scaler = GradScaler() if (device.type == 'cuda' and train_cfg.get('use_amp', False)) else None

        # out dirs per dataset
        ds_out = os.path.join(out_root, ds_name)
        os.makedirs(ds_out, exist_ok=True)

        # optionally resume
        if args.resume:
            # allow placeholders: {dataset} in resume path -> format with current ds_name
            resume_path = args.resume.format(dataset=ds_name) if '{dataset' in args.resume else args.resume
            if os.path.isfile(resume_path):
                print("Resuming from:", resume_path)
                ckpt = torch.load(resume_path, map_location=device)
                st = None
                for cand in ('model_state','state_dict','model_state_dict','model','state'):
                    if cand in ckpt:
                        st = ckpt[cand]; break
                if st is None and isinstance(ckpt, dict):
                    st = ckpt
                if st is not None:
                    # strip module. prefix for DataParallel compatibility
                    newst = {}
                    for k,v in st.items():
                        if k.startswith('module.'):
                            newst[k[len('module.'):]] = v
                        else:
                            newst[k] = v
                    
                    # Load state dict with proper handling for DataParallel
                    if use_multi_gpu:
                        model.module.load_state_dict(newst, strict=False)
                    else:
                        model.load_state_dict(newst, strict=False)
                    print("Loaded state dict (resume).")
                else:
                    print("[WARN] resume file had no model state dict; skipping load.")
            else:
                print(f"[WARN] resume path not found: {resume_path} (continuing from scratch)")

        best_metric = -1.0
        start_epoch = 1
        for epoch in range(start_epoch, epochs+1):
            print(f"\n[{ds_name}] Epoch {epoch}/{epochs}")
            
            # 更新学习率调度器
            current_lr = optimizer.param_groups[0]['lr']
            if isinstance(scheduler, WarmupCosineScheduler):
                current_lr = scheduler.step(epoch)
            
            # 训练一个epoch
            use_gradient_accumulation = train_cfg.get('use_gradient_accumulation', False)
            if use_gradient_accumulation:
                accumulation_steps = train_cfg.get('gradient_accumulation_steps', 4)
                print(f"使用梯度累积训练，累积步数: {accumulation_steps}, 有效batch_size: {batch_size * accumulation_steps}")
                train_res = train_one_epoch_with_accumulation(
                    model, device, train_loader, optimizer, loss_fn, 
                    scaler=scaler, log_every=train_cfg.get('log_every', 50),
                    accumulation_steps=accumulation_steps
                )
            else:
                train_res = train_one_epoch(model, device, train_loader, optimizer, loss_fn, scaler=scaler, log_every=train_cfg.get('log_every',50))
            
            # 更新模型EMA
            if model_ema is not None:
                model_ema.update(model.module if use_multi_gpu else model)

            val_res = validate_one_epoch(model, device, val_loader, loss_fn, n_save=0,
                                         out_dir=os.path.join(ds_out, 'val'), compute_slow_metrics=False, max_visualize=16)
            
            # 使用高级日志记录
            log_training_info(epoch, train_res, val_res, current_lr, model.module if use_multi_gpu else model)

            # 传统学习率调度器
            if scheduler is not None and not isinstance(scheduler, WarmupCosineScheduler):
                scheduler.step()

            # 检查早停
            if early_stopping is not None:
                should_stop = early_stopping(val_res['dice'], model.module if use_multi_gpu else model)
                if should_stop:
                    print(f"[{ds_name}] 早停触发，在第{epoch}轮停止训练")
                    break

            # save per-epoch ckpt
            ckpt_path = os.path.join(ds_out, f"epoch_{epoch:03d}.pth")
            # Save the actual model state (unwrap DataParallel if needed)
            model_state = model.module.state_dict() if use_multi_gpu else model.state_dict()
            state = {'epoch': epoch, 'model_state': model_state, 'optim_state': optimizer.state_dict()}
            torch.save(state, ckpt_path)
            print(f"[{ds_name}] Saved {ckpt_path}")

            # save best by dice
            if val_res.get('dice', -1.0) > best_metric:
                best_metric = val_res['dice']
                best_path = os.path.join(ds_out, 'best.pth')
                # 如果使用EMA，保存EMA模型作为最佳模型
                if model_ema is not None:
                    ema_state = {'epoch': epoch, 'model_state': model_ema.get_model().state_dict(), 'optim_state': optimizer.state_dict()}
                    torch.save(ema_state, best_path.replace('.pth', '_ema.pth'))
                    print(f"[{ds_name}] New best EMA model. Saved {best_path.replace('.pth', '_ema.pth')}")
                torch.save(state, best_path)
                print(f"[{ds_name}] New best. Saved {best_path}")

        # end dataset training
        print(f"\nFinished training dataset: {ds_name}. Best dice = {best_metric:.4f}")
        if early_stopping is not None:
            print(f"Early stopping best score: {early_stopping.best_score:.4f}")

if __name__ == '__main__':
    main()
