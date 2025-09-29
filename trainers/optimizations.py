# trainers/optimizations.py
import torch
import torch.nn as nn
import numpy as np
import os

class EarlyStopping:
    """早停机制，当验证指标不再改善时停止训练"""
    
    def __init__(self, patience=7, min_delta=0.001, restore_best_weights=True, mode='max'):
        """
        Args:
            patience: 容忍验证指标不改善的epoch数
            min_delta: 最小改善阈值
            restore_best_weights: 是否恢复最佳权重
            mode: 'max' 表示指标越大越好，'min' 表示指标越小越好
        """
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.mode = mode
        self.best_score = None
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, score, model):
        """
        Args:
            score: 当前验证指标
            model: 模型
            
        Returns:
            bool: 是否应该停止训练
        """
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(model)
            return False
            
        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta
            
        if improved:
            self.best_score = score
            self.counter = 0
            self.save_checkpoint(model)
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                if self.restore_best_weights and self.best_weights is not None:
                    model.load_state_dict(self.best_weights)
                return True
            return False
    
    def save_checkpoint(self, model):
        """保存最佳模型权重"""
        if self.restore_best_weights:
            self.best_weights = model.state_dict().copy()

class WarmupCosineScheduler:
    """带预热的余弦退火学习率调度器"""
    
    def __init__(self, optimizer, warmup_epochs, total_epochs, base_lr, min_lr=1e-6):
        """
        Args:
            optimizer: 优化器
            warmup_epochs: 预热epoch数
            total_epochs: 总epoch数
            base_lr: 基础学习率
            min_lr: 最小学习率
        """
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.current_epoch = 0
        
    def step(self, epoch=None):
        """更新学习率"""
        if epoch is not None:
            self.current_epoch = epoch
        else:
            self.current_epoch += 1
            
        if self.current_epoch < self.warmup_epochs:
            # 预热阶段：线性增长
            lr = self.base_lr * (self.current_epoch / self.warmup_epochs)
        else:
            # 余弦退火阶段
            progress = (self.current_epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (1 + np.cos(np.pi * progress))
            
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
            
        return lr

class ModelEMA:
    """指数移动平均模型，用于提高模型泛化能力"""
    
    def __init__(self, model, decay=0.9999):
        """
        Args:
            model: 原始模型
            decay: 衰减系数
        """
        self.decay = decay
        self.ema_model = self._create_ema_model(model)
        self.updates = 0
        
    def _create_ema_model(self, model):
        """创建EMA模型"""
        # 处理多层包装的模型（DataParallel + torch.compile）
        original_model = model
        
        # 首先检查DataParallel包装
        if hasattr(original_model, 'module'):
            original_model = original_model.module
            
        # 然后检查torch.compile包装
        if hasattr(original_model, '_orig_mod'):
            original_model = original_model._orig_mod
            
        # 从原始模型获取参数
        from models.unet import UNet
        
        # 获取模型的实际参数
        in_channels = original_model.inc.double_conv[0].in_channels
        num_classes = original_model.outc.conv.out_channels
        
        # 通过检查第一个卷积层的输出通道数来推断base_c
        # UNet的第一层输出通道数通常是base_c
        base_c = original_model.inc.double_conv[0].out_channels
        
        # 获取norm参数
        norm = 'gn'  # 默认值
        if hasattr(original_model.inc.double_conv[0], 'norm'):
            norm = 'gn' if 'GroupNorm' in str(type(original_model.inc.double_conv[1])) else 'bn'
        
        ema_model = UNet(
            in_channels=in_channels,
            num_classes=num_classes,
            base_c=base_c,
            bilinear=True,
            norm=norm
        )
        
        # 确保EMA模型在正确的设备上
        device = next(original_model.parameters()).device
        ema_model = ema_model.to(device)
        
        # 使用原始模型的state_dict
        ema_model.load_state_dict(original_model.state_dict())
        ema_model.eval()
        for param in ema_model.parameters():
            param.requires_grad_(False)
        return ema_model
        
    def update(self, model):
        """更新EMA模型"""
        self.updates += 1
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates))
        
        with torch.no_grad():
            for ema_param, model_param in zip(self.ema_model.parameters(), model.parameters()):
                ema_param.data.mul_(decay).add_(model_param.data, alpha=1 - decay)
                
    def get_model(self):
        """获取EMA模型"""
        return self.ema_model

def compile_model_if_available(model):
    """如果支持，编译模型以提高推理速度"""
    try:
        # PyTorch 2.0+ 支持模型编译
        if hasattr(torch, 'compile'):
            print("使用torch.compile优化模型...")
            compiled_model = torch.compile(model, mode='reduce-overhead')
            return compiled_model
        else:
            print("当前PyTorch版本不支持torch.compile")
            return model
    except Exception as e:
        print(f"模型编译失败: {e}")
        return model

def setup_advanced_optimizer(model, lr=1e-4, weight_decay=1e-4, optimizer_type='adamw'):
    """设置高级优化器"""
    if optimizer_type.lower() == 'adamw':
        # AdamW通常比Adam有更好的泛化能力
        optimizer = torch.optim.AdamW(
            model.parameters(), 
            lr=lr, 
            weight_decay=weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8
        )
    elif optimizer_type.lower() == 'sgd':
        # SGD with momentum
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=0.9,
            weight_decay=weight_decay,
            nesterov=True
        )
    else:
        # 默认使用Adam
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
    
    return optimizer

def get_memory_usage():
    """获取GPU内存使用情况"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3  # GB
        reserved = torch.cuda.memory_reserved() / 1024**3   # GB
        return f"GPU内存: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved"
    return "CUDA不可用"

def log_training_info(epoch, train_res, val_res, lr, model=None):
    """记录训练信息"""
    info = f"Epoch {epoch}: "
    info += f"Train(loss={train_res['loss']:.4f}, dice={train_res['dice']:.4f}) "
    info += f"Val(loss={val_res['loss']:.4f}, dice={val_res['dice']:.4f}) "
    info += f"LR={lr:.2e} "
    
    if model is not None:
        # 计算模型参数数量
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        info += f"Params={trainable_params/1e6:.2f}M "
    
    info += get_memory_usage()
    print(info)