# trainers/gradient_accumulation.py
import torch
from tqdm import tqdm
import time
from metrics.metrics import evaluate_batch

def dice_score(pred, target, eps=1e-6):
    """
    Binary dice. pred and target are tensors (N,H,W) or (N,1,H,W) with 0/1 values or probabilities.
    """
    # ensure shape (N, H, W)
    if pred.dim() == 4:
        pred = pred.squeeze(1)
    if target.dim() == 4:
        target = target.squeeze(1)
    pred_f = pred.float()
    target_f = target.float()
    inter = (pred_f * target_f).view(pred.shape[0], -1).sum(dim=1)
    union = (pred_f + target_f).view(pred.shape[0], -1).sum(dim=1)
    dice = (2.0 * inter + eps) / (union + eps)
    return dice.mean().item()

def train_one_epoch_with_accumulation(model, device, loader, optimizer, loss_fn, 
                                    scaler=None, log_every=50, accumulation_steps=4):
    """
    使用梯度累积的训练函数，可以模拟更大的batch size
    
    Args:
        model: 模型
        device: 设备
        loader: 数据加载器
        optimizer: 优化器
        loss_fn: 损失函数
        scaler: 混合精度缩放器
        log_every: 日志间隔
        accumulation_steps: 梯度累积步数
    
    Returns:
        dict: 包含平均损失、dice分数和训练时间
    """
    model.train()
    running_loss = 0.0
    running_dice = 0.0
    n_batches = 0
    t0 = time.time()

    pbar = tqdm(enumerate(loader), total=len(loader), desc='train', ncols=120)
    
    # 初始化梯度累积
    optimizer.zero_grad()
    accumulated_loss = 0.0
    accumulated_dice = 0.0
    
    for i, batch in pbar:
        imgs, masks, _ = batch
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        # 准备目标张量
        target = masks.unsqueeze(1).float()

        if scaler is not None:
            # 混合精度训练
            with torch.cuda.amp.autocast():
                logits = model(imgs)
                loss = loss_fn(logits, target)
                # 归一化损失以适应梯度累积
                loss = loss / accumulation_steps
            
            scaler.scale(loss).backward()
        else:
            # 标准精度训练
            logits = model(imgs)
            loss = loss_fn(logits, target)
            # 归一化损失以适应梯度累积
            loss = loss / accumulation_steps
            loss.backward()

        # 计算dice分数
        with torch.no_grad():
            if logits.shape[1] == 1:
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).long()
            else:
                preds = torch.argmax(logits, dim=1)
            batch_dice = dice_score(preds, masks)

        # 累积损失和指标
        accumulated_loss += loss.item() * accumulation_steps  # 恢复原始损失值
        accumulated_dice += batch_dice

        # 每accumulation_steps步或最后一步执行优化器更新
        if (i + 1) % accumulation_steps == 0 or (i + 1) == len(loader):
            if scaler is not None:
                # 梯度裁剪
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            
            optimizer.zero_grad()
            
            # 更新运行统计
            steps_in_accumulation = min(accumulation_steps, len(loader) - (i + 1 - accumulation_steps))
            running_loss += accumulated_loss / steps_in_accumulation
            running_dice += accumulated_dice / steps_in_accumulation
            n_batches += 1
            
            # 重置累积变量
            accumulated_loss = 0.0
            accumulated_dice = 0.0

        # 更新进度条
        if (i + 1) % log_every == 0 or (i + 1) == len(loader):
            if n_batches > 0:
                pbar.set_postfix({
                    'loss': f"{running_loss / n_batches:.4f}",
                    'dice': f"{running_dice / n_batches:.4f}",
                    'acc_steps': accumulation_steps
                })

    elapsed = time.time() - t0
    return {
        'loss': running_loss / max(1, n_batches), 
        'dice': running_dice / max(1, n_batches), 
        'time': elapsed,
        'effective_batch_size': loader.batch_size * accumulation_steps
    }