"""
Unified Trainer for AeroWF Model.

Supports contrastive learning pre-training and masked reconstruction pre-training.

Model architecture:
    Input → Dual-stream Encoders (Temporal/Spectral) → Hierarchical Aggregators → 
    Representation → Pre-training Tasks

Exogenous variables (METAR data) support:
    - METAR as context, not involved in masking/reconstruction
    - Only masks/reconstructs original time series data
    - Integrated via additive fusion with main representation

Supported training modes:
    1. pretrain: Contrastive learning pre-training
    2. masked_recon: Masked reconstruction pre-training
    3. supervised: Supervised learning
    4. linear_probe: Linear probing (frozen encoder)
    5. finetune: Fine-tuning

Usage:
    trainer = UnifiedTrainer(model, config, device)
    trainer.train(train_loader, val_loader, num_epochs)

Exogenous variable batch format:
    batch = (X, labels, idx) or batch = (X, labels, idx, exo_cat, exo_cont)
    - exo_cat: Categorical exogenous variables dict
    - exo_cont: Continuous exogenous variables dict
"""

import os
import time
import math
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import OrderedDict
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

try:
    # The files ship inside this package (models/AirFM/), not in a separate
    # `models.Series2Vec` package, so the original import path never resolved and
    # HAS_DTW was always False -- silently degrading the paper's SoftDTW
    # alignment prior (Eq. 6) to a plain Euclidean distance.
    from models.AirFM.soft_dtw_cuda import SoftDTW
    from models.AirFM.fft_filter import filter_frequencies
    HAS_DTW = True
except ImportError:
    HAS_DTW = False

logger = logging.getLogger('__main__')


def masked_forecast_loss(pred, target, node_mask=None):
    """MSE and MAE over valid runways only, for the multi-horizon forecast head.

    Padding positions are excluded the same way ``masked_mse_loss`` does it --
    sum over valid entries divided by the count of valid entries -- because the
    hierarchical aggregator writes non-zero values into padded nodes.

    Args:
        pred, target: (B, N, H, T) predicted / true values.
        node_mask: (B, N) bool, True = real runway.
    """
    error = pred - target
    squared, absolute = error ** 2, error.abs()

    if node_mask is not None:
        valid = node_mask.float().view(node_mask.shape[0], node_mask.shape[1], 1, 1)
        count = valid.sum() * pred.shape[2] * pred.shape[3]
        squared = squared * valid
        absolute = absolute * valid
    else:
        count = torch.tensor(float(squared.numel()), device=squared.device)

    count = count.clamp(min=1)
    return squared.sum() / count, absolute.sum() / count


def softdtw_use_cuda() -> bool:
    """Whether SoftDTW may use its CUDA kernels.

    Needs *numba's* CUDA target, not just a torch-visible device: the CUDA branch
    is ``@cuda.jit`` and requires libNVVM from the CUDA Toolkit. A plain driver
    install (driver present, no toolkit) makes ``torch.cuda.is_available()`` True
    while numba raises ``NvvmSupportError: libNVVM cannot be found``, so checking
    torch alone would pick a path that cannot run. Falls back to the numba CPU
    implementation, which needs only numba itself.
    """
    if not torch.cuda.is_available():
        return False
    try:
        from numba import cuda as numba_cuda
    except Exception:
        return False
    try:
        return bool(numba_cuda.is_available())
    except Exception:
        return False


class UnifiedTrainer:
    """
    Unified Trainer for AeroWF Model.
    
    Supports multiple training modes, unified management through configuration.
    """
    
    def __init__(self, model, config, device='cuda'):
        """
        Args:
            model: UnifiedSeries2Vec model
            config: Configuration dictionary
            device: Training device
        """
        self.model = model.to(device)
        self.config = config
        self.device = device
        
        # Training mode
        self.training_mode = config.get('training_mode') or config.get('task_type', 'pretrain')
        self.lambda_forecast = config.get('lambda_forecast', 1.0)
        self.lambda_thermo = config.get('lambda_thermo', 0.1)
        self.thermo_criterion = None
        
        # Optimizer
        self.optimizer = self._create_optimizer()
        
        # Learning rate scheduler
        self.scheduler = self._create_scheduler()
        
        # DTW-related (for original pre-training and unified pre-training)
        if HAS_DTW and self.training_mode in ['pretrain', 'unified_pretrain']:
            use_cuda = softdtw_use_cuda()
            self.sdtw = SoftDTW(use_cuda=use_cuda, gamma=0.1)
            self.filter_frequencies = filter_frequencies
            logger.info(
                f"[UnifiedTrainer] SoftDTW alignment enabled "
                f"(path={'cuda' if use_cuda else 'numba-cpu'})"
            )
        
        # Loss function
        self.criterion = self._create_criterion()
        
        # Logging
        self.save_dir = config.get('save_dir', './checkpoints')
        os.makedirs(self.save_dir, exist_ok=True)
        
        if SummaryWriter:
            self.writer = SummaryWriter(
                log_dir=os.path.join(self.save_dir, 'logs')
            )
        else:
            self.writer = None
        
        # Best model tracking
        # 选优指标可由 config 覆盖（'select_metric' / 'select_higher_is_better'）：
        # 极端类别不平衡下 val_accuracy 没有区分度，分类任务应改用 val_f1。
        self.select_metric, self.select_higher_is_better = self._select_metric_spec()
        self.best_metric = (
            float('-inf') if self.select_higher_is_better else float('inf')
        )
        self.patience_counter = 0
        self.patience = config.get('patience', 20)
        # Minimum improvement threshold: only improvements exceeding this value are considered "best"
        # Avoids frequent saving due to floating point precision differences
        self.min_delta = config.get('min_delta', 1e-4)
        
        # 训练统计
        self.epoch_metrics = OrderedDict()
        
        # 梯度裁剪
        self.grad_clip = config.get('grad_clip', 1.0)
        
        logger.info(f"[UnifiedTrainer] Mode: {self.training_mode}")
        logger.info(f"[UnifiedTrainer] Device: {device}")
    
    def _create_optimizer(self):
        """创建优化器"""
        lr = self.config.get('lr', 1e-3)
        weight_decay = self.config.get('weight_decay', 1e-5)
        optimizer_name = self.config.get('optimizer', 'AdamW')
        
        if optimizer_name == 'AdamW':
            return torch.optim.AdamW(
                self.model.parameters(), lr=lr, weight_decay=weight_decay
            )
        elif optimizer_name == 'RAdam':
            return torch.optim.RAdam(
                self.model.parameters(), lr=lr, weight_decay=weight_decay
            )
        else:
            return torch.optim.Adam(
                self.model.parameters(), lr=lr, weight_decay=weight_decay
            )
    
    def _create_scheduler(self):
        """创建学习率调度器（带Warmup）"""
        epochs = self.config.get('epochs', 100)
        min_lr = self.config.get('min_lr', 1e-6)
        warmup_epochs = min(self.config.get('warmup_epochs', 3), max(1, epochs // 3))
        if epochs <= 2:
            warmup_epochs = 0
        
        # 使用带Warmup的余弦退火
        def lr_lambda(epoch):
            if warmup_epochs > 0 and epoch < warmup_epochs:
                # 线性预热: 从 0.1x 增长到 1x
                return 0.1 + 0.9 * epoch / warmup_epochs
            else:
                # 余弦退火
                denom = max(1, epochs - warmup_epochs)
                progress = min(1.0, max(0.0, (epoch - warmup_epochs) / denom))
                return max(min_lr / self.config.get('lr', 1e-3), 
                          0.5 * (1 + math.cos(math.pi * progress)))
        
        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
    
    def _create_criterion(self):
        """创建损失函数"""
        if self.training_mode in ['supervised', 'multitask']:
            return nn.CrossEntropyLoss()
        elif self.training_mode == 'contrastive':
            return ContrastiveLoss(
                temperature=self.config.get('temperature', 0.07)
            )
        else:
            return None  # masked_recon和pretrain在模型内部计算损失
    
    # ===================== 训练方法 =====================
    
    def train_epoch(self, train_loader, epoch):
        """训练一个epoch"""
        self.model.train()
        
        epoch_loss = 0
        num_batches = 0
        loss_components = OrderedDict()
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}')
        
        for batch in pbar:
            loss, loss_dict = self._train_step(batch)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip)
            self.optimizer.step()
            
            # 记录
            with torch.no_grad():
                epoch_loss += loss.item()
                num_batches += 1
                
                for key, value in loss_dict.items():
                    if key not in loss_components:
                        loss_components[key] = 0
                    loss_components[key] += value
                
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        # 平均
        epoch_loss /= num_batches
        for key in loss_components:
            loss_components[key] /= num_batches
        
        # 记录到TensorBoard
        if self.writer:
            self.writer.add_scalar('Train/loss', epoch_loss, epoch)
            for key, value in loss_components.items():
                self.writer.add_scalar(f'Train/{key}', value, epoch)
            self.writer.add_scalar('Train/lr', self.optimizer.param_groups[0]['lr'], epoch)
        
        self.epoch_metrics['train_loss'] = epoch_loss
        self.epoch_metrics.update({f'train_{k}': v for k, v in loss_components.items()})
        
        return epoch_loss
    
    def _train_step(self, batch):
        """单步训练"""
        if self.training_mode == 'unified_pretrain':
            return self._unified_pretrain_step(batch)
        elif self.training_mode == 'pretrain':
            # 重定向到 unified_pretrain
            logger.warning("'pretrain' training mode 已废弃，使用 'unified_pretrain' 替代")
            return self._unified_pretrain_step(batch)
        elif self.training_mode == 'masked_recon':
            return self._masked_recon_step(batch)
        elif self.training_mode == 'contrastive':
            return self._contrastive_step(batch)
        elif self.training_mode == 'supervised' or self.training_mode == 'finetune':
            return self._supervised_step(batch)
        elif self.training_mode == 'forecast':
            return self._forecast_step(batch)
        elif self.training_mode == 'multitask':
            return self._multitask_step(batch)
        elif self.training_mode == 'linear_probe':
            return self._linear_probe_step(batch)
        else:
            raise ValueError(f"Unknown training mode: {self.training_mode}")
    
    def _parse_batch(self, batch):
        """
        解析batch数据，支持带/不带外生变量的格式
        
        支持的格式:
        - 字典格式（DownstreamDataset 返回）:
            {'x': ..., 'runway_mask': ..., 'label_2': ..., 'label_3': ...}
        - 元组格式（旧 MultiAirportDataset 返回）:
            - (X, labels, idx): 无外生变量（单机场/旧格式）
            - (X, labels, idx, exo_cat, exo_cont): 有外生变量（单机场/旧格式）
            - (X, labels, mask): 多机场混合格式（无外生变量）
            - (X, labels, mask, exo_cat, exo_cont): 多机场混合格式（有外生变量）
        
        Returns:
            X: 原始时序数据
            labels: 标签
            idx: 索引（或None，如果是多机场格式）
            node_mask: 节点掩码（或None，如果是旧格式）
            exo_cat: 离散外生变量字典（或None）
            exo_cont: 连续外生变量字典（或None）
        """
        # 处理字典格式的 batch（DownstreamDataset 返回）
        if isinstance(batch, dict):
            X = batch['x']
            # 标签：优先使用 label_2（2分类），否则 label_21（原始21类）
            if 'label_2' in batch:
                labels = batch['label_2']
            elif 'label_21' in batch:
                labels = batch['label_21']
            else:
                labels = None
            
            # 跑道掩码
            node_mask = batch.get('runway_mask', None)
            idx = None
            
            # 外生变量（如果存在）
            exo_cat = batch.get('exo_categorical', None)
            exo_cont = batch.get('exo_continuous', None)
            
            # 将外生变量移到设备（如果存在且是字典）
            if exo_cat is not None and isinstance(exo_cat, dict):
                exo_cat = {k: v.to(self.device) for k, v in exo_cat.items()}
            if exo_cont is not None and isinstance(exo_cont, dict):
                exo_cont = {k: v.to(self.device) for k, v in exo_cont.items()}
            
            return X, labels, idx, node_mask, exo_cat, exo_cont
        
        # 处理元组/列表格式的 batch（旧 MultiAirportDataset 返回）
        if len(batch) == 3:
            # 可能是 (X, labels, idx) 或 (X, labels, mask) 多机场格式
            X, labels, third = batch[0], batch[1], batch[2]
            
            # 判断是索引还是掩码：掩码是布尔张量
            if isinstance(third, torch.Tensor) and third.dtype == torch.bool:
                # 多机场格式: (X, labels, mask)
                node_mask = third
                idx = None
            else:
                # 旧格式: (X, labels, idx)
                node_mask = None
                idx = third
            
            exo_cat, exo_cont = None, None
            
        elif len(batch) == 5:
            # 旧格式: (X, labels, idx, exo_cat, exo_cont)
            X, labels, idx, exo_cat, exo_cont = batch
            node_mask = None
            
            # 将外生变量移到设备
            if exo_cat is not None and isinstance(exo_cat, dict):
                exo_cat = {k: v.to(self.device) for k, v in exo_cat.items()}
            if exo_cont is not None and isinstance(exo_cont, dict):
                exo_cont = {k: v.to(self.device) for k, v in exo_cont.items()}
                
        elif len(batch) == 6:
            # 新格式: (X, labels, mask, exo_cat, exo_cont, extra)
            X, labels, node_mask, exo_cat, exo_cont, _ = batch
            idx = None
            
            # 将外生变量移到设备
            if exo_cat is not None and isinstance(exo_cat, dict):
                exo_cat = {k: v.to(self.device) for k, v in exo_cat.items()}
            if exo_cont is not None and isinstance(exo_cont, dict):
                exo_cont = {k: v.to(self.device) for k, v in exo_cont.items()}
                
        else:
            raise ValueError(f"Unexpected batch format with {len(batch)} elements")
        
        return X, labels, idx, node_mask, exo_cat, exo_cont
    
    def _masked_recon_step(self, batch):
        """
        掩码重建步骤（支持外生变量和多机场掩码）
        
        外生变量处理:
        - 外生变量作为可见上下文，不参与掩码
        - 只掩码原始时序数据 X
        
        多机场处理:
        - 通过 node_mask 标记有效/虚拟节点
        - 掩码只应用于时间维度，不影响节点维度
        """
        X, labels, _, node_mask, exo_cat, exo_cont = self._parse_batch(batch)
        X = X.to(self.device)
        
        if node_mask is not None:
            node_mask = node_mask.to(self.device)
        
        # 前向传播：外生变量作为上下文，只对X进行掩码/重建
        total_loss, loss_dict = self.model(
            X, mode='masked_recon',
            exo_categorical=exo_cat,
            exo_continuous=exo_cont,
            node_mask=node_mask
        )
        return total_loss, loss_dict
    
    def _contrastive_step(self, batch):
        """对比学习步骤（支持外生变量和多机场掩码）"""
        X, labels, _, node_mask, exo_cat, exo_cont = self._parse_batch(batch)
        X = X.to(self.device)

        if node_mask is not None:
            node_mask = node_mask.to(self.device)

        # 数据增强（只对原数据增强，外生变量保持不变）
        X_aug1 = self._augment(X)
        X_aug2 = self._augment(X)

        # 前向传播（外生变量作为上下文，带掩码）
        proj1, proj2 = self.model(
            X_aug1, mode='contrastive', x2=X_aug2,
            exo_categorical=exo_cat,
            exo_continuous=exo_cont,
            node_mask=node_mask
        )

        # 计算损失
        loss = self.criterion(proj1, proj2)

        loss_dict = {
            'contrastive': loss.item(),
            'has_exo': exo_cat is not None or exo_cont is not None
        }
        return loss, loss_dict

    def _unified_pretrain_step(self, batch):
        """
        统一预训练步骤：掩码重建 + Batch-Batch 物理对比学习 联合优化

        Loss = λ_recon * loss_recon + λ_contrast * (loss_T + loss_F)
        """
        X, labels, _, node_mask, exo_cat, exo_cont = self._parse_batch(batch)
        X = X.to(self.device)

        if node_mask is not None:
            node_mask = node_mask.to(self.device)

        # 前向传播：调用统一预训练方法（带掩码）
        total_loss, loss_dict = self.model(
            X, mode='unified_pretrain',
            exo_categorical=exo_cat,
            exo_continuous=exo_cont,
            sdtw=self.sdtw if HAS_DTW else None,
            node_mask=node_mask
        )

        return total_loss, loss_dict
    
    def _supervised_step(self, batch):
        """有监督训练步骤（支持外生变量和多机场掩码）"""
        X, labels, _, node_mask, exo_cat, exo_cont = self._parse_batch(batch)
        X = X.to(self.device)
        labels = labels.to(self.device)
        
        if node_mask is not None:
            node_mask = node_mask.to(self.device)
        
        # 前向传播（外生变量作为上下文，带掩码）
        logits = self.model(
            X, mode='classify',
            exo_categorical=exo_cat,
            exo_continuous=exo_cont,
            node_mask=node_mask
        )
        
        # 损失
        loss = self.criterion(logits, labels)
        
        # 准确率
        with torch.no_grad():
            preds = logits.argmax(dim=-1)
            acc = (preds == labels).float().mean().item()
        
        loss_dict = {
            'ce_loss': loss.item(),
            'accuracy': acc,
            'has_exo': exo_cat is not None or exo_cont is not None
        }

        return loss, loss_dict

    def _forecast_step(self, batch):
        """多 horizon 风矢量预报步骤（跑道级）。

        目标由数据集提供：dict batch 的 'forecast_target'，形状 (B, N, H, T_hat)。
        """
        if not isinstance(batch, dict) or 'forecast_target' not in batch:
            raise KeyError("forecast 模式要求 dict batch 且包含 'forecast_target'")

        X, labels, _, node_mask, exo_cat, exo_cont = self._parse_batch(batch)
        X = X.to(self.device)
        target = batch['forecast_target'].to(self.device)
        if node_mask is not None:
            node_mask = node_mask.to(self.device)

        heading_angles = batch.get('runway_headings', None)
        if heading_angles is not None and isinstance(heading_angles, torch.Tensor):
            heading_angles = heading_angles.to(self.device)

        pred = self.model(
            X, mode='forecast',
            exo_categorical=exo_cat,
            exo_continuous=exo_cont,
            node_mask=node_mask,
            heading_angles=heading_angles,
        )
        loss, mae = masked_forecast_loss(pred, target, node_mask)

        loss_dict = {
            'forecast_mse': loss.item(),
            'forecast_mae': mae.item(),
            'has_exo': exo_cat is not None or exo_cont is not None,
        }

        if getattr(self, "thermo_criterion", None) is not None:
            thermo_loss = self.thermo_criterion(pred, node_mask)
            lambda_th = getattr(self, "lambda_thermo", 0.1)
            total_loss = loss + lambda_th * thermo_loss
            loss_dict['thermo_loss'] = thermo_loss.item()
            return total_loss, loss_dict

        return loss, loss_dict

    def _multitask_step(self, batch):
        """端到端多任务联合训练：单次前向同时完成致灾风险分类与全要素物理残差预报。"""
        if not isinstance(batch, dict):
            raise TypeError("multitask 模式要求 dict batch")

        X, labels, _, node_mask, exo_cat, exo_cont = self._parse_batch(batch)
        X = X.to(self.device)
        if node_mask is not None:
            node_mask = node_mask.to(self.device)
        heading_angles = batch.get('runway_headings', None)
        if heading_angles is not None and isinstance(heading_angles, torch.Tensor):
            heading_angles = heading_angles.to(self.device)

        logits, pred_fc = self.model(
            X, mode='multitask',
            exo_categorical=exo_cat,
            exo_continuous=exo_cont,
            node_mask=node_mask,
            heading_angles=heading_angles,
        )

        # 1. 致灾风险分类损失 (Focal Loss / CompoundCSILoss / CrossEntropy)
        cls_loss = torch.tensor(0.0, device=self.device)
        if labels is not None and self.criterion is not None:
            labels = labels.to(self.device)
            cls_loss = self.criterion(logits, labels)

        # 2. 物理预报损失 (Masked MSE / MAE) 与热力学一致性损失
        fc_loss = torch.tensor(0.0, device=self.device)
        fc_mae = torch.tensor(0.0, device=self.device)
        thermo_loss = torch.tensor(0.0, device=self.device)
        if pred_fc is not None and 'forecast_target' in batch:
            target = batch['forecast_target'].to(self.device)
            fc_loss, fc_mae = masked_forecast_loss(pred_fc, target, node_mask)
            if getattr(self, "thermo_criterion", None) is not None:
                thermo_loss = self.thermo_criterion(pred_fc, node_mask)

        lambda_fc = getattr(self, "lambda_forecast", 1.0)
        lambda_th = getattr(self, "lambda_thermo", 0.1)
        total_loss = cls_loss + lambda_fc * fc_loss + lambda_th * thermo_loss

        loss_dict = {
            'total': total_loss.item(),
            'cls_loss': cls_loss.item(),
            'forecast_mse': fc_loss.item(),
            'forecast_mae': fc_mae.item(),
            'thermo_loss': thermo_loss.item() if isinstance(thermo_loss, torch.Tensor) else 0.0,
            'has_exo': exo_cat is not None or exo_cont is not None,
        }
        return total_loss, loss_dict

    def _linear_probe_step(self, batch):
        """线性探测步骤（编码器冻结）"""
        # 确保编码器被冻结
        self.model.freeze_encoder()
        return self._supervised_step(batch)
    
    # ===================== 验证方法 =====================
    
    def validate(self, val_loader, epoch):
        """验证（支持外生变量）"""
        self.model.eval()
        
        val_loss = 0
        num_batches = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                # 解析batch（支持带/不带外生变量和多机场掩码）
                X, labels, _, node_mask, exo_cat, exo_cont = self._parse_batch(batch)
                X = X.to(self.device)
                labels = labels.to(self.device)
                
                if node_mask is not None:
                    node_mask = node_mask.to(self.device)
                
                if self.training_mode in ['supervised', 'finetune', 'linear_probe']:
                    logits = self.model(
                        X, mode='classify',
                        exo_categorical=exo_cat,
                        exo_continuous=exo_cont,
                        node_mask=node_mask
                    )
                    loss = self.criterion(logits, labels)
                    
                    preds = logits.argmax(dim=-1)
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
                    
                elif self.training_mode == 'masked_recon':
                    loss, _ = self.model(
                        X, mode='masked_recon',
                        exo_categorical=exo_cat,
                        exo_continuous=exo_cont,
                        node_mask=node_mask
                    )
                    
                elif self.training_mode == 'pretrain':
                    dist_T, dist_F, _, _ = self.model(
                        X, mode='pretrain',
                        exo_categorical=exo_cat,
                        exo_continuous=exo_cont,
                        node_mask=node_mask
                    )
                    # 简化验证：只计算距离矩阵的统计信息
                    loss = dist_T.mean() + dist_F.mean()

                elif self.training_mode == 'unified_pretrain':
                    loss, loss_dict = self.model(
                        X, mode='unified_pretrain',
                        exo_categorical=exo_cat,
                        exo_continuous=exo_cont,
                        sdtw=self.sdtw if HAS_DTW else None,
                        filter_frequencies=self.filter_frequencies if HAS_DTW else None,
                        node_mask=node_mask
                    )
                    # 使用 total loss 作为验证损失
                    loss = loss_dict.get('total', loss)

                elif self.training_mode == 'forecast':
                    if not isinstance(batch, dict) or 'forecast_target' not in batch:
                        raise KeyError("forecast 验证要求 dict batch 且包含 'forecast_target'")
                    target = batch['forecast_target'].to(self.device)
                    heading_angles = batch.get('runway_headings', None)
                    if heading_angles is not None and isinstance(heading_angles, torch.Tensor):
                        heading_angles = heading_angles.to(self.device)
                    pred = self.model(
                        X, mode='forecast',
                        exo_categorical=exo_cat,
                        exo_continuous=exo_cont,
                        node_mask=node_mask,
                        heading_angles=heading_angles,
                    )
                    loss, _ = masked_forecast_loss(pred, target, node_mask)

                elif self.training_mode == 'multitask':
                    heading_angles = batch.get('runway_headings', None)
                    if heading_angles is not None and isinstance(heading_angles, torch.Tensor):
                        heading_angles = heading_angles.to(self.device)
                    logits, pred_fc = self.model(
                        X, mode='multitask',
                        exo_categorical=exo_cat,
                        exo_continuous=exo_cont,
                        node_mask=node_mask,
                        heading_angles=heading_angles,
                    )
                    cls_loss = torch.tensor(0.0, device=self.device)
                    if labels is not None and self.criterion is not None:
                        labels = labels.to(self.device)
                        cls_loss = self.criterion(logits, labels)
                        preds = logits.argmax(dim=-1)
                        all_preds.extend(preds.cpu().numpy())
                        all_labels.extend(labels.cpu().numpy())

                    fc_loss = torch.tensor(0.0, device=self.device)
                    if pred_fc is not None and 'forecast_target' in batch:
                        target = batch['forecast_target'].to(self.device)
                        fc_loss, _ = masked_forecast_loss(pred_fc, target, node_mask)

                    lambda_fc = getattr(self, "lambda_forecast", 1.0)
                    loss = cls_loss + lambda_fc * fc_loss
                
                val_loss += loss.item() if hasattr(loss, 'item') else loss
                num_batches += 1
        
        val_loss /= num_batches
        
        # 计算指标
        metrics = {'val_loss': val_loss}
        
        if self.training_mode in ['supervised', 'finetune', 'linear_probe', 'multitask']:
            if len(all_labels) > 0 and len(all_preds) > 0:
                acc = accuracy_score(all_labels, all_preds)
                f1 = f1_score(all_labels, all_preds, average='macro')
                metrics['val_accuracy'] = acc
                metrics['val_f1'] = f1
        
        # 记录到TensorBoard
        if self.writer:
            for key, value in metrics.items():
                self.writer.add_scalar(f'Val/{key}', value, epoch)
        
        self.epoch_metrics.update(metrics)
        
        return metrics
    
    # ===================== 完整训练流程 =====================
    
    def train(self, train_loader, val_loader=None, test_loader=None, num_epochs=None,
              start_epoch=0):
        """
        完整训练流程

        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            test_loader: 测试数据加载器
            num_epochs: 总训练轮数（不是增量；续训时传同一个总数，学习率调度才连续）
            start_epoch: 起始 epoch（续训时传断点 +1）

        Returns:
            best_metrics: 最佳模型指标
            all_metrics: 所有指标
        """
        # `is not None`, not `or`: epochs=0 is a legitimate request meaning
        # "evaluate the loaded weights without training" (with --finetune-from),
        # and `0 or default` would silently turn that into a full run.
        num_epochs = num_epochs if num_epochs is not None else self.config.get('epochs', 100)

        logger.info("=" * 70)
        logger.info(f"开始训练: epoch {start_epoch}..{num_epochs - 1} / 共 {num_epochs}, "
                    f"模式: {self.training_mode}")
        logger.info("=" * 70)

        start_time = time.time()

        for epoch in range(start_epoch, num_epochs):
            # 训练
            train_loss = self.train_epoch(train_loader, epoch)
            
            # 验证
            val_metrics = {}
            if val_loader:
                val_metrics = self.validate(val_loader, epoch)
            
            # 学习率调度
            self.scheduler.step()
            
            # 打印
            lr = self.optimizer.param_groups[0]['lr']
            log_str = f"Epoch {epoch+1}/{num_epochs} | Train Loss: {train_loss:.4f}"
            if val_metrics:
                log_str += f" | Val Loss: {val_metrics.get('val_loss', 0):.4f}"
                if 'val_accuracy' in val_metrics:
                    log_str += f" | Val Acc: {val_metrics['val_accuracy']:.4f}"
            log_str += f" | LR: {lr:.6f}"
            logger.info(log_str)
            
            # 保存最佳模型
            is_best = self._check_best(val_metrics, epoch)
            if is_best:
                self.save_checkpoint(epoch, is_best=True)
                logger.info(f"✓ 保存最佳模型")
            
            # 早停
            if self.patience_counter >= self.patience:
                logger.info(f"早停: {self.patience} epochs无改善")
                break
            
            # 定期保存
            # Periodic safety checkpoint. The interval is configurable because the
            # hard-coded 10 costs up to 10 epochs of work on a crash -- for a long
            # unattended run that is the difference between hours lost or minutes.
            # The final epoch is always saved so a completed stage is resumable.
            save_every = max(1, int(self.config.get('save_every', 10)))
            if (epoch + 1) % save_every == 0 or epoch == num_epochs - 1:
                self.save_checkpoint(epoch)
        
        # 训练结束
        total_time = time.time() - start_time
        logger.info("=" * 70)
        logger.info(f"训练完成! 总时间: {total_time/60:.2f} 分钟")
        
        # 在测试集上评估
        if test_loader:
            logger.info("在测试集上评估最佳模型...")
            self.load_checkpoint('best_model.pth')
            test_metrics = self.evaluate(test_loader)
            logger.info(f"测试结果: {test_metrics}")
            self.epoch_metrics.update({f'test_{k}': v for k, v in test_metrics.items()})
        
        if self.writer:
            self.writer.close()
        
        return self.epoch_metrics
    
    def evaluate(self, data_loader):
        """评估模型（支持外生变量）"""
        self.model.eval()

        # 掩码重建任务：评估重建质量
        if self.training_mode == 'masked_recon':
            return self.evaluate_reconstruction(data_loader)

        # 统一预训练任务：使用线性探测评估
        if self.training_mode == 'unified_pretrain':
            return self.evaluate_linear_probe(data_loader)

        # 对比学习预训练（原始距离学习）：使用线性探测评估
        if self.training_mode == 'pretrain':
            return self.evaluate_linear_probe(data_loader)

        # 时频对比学习预训练：使用线性探测评估
        # 有监督任务：评估分类指标
        all_preds = []
        all_labels = []
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch in data_loader:
                X, labels, _, node_mask, exo_cat, exo_cont = self._parse_batch(batch)
                X = X.to(self.device)
                labels = labels.to(self.device)
                
                if node_mask is not None:
                    node_mask = node_mask.to(self.device)
                
                logits = self.model(
                    X, mode='classify',
                    exo_categorical=exo_cat,
                    exo_continuous=exo_cont,
                    node_mask=node_mask
                )
                loss = self.criterion(logits, labels)
                preds = logits.argmax(dim=-1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                total_loss += loss.item()
                num_batches += 1
        
        metrics = {
            'loss': total_loss / num_batches,
            'accuracy': accuracy_score(all_labels, all_preds),
            'f1_macro': f1_score(all_labels, all_preds, average='macro')
        }
        
        # 混淆矩阵
        cm = confusion_matrix(all_labels, all_preds)
        logger.info(f"混淆矩阵:\n{cm}")
        
        return metrics
    
    def evaluate_linear_probe(self, test_loader, train_loader=None):
        """线性探测评估（用于预训练模型）"""
        if train_loader is None:
            logger.warning("线性探测需要训练数据，使用测试数据进行评估")
            train_loader = test_loader
        
        self.model.eval()
        
        # 提取特征
        train_features, train_labels = self._extract_features(train_loader)
        test_features, test_labels = self._extract_features(test_loader)
        
        # 训练线性分类器
        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(train_features, train_labels)
        
        # 预测
        preds = clf.predict(test_features)
        
        metrics = {
            'accuracy': accuracy_score(test_labels, preds),
            'f1_macro': f1_score(test_labels, preds, average='macro')
        }
        
        return metrics
    
    def evaluate_reconstruction(self, test_loader):
        """
        评估掩码重建质量（用于masked_recon任务，支持外生变量）
        
        简化版: FreTS输出已是时域，融合后只做时域重建
        
        外生变量处理:
        - 外生变量作为可见上下文，不参与掩码
        - 只评估原数据的重建质量
        
        数据流:
            x_masked → encoder_T → h_T ─┐
                                        ├─→ (+exo) → h_F + h_T → decoder → recon
            x_masked → encoder_F → h_F ─┘
        
        Args:
            test_loader: 测试数据加载器
        
        Returns:
            metrics: 重建指标字典
                - test_recon_loss: 重建损失
        """
        self.model.eval()
        
        total_loss = 0
        recon_loss_list = []
        num_batches = 0
        
        with torch.no_grad():
            for batch in test_loader:
                X, labels, _, node_mask, exo_cat, exo_cont = self._parse_batch(batch)
                X = X.to(self.device)
                
                if node_mask is not None:
                    node_mask = node_mask.to(self.device)
                
                # 获取重建结果（外生变量作为上下文，带掩码）
                # loss_dict: {'total': ..., 'recon': ..., 'has_exogenous': ...}
                loss, loss_dict = self.model(
                    X, mode='masked_recon',
                    exo_categorical=exo_cat,
                    exo_continuous=exo_cont,
                    node_mask=node_mask
                )
                total_loss += loss.item()
                
                # 收集重建损失
                if 'recon' in loss_dict:
                    recon_loss_list.append(loss_dict['recon'])
                
                num_batches += 1
        
        # 汇总指标
        metrics = {
            'test_recon_loss': total_loss / num_batches,
        }
        
        if recon_loss_list:
            metrics['recon_mse'] = np.mean(recon_loss_list)
        
        return metrics
    
    
    def _extract_features(self, data_loader):
        """提取特征（支持外生变量和多机场掩码）"""
        features = []
        labels = []

        with torch.no_grad():
            for batch in data_loader:
                X, y, _, node_mask, exo_cat, exo_cont = self._parse_batch(batch)
                X = X.to(self.device)
                
                if node_mask is not None:
                    node_mask = node_mask.to(self.device)

                # 时频对比学习模式：使用融合表示 Z
                feat = self.model.get_representation(
                    X,
                    exo_categorical=exo_cat,
                    exo_continuous=exo_cont,
                    node_mask=node_mask
                )
                features.append(feat.cpu().numpy())
                labels.extend(y.numpy())

        return np.vstack(features), np.array(labels)

    # ===================== 辅助方法 =====================

    @staticmethod
    def generate_list(num):
        """
        生成索引对列表（与Series2Vec完全一致）

        Args:
            num: 生成的数量

        Returns:
            索引对列表，例如：[(1,0), (2,0), (2,1), (3,0), (3,1), (3,2)]
        """
        result = []
        for i in range(1, num + 1):
            for j in range(0, i):
                result.append((i, j))
        return result

    def _normalize(self, x):
        """
        归一化到[0, 1]（与Series2Vec的Distance_normalizer一致）

        Args:
            x: 输入张量

        Returns:
            归一化后的张量
        """
        if len(x) == 1:
            return x / (x + 1e-8)
        else:
            min_val = torch.min(x)
            max_val = torch.max(x)
            # 归一化到[0, 1]
            return (x - min_val) / (max_val - min_val + 1e-8)
    
    def _compute_dtw_distance(self, X, index=None):
        """计算DTW距离（使用与Series2Vec一致的索引方式）"""
        batch_size = X.shape[0]
        if index is None:
            index = self.generate_list(batch_size - 1)

        # 使用索引提取样本对
        combination1 = X[[i[0] for i in index]].to('cuda')
        combination2 = X[[i[1] for i in index]].to('cuda')
        Dtw_Distance = self.sdtw(combination1, combination2)

        return Dtw_Distance
    
    def _compute_euclidean_distance(self, X, index=None):
        """计算欧氏距离（使用与Series2Vec一致的索引方式）"""
        batch_size = X.shape[0]
        if index is None:
            index = self.generate_list(batch_size - 1)

        # 使用索引提取样本对
        combination1 = X[[i[0] for i in index]].to('cuda')
        combination2 = X[[i[1] for i in index]].to('cuda')
        combination1_flat = combination1.view(combination1.size(0), -1)
        combination2_flat = combination2.view(combination2.size(0), -1)
        distances = torch.norm(combination1_flat - combination2_flat, dim=1)

        return distances
    
    def _augment(self, x):
        """
        增强版数据增强（用于对比学习和防过拟合）
        
        增强策略:
        1. 高斯噪声 (概率0.8)
        2. 时间偏移 (概率0.5)
        3. 时间缩放/扭曲 (概率0.3)
        4. 随机遮蔽 (概率0.3)
        5. 通道Dropout (概率0.2)
        """
        augmented = x.clone()
        
        # 1. 高斯噪声 (80%概率)
        if torch.rand(1).item() < 0.8:
            noise_scale = torch.rand(1).item() * 0.15 + 0.05  # 0.05~0.2
            noise = torch.randn_like(augmented) * noise_scale
            augmented = augmented + noise
        
        # 2. 随机时间偏移 (50%概率)
        if torch.rand(1).item() < 0.5:
            shift = torch.randint(-8, 9, (1,)).item()
            if shift != 0:
                augmented = torch.roll(augmented, shifts=shift, dims=-1)
        
        # 3. 时间缩放/扭曲 (30%概率) - 通过插值实现
        if torch.rand(1).item() < 0.3:
            scale = torch.rand(1).item() * 0.2 + 0.9  # 0.9~1.1
            # 简化实现：只做幅度缩放
            augmented = augmented * scale
        
        # 4. 随机时间段遮蔽 (30%概率)
        if torch.rand(1).item() < 0.3:
            T = augmented.shape[-1]
            mask_len = int(T * (torch.rand(1).item() * 0.1 + 0.05))  # 5%~15%
            start = torch.randint(0, max(1, T - mask_len), (1,)).item()
            augmented[..., start:start+mask_len] = 0
        
        # 5. 通道Dropout (20%概率)
        if torch.rand(1).item() < 0.2 and augmented.dim() >= 2:
            if augmented.dim() == 3:  # (B, C, T)
                C = augmented.shape[1]
                drop_idx = torch.randint(0, C, (1,)).item()
                augmented[:, drop_idx, :] = 0
            elif augmented.dim() == 4:  # (B, N, T, C)
                C = augmented.shape[-1]
                drop_idx = torch.randint(0, C, (1,)).item()
                augmented[..., drop_idx] = 0
        
        return augmented
    
    def _select_metric_spec(self):
        """(metric_key, higher_is_better) used to pick the best checkpoint.

        Defaults to val_accuracy for classification-style modes and val_loss
        otherwise; ``config['select_metric']`` overrides the key, and the
        direction is inferred from the name unless given explicitly.
        """
        if 'select_metric' in self.config:
            key = self.config['select_metric']
        elif self.training_mode in ['supervised', 'finetune', 'linear_probe']:
            key = 'val_accuracy'
        else:
            key = 'val_loss'

        higher_is_better = self.config.get('select_higher_is_better')
        if higher_is_better is None:
            higher_is_better = 'loss' not in key
        return key, bool(higher_is_better)

    def _check_best(self, val_metrics, epoch):
        """
        检查是否为最佳模型

        使用 min_delta 阈值避免因微小波动频繁保存：
        - 对于损失等「越低越好」的指标：current < best - min_delta
        - 对于准确率/F1 等「越高越好」的指标：current > best + min_delta
        """
        if not val_metrics:
            return False

        key = self.select_metric
        if key not in val_metrics:
            logger.warning(f"[_check_best] 验证指标里没有 '{key}'，跳过选优")
            self.patience_counter += 1
            return False

        current = val_metrics[key]
        if self.select_higher_is_better:
            is_best = current > self.best_metric + self.min_delta
        else:
            is_best = current < self.best_metric - self.min_delta

        if is_best:
            self.best_metric = current
            self.patience_counter = 0
        else:
            self.patience_counter += 1
        
        return is_best
    
    def save_checkpoint(self, epoch, is_best=False):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_metric': self.best_metric,
            'config': self.config
        }
        
        if is_best:
            path = os.path.join(self.save_dir, 'best_model.pth')
        else:
            path = os.path.join(self.save_dir, f'checkpoint_epoch_{epoch+1}.pth')
        
        torch.save(checkpoint, path)
    
    def load_checkpoint(self, filename):
        """加载检查点"""
        path = os.path.join(self.save_dir, filename)
        if not os.path.exists(path):
            logger.warning(f"检查点不存在: {path}")
            return
        
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_metric = checkpoint['best_metric']
        
        logger.info(f"✓ 已加载检查点: {path}")


class ContrastiveLoss(nn.Module):
    """对比学习损失 (InfoNCE)"""
    
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, z1, z2):
        """
        Args:
            z1, z2: (batch, dim) 归一化后的特征
        """
        batch_size = z1.size(0)
        
        # 拼接
        z = torch.cat([z1, z2], dim=0)  # (2N, D)
        
        # 相似度矩阵
        sim = torch.mm(z, z.t()) / self.temperature  # (2N, 2N)
        
        # 正样本mask
        pos_mask = torch.zeros((2 * batch_size, 2 * batch_size), dtype=torch.bool, device=z.device)
        pos_mask[range(batch_size), range(batch_size, 2 * batch_size)] = True
        pos_mask[range(batch_size, 2 * batch_size), range(batch_size)] = True
        
        # 对角线mask
        diag_mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
        
        # 计算损失
        pos_sim = sim[pos_mask].view(2 * batch_size, -1)
        neg_mask = ~diag_mask & ~pos_mask
        neg_sim = sim[neg_mask].view(2 * batch_size, -1)
        
        logits = torch.cat([pos_sim, neg_sim], dim=1)
        labels = torch.zeros(2 * batch_size, dtype=torch.long, device=z.device)
        
        loss = F.cross_entropy(logits, labels)
        return loss


# ===================== 测试代码 =====================
if __name__ == '__main__':
    from models.Series2Vec.unified_model import UnifiedSeries2Vec
    from torch.utils.data import DataLoader, TensorDataset
    
    print("=" * 70)
    print("测试 UnifiedTrainer")
    print("=" * 70)
    
    # 创建模拟数据
    X_train = torch.randn(100, 11, 96)
    y_train = torch.randint(0, 5, (100,))
    X_test = torch.randn(20, 11, 96)
    y_test = torch.randint(0, 5, (20,))
    
    train_dataset = TensorDataset(X_train, y_train, torch.arange(100))
    test_dataset = TensorDataset(X_test, y_test, torch.arange(20))
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16)
    
    # 配置
    config = {
        'Data_shape': (16, 11, 96),
        'emb_size': 32,
        'rep_size': 64,
        'num_heads': 4,
        'dim_ff': 128,
        'dropout': 0.1,
        'num_labels': 5,
        'use_hierarchical': False,
        'use_masked_recon': True,
        'training_mode': 'supervised',
        'epochs': 3,
        'lr': 1e-3,
        'save_dir': './test_checkpoints'
    }
    
    # 创建模型和训练器
    model = UnifiedSeries2Vec(config, num_classes=5)
    trainer = UnifiedTrainer(model, config, device='cpu')
    
    # 训练
    metrics = trainer.train(train_loader, test_loader, test_loader, num_epochs=3)
    
    print(f"\n最终指标: {metrics}")
    print("\n✅ 测试通过!")
    print("=" * 70)
