# 解决Windows OpenMP库重复初始化冲突，必须放在所有import最前面
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# 强制添加项目根目录到Python路径，解决导入问题
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nnunet"))

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np
from torch.utils.tensorboard import SummaryWriter

# 导入自定义模块（注意路径修改）
from configuration import DEVICE, EPOCHS, LEARNING_RATE, WEIGHT_DECAY, NUM_CLASSES, DEEP_SUPERVISION, IN_CHANNELS, \
    LOSS_WEIGHTS, USE_SE, USE_AG
from paths import MODEL_SAVE_DIR, LOG_DIR
from dataset import get_dataloaders
from nnunet.network_architecture.unetpp_model import NestedUNet


# ========== 多分类Dice Loss（修复类型问题） ==========
# ========== 多分类Dice Loss（增加标签容错） ==========
class MultiClassDiceLoss(nn.Module):
    def __init__(self, weight=None, smooth=1e-5):
        super().__init__()
        self.weight = weight
        self.smooth = smooth

    def forward(self, inputs, target):
        # 核心修复：强制把target转成LongTensor，并移到和inputs相同的设备
        target = target.long().to(inputs.device)

        num_classes = inputs.shape[1]
        inputs = torch.softmax(inputs, dim=1)

        # 确保target是3D张量 [B, H, W]
        if len(target.shape) == 4:
            target = target.squeeze(1)

        #  再次强制清洗标签值，防止超出范围
        target = torch.clamp(target, 0, num_classes - 1)

        target_one_hot = torch.nn.functional.one_hot(target, num_classes=num_classes).permute(0, 3, 1, 2).float()

        total_loss = 0.0
        for c in range(num_classes):
            intersect = (inputs[:, c, ...] * target_one_hot[:, c, ...]).sum()
            union = inputs[:, c, ...].sum() + target_one_hot[:, c, ...].sum()
            dice = (2. * intersect + self.smooth) / (union + self.smooth)
            loss = 1 - dice
            if self.weight is not None:
                loss *= self.weight[c]
            total_loss += loss
        return total_loss / num_classes


# ========== 多分类Focal Loss（增加标签容错） ==========
class MultiClassFocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, target):
        # 核心修复：强制把target转成LongTensor，并移到和inputs相同的设备
        target = target.long().to(inputs.device)

        # 确保target是3D张量 [B, H, W]
        if len(target.shape) == 4:
            target = target.squeeze(1)

        #  再次强制清洗标签值，防止超出范围
        num_classes = inputs.shape[1]
        target = torch.clamp(target, 0, num_classes - 1)

        ce_loss = nn.CrossEntropyLoss(weight=self.alpha, reduction='none')(inputs, target)
        p = torch.softmax(inputs, dim=1)
        pt = torch.gather(p, 1, target.unsqueeze(1)).squeeze(1)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


# ========== 组合损失函数 ==========
class CombinedLoss(nn.Module):
    def __init__(self, class_weights=None):
        super().__init__()
        self.dice_loss = MultiClassDiceLoss(weight=class_weights)
        self.focal_loss = MultiClassFocalLoss(alpha=class_weights, gamma=2.0)

    def forward(self, outputs, target):
        # 适配深度监督的多尺度输出
        if isinstance(outputs, list):
            total_loss = 0.0
            for out in outputs:
                loss = 0.4 * self.dice_loss(out, target) + 0.6 * self.focal_loss(out, target)
                total_loss += loss
            return total_loss / len(outputs)
        else:
            return 0.4 * self.dice_loss(outputs, target) + 0.6 * self.focal_loss(outputs, target)


# ========== 验证集Dice计算 ==========
def calculate_val_dice(pred, mask, num_classes):
    dice_per_class = []
    pred_np = pred.cpu().numpy()
    mask_np = mask.cpu().numpy()
    for cls in range(1, num_classes):
        p_bin = (pred_np == cls).astype(np.uint8)
        m_bin = (mask_np == cls).astype(np.uint8)
        intersection = np.logical_and(p_bin, m_bin).sum()
        union = p_bin.sum() + m_bin.sum()
        dice = (2. * intersection + 1e-5) / (union + 1e-5)
        dice_per_class.append(dice)
    return np.mean(dice_per_class)


# ========== 训练主函数 ==========
def main():
    writer = SummaryWriter(log_dir=LOG_DIR)
    train_loader, val_loader = get_dataloaders()

    # 初始化模型
    model = NestedUNet(in_channels=IN_CHANNELS, num_classes=NUM_CLASSES, deep_supervision=DEEP_SUPERVISION,
                       use_se=USE_SE, use_ag=USE_AG).to(DEVICE)
    print(f"✅ UNet++模型初始化完成 | 输入通道: {IN_CHANNELS} | 类别数: {NUM_CLASSES} | 深度监督: {DEEP_SUPERVISION} | SE注意力: {USE_SE} | AG注意力: {USE_AG}")

    # 损失、优化器、学习率调度器
    class_weights = torch.tensor(LOSS_WEIGHTS, dtype=torch.float32).to(DEVICE)
    criterion = CombinedLoss(class_weights=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=20, T_mult=2)

    best_dice = 0.0
    best_epoch = 0

    # 训练循环
    for epoch in range(EPOCHS):
        print(f"\n===================== Epoch {epoch + 1}/{EPOCHS} =====================")
        model.train()
        total_train_loss = 0.0

        # 训练阶段
        train_pbar = tqdm(train_loader, desc="训练中")
        for imgs, masks in train_pbar:
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            outputs = model(imgs)
            loss = criterion(outputs, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()
            train_pbar.set_postfix({"批次损失": f"{loss.item():.4f}"})

        avg_train_loss = total_train_loss / len(train_loader)
        writer.add_scalar("Loss/Train", avg_train_loss, epoch)

        # 验证阶段
        model.eval()
        val_dice_list = []
        total_val_loss = 0.0

        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc="验证中")
            for imgs, masks in val_pbar:
                imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
                outputs = model(imgs)
                loss = criterion(outputs, masks)
                total_val_loss += loss.item()

                # 取最后一个尺度的输出计算指标
                pred = torch.argmax(outputs[-1] if isinstance(outputs, list) else outputs, dim=1).squeeze(0)
                mask = masks.squeeze(0)
                avg_dice = calculate_val_dice(pred, mask, NUM_CLASSES)
                val_dice_list.append(avg_dice)
                val_pbar.set_postfix({"批次Dice": f"{avg_dice:.4f}"})

        avg_val_loss = total_val_loss / len(val_loader)
        avg_val_dice = np.mean(val_dice_list)
        writer.add_scalar("Loss/Val", avg_val_loss, epoch)
        writer.add_scalar("Dice/Val", avg_val_dice, epoch)

        scheduler.step()
        print(
            f"训练平均损失: {avg_train_loss:.4f} | 验证平均损失: {avg_val_loss:.4f} | 验证平均Dice: {avg_val_dice:.4f}")

        # 保存最优模型
        if avg_val_dice > best_dice:
            best_dice = avg_val_dice
            best_epoch = epoch + 1
            torch.save(model.state_dict(), os.path.join(MODEL_SAVE_DIR, "best_unetpp_gitract.pth"))
            print(f"✅ 保存最优模型 | 最高验证Dice: {best_dice:.4f} | Epoch: {best_epoch}")

        # 保存最新模型
        torch.save(model.state_dict(), os.path.join(MODEL_SAVE_DIR, "latest_unetpp_gitract.pth"))

    # 训练结束
    print(f"\n🎉 训练全部完成！最优验证Dice: {best_dice:.4f} | 对应Epoch: {best_epoch}")
    print(f"模型保存在: {MODEL_SAVE_DIR}")
    writer.close()


if __name__ == "__main__":
    main()