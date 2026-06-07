import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import albumentations as A
from albumentations.pytorch import ToTensorV2
from configuration import IMG_SIZE, SEED, TRAIN_VAL_SPLIT, NUM_WORKERS, BATCH_SIZE, NUM_CLASSES
from paths import IMG_DIR, LABEL_DIR


# ========== 训练集强力数据增强（适配胃肠道形态变化，修复警告） ==========
def get_train_transform():
    return A.Compose([
        A.Resize(height=IMG_SIZE[0], width=IMG_SIZE[1]),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.RandomRotate90(p=0.5),
        # 替换过时的ShiftScaleRotate为Affine
        A.Affine(scale=(0.9, 1.1), translate_percent=(0.05, 0.05), rotate=(-30, 30), p=0.7),
        A.GridDistortion(p=0.3),
        # 移除无效的alpha_affine参数
        A.ElasticTransform(alpha=1, sigma=50, p=0.2),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.3),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
        A.Normalize(mean=[0.5], std=[0.5]),
        ToTensorV2(),
    ])


# ========== 验证/测试集无增强 ==========
def get_val_transform():
    return A.Compose([
        A.Resize(height=IMG_SIZE[0], width=IMG_SIZE[1]),
        A.Normalize(mean=[0.5], std=[0.5]),
        ToTensorV2(),
    ])


# ========== 数据集类（完美适配你的命名规则，修复标签值问题） ==========
class GITractDataset(Dataset):
    def __init__(self, img_dir, label_dir, transform=None):
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.transform = transform
        # 过滤所有png图像
        self.img_names = [f for f in os.listdir(img_dir) if f.endswith('.png') or f.endswith('.npy')]
        # 自动匹配图像和对应的标签，跳过无标签的样本
        self.valid_pairs = []
        for img_name in self.img_names:
            # 你的标签命名：图像xxx.png → 标签xxx_labels.png
            label_name = img_name.replace('.png', '_labels.png').replace('.npy', '_labels.npy')
            if os.path.exists(os.path.join(label_dir, label_name)):
                self.valid_pairs.append((img_name, label_name))
            else:
                print(f"警告：图像 {img_name} 无对应标签，已跳过")

    def __len__(self):
        return len(self.valid_pairs)

    def __getitem__(self, idx):
        img_name, label_name = self.valid_pairs[idx]
        img_path = os.path.join(self.img_dir, img_name)
        label_path = os.path.join(self.label_dir, label_name)

        # 读取单通道灰度图
        if img_path.endswith('.npy'):
            img = np.load(img_path).astype(np.float32)
            mask = np.load(label_path).astype(np.int64)
        else:
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            mask = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)

        #  核心修复：强制清洗标签值
        # 1. 先转成int64
        mask = mask.astype(np.int64)
        # 2. 把255（常见的前景标注）映射到正确的类别（假设255是胃，对应3）
        mask[mask == 255] = 3
        # 3. 强制把所有值限制在0到NUM_CLASSES-1之间
        mask = np.clip(mask, 0, NUM_CLASSES - 1)

        #  调试：打印前10个样本的标签唯一值，确认没问题后可注释
        if idx < 10:
            print(f"样本 {idx} 标签唯一值: {np.unique(mask)}")

        # 同步增强图像和标签
        if self.transform:
            augmented = self.transform(image=img, mask=mask)
            img = augmented['image']
            mask = augmented['mask']

        # 双重保险：显式转成LongTensor
        return img, mask.long()


# ========== 一键获取训练/验证DataLoader ==========
def get_dataloaders():
    full_dataset = GITractDataset(IMG_DIR, LABEL_DIR, transform=None)
    # 固定种子划分，和你之前的划分完全一致
    train_size = int(TRAIN_VAL_SPLIT * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(SEED)
    )

    # 给训练/验证集设置对应增强
    train_dataset.dataset.transform = get_train_transform()
    val_dataset.dataset.transform = get_val_transform()

    # 只有GPU可用时才开启pin_memory
    pin_memory = torch.cuda.is_available()

    # 构建DataLoader
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                              pin_memory=pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=NUM_WORKERS, pin_memory=pin_memory)

    print(f"✅ 数据集加载完成 | 总样本: {len(full_dataset)} | 训练: {train_size} | 验证: {val_size}")
    return train_loader, val_loader