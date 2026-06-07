# ========== 解决Windows OpenMP库重复初始化冲突，必须放在所有import最前面 ==========
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# 强制添加项目根目录到Python路径，解决自定义模块导入问题（和训练代码保持一致）
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nnunet"))

# ========== 核心依赖库 ==========
import torch
import cv2
import numpy as np
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader

# ========== 导入训练代码的自定义模块（确保测试代码和train.py在同一级目录） ==========
from nnunet.network_architecture.unetpp_model import NestedUNet
from configuration import DEVICE, NUM_CLASSES, IN_CHANNELS, DEEP_SUPERVISION, IMG_SIZE, USE_SE, USE_AG

# ==========  测试配置项（这里按你的本地路径修改，开箱即用） ==========
# 测试数据集路径
TEST_IMG_DIR = r"D:\Download.app\Cancer segment\all images"  # 测试图像文件夹
TEST_LABEL_DIR = r"D:\Download.app\Cancer segment\all lables"  # 测试标签文件夹（注意你这里是lables，不是labels）
# 训练好的模型路径（和你截图的路径完全一致）
MODEL_PATH = r"D:\Deep Learning\UNetPlusPlus\pytorch\saved_models\best_unetpp_gitract.pth"
# 测试结果保存路径
SAVE_RESULT_DIR = r"D:\Deep Learning\UNetPlusPlus\pytorch\test_results_02"
# 测试配置
BATCH_SIZE = 1  # 测试固定用1，避免维度错误
NUM_WORKERS = 0  # Windows系统固定0，避免多进程报错
SAVE_VISUAL = True  # 是否保存预测可视化图片
VISUAL_SAVE_RATE = 1000  # 每1000个样本保存一张可视化图（避免3万张全存卡死）

# ========== 标签映射规则（和训练代码完全一致，禁止修改） ==========
CLASS_NAMES = {
    0: "背景",
    1: "小肠",
    2: "大肠",
    3: "胃"
}


# ========== 测试集数据预处理（和验证集完全一致，无增强） ==========
def get_test_transform():
    return A.Compose([
        A.Resize(height=IMG_SIZE[0], width=IMG_SIZE[1]),
        A.Normalize(mean=[0.5], std=[0.5]),
        ToTensorV2(),
    ])


# ========== RGB标签转类别标签（和训练代码完全一致，禁止修改） ==========
def rgb_label_to_class(mask_rgb):
    mask_class = np.zeros((mask_rgb.shape[0], mask_rgb.shape[1]), dtype=np.int64)
    # 优先级和训练一致：胃 > 大肠 > 小肠，避免标签重叠
    mask_class[mask_rgb[:, :, 2] > 0] = 3  # 红通道→胃
    mask_class[mask_rgb[:, :, 0] > 0] = 2  # 蓝通道→大肠
    mask_class[mask_rgb[:, :, 1] > 0] = 1  # 绿通道→小肠
    return mask_class


# ========== 【核心修复版】指标计算函数 ==========
def compute_metrics_per_class(pred, mask, num_classes):
    """
    输入: pred [H, W], mask [H, W]
    输出:
        - dice_per_class, iou_per_class, hd95_per_class: 每个类别的指标
        - valid_mask: 每个类别是否为“有效样本”（双方都有目标）
    """
    dice_per_class = np.zeros(num_classes)
    iou_per_class = np.zeros(num_classes)
    hd95_per_class = np.zeros(num_classes)
    valid_mask = np.zeros(num_classes, dtype=bool)  # 标记该类别是否为有效样本

    pred_np = pred.cpu().numpy().astype(np.uint8)
    mask_np = mask.cpu().numpy().astype(np.uint8)

    for cls in range(num_classes):
        p_bin = (pred_np == cls)
        m_bin = (mask_np == cls)
        p_sum = p_bin.sum()
        m_sum = m_bin.sum()

        # ------------------------------
        # 1. 计算 Dice 和 IoU（逻辑不变，仅优化数值稳定性）
        # ------------------------------
        intersection = np.logical_and(p_bin, m_bin).sum()
        union = p_sum + m_sum
        dice = (2. * intersection + 1e-5) / (union + 1e-5)
        iou = (intersection + 1e-5) / (union - intersection + 1e-5)
        dice_per_class[cls] = dice
        iou_per_class[cls] = iou

        # ------------------------------
        # 2. 【核心修复】计算 HD95
        # ------------------------------
        if p_sum == 0 and m_sum == 0:
            # ✅ 情况1：金标准和预测都无该器官 → HD95=0（完全匹配），不计入有效样本
            hd95_per_class[cls] = 0.0
            valid_mask[cls] = False
        elif p_sum == 0 or m_sum == 0:
            # ⚠️ 情况2：仅一方有该器官 → HD95=最大值，不计入有效样本
            hd95_per_class[cls] = np.sqrt(IMG_SIZE[0] ** 2 + IMG_SIZE[1] ** 2)
            valid_mask[cls] = False
        else:
            # ✅ 情况3：双方都有该器官 → 正常计算 HD95，计入有效样本
            try:
                from medpy.metric import hd95
                # 确保输入是布尔类型（medpy要求）
                hd = hd95(p_bin.astype(bool), m_bin.astype(bool), voxelspacing=(1, 1))
                # 防止 HD95 出现 NaN/Inf
                if np.isnan(hd) or np.isinf(hd):
                    hd95_per_class[cls] = np.sqrt(IMG_SIZE[0] ** 2 + IMG_SIZE[1] ** 2)
                    valid_mask[cls] = False
                else:
                    hd95_per_class[cls] = hd
                    valid_mask[cls] = True
            except ImportError:
                raise ImportError("❌ 未安装 medpy 库，请运行: pip install medpy")
            except Exception as e:
                # 仅捕获非预期错误，打印警告，不计入有效样本
                print(f"⚠️  计算类别 {cls} 的 HD95 时出错: {str(e)}，已赋值为最大值")
                hd95_per_class[cls] = np.sqrt(IMG_SIZE[0] ** 2 + IMG_SIZE[1] ** 2)
                valid_mask[cls] = False

    return dice_per_class, iou_per_class, hd95_per_class, valid_mask


# ========== 测试数据集类 ==========
class GITractTestDataset(Dataset):
    def __init__(self, img_dir, label_dir, transform=None):
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.transform = transform
        self.img_label_pairs = self._get_all_pairs()

        if len(self.img_label_pairs) == 0:
            raise FileNotFoundError("❌ 未找到任何匹配的图像-标签对，请检查路径和文件名命名规则！")
        print(f"✅ 测试集加载完成 | 总样本数: {len(self.img_label_pairs)}")

    def _get_all_pairs(self):
        """匹配图像和标签，和训练代码命名规则完全一致"""
        pairs = []
        img_extensions = ('.png', '.npy', '.jpg', '.jpeg')
        img_names = [f for f in os.listdir(self.img_dir) if f.lower().endswith(img_extensions)]

        miss_label_count = 0
        for img_name in img_names:
            # 🔥 修复核心错误：os.path.splitext
            name, ext = os.path.splitext(img_name)
            label_name = f"{name}_labels{ext}"
            img_path = os.path.join(self.img_dir, img_name)
            label_path = os.path.join(self.label_dir, label_name)

            if os.path.exists(label_path):
                pairs.append((img_path, label_path, img_name))
            else:
                miss_label_count += 1

        if miss_label_count > 0:
            print(f"⚠️  有 {miss_label_count} 个图像未找到对应标签，已跳过")
        return pairs

    def __len__(self):
        return len(self.img_label_pairs)

    def __getitem__(self, idx):
        img_path, mask_path, img_name = self.img_label_pairs[idx]

        # 读取灰度图像
        if img_path.endswith('.npy'):
            img = np.load(img_path).astype(np.float32)
            if len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        # 读取RGB标签
        if mask_path.endswith('.npy'):
            mask_rgb = np.load(mask_path)
        else:
            mask_rgb = cv2.imread(mask_path, cv2.IMREAD_COLOR)
            if len(mask_rgb.shape) == 3:
                mask_rgb = cv2.cvtColor(mask_rgb, cv2.COLOR_BGR2RGB)

        # 转单通道类别标签
        mask = rgb_label_to_class(mask_rgb)
        mask = np.clip(mask, 0, NUM_CLASSES - 1)
        original_img = img.copy()  # 保存原图用于可视化

        # 数据预处理
        if self.transform:
            augmented = self.transform(image=img, mask=mask)
            img = augmented['image']
            mask = augmented['mask']

        return img, mask.long(), original_img, img_name


# ========== 可视化预测结果（已修复尺寸不匹配报错） ==========
def save_visualization(original_img, gt_mask, pred_mask, save_path, img_name):
    """
    生成可视化图：左=原图 | 中=金标准标签 | 右=模型预测
    修复：强制缩放原图至256x256，解决维度不匹配问题
    """
    # 核心修复：统一尺寸为模型输入大小 256x256
    original_img = cv2.resize(original_img, (IMG_SIZE[1], IMG_SIZE[0]), interpolation=cv2.INTER_NEAREST)

    # 归一化原图到0-255
    original_img = cv2.normalize(original_img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    original_img = cv2.cvtColor(original_img, cv2.COLOR_GRAY2BGR)

    # 金标准标签上色
    gt_colored = np.zeros((gt_mask.shape[0], gt_mask.shape[1], 3), dtype=np.uint8)
    gt_colored[gt_mask == 1] = [0, 255, 0]  # 小肠-绿色
    gt_colored[gt_mask == 2] = [0, 0, 255]  # 大肠-蓝色
    gt_colored[gt_mask == 3] = [255, 0, 0]  # 胃-红色

    # 预测结果上色
    pred_colored = np.zeros((pred_mask.shape[0], pred_mask.shape[1], 3), dtype=np.uint8)
    pred_colored[pred_mask == 1] = [0, 255, 0]
    pred_colored[pred_mask == 2] = [0, 0, 255]
    pred_colored[pred_mask == 3] = [255, 0, 0]

    # 拼接三张图
    concat_img = np.concatenate([original_img, gt_colored, pred_colored], axis=1)
    # 添加标题
    cv2.putText(concat_img, "Original", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(concat_img, "Ground Truth", (IMG_SIZE[0] + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(concat_img, "Prediction", (IMG_SIZE[0] * 2 + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # 保存图片
    os.makedirs(save_path, exist_ok=True)
    cv2.imwrite(os.path.join(save_path, f"pred_{img_name}"), concat_img)


# ========== 【修复版】测试主函数 ==========
def main():
    # 1. 创建结果保存文件夹
    os.makedirs(SAVE_RESULT_DIR, exist_ok=True)
    visual_save_dir = os.path.join(SAVE_RESULT_DIR, "visualization")
    os.makedirs(visual_save_dir, exist_ok=True)

    # 2. 加载测试数据集
    test_dataset = GITractTestDataset(
        img_dir=TEST_IMG_DIR,
        label_dir=TEST_LABEL_DIR,
        transform=get_test_transform()
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    # 3. 初始化并加载训练好的模型
    print(f"\n🔧 正在加载模型: {MODEL_PATH}")
    model = NestedUNet(
        in_channels=IN_CHANNELS,
        num_classes=NUM_CLASSES,
        deep_supervision=DEEP_SUPERVISION,
        use_se=USE_SE,
        use_ag=USE_AG
    ).to(DEVICE)

    # 加载模型权重
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"❌ 模型文件不存在，请检查路径: {MODEL_PATH}")
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    print("✅ 模型加载完成，已切换到评估模式")

    # 4. 【修改】初始化指标存储（增加有效样本计数）
    total_dice = np.zeros(NUM_CLASSES)
    total_iou = np.zeros(NUM_CLASSES)
    total_hd95 = np.zeros(NUM_CLASSES)
    valid_count = np.zeros(NUM_CLASSES, dtype=int)  # 每个类别的有效样本数
    sample_count = len(test_dataset)

    # 5. 【修改】测试循环
    print("\n🚀 开始测试...")
    with torch.no_grad():
        test_pbar = tqdm(test_loader, desc="测试进度")
        for idx, (imgs, masks, original_imgs, img_names) in enumerate(test_pbar):
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)

            # 模型推理（深度监督开启时，取最后一个输出，和训练代码一致）
            outputs = model(imgs)
            if isinstance(outputs, list):
                outputs = outputs[-1]

            # 取预测结果
            pred = torch.argmax(outputs, dim=1).squeeze(0)
            mask = masks.squeeze(0)

            # 【修改】计算单样本指标（接收 valid_mask）
            dice_per_cls, iou_per_cls, hd95_per_cls, valid_mask = compute_metrics_per_class(pred, mask, NUM_CLASSES)
            total_dice += dice_per_cls
            total_iou += iou_per_cls
            # 仅累加有效样本的 HD95
            for cls in range(NUM_CLASSES):
                if valid_mask[cls]:
                    total_hd95[cls] += hd95_per_cls[cls]
                    valid_count[cls] += 1

            # 保存可视化结果
            if SAVE_VISUAL and (idx % VISUAL_SAVE_RATE == 0):
                save_visualization(
                    original_img=original_imgs[0].numpy(),
                    gt_mask=mask.cpu().numpy(),
                    pred_mask=pred.cpu().numpy(),
                    save_path=visual_save_dir,
                    img_name=img_names[0]
                )

            # 更新进度条
            test_pbar.set_postfix({
                "平均Dice(器官)": f"{np.mean(total_dice[1:] / (idx + 1)):.4f}"
            })

    # 6. 【修改】计算整体平均指标
    avg_dice = total_dice / sample_count  # Dice/IoU 仍用所有样本平均
    avg_iou = total_iou / sample_count
    # HD95 仅用有效样本平均（避免无目标样本干扰）
    avg_hd95 = np.zeros(NUM_CLASSES)
    for cls in range(NUM_CLASSES):
        if valid_count[cls] > 0:
            avg_hd95[cls] = total_hd95[cls] / valid_count[cls]
        else:
            avg_hd95[cls] = 0.0  # 若没有有效样本，HD95 记 0

    # 器官平均（排除背景）
    organ_avg_dice = np.mean(avg_dice[1:])
    organ_avg_iou = np.mean(avg_iou[1:])
    organ_avg_hd95 = np.mean(avg_hd95[1:])

    # 7. 【修改】打印测试结果（增加有效样本统计）
    print("\n" + "=" * 80)
    print("📊 测试最终结果汇总")
    print("=" * 80)
    print(f"【整体器官平均指标】")
    print(f"平均Dice系数: {organ_avg_dice:.4f}")
    print(f"平均IoU交并比: {organ_avg_iou:.4f}")
    print(f"平均HD95豪斯多夫距离: {organ_avg_hd95:.4f}")
    print("-" * 80)
    print(f"【分器官详细指标】（括号内为有效样本数/总样本数）")
    for cls in range(1, NUM_CLASSES):
        print(f"{CLASS_NAMES[cls]}: "
              f"Dice={avg_dice[cls]:.4f} | "
              f"IoU={avg_iou[cls]:.4f} | "
              f"HD95={avg_hd95[cls]:.4f} "
              f"({valid_count[cls]}/{sample_count})")
    print("=" * 80)

    # 8. 保存结果到txt文件
    result_save_path = os.path.join(SAVE_RESULT_DIR, "test_metrics.txt")
    with open(result_save_path, "w", encoding="utf-8") as f:
        f.write("UNet++胃肠道分割测试结果\n")
        f.write(f"测试模型: {MODEL_PATH}\n")
        f.write(f"测试样本数: {sample_count}\n")
        f.write("=" * 60 + "\n")
        f.write(f"整体器官平均Dice: {organ_avg_dice:.4f}\n")
        f.write(f"整体器官平均IoU: {organ_avg_iou:.4f}\n")
        f.write(f"整体器官平均HD95: {organ_avg_hd95:.4f}\n")
        f.write("-" * 60 + "\n")
        f.write("分器官详细指标（括号内为有效样本数/总样本数）:\n")
        for cls in range(1, NUM_CLASSES):
            f.write(
                f"{CLASS_NAMES[cls]}: Dice={avg_dice[cls]:.4f} | IoU={avg_iou[cls]:.4f} | HD95={avg_hd95[cls]:.4f} ({valid_count[cls]}/{sample_count})\n")
    print(f"✅ 测试结果已保存到: {result_save_path}")
    if SAVE_VISUAL:
        print(f"✅ 可视化预测图已保存到: {visual_save_dir}")


if __name__ == "__main__":
    main()