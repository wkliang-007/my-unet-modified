# import os
#
# default_num_threads = 8 if 'nnUNet_def_n_proc' not in os.environ else int(os.environ['nnUNet_def_n_proc'])
# RESAMPLING_SEPARATE_Z_ANISO_THRESHOLD = 3  # determines what threshold to use for resampling the low resolution axis
# # separately (with NN)


import torch

# ========== 设备配置 ==========
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 0  # Windows系统必须设为0，避免报错

# ========== 数据集配置（完美适配你的数据） ==========
IN_CHANNELS = 1       # 单通道灰度医学图像
NUM_CLASSES = 4       # 背景(0)+小肠(1)+大肠(2)+胃(3)
IMG_SIZE = (256, 256)# 显存不足保持256，显存够可改成384
TRAIN_VAL_SPLIT = 0.8 # 80%训练/20%验证，和你之前一致
SEED = 42             # 固定随机种子，保证可复现

# ========== 训练超参数 ==========
BATCH_SIZE = 2        # 显存不足改成1，显存够改成4
EPOCHS = 200          # 训练轮数
LEARNING_RATE = 1e-4  # 学习率
WEIGHT_DECAY = 1e-4   # 权重衰减，防止过拟合

# ========== UNet++核心配置 ==========
DEEP_SUPERVISION = True  # 开启深度监督，UNet++核心优势
LOSS_WEIGHTS = [0.1, 0.3, 0.3, 0.3]  # 类别权重：背景权重低，器官权重高

# ========== 注意力机制配置 ==========
USE_SE = True  # SE 通道注意力（Squeeze-and-Excitation），嵌入每个VGGBlock
USE_AG = True  # 空间注意力门（Attention Gate），作用于跳跃连接