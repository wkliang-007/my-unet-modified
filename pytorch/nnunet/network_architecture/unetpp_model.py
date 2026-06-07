import torch
import torch.nn as nn
import torch.nn.functional as F


# ===========================================================================
#                       注意力模块
# ===========================================================================

class SEBlock(nn.Module):
    """Squeeze-and-Excitation 通道注意力模块

    通过全局平均池化压缩空间信息，然后学习通道间的重要性权重，
    最后对原始特征进行通道维度的重标定。

    参数:
        in_channels: 输入通道数
        reduction: 压缩比，控制中间层通道数（默认16）
    """
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)   # (B, C)
        y = self.fc(y).view(b, c, 1, 1)   # (B, C, 1, 1)
        return x * y.expand_as(x)          # 通道重标定


class AttentionGate(nn.Module):
    """空间注意力门（Attention U-Net 风格）

    用解码器的粗粒度语义特征（门控信号 g）引导编码器细粒度空间特征（x）的
    注意力加权，让模型聚焦于关键空间区域。

    参数:
        F_g: 门控信号（解码器特征）的通道数
        F_l: 输入特征（编码器跳跃连接）的通道数
        F_int: 中间层通道数（默认取 F_l 的一半）
    """
    def __init__(self, F_g, F_l, F_int=None):
        super().__init__()
        if F_int is None:
            F_int = F_l // 2
        # 门控信号投影
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        # 输入特征投影
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        # 注意力系数生成
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, g):
        """
        x: 编码器特征 (B, F_l, H, W)
        g: 解码器门控信号 (B, F_g, H, W) — 已上采样对齐
        返回: 注意力加权后的 x (B, F_l, H, W)
        """
        # 确保空间尺寸对齐
        if x.shape[2:] != g.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode='bilinear', align_corners=True)
        x_proj = self.W_x(x)                      # (B, F_int, H, W)
        g_proj = self.W_g(g)                      # (B, F_int, H, W)
        att_map = self.psi(self.relu(x_proj + g_proj))  # (B, 1, H, W)
        return x * att_map


# ===========================================================================
#                       UNet++ 基础卷积块
# ===========================================================================

class VGGBlock(nn.Module):
    """UNet++ 基础卷积块（两个 3x3 卷积 + BN + ReLU）

    新增可选 SE 通道注意力，帮助模型自动学习特征通道的重要性。

    参数:
        in_channels: 输入通道数
        middle_channels: 中间层通道数
        out_channels: 输出通道数
        use_se: 是否启用 SE 通道注意力（默认 True）
    """
    def __init__(self, in_channels, middle_channels, out_channels, use_se=True):
        super().__init__()
        self.use_se = use_se
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_channels, middle_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(middle_channels)
        self.conv2 = nn.Conv2d(middle_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if self.use_se:
            self.se = SEBlock(out_channels)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        if self.use_se:
            out = self.se(out)      # 通道注意力重标定
        return out


# ===========================================================================
#               UNet++ 主模型（集成双注意力机制）
# ===========================================================================

class NestedUNet(nn.Module):
    """UNet++ 官方原生架构，集成了两种注意力机制：

    1. SE Block（通道注意力）— 嵌入每个 VGGBlock，自动学习通道重要性
    2. Attention Gate（空间注意力）— 作用于跳跃连接，用粗粒度语义指导细粒度空间聚焦

    参数:
        in_channels: 输入图像通道数（灰度图=1）
        num_classes: 分割类别数（含背景）
        deep_supervision: 是否开启深度监督（UNet++ 核心优势）
        use_se: 是否启用 SE 通道注意力（默认 True，关闭后与原版一致）
        use_ag: 是否启用 Attention Gate 空间注意力（默认 True，关闭后与原版一致）
    """
    def __init__(self, in_channels=1, num_classes=4, deep_supervision=True,
                 use_se=True, use_ag=True):
        super().__init__()
        nb_filter = [32, 64, 128, 256, 512]
        self.deep_supervision = deep_supervision
        self.use_ag = use_ag

        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        # ===================== 编码器 =====================
        self.conv0_0 = VGGBlock(in_channels, nb_filter[0], nb_filter[0], use_se=use_se)
        self.conv1_0 = VGGBlock(nb_filter[0], nb_filter[1], nb_filter[1], use_se=use_se)
        self.conv2_0 = VGGBlock(nb_filter[1], nb_filter[2], nb_filter[2], use_se=use_se)
        self.conv3_0 = VGGBlock(nb_filter[2], nb_filter[3], nb_filter[3], use_se=use_se)
        self.conv4_0 = VGGBlock(nb_filter[3], nb_filter[4], nb_filter[4], use_se=use_se)

        # ===================== 嵌套密集跳跃连接（解码器） =====================
        self.conv0_1 = VGGBlock(nb_filter[0]+nb_filter[1], nb_filter[0], nb_filter[0], use_se=use_se)
        self.conv1_1 = VGGBlock(nb_filter[1]+nb_filter[2], nb_filter[1], nb_filter[1], use_se=use_se)
        self.conv2_1 = VGGBlock(nb_filter[2]+nb_filter[3], nb_filter[2], nb_filter[2], use_se=use_se)
        self.conv3_1 = VGGBlock(nb_filter[3]+nb_filter[4], nb_filter[3], nb_filter[3], use_se=use_se)

        self.conv0_2 = VGGBlock(nb_filter[0]*2+nb_filter[1], nb_filter[0], nb_filter[0], use_se=use_se)
        self.conv1_2 = VGGBlock(nb_filter[1]*2+nb_filter[2], nb_filter[1], nb_filter[1], use_se=use_se)
        self.conv2_2 = VGGBlock(nb_filter[2]*2+nb_filter[3], nb_filter[2], nb_filter[2], use_se=use_se)

        self.conv0_3 = VGGBlock(nb_filter[0]*3+nb_filter[1], nb_filter[0], nb_filter[0], use_se=use_se)
        self.conv1_3 = VGGBlock(nb_filter[1]*3+nb_filter[2], nb_filter[1], nb_filter[1], use_se=use_se)

        self.conv0_4 = VGGBlock(nb_filter[0]*4+nb_filter[1], nb_filter[0], nb_filter[0], use_se=use_se)

        # ===================== 注意力门（Attention Gates） =====================
        # 每个解码节点对同层编码器特征 x*_0 应用 AG，门控信号来自下层上采样特征
        if self.use_ag:
            # 第0层 (32通道) — 4个解码节点
            self.ag_0_1 = AttentionGate(F_g=nb_filter[1], F_l=nb_filter[0])  # gate: up(x1_0)
            self.ag_0_2 = AttentionGate(F_g=nb_filter[1], F_l=nb_filter[0])  # gate: up(x1_1)
            self.ag_0_3 = AttentionGate(F_g=nb_filter[1], F_l=nb_filter[0])  # gate: up(x1_2)
            self.ag_0_4 = AttentionGate(F_g=nb_filter[1], F_l=nb_filter[0])  # gate: up(x1_3)
            # 第1层 (64通道) — 3个解码节点
            self.ag_1_1 = AttentionGate(F_g=nb_filter[2], F_l=nb_filter[1])  # gate: up(x2_0)
            self.ag_1_2 = AttentionGate(F_g=nb_filter[2], F_l=nb_filter[1])  # gate: up(x2_1)
            self.ag_1_3 = AttentionGate(F_g=nb_filter[2], F_l=nb_filter[1])  # gate: up(x2_2)
            # 第2层 (128通道) — 2个解码节点
            self.ag_2_1 = AttentionGate(F_g=nb_filter[3], F_l=nb_filter[2])  # gate: up(x3_0)
            self.ag_2_2 = AttentionGate(F_g=nb_filter[3], F_l=nb_filter[2])  # gate: up(x3_1)
            # 第3层 (256通道) — 1个解码节点
            self.ag_3_1 = AttentionGate(F_g=nb_filter[4], F_l=nb_filter[3])  # gate: up(x4_0)

        # ===================== 深度监督输出头 =====================
        if self.deep_supervision:
            self.final1 = nn.Conv2d(nb_filter[0], num_classes, kernel_size=1)
            self.final2 = nn.Conv2d(nb_filter[0], num_classes, kernel_size=1)
            self.final3 = nn.Conv2d(nb_filter[0], num_classes, kernel_size=1)
            self.final4 = nn.Conv2d(nb_filter[0], num_classes, kernel_size=1)
        else:
            self.final = nn.Conv2d(nb_filter[0], num_classes, kernel_size=1)

    def forward(self, x):
        # ===================== 编码器路径 =====================
        x0_0 = self.conv0_0(x)                               # (B, 32, H, W)
        x1_0 = self.conv1_0(self.pool(x0_0))                 # (B, 64, H/2, W/2)
        x2_0 = self.conv2_0(self.pool(x1_0))                 # (B, 128, H/4, W/4)
        x3_0 = self.conv3_0(self.pool(x2_0))                 # (B, 256, H/8, W/8)
        x4_0 = self.conv4_0(self.pool(x3_0))                 # (B, 512, H/16, W/16)

        # ===================== 解码器路径（嵌套密集跳跃连接 + 注意力门） =====================
        # ---- 列1 (深度1) ----
        up_x1_0 = self.up(x1_0)                              # (B, 64, H, W)
        g_x0_0 = self.ag_0_1(x0_0, up_x1_0) if self.use_ag else x0_0
        x0_1 = self.conv0_1(torch.cat([g_x0_0, up_x1_0], 1))

        up_x2_0 = self.up(x2_0)                              # (B, 128, H/2, W/2)
        g_x1_0 = self.ag_1_1(x1_0, up_x2_0) if self.use_ag else x1_0
        x1_1 = self.conv1_1(torch.cat([g_x1_0, up_x2_0], 1))

        up_x3_0 = self.up(x3_0)                              # (B, 256, H/4, W/4)
        g_x2_0 = self.ag_2_1(x2_0, up_x3_0) if self.use_ag else x2_0
        x2_1 = self.conv2_1(torch.cat([g_x2_0, up_x3_0], 1))

        up_x4_0 = self.up(x4_0)                              # (B, 512, H/8, W/8)
        g_x3_0 = self.ag_3_1(x3_0, up_x4_0) if self.use_ag else x3_0
        x3_1 = self.conv3_1(torch.cat([g_x3_0, up_x4_0], 1))

        # ---- 列2 (深度2) ----
        up_x1_1 = self.up(x1_1)                              # (B, 64, H, W)
        g2_x0_0 = self.ag_0_2(x0_0, up_x1_1) if self.use_ag else x0_0
        x0_2 = self.conv0_2(torch.cat([g2_x0_0, x0_1, up_x1_1], 1))

        up_x2_1 = self.up(x2_1)                              # (B, 128, H/2, W/2)
        g2_x1_0 = self.ag_1_2(x1_0, up_x2_1) if self.use_ag else x1_0
        x1_2 = self.conv1_2(torch.cat([g2_x1_0, x1_1, up_x2_1], 1))

        up_x3_1 = self.up(x3_1)                              # (B, 256, H/4, W/4)
        g2_x2_0 = self.ag_2_2(x2_0, up_x3_1) if self.use_ag else x2_0
        x2_2 = self.conv2_2(torch.cat([g2_x2_0, x2_1, up_x3_1], 1))

        # ---- 列3 (深度3) ----
        up_x1_2 = self.up(x1_2)                              # (B, 64, H, W)
        g3_x0_0 = self.ag_0_3(x0_0, up_x1_2) if self.use_ag else x0_0
        x0_3 = self.conv0_3(torch.cat([g3_x0_0, x0_1, x0_2, up_x1_2], 1))

        up_x2_2 = self.up(x2_2)                              # (B, 128, H/2, W/2)
        g3_x1_0 = self.ag_1_3(x1_0, up_x2_2) if self.use_ag else x1_0
        x1_3 = self.conv1_3(torch.cat([g3_x1_0, x1_1, x1_2, up_x2_2], 1))

        # ---- 列4 (深度4，最深层) ----
        up_x1_3 = self.up(x1_3)                              # (B, 64, H, W)
        g4_x0_0 = self.ag_0_4(x0_0, up_x1_3) if self.use_ag else x0_0
        x0_4 = self.conv0_4(torch.cat([g4_x0_0, x0_1, x0_2, x0_3, up_x1_3], 1))

        # ===================== 深度监督多尺度输出 =====================
        if self.deep_supervision:
            return [self.final1(x0_1), self.final2(x0_2),
                    self.final3(x0_3), self.final4(x0_4)]
        else:
            return self.final(x0_4)
