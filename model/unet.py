from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """UNet 中最常见的基础卷积模块。

    原始 UNet 的每一级特征提取都会连续做两次 3x3 卷积。
    这里每次卷积后额外加了 BatchNorm 和 ReLU，训练会更稳定一些：

    Conv2d -> BatchNorm2d -> ReLU -> Conv2d -> BatchNorm2d -> ReLU

    参数说明：
        in_channels:  输入特征图的通道数。
        out_channels: 输出特征图的通道数。
        mid_channels: 中间层通道数，不传时默认等于 out_channels。
    """

    def __init__(self, in_channels: int, out_channels: int, mid_channels: int | None = None):
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels

        # padding=1 可以让 3x3 卷积前后的高宽保持不变。
        # bias=False 是因为后面紧跟 BatchNorm，BatchNorm 自己有可学习的平移参数。
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor):
        # 输入:  [B, in_channels,  H, W]
        # 输出:  [B, out_channels, H, W]
        # 这里不改变空间尺寸，只改变通道数和特征表达。
        return self.block(x)


class Down(nn.Module):
    """编码器里的下采样模块。

    UNet 的左半边是编码器，每往下一层：
    1. 用 MaxPool2d 把特征图高宽缩小一半；
    2. 用 DoubleConv 提取更高层、更抽象的语义特征；
    3. 通常把通道数翻倍，让模型在更小的空间尺寸上保存更多语义信息。

    举例：
        输入  [B, 64, 224, 224]
        输出  [B, 128, 112, 112]
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor):
        # 先下采样，再卷积提特征。
        return self.block(x)


class Up(nn.Module):
    """解码器里的上采样模块。

    UNet 的右半边是解码器，每往上一层：
    1. 先把深层特征 x 上采样到更大的空间尺寸；
    2. 再和编码器同尺度的 skip 特征拼接；
    3. 最后用 DoubleConv 融合两部分信息。

    x 来自更深层，语义信息强，但分辨率低；
    skip 来自编码器浅层，位置信息和边界细节更好。
    把两者在通道维度 concat 起来，就是 UNet 最核心的 skip connection。
    """

    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = True):
        super().__init__()
        if bilinear:
            # 双线性插值只改变空间尺寸，不改变通道数。
            # 所以拼接后进入 DoubleConv 的总通道数仍然是 in_channels。
            #
            # mid_channels=in_channels // 2 用来先压一部分通道，
            # 让 bilinear 版本的参数量和计算量不要太大。
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            # 转置卷积既负责上采样，也会把通道数减半。
            # 上采样后的特征再和 skip 特征拼接，拼接后的总通道数是 in_channels。
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor):
        # x:    来自更深一层的特征，语义强，尺寸较小。
        # skip: 来自编码器同尺度的特征，细节多，尺寸较大。
        x = self.up(x)

        # 如果输入图片的高宽不是 16 的整数倍，连续下采样和上采样后，
        # x 和 skip 可能会差 1 个像素。这里用 padding 对齐尺寸，
        # 这样模型可以兼容更多输入大小，不局限于 224、256 这类整齐尺寸。
        diff_y = skip.size(2) - x.size(2)
        diff_x = skip.size(3) - x.size(3)
        x = F.pad(
            x,
            [
                diff_x // 2,
                diff_x - diff_x // 2,
                diff_y // 2,
                diff_y - diff_y // 2,
            ],
        )

        # 在通道维度拼接。
        # 拼接前:
        #   x    [B, C, H, W]
        #   skip [B, C, H, W]
        # 拼接后:
        #   cat  [B, 2C, H, W]
        # 后面的 DoubleConv 会把 2C 融合成 out_channels。
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """最后的像素分类头。

    1x1 卷积只做通道映射，不改变高宽。
    它会把 UNet 解码后的特征通道映射成 num_classes 个类别分数通道。

    对于二分类语义分割：
        输出通道 0 表示背景分数；
        输出通道 1 表示目标分数。
    """

    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor):
        # 输入: [B, base_channels, H, W]
        # 输出: [B, num_classes,   H, W]
        return self.conv(x)


class UNet(nn.Module):
    """UNet semantic segmentation model.

    输入 shape:  [B, 3, H, W]
    输出 shape:  [B, num_classes, H, W]

    结构可以理解成一个 U 字形：

    左边编码器：
        inc   -> down1 -> down2 -> down3 -> down4
        尺寸越来越小，通道越来越多，语义越来越强。

    右边解码器：
        up1 -> up2 -> up3 -> up4 -> outc
        尺寸逐步恢复，每一级都会拼接左边同尺度特征。

    和 FCN 相比，UNet 不是简单把多层 score 相加，而是直接把编码器特征和
    解码器特征 concat 后再卷积融合，所以对边界和小目标通常更友好。
    """

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 3,
        base_channels: int = 64,
        bilinear: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.bilinear = bilinear

        # bilinear=True 时，最底部通道数会少一半。
        # 这样可以抵消双线性上采样版本没有转置卷积降通道的问题，
        # 保持整体参数量更接近经典实现。
        factor = 2 if bilinear else 1

        # 编码器部分。
        #
        # 假设 base_channels=64、输入是 [B, 3, 224, 224]：
        # inc:   [B, 64,  224, 224]
        # down1: [B, 128, 112, 112]
        # down2: [B, 256, 56,  56]
        # down3: [B, 512, 28,  28]
        # down4: [B, 512, 14,  14]   bilinear=True 时
        #
        # 如果 bilinear=False，down4 会输出 [B, 1024, 14, 14]，
        # 后面的转置卷积会负责把通道降回来。
        self.inc = DoubleConv(in_channels, base_channels)
        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 8)
        self.down4 = Down(base_channels * 8, base_channels * 16 // factor)

        # 解码器部分。
        #
        # up1 接收最底部特征 x5，并拼接 down3 的输出 x4；
        # up2 拼接 down2 的输出 x3；
        # up3 拼接 down1 的输出 x2；
        # up4 拼接 inc 的输出 x1。
        #
        # 这样模型既能利用深层语义判断“是什么”，也能利用浅层特征判断“在哪里”。
        self.up1 = Up(base_channels * 16, base_channels * 8 // factor, bilinear)
        self.up2 = Up(base_channels * 8, base_channels * 4 // factor, bilinear)
        self.up3 = Up(base_channels * 4, base_channels * 2 // factor, bilinear)
        self.up4 = Up(base_channels * 2, base_channels, bilinear)
        self.outc = OutConv(base_channels, num_classes)

        self._init_weights()

    def _init_weights(self):
        """初始化 UNet 中新建的卷积层和 BatchNorm 层。

        这里没有使用 ImageNet 预训练主干，所以所有卷积都从头训练。
        Kaiming 初始化适合 ReLU 激活函数，能让训练初期的梯度更稳定。
        """
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor):
        """前向传播。

        输入:
            x: [B, 3, H, W]，B 是 batch size，H/W 是图片高宽。

        输出:
            logits: [B, num_classes, H, W]

        注意这里输出的是 logits，不需要手动 softmax。
        训练时 CrossEntropyLoss 会直接接收 logits；
        预测时对 dim=1 做 argmax 得到最终类别 id。
        """
        # 编码器：逐步缩小空间尺寸，保存每一级特征用于后面的 skip connection。
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # 解码器：逐步上采样，并和对应的编码器特征拼接融合。
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        # 输出每个像素属于各类别的分数图。
        return self.outc(x)


def test_model(
    num_classes: int = 2,
    image_size: tuple[int, int] = (224, 224),
    base_channels: int = 64,
    bilinear: bool = True,
    device: str | torch.device | None = None,
):
    """快速检查模型是否能正常前向传播。

    这个函数不会训练模型，只会随机生成一张假图片，确认：
    1. UNet 可以成功创建；
    2. 前向传播没有维度错误；
    3. 输出尺寸仍然是 [B, num_classes, H, W]。
    """
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = UNet(
        num_classes=num_classes,
        base_channels=base_channels,
        bilinear=bilinear,
    ).to(device)
    model.eval()

    x = torch.randn(1, 3, image_size[0], image_size[1], device=device)
    with torch.no_grad():
        y = model(x)

    print("UNet model test")
    print(f"device: {device}")
    print(f"input shape:  {tuple(x.shape)}")
    print(f"output shape: {tuple(y.shape)}")
    print(f"num classes:  {num_classes}")
    print(f"base channels: {base_channels}")
    return y.shape


if __name__ == "__main__":
    test_model()
