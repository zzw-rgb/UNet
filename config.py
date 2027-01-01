from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent

# 数据集根目录默认放在项目的 data/VOCdevkit/VOC2012 下。
# 目录结构需要保持 VOC 语义分割格式：
# data/VOCdevkit/VOC2012/
#   JPEGImages/
#   SegmentationClass/
#   ImageSets/Segmentation/train.txt
#   ImageSets/Segmentation/val.txt
DATA_ROOT = PROJECT_ROOT / "data" / "VOCdevkit" / "VOC2012"

# 示例数据集默认有 2 个类别：
# 0 _background_
# 1 Dash
# 如果数据集目录下存在 class_names.txt，train.py 会优先读取文件中的类别名，
# 并用类别名数量覆盖这里的 NUM_CLASSES。
NUM_CLASSES = 2

# mask 中像素值为 255 的区域会被忽略，不参与 loss 和指标计算。
IGNORE_INDEX = 255

# 输入图像统一 resize 到这个尺寸，格式为 (高, 宽)。
IMAGE_SIZE = (224, 224)

# 训练时每个 batch 的图片数量。显存不够时可以调小。
BATCH_SIZE = 2

# 训练总轮数。
EPOCHS = 2

# 学习率，控制每次参数更新的步幅。
LR = 1e-4

# DataLoader 使用的子进程数量。Windows 下设为 0 更稳，速度需要时可再调大。
NUM_WORKERS = 0

# 随机种子，用来尽量保证每次训练结果可复现。
SEED = 42

# UNet 的基础通道数。64 是经典设置；如果显存紧张，可以改成 32。
BASE_CHANNELS = 64

# True 表示解码器使用双线性上采样；False 表示使用转置卷积上采样。
BILINEAR_UPSAMPLE = True

# 权重和预测结果的保存目录。
WEIGHTS_DIR = PROJECT_ROOT / "weights"
OUT_DIR = PROJECT_ROOT / "img_out"

# 训练过程中保存的最佳权重和最后一轮权重文件名。
BEST_WEIGHT_NAME = "best_unet.pth"
LAST_WEIGHT_NAME = "last_unet.pth"

# ImageNet 预训练模型常用的归一化均值和标准差。
# 输入图片会先转成 [0, 1]，再按 (image - MEAN) / STD 做归一化。
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
