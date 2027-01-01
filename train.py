from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import InterpolationMode

import config as cfg
from model import UNet
from utils import SegmentationMetric, VOCSegmentation, load_class_names
from utils.visualize import decode_mask, save_prediction_samples


def set_seed(seed: int):
    """固定随机种子，尽量让每次训练结果可复现。"""
    # Python 自带 random、numpy、torch 都有各自的随机数生成器，
    # 所以需要分别设置，避免数据打乱、初始化权重等步骤每次都不同。
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        # 如果使用 GPU，也同步设置 CUDA 的随机种子。
        torch.cuda.manual_seed_all(seed)


def get_num_classes(data_root: Path, cli_num_classes: int | None):
    """确定数据集类别数。

    优先级：
    1. 如果命令行传入 --num-classes，就使用命令行的值；
    2. 如果数据集目录下存在 class_names.txt，就按文件中的类别数量；
    3. 否则使用 config.py 里的默认 NUM_CLASSES。
    """
    if cli_num_classes is not None:
        return cli_num_classes
    class_names = load_class_names(data_root)
    return len(class_names) if class_names else cfg.NUM_CLASSES


def get_model_config(args: argparse.Namespace, checkpoint: dict | None = None):
    """读取 UNet 结构参数。

    如果 checkpoint 里保存过模型结构，就优先使用 checkpoint 的值，避免推理或继续训练时
    因为 base_channels / bilinear 和训练时不一致导致权重加载失败。
    """
    checkpoint_config = checkpoint.get("model_config", {}) if checkpoint else {}
    base_channels = int(
        checkpoint_config.get(
            "base_channels",
            getattr(args, "base_channels", cfg.BASE_CHANNELS),
        )
    )
    bilinear_value = checkpoint_config.get(
        "bilinear",
        getattr(args, "bilinear", cfg.BILINEAR_UPSAMPLE),
    )
    if isinstance(bilinear_value, str):
        bilinear = bilinear_value.lower() not in ("0", "false", "no", "off")
    else:
        bilinear = bool(bilinear_value)

    return {
        "base_channels": base_channels,
        "bilinear": bilinear,
    }


def create_model(
    num_classes: int,
    args: argparse.Namespace,
    device: torch.device,
    checkpoint: dict | None = None,
):
    model_config = get_model_config(args, checkpoint)
    model = UNet(
        num_classes=int(num_classes),
        base_channels=model_config["base_channels"],
        bilinear=model_config["bilinear"],
    ).to(device)
    return model, model_config


def make_loader(args: argparse.Namespace, split: str, shuffle: bool):
    """构建 VOC 格式语义分割数据集和 DataLoader。

    split 可以是 train 或 val，对应读取 ImageSets/Segmentation/train.txt
    或 val.txt。图片会在 VOCSegmentation 内部 resize、归一化，mask 会保持
    最近邻插值，避免类别 id 被插值成小数。
    """
    dataset = VOCSegmentation(
        data_root=args.data_root,
        split=split,
        image_size=tuple(args.image_size),
        mean=cfg.MEAN,
        std=cfg.STD,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        # pin_memory=True 可以让 CPU 到 GPU 的数据拷贝更快。
        # 只有在 CUDA 可用时才打开，CPU 训练时不需要。
        pin_memory=torch.cuda.is_available(),
    )
    return dataset, loader


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    num_classes: int,
    ignore_index: int,
):
    """训练一个 epoch。

    流程：
    1. model.train() 打开训练模式；
    2. 前向传播得到每个像素的类别 logits；
    3. 用 CrossEntropyLoss 计算像素级分类损失；
    4. 反向传播并更新参数；
    5. 同时统计 pixel accuracy、mean IoU 等分割指标。
    """
    model.train()
    metric = SegmentationMetric(num_classes, ignore_index)
    total_loss = 0.0

    for images, masks in loader:
        # images: [B, 3, H, W]
        # masks:  [B, H, W]，每个像素是类别 id。
        images = images.to(device)
        masks = masks.to(device)

        # logits: [B, num_classes, H, W]，还没有经过 softmax。
        # CrossEntropyLoss 内部会做 log-softmax，所以这里直接传 logits。
        logits = model(images)
        loss = criterion(logits, masks)

        # 标准 PyTorch 三步：
        # 1. zero_grad 清空上一轮累积的梯度；
        # 2. backward 根据 loss 反向传播，计算当前 batch 的梯度；
        # 3. step 根据梯度更新模型参数。
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # loss.item() 是当前 batch 的平均 loss。
        # 乘以 batch size 后累加，最后再除以整个数据集大小，得到 epoch 平均 loss。
        total_loss += loss.item() * images.size(0)

        # logits.argmax(dim=1) 将 [B, C, H, W] 变为 [B, H, W]，
        # 每个像素位置取分数最高的类别，作为预测 mask。
        metric.update(logits.argmax(dim=1), masks)

    avg_loss = total_loss / len(loader.dataset)
    return avg_loss, metric.compute()


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    ignore_index: int,
):
    """在验证集上评估模型。

    验证阶段不需要梯度，所以函数外面加了 @torch.no_grad()。
    model.eval() 会关闭 Dropout、固定 BatchNorm 的行为，使评估更稳定。
    """
    model.eval()
    metric = SegmentationMetric(num_classes, ignore_index)
    total_loss = 0.0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        # 验证阶段只做前向传播，不更新参数。
        # 这里仍然计算 loss，是为了观察验证集上的拟合情况。
        logits = model(images)
        loss = criterion(logits, masks)

        total_loss += loss.item() * images.size(0)
        metric.update(logits.argmax(dim=1), masks)

    avg_loss = total_loss / len(loader.dataset)
    return avg_loss, metric.compute()


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: optim.Optimizer,
    epoch: int,
    num_classes: int,
    class_names: list[str],
    best_miou: float,
    model_config: dict,
):
    """保存训练权重和训练状态。

    除了模型参数，还保存 optimizer、epoch、类别数和当前 best_miou，
    这样后续可以用 --resume 从中断位置继续训练。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            # model: 模型参数。预测和继续训练都必须依赖它。
            "model": model.state_dict(),
            # optimizer: 优化器状态。继续训练时保留 AdamW 的动量等内部状态。
            "optimizer": optimizer.state_dict(),
            # epoch: 当前训练到第几轮。resume 时会从 epoch + 1 开始。
            "epoch": epoch,
            # 类别信息也写进 checkpoint，推理时就不用完全依赖外部配置。
            "num_classes": num_classes,
            "class_names": class_names,
            "best_miou": best_miou,
            "model_config": model_config,
        },
        path,
    )


def load_checkpoint(path: Path, device: torch.device):
    """加载权重文件。

    为了兼容两种常见保存方式：
    - 本项目保存的是包含 "model" 字段的完整 checkpoint；
    - 有些代码只保存 state_dict，这里会自动包装成 {"model": ...}。
    """
    checkpoint = torch.load(path, map_location=device)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        return checkpoint
    return {"model": checkpoint}


def plot_history(history: list[dict[str, float]], out_dir: Path):
    """把训练过程中的 loss 和 mIoU 曲线保存成图片。"""
    if not history:
        return

    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = [item["epoch"] for item in history]

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, [item["train_loss"] for item in history], label="train")
    plt.plot(epochs, [item["val_loss"] for item in history], label="val")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.grid(True)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, [item["train_miou"] for item in history], label="train")
    plt.plot(epochs, [item["val_miou"] for item in history], label="val")
    plt.xlabel("epoch")
    plt.ylabel("mIoU")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig(out_dir / "train_curves.png", dpi=160)
    plt.close()


def run_train(args: argparse.Namespace):
    """训练入口。

    直接运行 train.py 时默认进入这里：
    1. 读取训练集/验证集；
    2. 创建 UNet 模型；
    3. 按 epoch 训练并验证；
    4. 保存 last/best 权重；
    5. 训练结束后保存曲线和若干验证集预测样例。
    """
    set_seed(args.seed)
    args.data_root = Path(args.data_root)
    args.weights_dir = Path(args.weights_dir)
    args.out_dir = Path(args.out_dir)

    # device 可能是 "cuda" 或 "cpu"。
    # 默认配置会优先使用 CUDA，没有显卡时自动退回 CPU。
    device = torch.device(args.device)

    # class_names 主要用于保存 checkpoint 和打印信息。
    # num_classes 决定模型最后输出多少个通道，也决定 CrossEntropyLoss 的类别范围。
    class_names = load_class_names(args.data_root)
    num_classes = get_num_classes(args.data_root, args.num_classes)

    # 如果指定 --resume，就先读取 checkpoint。
    # 后面创建模型时会复用 checkpoint 中保存的 UNet 结构参数。
    resume_checkpoint = load_checkpoint(Path(args.resume), device) if args.resume else None
    if resume_checkpoint and "num_classes" in resume_checkpoint:
        num_classes = int(resume_checkpoint["num_classes"])
    if resume_checkpoint and resume_checkpoint.get("class_names"):
        class_names = resume_checkpoint["class_names"]

    # 分别构建训练集和验证集。训练集打乱顺序，验证集保持固定顺序。
    train_dataset, train_loader = make_loader(args, "train", shuffle=True)
    val_dataset, val_loader = make_loader(args, "val", shuffle=False)

    # 创建 UNet。输出通道数等于类别数，输出尺寸和输入图片保持一致。
    model, model_config = create_model(num_classes, args, device, resume_checkpoint)

    # CrossEntropyLoss 用于多类别像素分类。
    # 输入 logits: [B, num_classes, H, W]
    # 标签 masks:  [B, H, W]
    # ignore_index=255 表示标签中像素值为 255 的区域不参与 loss 计算。
    criterion = nn.CrossEntropyLoss(ignore_index=args.ignore_index)

    # AdamW 是 Adam 的改进版本，把 weight_decay 和梯度更新解耦。
    # 对这种中小规模学习代码来说，AdamW 通常比普通 SGD 更容易快速收敛。
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # 如果指定 --resume，就从已有 checkpoint 继续训练。
    start_epoch = 1
    best_miou = -1.0
    if resume_checkpoint:
        model.load_state_dict(resume_checkpoint["model"])
        if "optimizer" in resume_checkpoint:
            optimizer.load_state_dict(resume_checkpoint["optimizer"])
        start_epoch = int(resume_checkpoint.get("epoch", 0)) + 1
        best_miou = float(resume_checkpoint.get("best_miou", -1.0))

    print(f"Device: {device}")
    print(f"Dataset: {args.data_root}")
    print(f"Classes: {num_classes} {class_names if class_names else ''}")
    print(f"Model: UNet {model_config}")
    print(f"Train/Val: {len(train_dataset)}/{len(val_dataset)}")

    history: list[dict[str, float]] = []
    best_path = args.weights_dir / cfg.BEST_WEIGHT_NAME
    last_path = args.weights_dir / cfg.LAST_WEIGHT_NAME

    for epoch in range(start_epoch, args.epochs + 1):
        tic = time.time()

        # 每个 epoch 都先训练，再验证。验证集 mIoU 用来判断是否保存 best 权重。
        train_loss, train_scores = train_one_epoch(
            model, train_loader, criterion, optimizer, device, num_classes, args.ignore_index
        )
        val_loss, val_scores = validate(
            model, val_loader, criterion, device, num_classes, args.ignore_index
        )

        train_miou = float(train_scores["mean_iou"])
        val_miou = float(val_scores["mean_iou"])
        cost = time.time() - tic

        # history 会在训练结束后用于绘制 train_curves.png。
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_miou": train_miou,
                "val_miou": val_miou,
            }
        )

        print(
            f"Epoch [{epoch:03d}/{args.epochs:03d}] "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"train_mIoU={train_miou:.4f} val_mIoU={val_miou:.4f} "
            f"time={cost:.1f}s"
        )

        # best_miou 记录验证集上的最佳 mean IoU。
        # 如果当前 epoch 的 val_miou 更高，就保存一份 best checkpoint。
        if val_miou > best_miou:
            best_miou = val_miou
            save_checkpoint(
                best_path,
                model,
                optimizer,
                epoch,
                num_classes,
                class_names,
                best_miou,
                model_config,
            )
            print(f"Saved best checkpoint: {best_path}")

        # last checkpoint 每个 epoch 都保存，方便中断后用 --resume 继续训练。
        # 这里放在 best_miou 更新之后保存，可以保证 last 里的 best_miou 也是最新值。
        save_checkpoint(
            last_path,
            model,
            optimizer,
            epoch,
            num_classes,
            class_names,
            best_miou,
            model_config,
        )

    plot_history(history, args.out_dir)
    save_prediction_samples(
        model,
        val_dataset,
        device,
        args.out_dir,
        num_classes,
        cfg.MEAN,
        cfg.STD,
        sample_count=args.sample_count,
    )
    print(f"Done. Weights: {args.weights_dir}")
    print(f"Images: {args.out_dir}")


def build_model_for_inference(
    args: argparse.Namespace,
    device: torch.device,
    require_checkpoint: bool = True,
):
    """创建推理用模型，并尽量加载训练好的权重。

    默认读取 weights/best_unet.pth，也可以通过 --checkpoint 指定其他权重。
    require_checkpoint=True 时，如果找不到权重会直接报错；
    require_checkpoint=False 时，会使用随机初始化模型跑通预测流程，方便检查代码。
    """
    checkpoint_path = Path(args.checkpoint or Path(args.weights_dir) / cfg.BEST_WEIGHT_NAME)
    if checkpoint_path.exists():
        checkpoint = load_checkpoint(checkpoint_path, device)
        num_classes = args.num_classes or checkpoint.get("num_classes") or get_num_classes(Path(args.data_root), None)

        # 这里先创建同结构模型，再把训练好的 state_dict 加载进去。
        model, _ = create_model(int(num_classes), args, device, checkpoint)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        return model, int(num_classes), checkpoint_path

    if require_checkpoint:
        raise FileNotFoundError(
            f"Cannot find checkpoint: {checkpoint_path}. "
            "Run training first or pass --checkpoint to an existing .pth file."
        )

    num_classes = args.num_classes or get_num_classes(Path(args.data_root), None)

    # 找不到 checkpoint 且允许随机权重预测时，会走到这里。
    # 这个分支只适合检查代码流程，不代表模型有实际分割能力。
    model, _ = create_model(int(num_classes), args, device)
    model.eval()
    return model, int(num_classes), None


def run_eval(args: argparse.Namespace):
    """验证入口：加载训练好的权重，在验证集上计算 loss 和分割指标。"""
    args.data_root = Path(args.data_root)
    args.out_dir = Path(args.out_dir)
    device = torch.device(args.device)

    dataset, loader = make_loader(args, "val", shuffle=False)
    model, num_classes, checkpoint_path = build_model_for_inference(args, device)
    criterion = nn.CrossEntropyLoss(ignore_index=args.ignore_index)

    print(f"Checkpoint: {checkpoint_path}")

    val_loss, val_scores = validate(model, loader, criterion, device, num_classes, args.ignore_index)
    print(f"Val loss: {val_loss:.4f}")
    print(f"Pixel Acc: {float(val_scores['pixel_acc']):.4f}")
    print(f"Mean Pixel Acc: {float(val_scores['mean_pixel_acc']):.4f}")
    print(f"mIoU: {float(val_scores['mean_iou']):.4f}")

    save_prediction_samples(
        model,
        dataset,
        device,
        args.out_dir,
        num_classes,
        cfg.MEAN,
        cfg.STD,
        sample_count=args.sample_count,
    )
    print(f"Images: {args.out_dir}")


@torch.no_grad()
def run_predict(args: argparse.Namespace):
    """单张图片预测入口。

    main.py 会默认调用这里，对项目根目录下的 test.jpg 做预测。
    输出两张图片：
    - *_mask.png：模型预测出的彩色分割 mask；
    - *_overlay.png：原图和 mask 的半透明叠加图。
    """
    if not args.image:
        raise ValueError("Please pass --image for predict mode.")

    args.data_root = Path(args.data_root)
    args.out_dir = Path(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    # main.py 默认不强制要求 checkpoint 存在，这样没有训练权重时也能跑通流程。
    # 如果用户显式传了 --checkpoint，则 require_checkpoint=True，路径错误会直接报错。
    model, num_classes, checkpoint_path = build_model_for_inference(
        args,
        device,
        require_checkpoint=args.checkpoint is not None,
    )
    if checkpoint_path is None:
        print(
            "Warning: no trained checkpoint was found. "
            "Running predict with randomly initialized weights."
        )
    else:
        print(f"Checkpoint: {checkpoint_path}")

    image_path = Path(args.image)
    image = Image.open(image_path).convert("RGB")
    original_size = image.size

    # 模型训练时使用固定 image_size，所以预测时也先 resize 到同样大小。
    # 得到预测 mask 后，再用最近邻插值 resize 回原图尺寸。
    resized = TF.resize(image, tuple(args.image_size), interpolation=InterpolationMode.BILINEAR)
    tensor = TF.to_tensor(resized)
    tensor = TF.normalize(tensor, mean=cfg.MEAN, std=cfg.STD).unsqueeze(0).to(device)

    # tensor shape: [1, 3, H, W]。
    # unsqueeze(0) 增加 batch 维度，因为模型始终按 batch 输入处理。
    logits = model(tensor)

    # 对类别维度取 argmax，得到每个像素最终预测的类别 id。
    pred = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
    nearest = Image.Resampling.NEAREST if hasattr(Image, "Resampling") else Image.NEAREST

    # decode_mask 会把类别 id 映射成 RGB 颜色，便于人眼查看。
    # resize mask 时必须使用最近邻插值，否则类别 id/颜色会被双线性插值混合。
    mask = decode_mask(pred, num_classes).resize(original_size, nearest)

    # overlay 是原图和预测 mask 的半透明叠加图，方便检查分割边界是否贴合目标。
    overlay = Image.blend(image, mask, alpha=0.45)

    mask_path = args.out_dir / f"{image_path.stem}_mask.png"
    overlay_path = args.out_dir / f"{image_path.stem}_overlay.png"
    mask.save(mask_path)
    overlay.save(overlay_path)
    print(f"Saved: {mask_path}")
    print(f"Saved: {overlay_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="UNet semantic segmentation learning code")

    # mode 决定 train.py 当前执行哪条流程：
    # train   训练模型；
    # eval    加载权重，在验证集上计算指标；
    # predict 加载权重，对单张图片做预测。
    parser.add_argument("--mode", choices=("train", "eval", "predict"), default="train")

    # 数据和类别相关参数。
    parser.add_argument("--data-root", default=str(cfg.DATA_ROOT))
    parser.add_argument("--num-classes", type=int, default=None)
    parser.add_argument("--image-size", type=int, nargs=2, default=list(cfg.IMAGE_SIZE))

    # 训练超参数。
    parser.add_argument("--batch-size", type=int, default=cfg.BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=cfg.EPOCHS)
    parser.add_argument("--lr", type=float, default=cfg.LR)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=cfg.NUM_WORKERS)
    parser.add_argument("--ignore-index", type=int, default=cfg.IGNORE_INDEX)
    parser.add_argument("--seed", type=int, default=cfg.SEED)

    # 文件路径相关参数。
    parser.add_argument("--weights-dir", default=str(cfg.WEIGHTS_DIR))
    parser.add_argument("--out-dir", default=str(cfg.OUT_DIR))
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--image", default=None)
    parser.add_argument("--sample-count", type=int, default=3)

    # 设备和 UNet 结构设置。
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--base-channels", type=int, default=cfg.BASE_CHANNELS)
    parser.add_argument("--bilinear", action="store_true", default=cfg.BILINEAR_UPSAMPLE)
    parser.add_argument("--transposed-conv", action="store_false", dest="bilinear")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.mode == "train":
        run_train(args)
    elif args.mode == "eval":
        run_eval(args)
    else:
        run_predict(args)


if __name__ == "__main__":
    main()
