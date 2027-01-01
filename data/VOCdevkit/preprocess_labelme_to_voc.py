#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 LabelMe 的语义分割标注转换成 VOC 格式数据集。

默认目录结构：
  VOC2012/
    JPEGImages/
      xxx.jpg      原始图片
      xxx.json     LabelMe 标注文件
    SegmentationClass/
      xxx.png      转换后的单通道标签图
    ImageSets/
      Segmentation/
        train.txt      训练集图片 id
        val.txt        验证集图片 id
        trainval.txt   全部图片 id

使用方法：
  python preprocess_labelme_to_voc.py --voc-root VOC2012

标签图像素值说明：
  0    背景
  1+   从 LabelMe json 中读取到的类别
  255  忽略区域，标签名为 __ignore__、_ignore_、ignore 时使用
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import random
import shutil
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw


# 忽略标签：这些区域会在标签图中写成 255，训练时通常不参与损失计算。
IGNORE_LABELS = {"__ignore__", "_ignore_", "ignore"}

# 支持查找的原始图片格式。
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def parse_args():
    parser = argparse.ArgumentParser(
        description="将 LabelMe json 标注转换为 VOC 的 SegmentationClass 标签图。"
    )
    parser.add_argument(
        "--voc-root",
        default="VOC2012",
        help="VOC 数据集根目录，例如 VOC2012。",
    )
    parser.add_argument(
        "--json-dir",
        default=None,
        help="LabelMe json 文件所在目录。默认：<voc-root>/JPEGImages。",
    )
    parser.add_argument(
        "--image-dir",
        default=None,
        help="图片输出目录。默认：<voc-root>/JPEGImages。",
    )
    parser.add_argument(
        "--mask-dir",
        default=None,
        help="标签图输出目录。默认：<voc-root>/SegmentationClass。",
    )
    parser.add_argument(
        "--imageset-dir",
        default=None,
        help="训练/验证 txt 输出目录。默认：<voc-root>/ImageSets/Segmentation。",
    )
    parser.add_argument(
        "--labels",
        default=None,
        help=(
            "可选的类别文件，每行一个类别名。若不提供，则按 json 中首次出现的顺序自动收集类别。"
        ),
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="验证集比例。默认：0.2。",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="训练/验证划分用的随机种子。默认：2026。",
    )
    parser.add_argument(
        "--txt-mode",
        choices=("id", "path"),
        default="id",
        help=(
            "写入 train/val txt 的内容。id 表示只写图片名主干，符合 VOC 常用格式；"
            "path 表示写相对图片路径。默认：id。"
        ),
    )
    parser.add_argument(
        "--line-width",
        type=int,
        default=5,
        help="LabelMe 中 line/linestrip 形状转 mask 时使用的线宽像素。默认：5。",
    )
    parser.add_argument(
        "--point-radius",
        type=int,
        default=3,
        help="LabelMe 中 point 形状转 mask 时使用的点半径像素。默认：3。",
    )
    parser.add_argument(
        "--no-copy-images",
        action="store_true",
        help="不把源图片复制到 JPEGImages。",
    )
    parser.add_argument(
        "--flat-imagesets",
        action="store_true",
        help="同时在 ImageSets 目录下直接写一份 train.txt/val.txt/trainval.txt。",
    )
    return parser.parse_args()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def iter_json_files(json_dir: Path):
    return sorted(json_dir.rglob("*.json"))


def clean_label(label: str):
    return label.strip()


def read_labels_file(path: Path):
    """读取用户指定的类别文件，自动跳过空行、注释行和背景类。"""
    labels: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower() in {"background", "_background_", "__background__"}:
            continue
        labels.append(line)
    return labels


def collect_labels(json_files: Iterable[Path]):
    """从所有 LabelMe json 文件中自动收集类别名。"""
    labels: list[str] = []
    seen: set[str] = set()
    for json_path in json_files:
        data = load_json(json_path)
        for shape in data.get("shapes", []):
            label = clean_label(str(shape.get("label", "")))
            if not label or label.lower() in IGNORE_LABELS:
                continue
            if label not in seen:
                seen.add(label)
                labels.append(label)
    return labels


def find_image_for_json(json_path: Path, data: dict, image_dir: Path):
    """根据 json 中的 imagePath 和常见图片后缀查找对应原图。"""
    image_path = data.get("imagePath")
    candidates: list[Path] = []

    if image_path:
        image_name = Path(str(image_path).replace("\\", "/")).name
        candidates.extend(
            [
                json_path.parent / image_path,
                json_path.parent / image_name,
                image_dir / image_name,
            ]
        )

    for ext in IMAGE_EXTENSIONS:
        candidates.append(json_path.with_suffix(ext))
        candidates.append(image_dir / f"{json_path.stem}{ext}")

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def write_image_from_json_data(data: dict, output_path: Path):
    """当 json 内嵌 imageData 时，直接解码生成原图文件。"""
    image_data = data.get("imageData")
    if not image_data:
        return None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(base64.b64decode(image_data))
    return output_path


def get_image_size(data: dict, image_path: Path | None):
    """优先使用 json 中记录的宽高；没有宽高时再读取图片尺寸。"""
    width = data.get("imageWidth")
    height = data.get("imageHeight")
    if width and height:
        return int(width), int(height)
    if image_path is None:
        raise ValueError("json 缺少 imageWidth/imageHeight，且没有找到对应图片。")
    with Image.open(image_path) as img:
        return img.size


def as_xy(points: Iterable[Iterable[float]]):
    return [(float(x), float(y)) for x, y in points]


def draw_shape(
    draw: ImageDraw.ImageDraw,
    shape: dict,
    value: int,
    line_width: int,
    point_radius: int,
):
    """把 LabelMe 的一个 shape 按类别 id 画到单通道 mask 上。"""
    points = as_xy(shape.get("points", []))
    if not points:
        return

    shape_type = shape.get("shape_type") or "polygon"
    shape_type = str(shape_type).lower()

    if shape_type == "polygon":
        if len(points) >= 3:
            draw.polygon(points, fill=value)
    elif shape_type == "rectangle":
        if len(points) >= 2:
            x1, y1 = points[0]
            x2, y2 = points[1]
            draw.rectangle([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)], fill=value)
    elif shape_type == "circle":
        if len(points) >= 2:
            cx, cy = points[0]
            px, py = points[1]
            radius = math.hypot(px - cx, py - cy)
            draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=value)
    elif shape_type in {"line", "linestrip"}:
        if len(points) >= 2:
            draw.line(points, fill=value, width=line_width, joint="curve")
    elif shape_type == "point":
        x, y = points[0]
        r = point_radius
        draw.ellipse([x - r, y - r, x + r, y + r], fill=value)
    else:
        print(f"[警告] 暂不支持 shape_type='{shape_type}'，已跳过。")


def voc_palette():
    """生成 VOC 常用调色板，方便直接查看标签图颜色。"""
    palette: list[int] = []
    for i in range(256):
        lab = i
        r = g = b = 0
        for j in range(8):
            r |= ((lab >> 0) & 1) << (7 - j)
            g |= ((lab >> 1) & 1) << (7 - j)
            b |= ((lab >> 2) & 1) << (7 - j)
            lab >>= 3
        palette.extend([r, g, b])
    return palette


def save_mask(mask: Image.Image, output_path: Path):
    """保存带 VOC 调色板的 png 标签图。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    paletted = mask.convert("P")
    paletted.putpalette(voc_palette())
    paletted.save(output_path)


def copy_image_if_needed(src: Path | None, dst: Path, no_copy: bool):
    """需要时把原图复制到 JPEGImages 目录。"""
    if no_copy or src is None:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() == dst.resolve():
        return
    shutil.copy2(src, dst)


def split_ids(items: list[str], val_ratio: float, seed: int):
    if not 0 <= val_ratio < 1:
        raise ValueError("--val-ratio 必须在 [0, 1) 范围内。")

    # 固定随机种子，保证每次运行得到的训练/验证划分一致。
    shuffled = items[:]
    random.Random(seed).shuffle(shuffled)
    val_count = int(round(len(shuffled) * val_ratio))
    if len(shuffled) > 1 and val_ratio > 0:
        val_count = max(1, val_count)
    val_ids = sorted(shuffled[:val_count])
    train_ids = sorted(shuffled[val_count:])
    return train_ids, val_ids


def write_txt(path: Path, lines: Iterable[str]):
    """按一行一个样本的格式写 txt 文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_imagesets(
    imageset_dir: Path,
    train: list[str],
    val: list[str],
    all_items: list[str],
    flat_dir: Path | None = None,
):
    """写出训练集、验证集和全集的 txt 文件。"""
    for out_dir in [imageset_dir] + ([flat_dir] if flat_dir else []):
        write_txt(out_dir / "train.txt", train)
        write_txt(out_dir / "val.txt", val)
        write_txt(out_dir / "trainval.txt", all_items)


def main():
    args = parse_args()

    voc_root = Path(args.voc_root)
    json_dir = Path(args.json_dir) if args.json_dir else voc_root / "JPEGImages"
    image_dir = Path(args.image_dir) if args.image_dir else voc_root / "JPEGImages"
    mask_dir = Path(args.mask_dir) if args.mask_dir else voc_root / "SegmentationClass"
    imageset_dir = Path(args.imageset_dir) if args.imageset_dir else voc_root / "ImageSets" / "Segmentation"

    json_files = iter_json_files(json_dir)
    if not json_files:
        raise FileNotFoundError(f"没有在该目录找到 LabelMe json 文件：{json_dir}")

    labels = read_labels_file(Path(args.labels)) if args.labels else collect_labels(json_files)
    if len(labels) > 254:
        raise ValueError("VOC 标签图最多支持 254 个类别，另加背景和忽略区域。")
    label_to_id = {label: idx + 1 for idx, label in enumerate(labels)}

    written_items: list[str] = []
    path_items: list[str] = []

    for json_path in json_files:
        data = load_json(json_path)
        src_image = find_image_for_json(json_path, data, image_dir)

        if src_image is None:
            image_name = Path(str(data.get("imagePath") or f"{json_path.stem}.jpg")).name
            src_image = write_image_from_json_data(data, image_dir / image_name)
        if src_image is None:
            raise FileNotFoundError(f"没有找到 json 对应图片，且 imageData 为空：{json_path}")

        image_name = Path(str(data.get("imagePath") or src_image.name).replace("\\", "/")).name
        if not Path(image_name).suffix:
            image_name = src_image.name
        dst_image = image_dir / image_name

        width, height = get_image_size(data, src_image)
        mask = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(mask)

        for shape in data.get("shapes", []):
            label = clean_label(str(shape.get("label", "")))
            if not label:
                continue
            value = 255 if label.lower() in IGNORE_LABELS else label_to_id.get(label)
            if value is None:
                raise KeyError(f"类别 '{label}' 不在类别文件中：{json_path}")
            draw_shape(draw, shape, int(value), args.line_width, args.point_radius)

        copy_image_if_needed(src_image, dst_image, args.no_copy_images)
        save_mask(mask, mask_dir / f"{Path(image_name).stem}.png")

        if args.txt_mode == "path":
            item = str(Path("JPEGImages") / image_name).replace("\\", "/")
        else:
            item = Path(image_name).stem
        written_items.append(item)
        path_items.append(f"JPEGImages/{image_name} SegmentationClass/{Path(image_name).stem}.png")

    written_items = sorted(set(written_items))
    train_items, val_items = split_ids(written_items, args.val_ratio, args.seed)
    flat_dir = voc_root / "ImageSets" if args.flat_imagesets else None
    write_imagesets(imageset_dir, train_items, val_items, written_items, flat_dir=flat_dir)

    write_txt(voc_root / "class_names.txt", ["_background_"] + labels)
    write_txt(
        voc_root / "label_map.txt",
        [f"0 _background_"] + [f"{idx} {label}" for label, idx in label_to_id.items()],
    )
    write_txt(voc_root / "image_mask_pairs.txt", sorted(set(path_items)))

    print("处理完成。")
    print(f"json 文件数量：{len(json_files)}")
    print(f"类别映射：{label_to_id}")
    print(f"标签图目录：{mask_dir}")
    print(f"数据集划分目录：{imageset_dir}")
    print(f"训练集：{len(train_items)}，验证集：{len(val_items)}，全集：{len(written_items)}")


if __name__ == "__main__":
    main()
