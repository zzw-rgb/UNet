from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image


DEFAULT_PALETTE = np.array(
    [
        [0, 0, 0],
        [220, 20, 60],
        [0, 128, 0],
        [30, 144, 255],
        [255, 165, 0],
        [138, 43, 226],
        [255, 215, 0],
        [0, 206, 209],
        [255, 105, 180],
        [128, 128, 128],
        [154, 205, 50],
        [70, 130, 180],
        [205, 92, 92],
        [46, 139, 87],
        [255, 99, 71],
        [100, 149, 237],
        [218, 112, 214],
        [189, 183, 107],
        [95, 158, 160],
        [244, 164, 96],
        [255, 255, 255],
    ],
    dtype=np.uint8,
)


def _palette(num_classes: int):
    if num_classes <= len(DEFAULT_PALETTE):
        return DEFAULT_PALETTE[:num_classes]

    rng = np.random.default_rng(2026)
    extra = rng.integers(0, 255, size=(num_classes - len(DEFAULT_PALETTE), 3), dtype=np.uint8)
    return np.vstack([DEFAULT_PALETTE, extra])


def decode_mask(mask: np.ndarray, num_classes: int):
    colors = _palette(num_classes)
    clipped = np.clip(mask, 0, num_classes - 1)
    return Image.fromarray(colors[clipped].astype(np.uint8))


def denormalize(image_tensor: torch.Tensor, mean: tuple[float, ...], std: tuple[float, ...]):
    image = image_tensor.detach().cpu().clone()
    mean_tensor = torch.tensor(mean).view(3, 1, 1)
    std_tensor = torch.tensor(std).view(3, 1, 1)
    image = image * std_tensor + mean_tensor
    image = image.clamp(0, 1)
    array = (image.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return Image.fromarray(array)


def save_prediction_samples(
    model: torch.nn.Module,
    dataset,
    device: torch.device,
    out_dir: str | Path,
    num_classes: int,
    mean: tuple[float, ...],
    std: tuple[float, ...],
    sample_count: int = 3,
):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model.eval()
    count = min(sample_count, len(dataset))
    with torch.no_grad():
        for index in range(count):
            image, mask = dataset[index]
            logits = model(image.unsqueeze(0).to(device))
            pred = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

            original = denormalize(image, mean, std)
            label = decode_mask(mask.numpy().astype(np.uint8), num_classes)
            pred_color = decode_mask(pred, num_classes)

            width, height = original.size
            canvas = Image.new("RGB", (width * 3, height))
            canvas.paste(original, (0, 0))
            canvas.paste(label, (width, 0))
            canvas.paste(pred_color, (width * 2, 0))
            canvas.save(out_path / f"sample_{index}.png")
