from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as cfg
from utils import VOCSegmentation, load_class_names


def main():
    data_root = Path(sys.argv[1]) if len(sys.argv) > 1 else cfg.DATA_ROOT
    class_names = load_class_names(data_root)
    print(f"Dataset: {data_root}")
    print(f"Classes ({len(class_names)}): {class_names}")

    for split in ("train", "val"):
        dataset = VOCSegmentation(data_root, split=split, image_size=cfg.IMAGE_SIZE)
        image, mask = dataset[0]
        print(
            f"{split}: {len(dataset)} samples, "
            f"image={tuple(image.shape)}, mask={tuple(mask.shape)}, "
            f"mask_min={int(mask.min())}, mask_max={int(mask.max())}"
        )


if __name__ == "__main__":
    main()
