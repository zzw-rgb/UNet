from __future__ import annotations

import numpy as np
import torch


class SegmentationMetric:
    def __init__(self, num_classes: int, ignore_index: int = 255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self):
        self.hist = np.zeros((self.num_classes, self.num_classes), dtype=np.float64)

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        preds_np = preds.detach().cpu().numpy().astype(np.int64)
        targets_np = targets.detach().cpu().numpy().astype(np.int64)

        mask = (
            (targets_np != self.ignore_index)
            & (targets_np >= 0)
            & (targets_np < self.num_classes)
        )
        if not np.any(mask):
            return

        values = self.num_classes * targets_np[mask] + preds_np[mask]
        hist = np.bincount(values, minlength=self.num_classes**2)
        self.hist += hist.reshape(self.num_classes, self.num_classes)

    def compute(self):
        diag = np.diag(self.hist)
        total = self.hist.sum()

        pixel_acc = diag.sum() / total if total > 0 else 0.0

        class_total = self.hist.sum(axis=1)
        class_acc = np.divide(
            diag,
            class_total,
            out=np.full_like(diag, np.nan, dtype=np.float64),
            where=class_total != 0,
        )

        union = self.hist.sum(axis=1) + self.hist.sum(axis=0) - diag
        iou = np.divide(
            diag,
            union,
            out=np.full_like(diag, np.nan, dtype=np.float64),
            where=union != 0,
        )

        return {
            "pixel_acc": float(pixel_acc),
            "mean_pixel_acc": float(np.nanmean(class_acc)) if not np.all(np.isnan(class_acc)) else 0.0,
            "mean_iou": float(np.nanmean(iou)) if not np.all(np.isnan(iou)) else 0.0,
            "class_iou": iou,
        }
