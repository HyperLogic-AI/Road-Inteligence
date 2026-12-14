from pathlib import Path

import cv2
import numpy as np
import torch

from roadvision import ANCHORS, REFERENCE_Y, pair


class RoadSurface:
    def __init__(self, source: Path, device):
        from transformers import SegformerForSemanticSegmentation

        self.device = device
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.network = SegformerForSemanticSegmentation.from_pretrained(source, local_files_only=True)
        self.network = self.network.to(device=device, dtype=self.dtype).eval()
        self.mean = torch.tensor([.485, .456, .406], device=device, dtype=self.dtype)[None, :, None, None]
        self.std = torch.tensor([.229, .224, .225], device=device, dtype=self.dtype)[None, :, None, None]

    @torch.inference_mode()
    def __call__(self, frame):
        sized = cv2.resize(frame, (640, 384), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(sized, cv2.COLOR_BGR2RGB)
        pixels = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(self.device, self.dtype) / 255
        logits = self.network(pixel_values=(pixels - self.mean) / self.std).logits.float()
        road = (logits[:, 0] - logits[:, 1:].max(1).values)[0].cpu().numpy()
        return road


def edges_from_surface(road):
    height, width = road.shape
    grid = np.linspace(0, 1, width)
    center_column = round(.5 * (width - 1))
    indices = np.unique(np.rint(ANCHORS * (height - 1)).astype(int))
    coords = []
    for index in indices:
        row = road[index]
        valid = row > 0
        good = np.flatnonzero(valid)
        if not good.size:
            continue
        seed = good[np.argmin(abs(good - center_column))]
        if abs(seed - center_column) > .105 * width:
            continue
        negative = np.flatnonzero(~valid[:seed])
        positive = np.flatnonzero(~valid[seed:]) + seed
        left = negative[-1] if len(negative) else -1
        right = positive[0] if len(positive) else width
        if left < 1 or right > width - 2 or right - left < 8:
            continue
        left_x = np.interp(0, row[left:left + 2], grid[left:left + 2])
        right_x = np.interp(0, row[right - 1:right + 1][::-1], grid[right - 1:right + 1][::-1])
        coords.append((index / (height - 1), left_x, right_x))
    if len(coords) < 7:
        return None
    rows, left_x, right_x = np.asarray(coords).T
    if rows[-1] < .865 or rows[0] > .74:
        return None
    result = []
    for columns in (left_x, right_x):
        weights = np.ones(len(rows))
        for _ in range(4):
            fit = np.polynomial.Polynomial.fit(rows, columns, 2, w=weights)
            weights = 1 / np.maximum(1, abs(fit(rows) - columns) / .018)
        result.append(fit(ANCHORS))
    curves = np.stack(result)
    if pair(*curves, flexible=True) is None:
        return None
    left, right = [np.interp(REFERENCE_Y, ANCHORS, curve) for curve in curves]
    return curves if left < .5 < right else None
