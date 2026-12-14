from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


IMAGE_WIDTH, IMAGE_HEIGHT = 448, 256
MAP_WIDTH, MAP_HEIGHT = IMAGE_WIDTH // 2, IMAGE_HEIGHT // 2


def normalize(images):
    return images / 127.5 - 1


class LaneHeatmap(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = resnet18(weights=None)
        self.backbone.layer4 = nn.Identity()
        self.backbone.fc = nn.Identity()
        self.context = nn.Sequential(nn.Conv2d(256, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU())
        self.middle = nn.Conv2d(128, 48, 1)
        self.detail = nn.Conv2d(64, 48, 1)
        self.edges = nn.Conv2d(64, 24, 1)
        self.decode = nn.Sequential(nn.Conv2d(48, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU())
        self.head = nn.Sequential(nn.Conv2d(24, 16, 3, padding=1), nn.BatchNorm2d(16),
                                  nn.ReLU(), nn.Conv2d(16, 1, 1))

    def initialize(self, path: Path):
        weights = torch.load(path, map_location="cpu", weights_only=True)["model"]
        self.backbone.load_state_dict({
            name.removeprefix("module.").removeprefix("model."): value
            for name, value in weights.items()
            if name.removeprefix("module.").removeprefix("model.") in self.backbone.state_dict()
            and name.removeprefix("module.").startswith("model.")
        })

    def features(self, images):
        base = self.backbone
        stem = base.relu(base.bn1(base.conv1(images)))
        detail = base.layer1(base.maxpool(stem))
        middle = base.layer2(detail)
        context = self.context(base.layer3(middle))
        middle = F.relu(self.middle(middle) + F.interpolate(context, size=middle.shape[-2:],
                                                           mode="bilinear", align_corners=False))
        detail = self.decode(self.detail(detail) + F.interpolate(middle, size=detail.shape[-2:],
                                                                 mode="bilinear", align_corners=False))
        merged = self.edges(stem) + F.interpolate(detail, size=stem.shape[-2:], mode="bilinear", align_corners=False)
        return F.relu(merged), context

    def forward(self, images):
        features, _ = self.features(images)
        return self.head(features).squeeze(1)


class HeatmapPredictor:
    def __init__(self, path: Path, device):
        self.device = device
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.network = LaneHeatmap()
        self.network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
        self.network = self.network.to(device=device, dtype=self.dtype,
                                       memory_format=torch.channels_last).eval()

    @torch.inference_mode()
    def __call__(self, frame):
        sized = cv2.resize(frame, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(sized, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=self.dtype)
        return self.network(normalize(tensor)).float().sigmoid()[0].cpu().numpy()

    @torch.inference_mode()
    def mirrored(self, frame):
        sized = cv2.resize(frame, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(sized, cv2.COLOR_BGR2RGB)
        pixels = np.stack((rgb, rgb[:, ::-1]))
        tensor = torch.from_numpy(pixels).permute(0, 3, 1, 2).to(self.device, dtype=self.dtype)
        native, mirror = self.network(normalize(tensor)).float().sigmoid().cpu().numpy()
        return 0.5 * (native + mirror[:, ::-1])


def mask_to_heatmap(mask):
    height, width = mask.shape
    lane_y, lane_x = np.nonzero((mask > 0) & (mask < 255))
    centers = np.zeros((MAP_HEIGHT, MAP_WIDTH), dtype=np.float32)
    if not lane_y.size:
        return centers.astype(np.uint8)
    row = np.rint(lane_y * (MAP_HEIGHT - 1) / (height - 1)).astype(int)
    lane_id = mask[lane_y, lane_x].astype(int)
    keys = lane_id * MAP_HEIGHT + row
    counts = np.bincount(keys)
    sums = np.bincount(keys, weights=lane_x)
    valid = np.flatnonzero(counts > 0)
    x = (sums[valid] / counts[valid]) * (MAP_WIDTH - 1) / (width - 1)
    for delta in range(-3, 4):
        column = np.rint(x).astype(int) + delta
        inside = (column >= 0) & (column < MAP_WIDTH)
        value = np.exp(-0.5 * ((column[inside] - x[inside]) / 1.15) ** 2)
        np.maximum.at(centers, (valid[inside] % MAP_HEIGHT, column[inside]), value)
    return np.rint(255 * centers).astype(np.uint8)
