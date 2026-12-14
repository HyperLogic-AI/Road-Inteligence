from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from lane_heatmap import IMAGE_HEIGHT, IMAGE_WIDTH, LaneHeatmap, normalize
from roadvision import ANCHORS


class EgoLane(LaneHeatmap):
    def __init__(self):
        super().__init__()
        self.context_sides = nn.Sequential(
            nn.Conv2d(50, 32, (3, 9), padding=(1, 4)), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 16, (3, 7), padding=(1, 6), dilation=(1, 2)), nn.BatchNorm2d(16), nn.ReLU(),
        )
        self.sides = nn.Sequential(nn.Conv2d(41, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(),
                                   nn.Conv2d(24, 2, 1))
        self.register_buffer("rows", torch.tensor(ANCHORS, dtype=torch.float32), persistent=False)

    def forward(self, images):
        features, context = self.features(images)
        batch, _, height, width = context.shape
        columns = torch.linspace(-1, 1, width, device=context.device, dtype=context.dtype)
        rows = torch.linspace(-1, 1, height, device=context.device, dtype=context.dtype)
        position = (columns.expand(batch, 1, height, width), rows[:, None].expand(batch, 1, height, width))
        context = self.context_sides(torch.cat((context, *position), dim=1))
        context = F.interpolate(context, size=features.shape[-2:], mode="bilinear", align_corners=False)
        heatmap = self.head(features)
        columns = torch.linspace(-1, 1, features.shape[-1], device=features.device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(self.rows.float() * 2 - 1, columns, indexing="ij")
        grid = torch.stack((grid_x, grid_y), dim=-1).expand(batch, -1, -1, -1)
        logits = self.sides(torch.cat((features, context, heatmap.clamp(-8, 8)), dim=1))
        return F.grid_sample(logits.float(), grid, align_corners=True), heatmap.squeeze(1)


class EgoPredictor:
    def __init__(self, path: Path, device):
        self.device = device
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.network = EgoLane()
        self.network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
        self.network = self.network.to(device=device, dtype=self.dtype, memory_format=torch.channels_last).eval()

    @torch.inference_mode()
    def __call__(self, frame, *, mirror=True):
        return self.decode(self.profile(frame, mirror=mirror)[None])

    @torch.inference_mode()
    def profile(self, frame, *, mirror=True, jitter=False, shrink=False):
        mode = cv2.INTER_AREA if frame.shape[1] >= IMAGE_WIDTH else cv2.INTER_LINEAR
        image = cv2.resize(frame, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=mode)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        transforms = [(1., 0.)]
        if jitter:
            transforms += [(.92, .035), (1.1, -.06), (1., -.025), (1., .025)]
        if shrink:
            transforms = [(.86, .07), (.74, .13), (.66, .17)]
        views = []
        for scale, shift in transforms:
            affine = np.float32([[scale, 0, shift * (IMAGE_WIDTH - 1)], [0, 1, 0]])
            view = (cv2.warpAffine(rgb, affine, (IMAGE_WIDTH, IMAGE_HEIGHT), borderMode=cv2.BORDER_REFLECT_101)
                    if (scale, shift) != (1., 0.) else rgb)
            views.extend((view, view[:, ::-1]) if mirror else (view,))
        pixels = np.stack(views)
        tensor = torch.from_numpy(pixels).permute(0, 3, 1, 2).to(self.device, dtype=self.dtype)
        logits, _ = self.network(normalize(tensor))
        distributions = logits.softmax(-1).cpu().numpy()
        if mirror:
            distributions = .5 * (distributions[::2] + distributions[1::2, ::-1, :, ::-1])
        if not jitter and not shrink:
            return distributions[0]
        x_axis = np.linspace(0, 1, len(distributions[0, 0, 0]))
        mapped = [] if shrink else [distributions[0] * 2]
        pairs = zip(distributions, transforms) if shrink else zip(distributions[1:], transforms[1:])
        for profile, (scale, shift) in pairs:
            mapped.append(np.apply_along_axis(lambda row: np.interp(scale * x_axis + shift, x_axis, row,
                                                                  left=0, right=0) * scale, -1, profile))
        return np.sum(mapped, axis=0) / (len(mapped) + (not shrink))

    @staticmethod
    def decode(distributions):
        profile = distributions[0]
        if len(distributions) > 1:
            profile = (profile + distributions[1, ::-1, :, ::-1]) * .5
        indices = profile.argmax(-1)
        grid = np.arange(profile.shape[-1])
        region = abs(grid - indices[..., None]) <= 2
        local = profile * region
        confidence = local.sum(-1)
        location = (local @ grid) / np.maximum(confidence, 1e-8) / (len(grid) - 1)
        return location, confidence
