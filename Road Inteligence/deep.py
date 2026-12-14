from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18

from roadvision import ANCHORS, REFERENCE_Y, fit_boundary, pair


ROW_ANCHORS = np.linspace(0.42, 1, 72)
COLUMN_ANCHORS = np.linspace(0, 1, 81)
HIGHWAY_ROWS = np.linspace(160, 710, 56) / 720
HIGHWAY_COLUMNS = np.linspace(0, 1, 41)


class UFLDv2Network(nn.Module):
    def __init__(self, highway=False):
        super().__init__()
        self.model = resnet18(weights=None)
        self.model.fc = nn.Identity()
        self.pool = nn.Conv2d(512, 8, 1)
        input_size = 2000 if highway else 4000
        row_bins = 100 if highway else 200
        row_count, column_count = (56, 41) if highway else (72, 81)
        self.output_shapes = ((row_bins, row_count, 4), (100, column_count, 4),
                              (2, row_count, 4), (2, column_count, 4))
        self.output_sizes = tuple(int(np.prod(shape)) for shape in self.output_shapes)
        self.cls = nn.Sequential(nn.Identity() if highway else nn.LayerNorm(input_size),
                                 nn.Linear(input_size, 2048), nn.ReLU(), nn.Linear(2048, sum(self.output_sizes)))

    def forward(self, frames):
        return tuple(output[0] for output in self.forward_batch(frames))

    def forward_batch(self, frames):
        model = self.model
        features = model.maxpool(model.relu(model.bn1(model.conv1(frames))))
        features = model.layer4(model.layer3(model.layer2(model.layer1(features))))
        prediction = self.cls(self.pool(features).flatten(1))
        return tuple(data.reshape(-1, *shape) for data, shape in zip(prediction.split(self.output_sizes, dim=1),
                                                                     self.output_shapes))


def decode(logits, presence, anchors, index, from_row):
    valid = np.flatnonzero(presence[1, :, index] > presence[0, :, index])
    if len(valid) <= len(anchors) / (2 if from_row else 4):
        return None
    scores = logits[:, :, index][:, valid]
    peaks = np.argmax(scores, axis=0)
    neighbors = np.clip(peaks + np.arange(-1, 2)[:, None], 0, len(scores) - 1)
    local = scores[neighbors, np.arange(len(valid))]
    local = np.where((peaks + np.arange(-1, 2)[:, None] == neighbors), local, -np.inf)
    weights = np.exp(local - local.max(axis=0))
    coords = (0.5 + (neighbors * weights).sum(axis=0) / weights.sum(axis=0)) / (len(scores) - 1)
    points = np.column_stack((coords, anchors[valid]) if from_row else (anchors[valid], coords))
    return fit_boundary(points)


class DeepDetector:
    def __init__(self, model_path: Path, device: str, *, highway=False):
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("PyTorch cannot access CUDA; use --device cpu or --detector opencv.")
        use_cuda = device == "cuda" or (device == "auto" and torch.cuda.is_available())
        self.device = torch.device("cuda" if use_cuda else "cpu")
        if not use_cuda:
            torch.set_num_threads(min(6, torch.get_num_threads()))
        self.dtype = torch.float16 if use_cuda else torch.float32
        self.name = f"ufldv2-{'tusimple' if highway else 'culane'}-res18/{self.device.type}"
        self.input_size = (800, 400) if highway else (1600, 533)
        self.anchors = (HIGHWAY_ROWS, HIGHWAY_COLUMNS) if highway else (ROW_ANCHORS, COLUMN_ANCHORS)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=self.dtype).reshape(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=self.dtype).reshape(1, 3, 1, 1)
        try:
            checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError) as exc:
            raise ValueError(f"Could not load UFLDv2 weights: {exc}") from exc
        state = {key.removeprefix("module."): value for key, value in checkpoint["model"].items()}
        with torch.device("meta"):
            network = UFLDv2Network(highway)
        network.load_state_dict(state, assign=True)
        self.network = network.to(device=self.device, dtype=self.dtype).eval()

    @torch.inference_mode()
    def __call__(self, frame: np.ndarray):
        return self.decode_outputs(self.predict(frame))

    @torch.inference_mode()
    def predict(self, frame: np.ndarray):
        pixels = cv2.resize(frame, self.input_size, interpolation=cv2.INTER_LINEAR)[-320:]
        rgb = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
        inputs = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=self.dtype)
        return tuple(output.float().cpu().numpy()
                     for output in self.network((inputs / 255 - self.mean) / self.std))

    @torch.inference_mode()
    def predict_many(self, frames):
        pictures = [cv2.resize(frame, self.input_size, interpolation=cv2.INTER_LINEAR)[-320:, :, ::-1]
                    for frame in frames]
        inputs = torch.from_numpy(np.stack(pictures)).permute(0, 3, 1, 2).to(self.device, dtype=self.dtype)
        outputs = tuple(output.float().cpu().numpy()
                        for output in self.network.forward_batch((inputs / 255 - self.mean) / self.std))
        return list(zip(*outputs))

    @staticmethod
    def decode_outputs(outputs):
        rows, columns, row_presence, col_presence = outputs
        left = decode(rows, row_presence, ROW_ANCHORS, 1, True)
        right = decode(rows, row_presence, ROW_ANCHORS, 2, True)
        if pair(left, right) is not None:
            return left, right
        left_alt = decode(columns, col_presence, COLUMN_ANCHORS, 0, False)
        right_alt = decode(columns, col_presence, COLUMN_ANCHORS, 3, False)
        for candidate_left, candidate_right in ((left, right_alt), (left_alt, right)):
            if pair(candidate_left, candidate_right) is not None:
                return candidate_left, candidate_right
        return left, right
