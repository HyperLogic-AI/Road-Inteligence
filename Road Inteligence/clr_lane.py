from itertools import product

import cv2
import numpy as np
import torch

from roadvision import ANCHORS, REFERENCE_Y, pair


class CLRLane:
    def __init__(self, weights, device):
        self.device = device
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.network = torch.jit.load(str(weights), map_location=device).to(dtype=self.dtype).eval()

    @torch.inference_mode()
    def __call__(self, frame, vehicle_x=.5, crop_fraction=.43):
        cut = int(crop_fraction * frame.shape[0])
        cropped = cv2.resize(frame[cut:], (800, 320), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(cropped).permute(2, 0, 1).unsqueeze(0).to(self.device, self.dtype) / 255
        output = [item[0].float().cpu().numpy() for item in self.network(tensor)]
        scores, starts, lengths, curves = output
        rows = np.linspace(1, cut / max(1, frame.shape[0] - 1), 72)
        sides = ([], [])
        for index in np.argsort(-scores)[:16]:
            if scores[index] < .35:
                break
            start = int(np.clip(round((1 - starts[index]) * 71), 0, 71))
            end = min(72, start + int(round(lengths[index] * 71)))
            points = curves[index]
            while start > 0 and 0 <= points[start - 1] <= 1:
                start -= 1
            if end - start < 12 or rows[start] < REFERENCE_Y - .012 or rows[end - 1] > .73:
                continue
            allowed_rows, allowed_points = rows[start:end][::-1], points[start:end][::-1]
            values = np.interp(ANCHORS, allowed_rows, allowed_points)
            if ANCHORS[0] < allowed_rows[0]:
                top = ANCHORS < allowed_rows[0]
                slope = np.clip((allowed_points[3] - allowed_points[0]) /
                                (allowed_rows[3] - allowed_rows[0]), -2, 2)
                values[top] += (ANCHORS[top] - allowed_rows[0]) * slope
            position = float(np.interp(REFERENCE_Y, ANCHORS, values))
            if not .06 < abs(vehicle_x - position) < .53:
                continue
            side = sides[int(position > vehicle_x)]
            if not any(abs(position - other[0]) < .020 for other in side):
                side.append((position, float(scores[index]), values))
        choices = []
        for left, right in product(*sides):
            if pair(left[2], right[2], flexible=True) is not None:
                score = .7 * (left[1] + right[1]) - (right[0] - left[0])
                choices.append((score, left[2], right[2]))
        best = max(choices, key=lambda choice: choice[0], default=None)
        return (best[1], best[2]) if best is not None else (None, None)
