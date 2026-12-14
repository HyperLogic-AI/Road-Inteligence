from __future__ import annotations

import cv2
import numpy as np

from geometry import GeometryDetector, choose, decode_curves, lane_groups
from roadvision import ANCHORS, REFERENCE_Y


def image_adjust(frame, boundaries):
    if not any(curve is not None for curve in boundaries):
        return boundaries
    width, height = 640, 360
    reduced = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    light = cv2.cvtColor(reduced, cv2.COLOR_BGR2GRAY).astype(np.float32)
    light = cv2.blur(light, (3, 1))
    hls = cv2.cvtColor(reduced, cv2.COLOR_BGR2HLS)
    sample_y = np.linspace(0.66, 0.92, 44)
    image_y = np.rint(sample_y * (height - 1)).astype(int)[:, None]
    steps = np.arange(-11, 12)
    results = []
    for curve in boundaries:
        if curve is None:
            results.append(None)
            continue
        expected = np.rint(np.interp(sample_y, ANCHORS, curve) * (width - 1)).astype(int)[:, None]
        columns = np.clip(expected + steps, 9, width - 10)
        left = light[image_y, columns - 6]
        right = light[image_y, columns + 6]
        center = light[image_y, columns]
        hue, luminance, saturation = hls[image_y, columns].transpose(2, 0, 1)
        stripe = ((hue >= 13) & (hue <= 40) & (saturation > 65) & (luminance > 75)
                  | (saturation < 125) & (center > 135))
        strength = np.maximum(center - np.maximum(left, right) - 9, 0) * stripe
        votes = np.exp(-0.5 * (steps / 6) ** 2) * strength.clip(0, 24).sum(axis=0)
        winner = int(votes.argmax())
        if not votes[winner]:
            results.append(curve)
            continue
        support = np.where((np.abs(steps - steps[winner]) <= 2)[None, :], strength, 0).max(axis=1) > 2
        if support.sum() < 10 or np.ptp(sample_y[support]) < 0.11:
            results.append(curve)
            continue
        results.append(curve + steps[winner] * (0.65 / (width - 1)))
    return tuple(results)


def average_view(native, mirror):
    result = []
    for first, second in zip(native, mirror):
        if np.mean(np.abs(first[-7:] - second[-7:])) < 0.038:
            result.append((first * 1.35 + second) / 2.35)
        else:
            result.append(first)
    return tuple(result)


class PrecisionDetector(GeometryDetector):
    crossing_aware = True

    def __init__(self, model, device, vehicle_x, *, highway=False):
        super().__init__(model, device, vehicle_x, highway=highway)
        self.highway = highway
        self.centered_default = not highway
        profile = "highway" if highway else "general"
        self.name = f"ufldv2-precision-{profile}/{self.base.device.type}"

    def decode(self, outputs, flipped=False):
        return decode_curves(outputs, "mirror" if flipped else "native", flipped, self.base.anchors)

    def preferred_pair(self, candidates):
        inner = tuple(next((lane.x for lane in candidates if lane.source.endswith(side)), None)
                      for side in ("inner-left", "inner-right"))
        if self.valid(*inner):
            return inner
        recovered, _ = choose(candidates, self.vehicle_x)
        return recovered

    def __call__(self, frame):
        if self.highway:
            native_output, mirror_output = self.base.predict_many([frame, cv2.flip(frame, 1)])
            native_candidates, mirror_candidates = self.decode(native_output), self.decode(mirror_output, flipped=True)
            native, mirror = self.preferred_pair(native_candidates), self.preferred_pair(mirror_candidates)
            complete = [boundaries for boundaries in (native, mirror) if self.valid(*boundaries)]
            combined = native_candidates + mirror_candidates
            blended = average_view(*complete) if len(complete) == 2 else complete[0] if complete else (None, None)
            if not self.valid(*blended):
                blended, _ = choose(combined, self.vehicle_x)
            if self.brackets(*native):
                return blended if self.brackets(*blended) else native
            return self.associate(combined, (native, blended))
        native_candidates = self.decode(self.base.predict(frame))
        native = self.preferred_pair(native_candidates)
        if self.brackets(*native):
            adjusted = image_adjust(frame, native)
            if self.brackets(*adjusted):
                return adjusted
            return native
        mirror_candidates = self.decode(self.base.predict(cv2.flip(frame, 1)), flipped=True)
        return self.associate(native_candidates + mirror_candidates, ())

    def brackets(self, left, right):
        if not self.valid(left, right):
            return False
        minimum, maximum = (float(np.interp(REFERENCE_Y, ANCHORS, curve)) for curve in (left, right))
        return minimum <= self.vehicle_x <= maximum

    def associate(self, candidates, fallback):
        sides = [[], []]
        for curve, quality, support in lane_groups(candidates):
            reference_x = float(np.interp(REFERENCE_Y, ANCHORS, curve))
            if quality >= 0.66 or (quality >= 0.55 and support > 1):
                sides[int(reference_x >= self.vehicle_x)].append((curve, quality, abs(reference_x - self.vehicle_x)))
        ranked = ((left_distance + right_distance + 0.045 * (2 - left_quality - right_quality), left, right)
                  for left, left_quality, left_distance in sides[0]
                  for right, right_quality, right_distance in sides[1]
                  if self.brackets(left, right))
        best = min(ranked, key=lambda candidate: candidate[0], default=None)
        if best is not None:
            return best[1:]
        for left, right in fallback:
            if self.brackets(left, right):
                return left, right
        partial, _ = choose(candidates, self.vehicle_x)
        if self.brackets(*partial) or any(curve is None for curve in partial):
            return partial
        return None, None
