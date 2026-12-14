import cv2
import numpy as np

from lane_heatmap import HeatmapPredictor
from precision import PrecisionDetector
from roadvision import ANCHORS, REFERENCE_Y, fit_boundary, pair


def at_reference(boundary):
    return float(np.interp(REFERENCE_Y, ANCHORS, boundary))


def distance(first, second):
    return float(np.mean(np.abs(first[-8:] - second[-8:])))


def peaks(profile, floor):
    return np.flatnonzero((profile[1:-1] >= floor) & (profile[1:-1] > profile[:-2])
                          & (profile[1:-1] >= profile[2:])) + 1


def trace(heatmap, row_peaks, row, column, direction):
    height, width = heatmap.shape
    points = []
    velocity = 0.0
    position = float(column)
    last_seen = row
    for current in range(row + direction, round((0.51 if direction < 0 else 0.98) * (height - 1)), direction):
        gap = abs(current - last_seen)
        expected = position + gap * velocity
        options = row_peaks[current]
        options = options[np.abs(options - expected) <= min(11, 4 + 2 * gap)]
        if not options.size:
            if gap > 5:
                break
            continue
        confidence = heatmap[current, options]
        index = int(np.argmax(confidence - 0.07 * np.abs(options - expected)))
        mark = options[index]
        refined = peak_location(heatmap[current], mark)
        velocity = 0.65 * velocity + 0.35 * (refined - position) / gap
        position, last_seen = refined, current
        points.append((refined / (width - 1), current / (height - 1), confidence[index]))
    return points


def peak_location(profile, mark):
    left, middle, right = profile[mark - 1:mark + 2]
    denominator = 2 * (2 * middle - left - right)
    return mark + (float(np.clip((right - left) / denominator, -0.5, 0.5)) if denominator > 1e-5 else 0.0)


def heatmap_curves(heatmap):
    height, width = heatmap.shape
    row_peaks = [peaks(profile, 0.28) for profile in heatmap]
    candidates = []
    for fraction in (0.91, 0.85, 0.79):
        row = round(fraction * (height - 1))
        for column in row_peaks[row]:
            if heatmap[row, column] < 0.46:
                continue
            points = trace(heatmap, row_peaks, row, column, -1) + trace(heatmap, row_peaks, row, column, 1)
            points.append((column / (width - 1), row / (height - 1), heatmap[row, column]))
            values = np.asarray(points)
            close = values[values[:, 1] >= 0.75]
            if len(close) < 12 or values[:, 1].max() < 0.855:
                continue
            curve = fit_boundary(values[:, :2])
            if curve is None:
                continue
            confidence = float(np.median(close[:, 2])) - max(0, 0.92 - values[:, 1].max()) * 2
            for index, (existing, score) in enumerate(candidates):
                if distance(existing, curve) < 0.028:
                    if confidence > score:
                        candidates[index] = curve, confidence
                    break
            else:
                candidates.append((curve, confidence))
    return candidates


class TrainedDetector(PrecisionDetector):
    width_guard = True

    def __init__(self, model, device, vehicle_x, heatmap):
        super().__init__(model, device, vehicle_x)
        self.heatmap = HeatmapPredictor(heatmap, self.base.device)
        self.name = f"ufldv2-vil-heatmap/{self.base.device.type}"

    def __call__(self, frame):
        original = super().__call__(frame)
        heatmap = self.heatmap(frame)
        candidates = heatmap_curves(cv2.GaussianBlur(heatmap, (1, 3), 0))
        self.lane_evidence = original, tuple(curve for curve, strength in candidates if strength >= 0.51)
        return self.fuse(original, candidates)

    def fuse(self, original, candidates):
        evidence = [[], []]
        for curve, confidence in candidates:
            column = at_reference(curve)
            if confidence >= 0.51:
                evidence[int(column >= self.vehicle_x)].append((curve, confidence))
        sides = []
        for options, native in zip(evidence, original):
            if native is None:
                sides.append(options)
                continue
            nearby = [(curve, score) for curve, score in options if distance(native, curve) < 0.025]
            if nearby:
                match, score = min(nearby, key=lambda item: distance(native, item[0]))
                sides.append([(0.6 * native + 0.4 * match, score + 0.20), *options])
            else:
                sides.append([(native, 0.52), *options])

        if self.brackets(*original):
            refined = tuple(options[0][0] for options in sides)
            return refined if self.brackets(*refined) else original
        choices = ((left_score + right_score - 0.45 * abs(at_reference(right) - at_reference(left) - 0.52), left, right)
                   for left, left_score in sides[0] for right, right_score in sides[1]
                   if pair(left, right, flexible=True) is not None and self.brackets(left, right))
        best = max(choices, key=lambda option: option[0], default=None)
        return best[1:] if best is not None else original
