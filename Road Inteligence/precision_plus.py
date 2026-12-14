from pathlib import Path

import cv2
import numpy as np

from black_detector import BlackDetector
from evidence_rank import load_model, predict
from roadvision import ANCHORS, pair
from trained_detector import at_reference, heatmap_curves


PLUS_MODEL = Path(__file__).resolve().parent / "models" / "precision-plus-rank.json"
PROBE_ROWS = np.linspace(.68, .965, 37)
PROBE_STEPS = np.arange(-11, 12)


def enhanced_view(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    light = lab[:, :, 0]
    contrast = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 6)).apply(light)
    lab[:, :, 0] = cv2.addWeighted(light, .32, contrast, .68, 0)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def marking_map(frame):
    image = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    light = cv2.blur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (3, 1)).astype(np.float32)
    contrast = np.maximum.reduce([light - np.maximum(np.roll(light, step, axis=1),
                                                      np.roll(light, -step, axis=1))
                                  for step in (4, 7, 11)])
    hls = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)
    hue, luminance, saturation = hls.transpose(2, 0, 1)
    white = (saturation < 125) & (luminance > 68)
    yellow = (hue >= 12) & (hue <= 42) & (saturation >= 60) & (luminance > 53)
    ridge = np.clip(contrast / 45, 0, 1) * (white | yellow)
    ridge[:, :12] = 0
    ridge[:, -12:] = 0
    return ridge


def marking_features(curve, marking):
    max_y, max_x = np.asarray(marking.shape) - 1
    rows = np.rint(PROBE_ROWS * max_y).astype(int)
    centers = np.interp(PROBE_ROWS, ANCHORS, curve) * max_x
    columns = np.clip(np.rint(centers).astype(int)[:, None] + PROBE_STEPS, 0, max_x)
    windows = marking[rows[:, None], columns]
    distances = columns - centers[:, None]
    quality = windows * np.exp(-.5 * (distances / 7) ** 2)
    at_peak = np.argmax(quality, axis=1)
    index = np.arange(len(rows))
    weights = quality[index, at_peak]
    shifts = distances[index, at_peak]
    support = weights > .13
    focused = windows[:, 9:14].max(axis=1)
    recent = PROBE_ROWS >= .84
    features = [float(focused.mean()), float(focused[recent].mean()),
                float((focused > .19).mean()), float(weights.mean()), float(support.mean()),
                0., 0., 0.]
    if support.sum() < 7:
        return features, None
    shift = float(np.median(shifts[support]))
    consistent = support & (np.abs(shifts - shift) <= 2.2)
    features[5:] = [shift / max_x, float(np.std(shifts[support]) / max_x), float(consistent.mean())]
    if consistent.sum() < 7 or np.ptp(PROBE_ROWS[consistent]) < .08:
        return features, None
    shift = float(np.average(shifts[consistent], weights=weights[consistent]))
    if not 2 <= abs(shift) <= 10:
        return features, None
    return features, curve + shift / max_x


class PrecisionPlusDetector(BlackDetector):
    def __init__(self, *args, plus_model=PLUS_MODEL, **kwargs):
        super().__init__(*args, **kwargs)
        self.plus_model = load_model(plus_model) if plus_model else None
        self.name = f"meridian-precision-plus/{self.base.device.type}"

    def __call__(self, frame):
        original = super().__call__(frame)
        self.black_pair = original
        self.black_evidence = self.lane_evidence
        self.plus_board = self.build_board(frame, original)
        selected = self.recommend_plus(self.plus_board, self.plus_model) if self.plus_model else original
        if selected is not original:
            self.lane_evidence = self.lane_evidence[0], self.lane_evidence[1] + selected
        return selected

    def extend_evidence(self, frame, evidence, sides):
        super().extend_evidence(frame, evidence, sides)
        self.sources = evidence

    def build_board(self, frame, black):
        marked = marking_map(frame)
        brightness = float(cv2.cvtColor(frame[frame.shape[0] // 2::8, ::8], cv2.COLOR_BGR2GRAY).mean() / 255)
        dark = brightness < .405
        extra = []
        if dark:
            enhanced = self.verifier.mirrored(enhanced_view(frame))
            extra = heatmap_curves(cv2.GaussianBlur(enhanced, (1, 3), 0))
        maps = [*self.sources, extra]
        curves = [[], []]
        coordinates = [[], []]

        def add(curve, side, adjustment=False):
            position = at_reference(curve)
            if (position < self.vehicle_x) != (side == 0):
                return
            if any(abs(value - position) < .0016 for value in coordinates[side]):
                return
            if len(curves[side]) < 11:
                coordinates[side].append(position)
                curves[side].append((curve, adjustment))

        for side, boundary in enumerate(black):
            if boundary is not None:
                add(boundary, side)
        for source in maps:
            for curve, strength in sorted(source, key=lambda item: item[1], reverse=True):
                if strength >= .36:
                    add(curve, int(at_reference(curve) >= self.vehicle_x))

        info = {}
        for side, boundaries in enumerate(curves):
            for curve, _ in boundaries[:5]:
                features, adjusted = marking_features(curve, marked)
                info[id(curve)] = features
                if adjusted is not None:
                    add(adjusted, side, True)

        max_y, max_x = np.asarray(self.verified_map.shape) - 1
        map_rows = np.rint(PROBE_ROWS * max_y).astype(int)[:, None]
        boundary_info = {}

        for side, boundaries in enumerate(curves):
            for curve, adjusted in boundaries:
                position = at_reference(curve)
                column = np.rint(np.interp(PROBE_ROWS, ANCHORS, curve) * max_x).astype(int)[:, None]
                scores = self.verified_map[map_rows, np.clip(column + np.arange(-3, 4), 0, max_x)]
                features = [position - self.vehicle_x, float(curve[-1] - curve[-6]),
                            float(scores[:, 3].mean()), float(scores.max(axis=1).mean()),
                            float((scores.max(axis=1) > .55).mean()), float(adjusted)]
                offset = abs(position - at_reference(black[side])) if black[side] is not None else 1.
                features.append(offset)
                for source in maps:
                    candidate = min(source, key=lambda item: abs(position - at_reference(item[0])), default=None)
                    if candidate is None:
                        features.extend((1., 1., 0.))
                    else:
                        other, quality = candidate
                        features.extend((abs(position - at_reference(other)),
                                         float(np.mean(np.abs(curve[-7:] - other[-7:]))), quality))
                marking = info.get(id(curve))
                if marking is None:
                    marking, _ = marking_features(curve, marked)
                boundary_info[id(curve)] = [*features, *marking]

        options, features = [], []
        has_black = self.brackets(*black) and pair(*black, flexible=True) is not None
        eligible = [(left, right) for left, _ in curves[0] for right, _ in curves[1]
                    if self.brackets(left, right) and pair(left, right, flexible=True) is not None]
        if has_black:
            eligible = [black, *((left, right) for left, right in eligible
                                 if left is not black[0] or right is not black[1])]
        black_left, black_right = map(at_reference, black) if has_black else (0., 0.)
        for left, right in eligible:
            left_x, right_x = at_reference(left), at_reference(right)
            features.append([right_x - left_x, right[-1] - left[-1], right[0] - left[0],
                             (right_x + left_x) / 2 - self.vehicle_x, brightness,
                             float(has_black), abs(right_x - left_x - (black_right - black_left)),
                             *boundary_info[id(left)], *boundary_info[id(right)]])
            options.append((left, right))
        return black, options, np.asarray(features, dtype=np.float32)

    @staticmethod
    def recommend_plus(board, model, scores=None):
        black, options, features = board
        if not options:
            return black
        if scores is None:
            scores = predict(features, model)
        index = int(np.argmax(scores))
        candidate = options[index]
        if options[0][0] is black[0] and options[0][1] is black[1]:
            return candidate if index and scores[index] >= scores[0] + model[2] else black
        if scores[index] >= model[3] and all(features[index, start + 2] >= .28
                                              or features[index, start + 4] >= .39
                                              for start in (7, (features.shape[1] + 7) // 2)):
            return candidate
        return black
