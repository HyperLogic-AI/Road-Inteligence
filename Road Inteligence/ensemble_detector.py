from __future__ import annotations

import cv2
import numpy as np

from lane_heatmap import HeatmapPredictor
from precision import PrecisionDetector
from roadvision import ANCHORS, REFERENCE_Y, pair
from trained_detector import TrainedDetector, at_reference, distance, heatmap_curves


def local_center(curve, heatmap):
    height, width = heatmap.shape
    target = round(REFERENCE_Y * (height - 1))
    rows = np.arange(target - 14, min(height - 1, target + 8))
    coordinates = rows / (height - 1)
    expected = np.interp(coordinates, ANCHORS, curve) * (width - 1)
    columns = np.rint(expected).astype(int)[:, None] + np.arange(-6, 7)
    columns = columns.clip(1, width - 2)
    values = heatmap[rows[:, None], columns]
    strongest = (values * np.exp(-0.5 * ((columns - expected[:, None]) / 5) ** 2)).argmax(axis=1)
    peaks = columns[np.arange(len(rows)), strongest]
    middle = heatmap[rows, peaks]
    previous = heatmap[rows, peaks - 1]
    following = heatmap[rows, peaks + 1]
    bend = 2 * (2 * middle - previous - following)
    keep = (middle >= 0.52) & (bend > 0.018) & (middle >= previous) & (middle >= following)
    if keep.sum() < 8 or np.ptp(rows[keep]) < 9:
        return curve
    accurate = peaks[keep] + ((following[keep] - previous[keep]) / bend[keep]).clip(-0.5, 0.5)
    delta = accurate - expected[keep]
    nearby = np.abs(delta - np.median(delta)) <= 1.6
    if nearby.sum() < 7:
        return curve
    centered_y = rows[keep][nearby] / (height - 1) - REFERENCE_Y
    residual = delta[nearby] / (width - 1)
    weights = middle[keep][nearby] * np.exp(-0.5 * (centered_y / 0.07) ** 2)
    slope, shift = np.polyfit(centered_y, residual, 1, w=weights)
    slope = np.clip(slope, -0.18, 0.18)
    if abs(shift) > 0.025:
        return curve
    influence = np.clip((ANCHORS - 0.68) / 0.18, 0, 1)
    return curve + influence * (shift + (ANCHORS - REFERENCE_Y) * slope) * 0.65


class EnsembleDetector(TrainedDetector):
    def __init__(self, model, device, vehicle_x, heatmap, *, reference_weights=None):
        super().__init__(model, device, vehicle_x, heatmap)
        self.reference = HeatmapPredictor(reference_weights, self.base.device) if reference_weights else None
        variant = "paired" if self.reference is not None else "ensemble"
        self.name = f"ufldv2-vil-{variant}/{self.base.device.type}"

    def __call__(self, frame):
        original = PrecisionDetector.__call__(self, frame)
        probability = self.heatmap.mirrored(frame)
        blurred = cv2.GaussianBlur(probability, (1, 3), 0)
        candidates = heatmap_curves(blurred)
        self.lane_evidence = original, tuple(curve for curve, strength in candidates if strength >= 0.51)
        chosen = self.fuse(original, candidates)
        if self.brackets(*chosen):
            updated = tuple(local_center(curve, blurred) for curve in chosen)
            if self.brackets(*updated):
                chosen = updated
        if self.reference is not None:
            reference_map = cv2.GaussianBlur(self.reference(frame), (1, 3), 0)
            reference_curves = heatmap_curves(reference_map)
            reference = self.fuse(original, reference_curves)
            if self.brackets(*reference):
                blended = tuple(self.reconcile(old, new) for old, new in zip(reference, chosen))
                if self.brackets(*blended):
                    chosen = blended
            self.lane_evidence = original, tuple(curve for curve, strength in candidates + reference_curves
                                                 if strength >= 0.51)
        return self.resolve(frame, chosen, original, candidates)

    def resolve(self, frame, chosen, original, candidates):
        return chosen

    @staticmethod
    def reconcile(reference, updated):
        if updated is None:
            return reference
        gap = max(distance(updated, reference), abs(at_reference(updated) - at_reference(reference)))
        if gap >= 0.035:
            return reference
        weight = 0.58 * (1 - max(0, (gap - 0.010) / 0.025))
        return reference * (1 - weight) + updated * weight


class WeatherEnsembleDetector(EnsembleDetector):
    def __init__(self, model, device, vehicle_x, heatmap, weather_weights):
        super().__init__(model, device, vehicle_x, heatmap)
        self.weather = HeatmapPredictor(weather_weights, self.base.device)
        self.name = f"ufldv2-vil-weather/{self.base.device.type}"

    def __call__(self, frame):
        original = PrecisionDetector.__call__(self, frame)
        normal = self.heatmap.mirrored(frame)
        augmented = self.weather.mirrored(frame)
        mixed = cv2.GaussianBlur(normal * 0.5 + augmented * 0.5, (1, 3), 0)
        candidates = heatmap_curves(mixed)
        if not self.brackets(*original):
            weather_curves = heatmap_curves(cv2.GaussianBlur(augmented, (1, 3), 0))
            candidates.extend((curve, score - 0.09) for curve, score in weather_curves if score >= 0.72
                              and all(distance(curve, other) > 0.025 for other, _ in candidates))
        self.lane_evidence = original, tuple(curve for curve, strength in candidates if strength >= 0.51)
        chosen = self.fuse(original, candidates)
        if self.brackets(*chosen):
            updated = tuple(local_center(curve, mixed) for curve in chosen)
            if self.brackets(*updated):
                chosen = updated
        return chosen


class ResolvedEnsembleDetector(EnsembleDetector):
    def __init__(self, model, device, vehicle_x, heatmap, *, verification_weights):
        super().__init__(model, device, vehicle_x, heatmap)
        self.verifier = HeatmapPredictor(verification_weights, self.base.device)
        self.name = f"ufldv2-vil-resolved/{self.base.device.type}"

    def resolve(self, frame, chosen, original, candidates):
        proposals = [[], []]
        for curve, strength in candidates:
            column = at_reference(curve)
            side = int(column >= self.vehicle_x)
            previous = chosen[side]
            if strength >= 0.68 and (previous is None
                    or abs(at_reference(previous) - self.vehicle_x) - abs(column - self.vehicle_x) > 0.085):
                proposals[side].append(curve)
        if not any(proposals):
            return chosen
        verified = self.verification_curves(frame)
        corrections = []
        for side, options in enumerate(proposals):
            for curve in options:
                match = max(((strength, vote) for vote, strength in verified
                             if distance(vote, curve) < 0.022
                             and abs(at_reference(vote) - at_reference(curve)) < 0.014),
                            default=None, key=lambda option: option[0])
                if match is not None and match[0] >= 0.69:
                    adjusted = 0.5 * (curve + match[1])
                    if int(at_reference(adjusted) >= self.vehicle_x) == side:
                        corrections.append((side, adjusted))
        if not corrections:
            return chosen
        baseline = pair(*chosen, flexible=True)
        alternatives = []
        for side, boundary in corrections:
            other = 1 - side
            existing = chosen[other]
            options = [(curve, strength) for curve, strength in verified
                       if strength >= 0.42 and int(at_reference(curve) >= self.vehicle_x) == other]
            for opposite, confidence in options:
                if existing is not None and distance(opposite, existing) < 0.038:
                    opposite = 0.65 * existing + 0.35 * opposite
                    confidence = max(0.62, confidence)
                elif confidence < 0.44:
                    continue
                estimate = (boundary, opposite) if side == 0 else (opposite, boundary)
                if not self.brackets(*estimate):
                    continue
                width = at_reference(estimate[1]) - at_reference(estimate[0])
                if not 0.22 <= width <= 0.69:
                    continue
                if existing is not None and distance(opposite, existing) > 0.065:
                    if baseline is not None and width >= at_reference(baseline.right) - at_reference(baseline.left) - 0.07:
                        continue
                    if confidence < 0.52 and not (0.22 < width < 0.36):
                        continue
                alternatives.append((confidence - 0.55 * abs(width - 0.43), estimate))
        if not alternatives:
            return chosen
        _, revised = max(alternatives, key=lambda option: option[0])
        self.lane_evidence = original, tuple(curve for curve, strength in candidates if strength >= 0.51) + revised
        return revised

    def verification_curves(self, frame):
        return heatmap_curves(cv2.GaussianBlur(self.verifier.mirrored(frame), (1, 3), 0))


class AdaptiveEnsembleDetector(ResolvedEnsembleDetector):
    def __init__(self, model, device, vehicle_x, heatmap, *, verification_weights):
        super().__init__(model, device, vehicle_x, heatmap, verification_weights=verification_weights)
        self.name = f"ufldv2-vil-adaptive/{self.base.device.type}"
        self._verified = None

    def verification_curves(self, frame):
        if self._verified is None:
            self._verified = super().verification_curves(frame)
        return self._verified

    def resolve(self, frame, chosen, original, candidates):
        self._verified = None
        resolved = super().resolve(frame, chosen, original, candidates)
        if self.brackets(*resolved):
            return resolved
        verified = self.verification_curves(frame)
        sources = [(curve, score) for curve, score in candidates if score >= 0.52]
        sources.extend((curve, 0.65) for curve in original if curve is not None)
        final = self._recover_pair(verified, sources)
        if final is None:
            return resolved
        self.lane_evidence = original, self.lane_evidence[1] + final
        return final

    def _recover_pair(self, verified, sources):
        sides = [[], []]
        for curve, confidence in verified:
            if confidence < 0.59:
                continue
            column = at_reference(curve)
            support = max((score for vote, score in sources if distance(vote, curve) < 0.027
                           and abs(at_reference(vote) - column) < 0.019), default=0.0)
            sides[int(column >= self.vehicle_x)].append((curve, confidence, support, column))

        alternatives = []
        for left, left_score, left_support, left_x in sides[0]:
            for right, right_score, right_support, right_x in sides[1]:
                width = right_x - left_x
                if not 0.20 <= width <= 0.76 or not self.brackets(left, right):
                    continue
                if min(left_score, right_score) < 0.75 and max(left_support, right_support) == 0:
                    continue
                score = (left_score + right_score + 0.28 * (left_support + right_support)
                         - 0.60 * width - 0.22 * abs((left_x + right_x) / 2 - self.vehicle_x))
                alternatives.append((score, left, right))
        best = max(alternatives, key=lambda option: option[0], default=None)
        return best[1:] if best is not None else None


