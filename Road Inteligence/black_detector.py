from pathlib import Path

import cv2
import numpy as np

from evidence_rank import EvidenceRankDetector, load_model, predict
from curve_refiner import MODEL as CURVE_MODEL, refine
from lane_heatmap import HeatmapPredictor
from roadvision import ANCHORS, pair
from trained_detector import at_reference, heatmap_curves


BLACK_MODEL = Path(__file__).resolve().parent / "models" / "black-rank.json"
ROAD_SPECIALIST = BLACK_MODEL.with_name("road-specialist.pth")


def usable_specialist(candidate, vehicle_x):
    estimate = pair(*candidate, flexible=True)
    if estimate is None:
        return False
    left, right = at_reference(estimate.left), at_reference(estimate.right)
    return .19 <= right - left <= .76 and left <= vehicle_x <= right


def fuse_specialist(baseline, candidate, vehicle_x, *, shape=False):
    old_pair = pair(*baseline, flexible=True)
    new_pair = pair(*candidate, flexible=True)
    if new_pair is None or not usable_specialist(candidate, vehicle_x):
        return baseline
    if old_pair is None:
        return candidate
    if not shape:
        return baseline
    delta = np.stack(candidate) - np.stack(baseline)
    if np.max(abs(delta[:, -4:])) > .018 or np.quantile(abs(delta), .9) > .026:
        return baseline
    chord = np.linspace(old_pair.center[0], old_pair.center[-1], len(ANCHORS))
    if np.max(abs(old_pair.center - chord)) < .008:
        return baseline
    updated = tuple(np.stack(baseline) + np.clip(delta, -.019, .019) * .58)
    return updated if pair(*updated, flexible=True) is not None else baseline


class BlackDetector(EvidenceRankDetector):
    def __init__(self, *args, black_model=BLACK_MODEL, curve_model=CURVE_MODEL, noise_guard=False,
                 specialist_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.black_model = load_model(black_model) if black_model else None
        self.curve_model = load_model(curve_model) if curve_model and Path(curve_model).is_file() else None
        self.noise_guard = noise_guard
        self.specialist = (HeatmapPredictor(specialist_weights, self.base.device)
                           if specialist_weights and specialist_weights.is_file() else None)
        self.name = f"meridian-black{'-curve' if self.curve_model else ''}/{self.base.device.type}"
        if self.noise_guard:
            self.name = f"meridian-black-noise-guard/{self.base.device.type}"
        if self.specialist is not None:
            self.name = f"meridian-black-specialist/{self.base.device.type}"

    def __call__(self, frame):
        original = frame
        if self.noise_guard:
            from noise_guard import clean_frame
            frame = clean_frame(frame)
        if self.specialist is None:
            return super().__call__(frame)
        if frame is not original:
            candidate = self.specialist_prediction(frame)
            if usable_specialist(candidate, self.vehicle_x):
                return candidate
            return super().__call__(frame)
        baseline = super().__call__(frame)
        if pair(*baseline, flexible=True) is not None:
            return baseline
        evidence, verified_map = self.lane_evidence, self.verified_map
        candidate = self.specialist_prediction(frame)
        if usable_specialist(candidate, self.vehicle_x):
            return candidate
        self.lane_evidence, self.verified_map = evidence, verified_map
        return baseline

    def specialist_prediction(self, frame):
        existing = self.heatmap
        self.heatmap = self.specialist
        try:
            return super().__call__(frame)
        finally:
            self.heatmap = existing

    def resolve(self, frame, chosen, original, candidates):
        selected = super().resolve(frame, chosen, original, candidates)
        if self.curve_model is not None:
            adjusted = refine(selected, self.verified_map, self.curve_model)
            if adjusted is not selected:
                self.lane_evidence = original, self.lane_evidence[1] + adjusted
            return adjusted
        return selected

    def extend_evidence(self, frame, evidence, sides):
        cut = round(frame.shape[0] * .18)
        top = cut / max(1, frame.shape[0] - 1)
        crop = self.verifier.mirrored(frame[cut:])
        native = cv2.GaussianBlur(crop, (1, 3), 0)
        extra = []
        for curve, score in heatmap_curves(native):
            transformed = np.interp((ANCHORS - top) / (1 - top), ANCHORS, curve)
            extra.append((transformed, score))
        evidence.append(extra)
        for curve, score in extra:
            column = at_reference(curve)
            side = sides[int(column >= self.vehicle_x)]
            if score >= .44 and not any(abs(column - at_reference(other)) < .003 for other in side):
                side.append(curve)

    def select_pair(self, base_valid):
        baseline, candidates, features = self.board
        if not candidates or self.black_model is None:
            return baseline
        return self.recommend(baseline, candidates, features, predict(features, self.black_model),
                              self.black_model[2], self.black_model[3])

    @staticmethod
    def recommend(baseline, candidates, features, scores, margin, floor):
        winner = int(np.argmax(scores))
        if candidates[0] is baseline:
            return candidates[winner] if scores[winner] >= scores[0] + margin else baseline
        support = features[winner]
        left, right = candidates[winner]
        estimate = pair(left, right, flexible=True)
        if (estimate is not None and scores[winner] >= floor and support[0] >= .19
                and all((support[start + 4] <= .024 and support[start + 5] >= .51
                         or support[start + 6] <= .024 and support[start + 7] >= .58)
                        and (support[start + 12] <= .025 and support[start + 13] >= .52
                             or support[start + 8] <= .025)
                        for start in (7, 23))):
            return candidates[winner]
        return baseline
