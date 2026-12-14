from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from ensemble_detector import ResolvedEnsembleDetector
from roadvision import ANCHORS, pair
from trained_detector import at_reference, heatmap_curves


RANK_MODEL = Path(__file__).resolve().parent / "models" / "evidence-rank.json"


class EvidenceRankDetector(ResolvedEnsembleDetector):
    """Rank complete lane pairs using agreement and local marking evidence."""

    def __init__(self, *args, rank_model=RANK_MODEL, **kwargs):
        super().__init__(*args, **kwargs)
        self.rank_model = load_model(rank_model) if rank_model else None
        self.name = f"meridian-evidence-guarded/{self.base.device.type}"

    def __call__(self, frame):
        self.verified = None
        return super().__call__(frame)

    def verification_curves(self, frame):
        if self.verified is None:
            self.verified_map = cv2.GaussianBlur(self.verifier.mirrored(frame), (1, 3), 0)
            self.verified = heatmap_curves(self.verified_map)
        return self.verified

    def resolve(self, frame, chosen, original, candidates):
        baseline = super().resolve(frame, chosen, original, candidates)
        verified = self.verification_curves(frame)
        frame_features = frame[frame.shape[0] // 2::12, ::12].astype(np.float32)
        brightness = frame_features.mean() / 255
        contrast = frame_features.std() / 255
        sides = [[], []]
        evidence = [list(candidates), list(verified),
                    [(curve, 1.0) for curve in original if curve is not None],
                    [(curve, 1.0) for curve in baseline if curve is not None]]
        for curve, strength in (*evidence[3], *evidence[2], *evidence[0], *evidence[1]):
            column = at_reference(curve)
            side = sides[int(column >= self.vehicle_x)]
            if strength >= .38 and not any(abs(column - at_reference(other)) < .003 and
                                           np.mean(np.abs(curve - other)) < .008 for other in side):
                side.append(curve)

        self.extend_evidence(frame, evidence, sides)
        base_valid = self.brackets(*baseline)
        rows, options = [], []

        def boundary_features(curve, side):
            column = at_reference(curve)
            row_ids = np.rint(ANCHORS[-12:] * (self.verified_map.shape[0] - 1)).astype(int)
            col_ids = np.rint(curve[-12:] * (self.verified_map.shape[1] - 1)).astype(int)
            probes = self.verified_map[row_ids[:, None],
                                       np.clip(col_ids[:, None] + np.arange(-2, 3), 0, self.verified_map.shape[1] - 1)]
            output = [abs(column - self.vehicle_x), abs(curve[-1] - curve[-8]),
                      float(probes[:, 2].mean()), float(probes.max(axis=1).mean())]
            for source in evidence:
                nearest = sorted((abs(column - at_reference(other)), strength) for other, strength in source)
                output.extend(nearest[0] if nearest else (1.0, 0.0))
            for source in (original, baseline):
                other = source[side]
                output.append(abs(column - at_reference(other)) if other is not None else 1.0)
            return output

        if base_valid:
            options.append(baseline)
        for left in sides[0][:8]:
            for right in sides[1][:8]:
                if not self.brackets(left, right) or pair(left, right, flexible=True) is None:
                    continue
                if options and left is baseline[0] and right is baseline[1]:
                    continue
                options.append((left, right))
        feature_cache = {}
        for left, right in options:
            width = at_reference(right) - at_reference(left)
            for side, curve in enumerate((left, right)):
                if id(curve) not in feature_cache:
                    feature_cache[id(curve)] = boundary_features(curve, side)
            left_features, right_features = feature_cache[id(left)], feature_cache[id(right)]
            rows.append([width, right[-1] - left[-1], right[-9] - left[-9],
                         abs(left_features[0] - right_features[0]), brightness, contrast,
                         float(base_valid), *left_features, *right_features])
        self.board = baseline, options, np.asarray(rows, dtype=np.float32)
        selected = self.select_pair(base_valid)
        if selected is not baseline:
            self.lane_evidence = original, self.lane_evidence[1] + selected
        return selected

    def extend_evidence(self, frame, evidence, sides):
        pass

    def select_pair(self, base_valid):
        return choose(self.board, self.rank_model) if self.rank_model is not None and base_valid else self.board[0]


def load_model(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    trees = [tuple(np.asarray(tree[key]) for key in ("feature", "threshold", "left", "right", "value"))
             for tree in config["trees"]]
    return float(config["intercept"]), trees, float(config["switch_margin"]), float(config["rescue_floor"])


def predict(features, model):
    intercept, trees, _, _ = model
    scores = np.full(len(features), intercept, dtype=np.float32)
    indexes = np.arange(len(features))
    for columns, thresholds, left, right, values in trees:
        nodes = np.zeros(len(features), dtype=np.intp)
        for _ in range(12):
            columns_at_node = columns[nodes]
            active = columns_at_node >= 0
            if not np.any(active):
                break
            passed = features[indexes[active], columns_at_node[active]] <= thresholds[nodes[active]]
            nodes[active] = np.where(passed, left[nodes[active]], right[nodes[active]])
        scores += values[nodes]
    return scores


def choose(board, model):
    baseline, options, features = board
    if not options:
        return baseline
    scores = predict(features, model)
    return pick(baseline, options, scores, model[2], model[3])


def pick(baseline, options, scores, margin, floor):
    winner = int(np.argmax(scores))
    if options[0] is baseline:
        return options[winner] if scores[winner] >= scores[0] + margin else baseline
    return options[winner] if scores[winner] >= floor else baseline
