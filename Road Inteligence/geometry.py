from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from deep import COLUMN_ANCHORS, ROW_ANCHORS, DeepDetector
from roadvision import ANCHORS, REFERENCE_Y, fit_boundary, pair


@dataclass(frozen=True)
class Candidate:
    x: np.ndarray
    score: float
    source: str


def decode_curves(outputs, source, flipped=False, anchor_sets=(ROW_ANCHORS, COLUMN_ANCHORS)):
    rows, cols, row_presence, col_presence = outputs
    row_anchors, column_anchors = anchor_sets
    candidates = []
    for logits, presence, anchors, index, is_row in (
        (rows, row_presence, row_anchors, 1, True),
        (rows, row_presence, row_anchors, 2, True),
        (cols, col_presence, column_anchors, 0, False),
        (cols, col_presence, column_anchors, 3, False),
    ):
        score = 1 / (1 + np.exp(np.clip(presence[0, :, index] - presence[1, :, index], -35, 35)))
        valid = np.flatnonzero(score > 0.53)
        if valid.size < (19 if is_row else 14):
            continue
        raw = logits[:, :, index][:, valid]
        peaks = np.argmax(raw, axis=0)
        window = peaks + np.arange(-1, 2)[:, None]
        bins = window.clip(0, raw.shape[0] - 1)
        local = np.where(window == bins, raw[bins, np.arange(valid.size)], -np.inf)
        weights = np.exp(local - local.max(axis=0))
        position = ((weights * bins).sum(axis=0) / weights.sum(axis=0) + 0.5) / (raw.shape[0] - 1)
        x, y = (position, anchors[valid]) if is_row else (anchors[valid], position)
        if flipped:
            x = 1 - x
        close = (y > 0.75) & (y < 1.015)
        if close.sum() < 4 or y.max() < 0.83:
            continue
        boundary = fit_boundary(np.column_stack((x, y)))
        if boundary is None:
            continue
        certainty = float(np.mean(score[valid][close]))
        weight = certainty * (1 if is_row else 0.62)
        kind = ("inner-left" if index == 1 else "inner-right") if is_row else ("outer-left" if index == 0 else "outer-right")
        candidates.append(Candidate(boundary, weight, f"{source}/{kind}"))
    return candidates


def distance(left, right):
    return float(np.mean(np.abs(left[-8:] - right[-8:])))


def lane_groups(candidates):
    groups = []
    for current in sorted(candidates, key=lambda lane: -lane.score):
        for group in groups:
            if distance(current.x, group[0].x) < 0.043:
                if current.source.split("/")[0] not in {member.source.split("/")[0] for member in group}:
                    group.append(current)
                break
        else:
            groups.append([current])
    estimates = []
    for group in groups:
        weights = [member.score ** 2 for member in group]
        fused = np.average([member.x for member in group], axis=0, weights=weights)
        source_count = len(group)
        quality = max(member.score for member in group) + 0.12 * min(source_count - 1, 2)
        estimates.append((fused, quality, source_count))
    return estimates


def choose(candidates, vehicle_x):
    sides = [[], []]
    for boundary, quality, support in lane_groups(candidates):
        at_ref = float(np.interp(REFERENCE_Y, ANCHORS, boundary))
        proximity = abs(at_ref - vehicle_x)
        if proximity < 0.67 and (quality >= 0.63 or support >= 2):
            sides[int(at_ref >= vehicle_x)].append((boundary, quality, proximity, support))
    possible = []
    for left, left_quality, left_dist, left_support in sides[0]:
        for right, right_quality, right_dist, right_support in sides[1]:
            if pair(left, right, flexible=True) is None:
                continue
            width = left_dist + right_dist
            score = (left_quality + right_quality
                     - 0.75 * abs(width - 0.53)
                     - 0.27 * abs(left_dist - right_dist))
            possible.append((score, min(left_support, right_support), left, right))
    if possible:
        _, support, left, right = max(possible, key=lambda result: result[:2])
        return (left, right), support
    strongest = [max(side, key=lambda item: item[1] - 0.45 * item[2]) if side else None for side in sides]
    if all(strongest):
        weaker = int(strongest[0][1] >= strongest[1][1])
        strongest[weaker] = None
    return tuple(item[0] if item else None for item in strongest), 0


class GeometryDetector:
    flexible = True

    def __init__(self, model, device, vehicle_x, *, enhance=True, highway=False):
        self.base = DeepDetector(model, device, highway=highway)
        self.name = f"ufldv2-{'highway' if highway else 'geometry'}/{self.base.device.type}"
        self.vehicle_x = vehicle_x
        self.enhance = enhance

    def __call__(self, frame):
        candidates = decode_curves(self.base.predict(frame), "native", anchor_sets=self.base.anchors)
        inner = [next((lane.x for lane in candidates if lane.source.endswith(side)), None)
                 for side in ("inner-left", "inner-right")]
        if self.valid(*inner):
            return tuple(inner)
        boundaries, _ = choose(candidates, self.vehicle_x)
        if self.valid(*boundaries):
            return boundaries
        if self.enhance:
            candidates += decode_curves(self.base.predict(cv2.flip(frame, 1)), "mirror", flipped=True,
                                        anchor_sets=self.base.anchors)
            recovered, _ = choose(candidates, self.vehicle_x)
            if self.valid(*recovered):
                return recovered
        return boundaries

    def valid(self, left, right):
        if pair(left, right, flexible=True) is None:
            return False
        left_x, right_x = [float(np.interp(REFERENCE_Y, ANCHORS, curve)) for curve in (left, right)]
        return left_x - 0.025 < self.vehicle_x < right_x + 0.025
