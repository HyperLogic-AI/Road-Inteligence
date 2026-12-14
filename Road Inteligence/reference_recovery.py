from collections import deque
from dataclasses import replace

import cv2
import numpy as np

from consensus import boundary_distance
from ensemble_detector import local_center
from gap_recovery import GapRecovery
from lane_heatmap import HeatmapPredictor
from merge_continuity import MergeContinuity
from roadvision import ANCHORS, REFERENCE_Y, pair
from temporal import TemporalStabilizer, same_lane


class ReferenceRecovery(GapRecovery):
    def __init__(self, *, flexible, vehicle_x, fps, detector, weights, predictor=None):
        super().__init__(flexible=flexible, vehicle_x=vehicle_x, fps=fps, detector=detector)
        self.refinement = predictor if predictor is not None else HeatmapPredictor(weights, detector.base.device)
        self.adjustments = deque()
        self.position = 0
        self.output_radius = self.radius + 2

    def push(self, raw, tracked, payload, boundaries, evidence, *, frame):
        output = super().push(raw, tracked, (payload, frame, evidence), boundaries, evidence, frame=frame)
        return self._queue(*output) if output is not None else None

    def flush(self):
        for output in super().flush():
            result = self._queue(*output)
            if result is not None:
                yield result
        while len(self.adjustments) > self.position:
            yield self._emit_adjustment()
        self.adjustments.clear()
        self.position = 0

    def _queue(self, wrapped, estimate):
        payload, adjusted = self._adjust(wrapped, estimate)
        self.adjustments.append((payload, estimate, adjusted))
        return self._emit_adjustment() if len(self.adjustments) - self.position > 2 else None

    def _emit_adjustment(self):
        index = self.position
        payload, baseline, refined = self.adjustments[index]
        if baseline is not None and baseline.status == 'measured' and refined is not baseline:
            movement = np.zeros((2, len(baseline.left)))
            total = 0.0
            for offset in (-2, -1, 0, 1, 2):
                if not 0 <= index + offset < len(self.adjustments):
                    continue
                _, neighbor, adjusted = self.adjustments[index + offset]
                if neighbor is None or neighbor.status != 'measured' or not same_lane(baseline, neighbor, abs(offset) or 1):
                    continue
                weight = (3, 2, 1)[abs(offset)]
                movement += weight * np.stack((adjusted.left - neighbor.left, adjusted.right - neighbor.right))
                total += weight
            result = pair(baseline.left + movement[0] / total, baseline.right + movement[1] / total,
                          flexible=self.flexible)
            refined = replace(baseline, left=result.left, right=result.right) if self._valid(result) else baseline
        if index == 2:
            self.adjustments.popleft()
        else:
            self.position += 1
        return payload, refined

    def _adjust(self, wrapped, estimate):
        payload, frame, evidence = wrapped
        if estimate is None or estimate.status != "measured" or evidence is None or not evidence[1]:
            return payload, estimate
        curves = (estimate.left, estimate.right)
        supported = [min(boundary_distance(curve, vote) for vote in evidence[1]) < 0.028 for curve in curves]
        if not any(supported):
            return payload, estimate
        heatmap = cv2.GaussianBlur(self.refinement.mirrored(frame), (1, 3), 0)
        updated = []
        for curve, valid in zip(curves, supported):
            adjusted = local_center(curve, heatmap) if valid else curve
            correction = adjusted - curve
            updated.append(curve + np.clip(correction, -0.006, 0.006))
        result = pair(*updated, flexible=self.flexible)
        if not self._valid(result):
            return payload, estimate
        return payload, replace(estimate, left=result.left, right=result.right)


class StabilizedReferenceRecovery(ReferenceRecovery):
    def __init__(self, *, flexible, vehicle_x, fps, detector, weights, observe_reference=None, predictor=None):
        super().__init__(flexible=flexible, vehicle_x=vehicle_x, fps=fps, detector=detector, weights=weights,
                         predictor=predictor)
        stabilizer = getattr(detector, "stabilizer_class", TemporalStabilizer)
        self.stabilizer = stabilizer(flexible=flexible, vehicle_x=vehicle_x, fps=fps)
        self.continuity = RoadContinuity(fps, flexible, vehicle_x) if hasattr(detector, "precision_observation") else None
        self.merge = MergeContinuity(fps, vehicle_x) if self.continuity and flexible else None
        if self.merge is not None:
            self.output_radius += self.merge.radius
        self.output_radius += self.stabilizer.radius + (self.continuity.radius if self.continuity else 0)
        self.observe_reference = observe_reference

    def push(self, raw, tracked, payload, boundaries, evidence, *, frame):
        thumbnail = self._thumbnail(frame)
        scene_cut = (self.previous_thumbnail is not None
                     and np.mean(cv2.absdiff(thumbnail, self.previous_thumbnail)) > 38)
        direct = raw if getattr(self.detector, "precision_observation", False) else None
        ready = super().push(raw, tracked, ((payload, direct), scene_cut), boundaries, evidence, frame=frame)
        return self._stabilize(*ready) if ready is not None else None

    def flush(self):
        for ready in super().flush():
            result = self._stabilize(*ready)
            if result is not None:
                yield result
        for result in self.stabilizer.flush():
            result = self._publish(result)
            if result is not None:
                yield result
        if self.continuity is not None:
            for ready in self.continuity.flush():
                output = self.merge.push(*ready) if self.merge is not None else ready
                if output is not None:
                    yield output
        if self.merge is not None:
            yield from self.merge.flush()

    def _stabilize(self, wrapped, estimate):
        payload, scene_cut = wrapped
        if self.observe_reference is not None:
            self.observe_reference(payload[0], estimate)
        result = self.stabilizer.push(payload, estimate, scene_cut=scene_cut)
        return self._publish(result) if result is not None else None

    def _publish(self, result):
        (payload, direct), estimate = result
        output = self._preserve_direct(result)
        if self.continuity is None:
            return output
        ready = self.continuity.push(*output, direct)
        return self.merge.push(*ready) if self.merge is not None and ready is not None else ready

    def _preserve_direct(self, result):
        (payload, direct), estimate = result
        if direct is not None and estimate is not None:
            left = estimate.left - direct.left
            right = estimate.right - direct.right
            if max(np.max(abs(left)), np.max(abs(right))) < .010:
                geometry = pair(direct.left + np.clip(.12 * left, -.0004, .0004),
                                direct.right + np.clip(.12 * right, -.0004, .0004),
                                flexible=self.flexible) or direct
            else:
                geometry = direct
            estimate = replace(estimate, left=geometry.left, right=geometry.right)
        return payload, estimate


class RoadContinuity:
    def __init__(self, fps, flexible, vehicle_x):
        self.radius = max(3, min(7, round(fps * .19)))
        self.flexible = flexible
        self.vehicle_x = vehicle_x
        self.window = deque()
        self.position = 0
        self.repairs = 0

    def push(self, payload, estimate, direct):
        self.window.append((payload, estimate, direct))
        return self.emit() if len(self.window) - self.position > self.radius else None

    def flush(self):
        while len(self.window) > self.position:
            yield self.emit()
        self.window.clear()
        self.position = 0

    def emit(self):
        index = self.position
        payload, estimate, direct = self.window[index]
        if estimate is not None:
            updated = self.correct(estimate, direct, index)
            self.repairs += updated is not estimate
            estimate = updated
        if index == self.radius:
            self.window.popleft()
        else:
            self.position += 1
        return payload, estimate

    def correct(self, estimate, direct, index):
        if not self.flexible:
            return estimate
        curves = np.asarray((estimate.left, estimate.right))
        prior = self.neighbor_median(range(index))
        future = self.neighbor_median(range(index + 1, len(self.window)))
        if prior is None or future is None:
            return estimate
        support = (prior + future) * .5
        drift = abs(prior - future)
        if np.max(np.median(drift[:, 4:], axis=1)) > .033:
            return estimate
        delta = support - curves
        kink = np.pad(abs(np.diff(curves, n=2)), ((0, 0), (1, 1)), mode="edge")
        neighbor_kink = np.pad(abs(np.diff(support, n=2)), ((0, 0), (1, 1)), mode="edge")
        consistent = drift < .035
        spike = (abs(delta) > .018) & (kink > .022) & (neighbor_kink < .022) & consistent
        shifted = np.median(abs(delta[:, 3:]), axis=1) > .054
        if direct is None or (estimate.risk or 0) >= .24:
            shifted |= np.median(abs(delta[:, 3:]), axis=1) > .038
        repair = spike | (shifted[:, None] & consistent)
        if not repair.any():
            return estimate
        influence = np.maximum.reduce([repair, np.pad(repair[:, :-1], ((0, 0), (1, 0))),
                                        np.pad(repair[:, 1:], ((0, 0), (0, 1))) * .55])
        updated = pair(*(curves + delta * influence), flexible=True)
        if updated is None or not (np.interp(REFERENCE_Y, ANCHORS, updated.left) < self.vehicle_x
                                   < np.interp(REFERENCE_Y, ANCHORS, updated.right)):
            return estimate
        return replace(estimate, left=updated.left, right=updated.right, status="inferred")

    def neighbor_median(self, indexes):
        samples = [self.window[index][2] for index in indexes if self.window[index][2] is not None]
        if len(samples) < 2:
            return None
        return np.median([(lane.left, lane.right) for lane in samples], axis=0)
