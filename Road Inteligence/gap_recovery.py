from collections import deque
from dataclasses import replace

import cv2
import numpy as np

from consensus import boundary_distance
from roadvision import ANCHORS, REFERENCE_Y, pair
from width_recovery import WidthRecovery


class GapRecovery(WidthRecovery):
    def __init__(self, *, flexible, vehicle_x, fps, detector):
        super().__init__(flexible=flexible, vehicle_x=vehicle_x, fps=fps)
        self.detector = detector
        self.radius = max(WidthRecovery.radius, min(18, round(fps * 0.48)))
        self.horizon = min(18, max(self.radius, round(fps * 0.6)))
        self.frame_index = -1
        self.observations = deque()
        self.pending = deque()
        self.contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 6))

    def push(self, raw, tracked, payload, boundaries, evidence, *, frame):
        self.frame_index += 1
        gray = self._thumbnail(frame)
        dark = np.median(gray[24:33]) < 74
        if (self.previous_thumbnail is not None
                and np.mean(cv2.absdiff(gray, self.previous_thumbnail)) > 38):
            self.observations.append((self.frame_index, None))
        if dark:
            observation = raw if self._valid(raw) else self._contrast_pair(frame, boundaries)
            if observation is not None:
                self.observations.append((self.frame_index, observation))
        result = super().push(raw, tracked, (self.frame_index, payload, boundaries, dark), boundaries, evidence,
                              frame=frame, thumbnail=gray)
        if result is not None:
            self.pending.append(result)
        if self.pending and self.frame_index - self.pending[0][0][0] >= self.radius:
            return self._fill(*self.pending.popleft())
        return None

    def flush(self):
        self.pending.extend(super().flush())
        while self.pending:
            yield self._fill(*self.pending.popleft())
        self.frame_index = -1
        self.observations.clear()

    def _contrast_pair(self, frame, native):
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = self.contrast.apply(lab[:, :, 0])
        evidence = getattr(self.detector, 'lane_evidence', None)
        updated = self.detector(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR))
        if hasattr(self.detector, 'lane_evidence'):
            self.detector.lane_evidence = evidence
        if any(first is not None and second is not None and boundary_distance(first, second) > 0.052
               for first, second in zip(native, updated)):
            return None
        candidate = pair(*updated, flexible=self.flexible)
        return candidate if self._valid(candidate) else None

    def _valid(self, estimate):
        if estimate is None:
            return False
        left, right = [np.interp(REFERENCE_Y, ANCHORS, curve) for curve in (estimate.left, estimate.right)]
        return left + 0.035 < self.vehicle_x < right - 0.035 and 0.24 < right - left < 0.70

    def _fill(self, wrapped, estimate):
        index, payload, boundaries, dark = wrapped
        while self.observations and self.observations[0][0] < index - self.horizon:
            self.observations.popleft()
        if estimate is not None or not dark:
            return payload, estimate
        start, end = index - self.horizon, index + self.horizon
        for number, observation in self.observations:
            if observation is None:
                if number <= index:
                    start = max(start, number)
                else:
                    end = min(end, number - 1)
        before = [(number, observation) for number, observation in self.observations
                  if observation is not None and start <= number < index]
        after = [(number, observation) for number, observation in self.observations
                 if observation is not None and index < number <= end]
        if len(before) < 2 or len(after) < 2:
            return payload, None
        nearest = before[-2:] + after[:2]
        first_index, first = nearest[1]
        last_index, last = nearest[2]
        if last_index - first_index > self.horizon or any(
                self._pair_distance(first, observation.left, observation.right) > 0.045
                for _, observation in nearest):
            return payload, None
        fraction = (index - first_index) / (last_index - first_index)
        curves = [left * (1 - fraction) + right * fraction
                  for left, right in zip((first.left, first.right), (last.left, last.right))]
        if any(raw is not None and boundary_distance(raw, candidate) > 0.050
               for raw, candidate in zip(boundaries, curves)):
            return payload, None
        current = next((observation for number, observation in self.observations if number == index), None)
        if current is not None and all(boundary_distance(observed, candidate) < 0.025
                                       for observed, candidate in zip((current.left, current.right), curves)):
            curves = [0.6 * candidate + 0.4 * observed
                      for observed, candidate in zip((current.left, current.right), curves)]
        result = pair(*curves, flexible=self.flexible)
        return payload, replace(result, status='inferred', risk=0.60) if self._valid(result) else None
