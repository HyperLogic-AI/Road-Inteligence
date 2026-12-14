from __future__ import annotations

from collections import deque
from dataclasses import replace

import numpy as np

from roadvision import ANCHORS, REFERENCE_Y, Estimate, pair
from temporal import CenteredSmoother


RISK_THRESHOLD = 0.35


def boundary_distance(first, second):
    return float(np.median(np.abs(first[-7:] - second[-7:])))


class ConsensusSmoother:
    window_radius = 4
    radius = CenteredSmoother.radius + window_radius

    def __init__(self, *, flexible: bool, vehicle_x: float):
        self.centered = CenteredSmoother(flexible=flexible)
        self.window = deque()
        self.history = 0
        self.flexible = flexible
        self.vehicle_x = vehicle_x
        self.previous = None

    def push(self, raw, tracked, payload, boundaries, evidence=None):
        ready = self.centered.push(raw, tracked, (boundaries, payload, evidence))
        return self._append(*ready) if ready is not None else None

    def flush(self):
        for ready in self.centered.flush():
            result = self._append(*ready)
            if result is not None:
                yield result
        while len(self.window) > self.history:
            yield self._emit()
        self.window.clear()
        self.history = 0
        self.previous = None

    def _append(self, data, centered):
        boundaries, payload, evidence = data
        crossing = self._changed_lane(self.previous, centered)
        self.window.append((boundaries, centered, crossing, payload, evidence))
        self.previous = centered
        if len(self.window) - self.history > self.window_radius:
            return self._emit()
        return None

    def _changed_lane(self, previous, current):
        if previous is None or current is None:
            return False
        jump = max(boundary_distance(previous.left, current.left),
                   boundary_distance(previous.right, current.right))
        return jump > 0.16 and previous.offset(self.vehicle_x) * current.offset(self.vehicle_x) < -500

    def _emit(self):
        position = self.history
        _, centered, _, payload, _ = self.window[position]
        result = self._refine(position, centered)
        if result is not None:
            result = replace(result, risk=self._risk(position, result))
        if self.history == self.window_radius:
            self.window.popleft()
        else:
            self.history += 1
        return payload, result

    def _risk(self, position, estimate):
        boundaries, _, _, _, evidence = self.window[position]
        left, right = (np.interp(REFERENCE_Y, ANCHORS, curve) for curve in (estimate.left, estimate.right))
        if not left <= self.vehicle_x <= right:
            return 1.0

        def ramp(value, start, end):
            return float(np.clip((value - start) / (end - start), 0, 1))

        width = right - left
        near_edge = 1 - ramp(min(self.vehicle_x - left, right - self.vehicle_x), 0.020, 0.125)
        unusual_width = max(ramp(width, 0.58, 0.84), 1 - ramp(width, 0.17, 0.28))
        distances = [boundary_distance(curve, observed) if observed is not None else 0.085
                     for curve, observed in zip((estimate.left, estimate.right), boundaries)]
        disagreement = ramp(max(distances), 0.017, 0.090)
        history_deficit = {"measured": 0, "inferred": 0.45, "held": 1.0}[estimate.status]
        evidence_deficit = 0.0
        if evidence is not None:
            native, heatmap = evidence
            for curve, initial in zip((estimate.left, estimate.right), native):
                gap = min((boundary_distance(curve, vote) for vote in heatmap), default=0.085)
                native_gap = boundary_distance(curve, initial) if initial is not None else 0.085
                evidence_deficit += (ramp(gap, 0.022, 0.070) + ramp(native_gap, 0.018, 0.065)) / 4
        return min(1.0, 0.35 * near_edge + 0.35 * unusual_width + 0.28 * disagreement
                   + 0.29 * history_deficit + 0.55 * evidence_deficit)

    def _refine(self, position, centered):
        recovered = self._confirmed_recovery(position, centered)
        if recovered is not None:
            return recovered
        if centered is None:
            return None
        start = max(0, position - self.window_radius)
        end = min(len(self.window), position + self.window_radius + 1)
        for index in range(start + 1, end):
            if self.window[index][2]:
                if index <= position:
                    start = index
                else:
                    end = index
                    break
        output = []
        for side, baseline in enumerate((centered.left, centered.right)):
            samples = []
            for index in range(start, end):
                candidate = self.window[index][0][side]
                if candidate is None:
                    continue
                delta = index - position
                discrepancy = boundary_distance(candidate, baseline)
                if discrepancy > min(0.135, 0.040 + 0.017 * abs(delta)):
                    continue
                if centered.status != "measured" and delta == 0 and discrepancy > 0.016:
                    continue
                samples.append((delta, candidate, self.window[index][4]))
            revised = self._fit(samples, baseline)
            output.append(0.15 * baseline + 0.85 * revised)
        result = pair(*output, flexible=self.flexible)
        if result is None:
            return centered
        left_x, right_x = (np.interp(REFERENCE_Y, ANCHORS, curve) for curve in output)
        if not left_x <= self.vehicle_x <= right_x:
            return centered
        return Estimate(result.left, result.right, centered.status)

    def _confirmed_recovery(self, position, centered):
        if (centered is not None and centered.status == "measured") or position + 2 >= len(self.window):
            return None
        left, right = self.window[position][0]
        candidate = pair(left, right, flexible=self.flexible)
        if candidate is None or not np.interp(REFERENCE_Y, ANCHORS, left) <= self.vehicle_x <= np.interp(
                REFERENCE_Y, ANCHORS, right):
            return None
        if centered is not None and self._pair_distance(candidate, centered.left, centered.right) < 0.070:
            return None
        for index in (position + 1, position + 2):
            next_left, next_right = self.window[index][0]
            if next_left is None or next_right is None or self._pair_distance(candidate, next_left, next_right) > 0.035:
                return None
        for index in range(position + 1, min(len(self.window), position + self.window_radius + 1)):
            estimate = self.window[index][1]
            if (estimate is not None and estimate.status == "measured"
                    and self._pair_distance(candidate, estimate.left, estimate.right) < 0.040):
                return candidate
        return None

    @staticmethod
    def _pair_distance(candidate, left, right):
        return max(boundary_distance(candidate.left, left), boundary_distance(candidate.right, right))

    def _fit(self, samples, baseline):
        if not samples:
            return baseline
        times = np.asarray([time for time, _, _ in samples], dtype=float)
        curves = np.stack([curve for _, curve, _ in samples])
        weights = np.exp(-0.5 * (times / (self.window_radius / 1.55)) ** 2)
        for iteration in range(2):
            centered = times - np.average(times, weights=weights)
            variance = weights @ centered**2
            velocity = np.clip((weights * centered) @ curves / max(variance, 1e-9), -0.025, 0.025)
            intercepts = curves - times[:, None] * velocity
            predicted = np.average(intercepts, weights=weights, axis=0)
            if iteration == 0:
                residuals = np.median(np.abs(intercepts - predicted)[:, -7:], axis=1)
                weights *= np.minimum(1.0, 0.009 / np.maximum(residuals, 1e-6))
        return baseline if boundary_distance(predicted, baseline) > 0.034 else predicted


class EvidenceSmoother(ConsensusSmoother):
    def _fit(self, samples, baseline):
        if not samples:
            return baseline
        times = np.asarray([time for time, _, _ in samples], dtype=float)
        curves = np.stack([curve for _, curve, _ in samples])
        gaps = [min((boundary_distance(curve, vote) for vote in evidence[1]), default=0.08) if evidence else 0.08
                for _, curve, evidence in samples]
        strength = np.clip((0.055 - np.asarray(gaps)) / 0.046, 0, 1)
        weights = np.exp(-0.5 * (times / 2.0) ** 2) * (0.48 + 0.52 * strength)
        for iteration in range(2):
            centered = times - np.average(times, weights=weights)
            variance = weights @ centered**2
            velocity = np.clip((weights * centered) @ curves / max(variance, 1e-9), -0.03, 0.03)
            intercepts = curves - times[:, None] * velocity
            predicted = np.average(intercepts, weights=weights, axis=0)
            if iteration == 0:
                residuals = np.median(np.abs(intercepts - predicted)[:, -7:], axis=1)
                weights *= np.minimum(1.0, (0.008 + 0.003 * strength) / np.maximum(residuals, 1e-6))
        return baseline if boundary_distance(predicted, baseline) > 0.034 else predicted
