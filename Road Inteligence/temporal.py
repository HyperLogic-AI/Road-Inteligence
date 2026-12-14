from collections import deque
from dataclasses import replace
from typing import Generic, TypeVar

import numpy as np

from roadvision import ANCHORS, REFERENCE_Y, Estimate, pair


Payload = TypeVar("Payload")


def same_lane(first: Estimate, second: Estimate, gap: int = 1) -> bool:
    left = np.mean(np.abs(first.left[-7:] - second.left[-7:]))
    right = np.mean(np.abs(first.right[-7:] - second.right[-7:]))
    return max(left, right) < min(0.09, 0.030 * gap + 0.014)


class CenteredSmoother(Generic[Payload]):
    radius = 4

    def __init__(self, *, flexible: bool):
        self.flexible = flexible
        self.window: deque[tuple[Estimate | None, Estimate | None, Payload]] = deque()
        self.history = 0

    def push(self, raw: Estimate | None, tracked: Estimate | None,
             payload: Payload) -> tuple[Payload, Estimate | None] | None:
        self.window.append((raw, tracked, payload))
        if len(self.window) - self.history > self.radius:
            return self._emit()
        return None

    def flush(self):
        while len(self.window) > self.history:
            yield self._emit()
        self.window.clear()
        self.history = 0

    def _emit(self) -> tuple[Payload, Estimate | None]:
        position = self.history
        raw, tracked, payload = self.window[position]
        result = self._refine(position, raw, tracked)
        if self.history == self.radius:
            self.window.popleft()
        else:
            self.history += 1
        return payload, result

    def _neighbors(self, position: int, anchor: Estimate, direction: int):
        last, last_step = anchor, 0
        for step in range(1, self.radius + 1):
            index = position + step * direction
            if not 0 <= index < len(self.window):
                break
            raw, tracked, _ = self.window[index]
            if tracked is None:
                break
            if tracked.status != "measured" or raw is None:
                continue
            if not same_lane(last, raw, step - last_step):
                break
            yield step * direction, raw
            last, last_step = raw, step

    def _refine(self, position: int, raw: Estimate | None, tracked: Estimate | None) -> Estimate | None:
        if tracked is None:
            return None
        measured = tracked.status == "measured" and raw is not None
        anchor = raw if measured else tracked
        before = list(self._neighbors(position, anchor, -1))
        after = list(self._neighbors(position, anchor, 1))
        if not measured:
            if not (before and after):
                return tracked
            first_time, first = before[0]
            next_time, following = after[0]
            span = next_time - first_time
            if not same_lane(first, following, span):
                return tracked
            fraction = -first_time / span
            result = pair(first.left * (1 - fraction) + following.left * fraction,
                          first.right * (1 - fraction) + following.right * fraction,
                          flexible=self.flexible)
            return Estimate(result.left, result.right, "inferred") if result is not None else tracked

        group = before + [(0, anchor)] + after
        time = np.asarray([index for index, _ in group], dtype=float)
        weights = np.exp(-0.5 * (time / 2.5) ** 2)
        weight_sum, moment, second_moment = weights.sum(), weights @ time, weights @ time**2
        denominator = weight_sum * second_moment - moment**2
        if denominator > 1e-9:
            weights *= (second_moment - moment * time) / denominator
        weights /= weights.sum()
        left = weights @ np.stack([lane.left for _, lane in group])
        right = weights @ np.stack([lane.right for _, lane in group])
        result = pair(0.2 * tracked.left + 0.8 * left, 0.2 * tracked.right + 0.8 * right,
                      flexible=self.flexible)
        return result if result is not None else tracked


class TemporalStabilizer(Generic[Payload]):
    def __init__(self, *, flexible: bool, vehicle_x: float, fps: float):
        self.flexible = flexible
        self.vehicle_x = vehicle_x
        self.radius = max(2, min(10, round(fps * 0.22)))
        times = np.arange(-self.radius, self.radius + 1) / self.radius
        basis = np.column_stack((np.ones_like(times), times, times**2))
        weighted = basis.T * np.exp(-0.5 * times**2)
        self.coefficients = np.linalg.solve(weighted @ basis, weighted)[0]
        self.window: deque[tuple[Payload, Estimate | None, bool]] = deque()
        self.position = 0

    def push(self, payload: Payload, estimate: Estimate | None, *, scene_cut: bool = False):
        self.window.append((payload, estimate, scene_cut))
        return self._emit() if len(self.window) - self.position > self.radius else None

    def flush(self):
        while len(self.window) > self.position:
            yield self._emit()
        self.window.clear()
        self.position = 0

    def _emit(self):
        payload, estimate, _ = self.window[self.position]
        if estimate is not None and estimate.status == "measured":
            estimate = self._stabilize(estimate)
        if self.position == self.radius:
            self.window.popleft()
        else:
            self.position += 1
        return payload, estimate

    def _neighbors(self, estimate, direction):
        previous = estimate
        index = self.position
        for distance in range(1, self.radius + 1):
            following = index + direction
            if not 0 <= following < len(self.window) or self.window[max(index, following)][2]:
                break
            _, neighbor, _ = self.window[following]
            if neighbor is None or neighbor.status != "measured" or not same_lane(previous, neighbor):
                break
            yield neighbor
            previous, index = neighbor, following

    def _stabilize(self, estimate):
        before = list(self._neighbors(estimate, -1))
        after = list(self._neighbors(estimate, 1))
        if len(before) != self.radius or len(after) != self.radius:
            return estimate
        group = before[::-1] + [estimate] + after
        curves = np.asarray([(lane.left, lane.right) for lane in group])
        positions = np.asarray([[np.interp(REFERENCE_Y, ANCHORS, curve) for curve in frame] for frame in curves])
        if np.max(np.abs(np.diff(positions, axis=0))) > 0.012:
            return estimate
        base = np.stack((estimate.left, estimate.right))
        changes = np.einsum('t,tsa->sa', self.coefficients, curves - base)
        center, half_width = self._correction(changes)
        result = pair(base[0] + center - half_width, base[1] + center + half_width, flexible=self.flexible)
        if result is None:
            return estimate
        left, right = (float(np.interp(REFERENCE_Y, ANCHORS, curve)) for curve in (result.left, result.right))
        if not left <= self.vehicle_x <= right:
            return estimate
        return replace(estimate, left=result.left, right=result.right)

    @staticmethod
    def _correction(changes):
        center = np.clip(0.15 * changes.mean(axis=0), -0.001, 0.001)
        half_width = np.clip(0.075 * (changes[1] - changes[0]), -0.001, 0.001)
        return center, half_width
