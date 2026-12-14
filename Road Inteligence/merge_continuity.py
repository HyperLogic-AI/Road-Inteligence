from collections import deque
from dataclasses import replace

import numpy as np

from roadvision import ANCHORS, REFERENCE_Y, pair


class MergeContinuity:
    """Repair a transient branch choice only when the same path returns."""

    def __init__(self, fps, vehicle_x):
        self.radius = max(12, min(54, round(1.55 * fps)))
        self.vehicle_x = vehicle_x
        self.future = deque()
        self.history = deque(maxlen=self.radius)

    def push(self, payload, estimate):
        self.future.append((payload, estimate))
        if len(self.future) > self.radius:
            return self.emit()

    def flush(self):
        while self.future:
            yield self.emit()
        self.history.clear()

    def emit(self):
        payload, estimate = self.future.popleft()
        updated = self.correct_local_outlier(self.correct(estimate))
        self.history.append(estimate)
        return payload, updated

    @staticmethod
    def context(samples):
        usable = [(item.left, item.right) for item in samples if item is not None and item.status != "held"]
        if len(usable) < max(5, .7 * len(samples)):
            return None
        curves = np.asarray(usable)
        center = np.median(curves, axis=0)
        return center, np.median(abs(curves - center), axis=0)

    def correct_local_outlier(self, estimate):
        if estimate is None or estimate.status == "held" or (estimate.risk or 0) < .35:
            return estimate
        wing = max(5, round(self.radius * .20))
        if len(self.history) < wing or len(self.future) < wing:
            return estimate

        def reliable(samples):
            usable = [item for item in samples if item is not None and item.status == "measured"
                      and (item.risk or 0) <= .32]
            if len(usable) < 3:
                return None
            curves = np.asarray([(item.left, item.right) for item in usable])
            median = np.median(curves, axis=0)
            return median, np.median(abs(curves - median), axis=0)

        before = reliable(list(self.history)[-wing:])
        after = reliable([item for _, item in list(self.future)[:wing]])
        if before is None or after is None:
            return estimate
        first, first_mad = before
        last, last_mad = after
        support = (first + last) * .5
        observed = np.stack((estimate.left, estimate.right))
        diff = observed - support
        reliable_rows = (abs(first - last) <= .030) & (np.maximum(first_mad, last_mad) <= .020) & (ANCHORS >= .73)
        output = observed.copy()
        for side in range(2):
            other = 1 - side
            adjustment = np.zeros_like(ANCHORS)
            common = reliable_rows[side] & reliable_rows[other] & (abs(diff[other]) <= .025)
            changed = np.flatnonzero(common & (abs(diff[side]) >= .034))
            for run in np.split(changed, np.flatnonzero(np.diff(changed) > 1) + 1):
                if len(run) < 3 or np.max(abs(diff[side, run])) < .049:
                    continue
                if len(np.unique(np.sign(diff[side, run]))) == 1:
                    adjustment[run] = diff[side, run]
                    for edge, direction in ((run[0], -1), (run[-1], 1)):
                        for distance, weight in ((1, .75), (2, .40)):
                            row = edge + distance * direction
                            if not 0 <= row < len(ANCHORS) or ANCHORS[row] < .70:
                                continue
                            if diff[side, row] * diff[side, edge] > 0 and abs(diff[other, row]) <= .045:
                                taper = np.sign(diff[side, edge]) * min(abs(diff[side, row]), abs(diff[side, edge]) * weight)
                                if abs(taper) > abs(adjustment[row]):
                                    adjustment[row] = taper
            output[side] -= adjustment
        if np.array_equal(output, observed):
            return estimate
        candidate = pair(*output, flexible=True)
        if candidate is None or not (np.interp(REFERENCE_Y, ANCHORS, candidate.left) < self.vehicle_x
                                     < np.interp(REFERENCE_Y, ANCHORS, candidate.right)):
            return estimate
        return replace(estimate, left=candidate.left, right=candidate.right, status="inferred")

    def correct(self, estimate):
        if estimate is None or estimate.status == "held":
            return estimate
        span = min(len(self.history), len(self.future))
        if span < max(10, self.radius // 2):
            return estimate
        inner = span // 2
        before = self.context(list(self.history)[-span:-inner])
        after = self.context([item for _, item in list(self.future)[inner:span]])
        if before is None or after is None:
            return estimate
        first, first_mad = before
        last, last_mad = after
        observed = np.stack((estimate.left, estimate.right))
        output = observed.copy()
        for side in range(2):
            corridor = (first[side] + last[side]) * .5
            spread = np.maximum(first_mad[side], last_mad[side])
            drift = abs(last[side] - first[side])
            active = ANCHORS >= .73
            trusted = active & (drift < .042) & (spread < .026)
            if trusted.sum() < 5:
                continue
            difference = observed[side] - corridor
            suspect = trusted & (abs(difference) > np.maximum(.027, 2 * spread + .5 * drift))
            if suspect.sum() < 3 and not np.any(suspect & (abs(difference) > .09)):
                continue
            if not (np.all(difference[suspect] > 0) or np.all(difference[suspect] < 0)):
                continue
            weight = np.clip((abs(difference) - .006) / .018, 0, 1)
            weight *= np.clip((.065 - drift) / .023, 0, 1) * np.clip((.045 - spread) / .019, 0, 1)
            output[side] -= difference * weight
        if np.array_equal(output, observed):
            return estimate
        candidate = pair(*output, flexible=True)
        if candidate is None or not (np.interp(REFERENCE_Y, ANCHORS, candidate.left) < self.vehicle_x
                                     < np.interp(REFERENCE_Y, ANCHORS, candidate.right)):
            return estimate
        return replace(estimate, left=candidate.left, right=candidate.right, status="inferred")
