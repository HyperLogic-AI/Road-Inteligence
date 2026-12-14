from collections import deque
from dataclasses import replace

import cv2
import numpy as np

from consensus import EvidenceSmoother, RISK_THRESHOLD, boundary_distance
from roadvision import ANCHORS, REFERENCE_Y, pair


class WidthRecovery(EvidenceSmoother):
    def __init__(self, *, flexible, vehicle_x, fps):
        super().__init__(flexible=flexible, vehicle_x=vehicle_x)
        self.delay = max(5, round(fps * 0.36))
        self.minimum = max(6, round(fps * 0.32))
        self.history_width = deque(maxlen=self.delay + max(self.minimum, round(fps * 0.96)))
        self.previous_geometry = None
        self.previous_thumbnail = None

    @staticmethod
    def _thumbnail(frame):
        small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    def push(self, raw, tracked, payload, boundaries, evidence, *, frame, thumbnail=None):
        gray = self._thumbnail(frame) if thumbnail is None else thumbnail
        darkness = float(np.median(gray[24:33]))
        cut = (self.previous_thumbnail is not None
               and float(np.mean(cv2.absdiff(gray, self.previous_thumbnail))) > 38)
        self.previous_thumbnail = gray
        result = super().push(raw, tracked, (payload, evidence, darkness, cut), boundaries, evidence)
        return self._recover(*result) if result is not None else None

    def flush(self):
        for result in super().flush():
            yield self._recover(*result)
        self.history_width.clear()
        self.previous_geometry = None
        self.previous_thumbnail = None

    def _recover(self, wrapped, estimate):
        payload, evidence, darkness, cut = wrapped
        if cut or self._changed_lane(self.previous_geometry, estimate):
            self.history_width.clear()
        if estimate is not None:
            self.previous_geometry = estimate
        history = [coordinates for coordinates in list(self.history_width)[:-self.delay] if coordinates is not None]
        coordinates = None
        if estimate is not None and estimate.status == 'measured' and darkness < 74:
            coordinates = np.array([np.interp(REFERENCE_Y, ANCHORS, estimate.left),
                                    np.interp(REFERENCE_Y, ANCHORS, estimate.right)])
        self.history_width.append(coordinates)
        if coordinates is None or evidence is None or len(history) < self.minimum:
            return payload, estimate
        historic = np.asarray(history)
        widths = historic[:, 1] - historic[:, 0]
        typical = float(np.median(widths))
        if np.percentile(widths, 80) - np.percentile(widths, 20) > typical * 0.13:
            return payload, estimate
        width = coordinates[1] - coordinates[0]
        shortfall = typical * 0.91 - width
        if shortfall <= 0 or typical < 0.28:
            return payload, estimate
        curves = (estimate.left, estimate.right)
        missing = np.array([min((boundary_distance(curve, vote) for vote in evidence[1]), default=0.085) > 0.045
                            for curve in curves])
        reference = np.median(historic, axis=0)
        drift = np.maximum((coordinates - reference) * (1, -1), 0) * missing
        if not np.any(drift > typical * 0.075):
            return payload, estimate
        correction = min(0.065, shortfall * min(1, shortfall / (typical * 0.07)))
        weights = drift ** 2 / (drift @ drift)
        taper = np.clip((ANCHORS - 0.58) / (REFERENCE_Y - 0.58), 0, 1.16)
        left = estimate.left - correction * weights[0] * taper
        right = estimate.right + correction * weights[1] * taper
        result = pair(left, right, flexible=self.flexible)
        if result is None or correction < 0.003:
            return payload, estimate
        return payload, replace(result, status='inferred', risk=max(RISK_THRESHOLD, estimate.risk or 0.0))
