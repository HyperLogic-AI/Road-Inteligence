from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


ANCHORS = np.linspace(0.61, 0.94, 12)
REFERENCE_Y = 0.90


@dataclass(frozen=True)
class Estimate:
    left: np.ndarray
    right: np.ndarray
    status: str = "measured"
    risk: float | None = None

    @property
    def center(self) -> np.ndarray:
        return (self.left + self.right) / 2

    @property
    def visible(self) -> slice:
        overlap = np.flatnonzero(self.right - self.left < 0.015)
        return slice(int(overlap[-1]) + 1 if overlap.size else 0, None)

    def offset(self, vehicle_x: float) -> float:
        width = np.interp(REFERENCE_Y, ANCHORS, self.right - self.left)
        center = np.interp(REFERENCE_Y, ANCHORS, self.center)
        return float(100 * (vehicle_x - center) / width)


def fit_boundary(points: np.ndarray) -> np.ndarray | None:
    if len(points) < 5 or np.ptp(points[:, 1]) < 0.14 or points[:, 1].max() < 0.76:
        return None
    xs, ys = points.T
    degree = 2 if np.ptp(ys) >= 0.25 else 1
    curve = np.polynomial.Polynomial.fit(ys, xs, degree)
    residual = np.abs(curve(ys) - xs)
    keep = residual <= max(0.015, float(np.median(residual)) * 2.5)
    if keep.sum() >= 5 and np.ptp(ys[keep]) >= 0.14:
        curve = np.polynomial.Polynomial.fit(ys[keep], xs[keep], min(degree, 2 if np.ptp(ys[keep]) >= 0.25 else 1))
    if np.median(np.abs(curve(ys) - xs)) > 0.028:
        return None
    values = curve(ANCHORS)
    if not np.all(np.isfinite(values)) or np.any(values < -0.25) or np.any(values > 1.25):
        return None
    return values


def pair(left: np.ndarray | None, right: np.ndarray | None, *, flexible: bool = False) -> Estimate | None:
    if left is None or right is None:
        return None
    widths = right - left
    if np.any(widths > 1.05):
        return None
    overlap = np.flatnonzero(widths < 0.015)
    start = int(overlap[-1]) + 1 if overlap.size else 0
    if start > (4 if flexible else 0):
        return None
    if not 0.16 < np.interp(REFERENCE_Y, ANCHORS, widths) < 0.90:
        return None
    if widths[-1] < widths[start] * 1.25:
        return None
    return Estimate(left, right)


class ClassicalDetector:
    name = "opencv"

    def __init__(self, vehicle_x: float):
        self.vehicle_x = vehicle_x

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
        width, height = 768, 432
        work = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        hls = cv2.cvtColor(work, cv2.COLOR_BGR2HLS)
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        hue, lightness, saturation = cv2.split(hls)
        local = cv2.blur(gray, (21, 21))
        contrast = cv2.subtract(gray, local)
        white = (lightness >= 155) & (saturation <= 135) & (contrast > 13)
        yellow = (hue >= 12) & (hue <= 44) & (saturation > 65) & (lightness > 76) & (contrast > 9)
        mask = np.zeros((height, width), np.uint8)
        mask[white | yellow] = 255
        roi = np.zeros_like(mask)
        cv2.fillPoly(roi, [np.int32([[72, 431], [319, 210], [449, 210], [696, 431]])], 255)
        mask &= roi
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8))
        lines = cv2.HoughLinesP(mask, 1, np.pi / 180, 17, minLineLength=18, maxLineGap=32)
        candidates: list[list[tuple[float, float, float, float, float]]] = [[], []]
        if lines is None:
            return None, None
        for x_start, y_start, x_end, y_end in lines.reshape(-1, 4):
            dx, dy = int(x_end) - int(x_start), int(y_end) - int(y_start)
            if abs(dy) < 12 or not 0.23 < abs(dx / dy) < 2.8:
                continue
            at_reference = (x_start + (REFERENCE_Y * height - y_start) * dx / dy) / width
            side = int(at_reference >= self.vehicle_x)
            if (side == 0 and dx / dy >= 0) or (side == 1 and dx / dy <= 0):
                continue
            if not 0.07 < abs(at_reference - self.vehicle_x) < 0.46:
                continue
            candidates[side].append((at_reference, x_start, y_start, x_end, y_end))
        return tuple(self._fit_side(side, width, height) for side in candidates)

    def _fit_side(self, lines: list, width: int, height: int) -> np.ndarray | None:
        if not lines:
            return None
        weights = np.array([np.hypot(line[3] - line[1], line[4] - line[2]) for line in lines])
        references = np.array([line[0] for line in lines])
        agreement = (np.abs(references[:, None] - references) < 0.07) @ weights
        selected = references[np.argmax(agreement)]
        points = []
        for reference, x_start, y_start, x_end, y_end in lines:
            if abs(reference - selected) <= 0.07:
                count = max(3, int(abs(y_end - y_start) / 10))
                points.extend(zip(np.linspace(x_start, x_end, count) / width,
                                  np.linspace(y_start, y_end, count) / height))
        return fit_boundary(np.asarray(points))


class Tracker:
    def __init__(self, fps: float, *, flexible: bool = False, crossing_x: float | None = None,
                 width_guard: bool = False):
        self.fps = fps
        self.max_hold = max(1, round(fps * 0.30))
        self.confirm = max(2, round(fps * 0.12))
        self.previous: Estimate | None = None
        self.flexible = flexible
        self.crossing_x = crossing_x
        self.width_guard = width_guard
        self.misses = 0
        self.pending: Estimate | None = None
        self.pending_count = 0
        self.last_measured: Estimate | None = None
        self.velocity = 0.0

    def update_frame(self, frame, left, right):
        return self.update(left, right)

    def update(self, left: np.ndarray | None, right: np.ndarray | None) -> Estimate | None:
        observed = pair(left, right, flexible=self.flexible)
        if self.previous is None:
            self.previous = self.last_measured = observed
            return observed
        previous = self.previous
        if observed is not None:
            rows = slice(-7, None) if self.flexible else slice(None)
            jump = max(float(np.median(np.abs(observed.left[rows] - previous.left[rows]))),
                       float(np.median(np.abs(observed.right[rows] - previous.right[rows]))))
            if jump > 0.072:
                crossed = self._shared_boundary_crossed(previous, observed, rows)
                shift = self._stable_side_shift(previous, observed, rows) if self.width_guard and not crossed else None
                if shift is not None and self.misses < self.max_hold:
                    self.pending = None
                    self.pending_count = 0
                    return self._hold(shift, "inferred")
                if crossed:
                    self.pending_count = self.confirm
                elif self.pending is not None and (
                    np.median(np.abs(observed.left - self.pending.left)) < 0.05
                    and np.median(np.abs(observed.right - self.pending.right)) < 0.05
                ):
                    self.pending_count += 1
                else:
                    self.pending_count = 1
                self.pending = observed
                if self.pending_count < self.confirm:
                    return self._hold()
                updated = observed
                self.velocity = 0.0
            else:
                alpha = 1 - np.exp(-1 / (self.fps * (0.16 if jump < 0.03 else 0.065)))
                if self.flexible and self.last_measured is not None and self.misses == 0:
                    movement = float(np.median((observed.center - self.last_measured.center)[rows])) * self.fps
                    self.velocity = 0.50 * self.velocity + 0.50 * movement
                    speed = abs(self.velocity)
                    if movement * self.velocity > 0:
                        alpha = max(alpha, float(np.interp(speed, [0.035, 0.18], [alpha, 0.85])))
                updated = Estimate(previous.left * (1 - alpha) + observed.left * alpha,
                                   previous.right * (1 - alpha) + observed.right * alpha)
            self.pending = None
            self.pending_count = self.misses = 0
            self.previous = updated
            self.last_measured = observed
            return updated
        self.pending = None
        self.pending_count = 0
        if self.misses < self.max_hold and ((left is None) != (right is None)):
            measurement, old = (left, previous.left) if left is not None else (right, previous.right)
            shift = float(np.median(measurement - old))
            if abs(shift) < 0.045:
                return self._hold(0.25 * shift, "inferred")
        return self._hold()

    def _shared_boundary_crossed(self, previous, observed, rows):
        if self.crossing_x is None:
            return False
        for old, new in ((previous.left, observed.right), (previous.right, observed.left)):
            if np.median(np.abs(old[rows] - new[rows])) > 0.038:
                continue
            at_reference = float(np.interp(REFERENCE_Y, ANCHORS, new))
            old_offset = previous.offset(self.crossing_x)
            new_offset = observed.offset(self.crossing_x)
            if (abs(at_reference - self.crossing_x) < 0.055
                    and abs(old_offset) >= 36 and abs(new_offset) >= 36
                    and old_offset * new_offset < 0):
                return True
        return False

    def _stable_side_shift(self, previous, observed, rows):
        old_width = np.interp(REFERENCE_Y, ANCHORS, previous.right - previous.left)
        new_width = np.interp(REFERENCE_Y, ANCHORS, observed.right - observed.left)
        if new_width > old_width * 0.78:
            return None
        movements = [float(np.median((current - old)[rows]))
                     for old, current in ((previous.left, observed.left), (previous.right, observed.right))]
        stable, moving = sorted(movements, key=abs)
        if abs(stable) < 0.025 and abs(moving) > 0.090:
            return stable
        return None

    def _hold(self, shift: float = 0.0, status: str = "held") -> Estimate | None:
        self.misses += 1
        self.velocity = 0.0
        if self.misses > self.max_hold:
            self.previous = self.pending = None
            self.last_measured = None
            self.pending_count = 0
            return None
        self.previous = Estimate(self.previous.left + shift, self.previous.right + shift, status)
        return self.previous


class CurveTracker(Tracker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.thumbnail = None
        self.scene_cut = False

    def update_frame(self, frame, left, right):
        reduced = cv2.resize(frame, (48, 27), interpolation=cv2.INTER_AREA)
        thumbnail = cv2.cvtColor(reduced, cv2.COLOR_BGR2GRAY)
        self.scene_cut = self.thumbnail is not None and cv2.absdiff(thumbnail, self.thumbnail).mean() > 38
        self.thumbnail = thumbnail
        if self.scene_cut:
            self.previous = self.last_measured = self.pending = None
            self.misses = self.pending_count = 0
            self.velocity = 0.
        return self.update(left, right)

    def update(self, left, right):
        prior, last = self.previous, self.last_measured
        settled = self.misses == 0
        track = super().update(left, right)
        if not settled or prior is None or last is None or track is None or track.status != "measured":
            return track
        if track is self.last_measured or left is None or right is None:
            return track
        previous = np.stack((last.left, last.right))
        observed = np.stack((left, right))
        movement = observed - previous
        if np.max(abs(movement[:, -4:])) > .055:
            return track
        correction = np.zeros_like(observed)
        for index in range(len(ANCHORS) - 3):
            window = slice(max(0, index - 1), index + 2)
            if not np.all(previous[1, window] - previous[0, window] > .025):
                continue
            lateral = np.median(movement[:, window], axis=1)
            if np.prod(lateral) <= 0 or abs(np.ptp(lateral)) > .018:
                continue
            strength = float(np.interp(abs(lateral.mean()), [.007, .032], [0., .67]))
            correction[:, index] = strength * (observed[:, index] - [track.left[index], track.right[index]])
        if np.any(correction):
            updated = pair(track.left + correction[0], track.right + correction[1], flexible=self.flexible)
            if updated is not None:
                self.previous = updated
                return updated
        return track


class PrecisionTracker(CurveTracker):
    def __init__(self, *args, detector, **kwargs):
        super().__init__(*args, **kwargs)
        self.detector = detector

    def update(self, left, right):
        if not self.detector.precision_observation:
            return super().update(left, right)
        observed = pair(left, right, flexible=self.flexible)
        if observed is None:
            return super().update(left, right)
        prior = self.last_measured
        if prior is not None and self.misses == 0:
            delta_left = prior.left - observed.left
            delta_right = prior.right - observed.right
            if max(np.max(abs(delta_left)), np.max(abs(delta_right))) < .014:
                observed = pair(observed.left + np.clip(.12 * delta_left, -.00065, .00065),
                                observed.right + np.clip(.12 * delta_right, -.00065, .00065),
                                flexible=self.flexible) or observed
        self.previous = self.last_measured = observed
        self.pending = None
        self.pending_count = self.misses = 0
        self.velocity = 0.
        return observed


def make_tracker(detector, fps, vehicle_x, *, precision=True):
    settings = dict(flexible=getattr(detector, "flexible", False),
                    crossing_x=vehicle_x if getattr(detector, "crossing_aware", False) else None,
                    width_guard=getattr(detector, "width_guard", False))
    if precision and hasattr(detector, "precision_observation"):
        return PrecisionTracker(fps, detector=detector, **settings)
    cls = CurveTracker if getattr(detector, "noise_guard", False) else Tracker
    return cls(fps, **settings)
