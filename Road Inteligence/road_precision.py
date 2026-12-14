import numpy as np

from black_detector import BLACK_MODEL, BlackDetector
from ego_lane import EgoPredictor
from road_visibility import light_probe, wide_boundary
from roadvision import ANCHORS, REFERENCE_Y, pair


EGO_PRECISION_MODEL = BLACK_MODEL.with_name("ego-precision.pth")
WIDE_BOUNDARY_MODEL = BLACK_MODEL.with_name("ego-wide-boundary.pth")
NIGHT_BOUNDARY_MODEL = BLACK_MODEL.with_name("ego-night-boundary.pth")
DAY_BOUNDARY_MODEL = BLACK_MODEL.with_name("ego-day-boundary.pth")


def accepted(curves, confidence, vehicle_x):
    if pair(*curves, flexible=True) is None:
        return False
    left, right = (np.interp(REFERENCE_Y, ANCHORS, boundary) for boundary in curves)
    return left < vehicle_x < right and np.quantile(confidence[:, -7:], .2) >= .08


class NightAgreement:
    def __init__(self, baseline, night):
        self.baseline = baseline
        self.night = night

    def __call__(self, frame):
        profile = self.baseline.profile(frame)
        curves, confidence = self.baseline.decode(profile[None])
        if np.quantile(confidence[:, -7:], .2) >= .70 or light_probe(frame)[-1] <= 14:
            return curves, confidence
        return self.baseline.decode((.35 * profile + .65 * self.night.profile(frame))[None])


class SceneAgreement:
    def __init__(self, primary, day, night, *, weight=.58):
        self.primary = primary
        self.day = day
        self.night = night
        self.weight = weight

    def __call__(self, frame):
        main = self.primary.profile(frame)
        curves, confidence = self.primary.decode(main[None])
        if light_probe(frame)[-1] > 14:
            if np.quantile(confidence[:, -7:], .2) >= .70:
                return curves, confidence
            return self.primary.decode((.35 * main + .65 * self.night.profile(frame))[None])
        alternative = self.day.profile(frame)
        fitted, strength = self.primary.decode(alternative[None])
        eligible = np.quantile(strength[:, -7:], .2, axis=1) > np.quantile(confidence[:, -7:], .2, axis=1) + .15
        steady = np.median(abs(np.diff(fitted, n=2)), axis=1) <= np.median(abs(np.diff(curves, n=2)), axis=1)
        influence = np.where(eligible & steady, .78, self.weight)[:, None, None]
        return self.primary.decode((main * (1 - influence) + alternative * influence)[None])


class PrecisionRoadDetector(BlackDetector):
    def __init__(self, *args, ego_weights=EGO_PRECISION_MODEL, edge_weights=WIDE_BOUNDARY_MODEL,
                 night_weights=NIGHT_BOUNDARY_MODEL, day_weights=DAY_BOUNDARY_MODEL, **kwargs):
        super().__init__(*args, **kwargs)
        self.primary = EgoPredictor(ego_weights, self.base.device)
        self.precision_observation = False
        self.ego = self.primary
        if night_weights is not None and night_weights.is_file():
            night = EgoPredictor(night_weights, self.base.device)
            if day_weights is not None and day_weights.is_file():
                self.ego = SceneAgreement(self.primary, EgoPredictor(day_weights, self.base.device), night)
            else:
                self.ego = NightAgreement(self.primary, night)
        self.wide = (EgoPredictor(edge_weights, self.base.device)
                     if edge_weights is not None and edge_weights.is_file() else None)
        self.cropped_name = self.name
        variant = "-scene" if isinstance(self.ego, SceneAgreement) else "-wide" if self.wide else ""
        self.name = f"meridian-ego-precision{variant}/{self.base.device.type}"

    def __call__(self, frame):
        self.precision_observation = False
        if abs(self.vehicle_x - .5) <= .018:
            curves, confidence = self.ego(frame)
            if self.wide is not None:
                wide = wide_boundary(frame, self.wide, curves, confidence)
                if wide is not None and pair(*wide, flexible=True) is not None:
                    self.precision_observation = True
                    self.lane_evidence = (None, None), tuple(wide)
                    return tuple(wide)
            if accepted(curves, confidence, self.vehicle_x):
                self.precision_observation = True
                self.lane_evidence = (None, None), tuple(curves)
                return tuple(curves)
        return super().__call__(frame)

    def detect_cropped(self, frame):
        return super().__call__(frame)
