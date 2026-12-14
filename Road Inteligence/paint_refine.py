import cv2
import numpy as np

from roadvision import ANCHORS, pair


OFFSETS = np.arange(-10, 11, dtype=np.float32)


def features(frame, curves, confidence):
    height = 360
    width = 640
    view = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    light = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    smoothed = cv2.GaussianBlur(light, (5, 5), .85)
    slopes = np.gradient(curves, ANCHORS, axis=1)
    step = np.arange(-5, 6, dtype=np.float32)
    center = curves[:, :, None] * (width - 1) + slopes[:, :, None] * (width - 1) / (height - 1) * step
    cols = (center[:, :, :, None] + OFFSETS).reshape(-1, len(OFFSETS)).astype(np.float32)
    rows = np.broadcast_to((ANCHORS[:, None] * (height - 1) + step[:, None].T)[None, :, :, None],
                           (2, len(ANCHORS), len(step), len(OFFSETS))).reshape(cols.shape).astype(np.float32)
    sample = cv2.remap(smoothed, cols, rows, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    trace = np.median(sample.reshape(2, len(ANCHORS), len(step), len(OFFSETS)), axis=2).astype(np.float32)
    profiles = [(trace[:, :, 4:-4] - np.maximum(trace[:, :, :-(8)], trace[:, :, 8:])) / 40]
    profiles.append((trace[:, :, 3:-3] - .5 * (trace[:, :, :-6] + trace[:, :, 6:])) / 40)
    cols_feature = np.linspace(-1, 1, len(ANCHORS))[None, :, None]
    result = np.concatenate([
        *profiles,
        confidence[:, :, None],
        np.broadcast_to(cols_feature, (2, len(ANCHORS), 1)),
        (curves - .5)[:, :, None],
        np.tile((curves[1] - curves[0])[None, :, None], (2, 1, 1)),
        np.abs(slopes)[:, :, None],
        np.median(trace, axis=-1, keepdims=True) / 255.,
        np.std(trace, axis=-1, keepdims=True) / 30.,
    ], axis=-1)
    return result


def predict(refiner, frame, curves, confidence):
    matrix = features(frame, curves, confidence)
    coefficients = np.asarray(refiner)
    delta = np.clip(matrix @ coefficients[:-1] + coefficients[-1], -.006, .006)
    delta *= np.clip((confidence - .12) / .42, 0, 1)
    adjusted = curves + delta
    return adjusted if pair(*adjusted, flexible=True) is not None else curves
