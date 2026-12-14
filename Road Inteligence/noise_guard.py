from __future__ import annotations

import cv2
import numpy as np


def road_noise(luminance):
    road = luminance[int(luminance.shape[0] * .58):, :]
    blurred = cv2.GaussianBlur(road, (5, 5), 1.1)
    vertical = abs(cv2.Sobel(blurred, cv2.CV_32F, 0, 1))
    horizontal = abs(cv2.Sobel(blurred, cv2.CV_32F, 1, 0))
    quiet = (vertical + horizontal) < 46
    residual = cv2.absdiff(road, blurred)
    return float(np.percentile(residual[quiet], 70)) if quiet.sum() >= 64 else 0.


def clean_frame(frame, *, force=None):
    height, width = frame.shape[:2]
    scale = min(1., 960 / width)
    view = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
    channels = cv2.cvtColor(view, cv2.COLOR_BGR2YCrCb)
    light = channels[:, :, 0]
    probe = cv2.resize(light, (480, 270), interpolation=cv2.INTER_AREA)
    noise = road_noise(probe)
    if force in (None, "strong") and noise < 4:
        return frame
    sigma = float(np.clip(1.9 * noise, 8, 27))
    if force != "contrast":
        channels[:, :, 0] = cv2.bilateralFilter(light, 7, sigma, 2.)
        if force in (None, "strong") and noise >= 12:
            channels[:, :, 0] = cv2.bilateralFilter(channels[:, :, 0], 7, min(38., noise * 2.2), 1.7)
        for channel in (1, 2):
            channels[:, :, channel] = cv2.GaussianBlur(channels[:, :, channel], (3, 3), .8)
    if force in ("contrast", "both"):
        adjusted = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8)).apply(channels[:, :, 0])
        channels[:, :, 0] = cv2.addWeighted(channels[:, :, 0], .65, adjusted, .35, 0)
    return cv2.cvtColor(channels, cv2.COLOR_YCrCb2BGR)
