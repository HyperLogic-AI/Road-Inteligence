from dataclasses import replace

import cv2
import numpy as np

from roadvision import ANCHORS, REFERENCE_Y, pair


WIDTH = 640
HEIGHT = 360
OFFSETS = np.arange(-27, 28)


def bright_plateau(gray):
    peaks = np.zeros_like(gray)
    columns = np.arange(gray.shape[1])
    narrow = np.zeros_like(gray)
    for half in (3, 6, 10, 14, 20, 26):
        image = cv2.boxFilter(gray, -1, (max(3, half // 2 * 2 + 1), 1))
        left = image[:, (columns - half).clip(0, WIDTH - 1)]
        right = image[:, (columns + half).clip(0, WIDTH - 1)]
        if half <= 6:
            narrow = np.maximum(narrow, image - np.maximum(left, right))
        else:
            peaks = np.maximum(peaks, image - np.maximum(left, right))
    return np.where(peaks >= 1.32 * narrow + 2, peaks, 0)


def correct_near_paint(frame, estimate, vehicle_x=.5):
    if estimate is None or estimate.status == "held":
        return estimate
    resized = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if np.median(gray[301:332, 250:385]) > 104:
        return estimate
    gray = cv2.GaussianBlur(gray, (3, 3), .65)
    ridge = bright_plateau(gray)
    ordinates = np.arange(301, 340, 2)
    curves = np.asarray((estimate.left, estimate.right))
    corrected = curves.copy()
    for index, edge in enumerate(curves):
        columns = np.interp(ordinates / (HEIGHT - 1), ANCHORS, edge) * (WIDTH - 1)
        search = (np.rint(columns)[:, None] + OFFSETS).astype(int).clip(0, WIDTH - 1)
        evidence = ridge[ordinates[:, None], search]
        strength = evidence - .14 * abs(OFFSETS)
        chosen = np.argmax(strength, axis=1)
        offsets = search[np.arange(len(ordinates)), chosen] - columns
        confidence = evidence[np.arange(len(ordinates)), chosen]
        for anchor in np.flatnonzero(ANCHORS >= .835):
            target = ANCHORS[anchor] * (HEIGHT - 1)
            nearby = abs(ordinates - target) <= 10
            reliable = nearby & (confidence >= 6.0) & (abs(offsets) <= 25)
            if reliable.sum() < 3:
                continue
            shift = float(np.median(offsets[reliable]))
            dispersion = np.median(abs(offsets[reliable] - shift))
            if dispersion > 4.0 or abs(shift) < 2.0:
                continue
            strength = np.median(confidence[reliable])
            gain = .96 if reliable.sum() >= 4 and strength >= 14 else .72
            corrected[index, anchor] += shift * gain / (WIDTH - 1)
    delta = corrected - curves
    if not delta.any():
        return estimate
    footprint = np.pad(delta, ((0, 0), (1, 1)), mode="edge")
    delta = .86 * delta + .07 * footprint[:, :-2] + .07 * footprint[:, 2:]
    result = pair(*(curves + delta), flexible=True)
    if result is None or not (np.interp(REFERENCE_Y, ANCHORS, result.left) < vehicle_x
                              < np.interp(REFERENCE_Y, ANCHORS, result.right)):
        return estimate
    return replace(estimate, left=result.left, right=result.right)
