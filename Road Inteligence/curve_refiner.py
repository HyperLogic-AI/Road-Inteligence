from pathlib import Path

import numpy as np

from evidence_rank import load_model, predict
from roadvision import ANCHORS, pair
from trained_detector import peak_location, peaks


MODEL = Path(__file__).resolve().parent / "models" / "curve-refiner.json"
STRAIGHT = np.linspace(0, 1, len(ANCHORS))


def features(boundary, other, heatmap, side):
    height, width = heatmap.shape
    rows = np.rint(ANCHORS * (height - 1)).astype(int)
    near = boundary * (width - 1)
    displacements = np.zeros(len(rows))
    support = np.zeros(len(rows))
    at_curve = np.zeros(len(rows))
    radius = np.linspace(.077, .035, len(rows)) * (width - 1)
    for index, (row, column, reach) in enumerate(zip(rows, near, radius)):
        profile = heatmap[row]
        at_curve[index] = np.interp(column, np.arange(width), profile, left=0, right=0)
        choices = peaks(profile, .24)
        choices = choices[np.abs(choices - column) <= reach]
        if choices.size:
            scores = profile[choices] - .38 * abs(choices - column) / reach
            selected = choices[np.argmax(scores)]
            displacements[index] = (peak_location(profile, selected) - column) / (width - 1)
            support[index] = profile[selected]
    neighbors = np.pad(displacements, 2, mode="edge")
    support_neighbors = np.pad(support, 2, mode="edge")
    bend = boundary - (boundary[0] + STRAIGHT * (boundary[-1] - boundary[0]))
    other_bend = other - (other[0] + STRAIGHT * (other[-1] - other[0]))
    signed = 1 if side == 0 else -1
    return np.column_stack((
        ANCHORS, signed * (boundary - .5), signed * (other - boundary),
        signed * bend, signed * other_bend, signed * np.gradient(boundary),
        signed * np.gradient(other), signed * displacements, at_curve, support,
        *(signed * neighbors[index:index + len(rows)] for index in (0, 1, 3, 4)),
        *(support_neighbors[index:index + len(rows)] for index in (0, 1, 3, 4)),
    )).astype(np.float32)


def refine(selected, heatmap, model, strength=1.0):
    left, right = selected
    if left is None or right is None or heatmap is None:
        return selected
    feature_rows = [features(boundary, other, heatmap, side)
                    for side, (boundary, other) in enumerate(((left, right), (right, left)))]
    residuals = predict(np.vstack(feature_rows), model).reshape(2, -1)
    corrections = []
    for residual, rows, sign in zip(residuals, feature_rows, (1, -1)):
        evidence = np.clip((rows[:, 9] - .22) * 3.2, 0, 1)
        correction = strength * evidence * np.clip(residual * sign, -.07, .07)
        padded = np.pad(correction, 2, mode="edge")
        corrections.append(np.convolve(padded, [.08, .17, .50, .17, .08], mode="valid"))
    adjusted = left + corrections[0], right + corrections[1]
    return adjusted if pair(*adjusted, flexible=True) is not None else selected
