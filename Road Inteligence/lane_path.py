import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from roadvision import ANCHORS


def decode_path(profiles, *, strength=.75):
    result = []
    for side in profiles:
        candidates, penalties = [], []
        width = side.shape[-1]
        x_axis = np.arange(width)
        for row in side:
            blurred = gaussian_filter1d(row, 1.3)
            peaks = np.unique(np.append(find_peaks(blurred)[0], blurred.argmax()))
            chosen = peaks[np.argsort(-blurred[peaks])[:6]]
            if len(chosen) < 6:
                chosen = np.pad(chosen, (0, 6 - len(chosen)), mode="edge")
            vote = row * (abs(x_axis - chosen[:, None]) <= 2)
            mass = vote.sum(-1)
            candidates.append((vote @ x_axis) / np.maximum(1e-9, mass))
            penalties.append(-np.log(mass.clip(1e-8)))
        positions, penalties = np.asarray(candidates), np.asarray(penalties)
        movement = positions[1:, None, :] - positions[:-1, :, None]
        total = penalties[0, :, None] + penalties[1, None, :] + (movement[0] / 13.) ** 2
        history = []
        for index in range(2, len(ANCHORS)):
            acceleration = movement[index - 1][None, :, :] - movement[index - 2][:, :, None]
            cost = total[..., None] + strength * np.log1p((acceleration / 2.6) ** 2)
            history.append(cost.argmin(axis=0))
            total = cost.min(axis=0) + penalties[index, None, :] + .11 * (movement[index - 1] / 12.) ** 2
        best = list(np.unravel_index(total.argmin(), total.shape))
        for back in reversed(history):
            best.insert(0, back[best[0], best[1]])
        result.append(positions[np.arange(len(best)), best] / (width - 1))
    return np.asarray(result)
