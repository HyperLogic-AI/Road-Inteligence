import cv2
import numpy as np

from roadvision import ANCHORS, REFERENCE_Y, pair


def constrain_wide(curves, strength):
    fitted = []
    for side, weight in zip(curves, strength):
        usable = (side > .019) & (side < .981) & (weight > .10)
        if usable.sum() < 5 or ANCHORS[usable][-1] < .75:
            return None
        rows, values = ANCHORS[usable], side[usable]
        importance = np.sqrt(weight[usable])
        for _ in range(3):
            line = np.polynomial.Polynomial.fit(rows, values, 1, w=importance)
            importance = np.sqrt(weight[usable] / np.maximum(1, abs(line(rows) - values) / .025))
        fitted.append(line(ANCHORS))
    out = np.asarray(fitted)
    width = out[1] - out[0]
    reference = np.interp(REFERENCE_Y, ANCHORS, width)
    if not .59 <= reference <= 1.11 or width[0] > .58 or not np.all(width > .08):
        return None
    if abs(out.mean(axis=0)[-3] - .5) > .17:
        return None
    return out.mean(axis=0) + (out - out.mean(axis=0)) * min(1., .895 / reference, 1.04 / width[-1])


def light_probe(frame):
    view = cv2.resize(frame, (448, 256), interpolation=cv2.INTER_AREA)
    channels = cv2.cvtColor(view, cv2.COLOR_BGR2YCrCb)
    cut = int(.57 * len(channels))
    median_y = float(np.median(channels[cut:, :, 0]))
    median_cr = float(np.median(channels[cut:, :, 1]))
    median_cb = float(np.median(channels[cut:, :, 2]))
    return view, channels, median_y, median_cr - median_cb


def wide_boundary(frame, edge_model, native, confidence):
    certainty = float(np.quantile(confidence[:, -7:], .2))
    roughness = float(np.quantile(abs(np.diff(native, n=2)), .8))
    if certainty >= .47 and roughness <= .07:
        return None
    if light_probe(frame)[-1] >= 8:
        return None
    edges, strength = edge_model(frame)
    if (edges[1] - edges[0])[-3] <= .83:
        return None
    wide, weights = edge_model.decode(edge_model.profile(frame, shrink=True)[None])
    full_fit, wide_fit = constrain_wide(edges, strength), constrain_wide(wide, weights)
    if full_fit is None:
        return wide_fit
    if wide_fit is None:
        return full_fit
    return full_fit * .65 + wide_fit * .35


def photometric_profiles(net, view, channels):
    luminance = channels[:, :, 0]
    luma = cv2.fastNlMeansDenoising(luminance, None, 12, 7, 13)
    smooth = channels.copy()
    smooth[:, :, 0] = luma
    adjusted = cv2.createCLAHE(clipLimit=1.65, tileGridSize=(8, 6)).apply(luma)
    neutral = np.stack((luma, luma, luma), axis=-1)
    hls = cv2.cvtColor(view, cv2.COLOR_BGR2HLS)
    hls[:, :, 1] = cv2.addWeighted(adjusted, .6, luma, .4, 0.)
    hls[:, :, 2] = (hls[:, :, 2] * .55).astype(np.uint8)
    return (
        net.profile(cv2.cvtColor(smooth, cv2.COLOR_YCrCb2BGR)),
        net.profile(neutral),
        net.profile(cv2.cvtColor(hls, cv2.COLOR_HLS2BGR)),
    )
