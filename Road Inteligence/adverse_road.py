from __future__ import annotations

import cv2
import numpy as np


def snow_corridor(frame):
    """Find the central slush corridor bordered by bright, low-chroma snow."""
    width, height = 400, 225
    work = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    work = cv2.medianBlur(work, 5)
    blue, green, red = cv2.split(work.astype(np.float32))
    gray = .114 * blue + .587 * green + .299 * red
    slush = (red - blue > 12) & (green - blue > 3) & (gray > 72)
    slush[:int(.61 * height)] = False
    slush[int(.975 * height):] = False
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 7))
    mask = cv2.morphologyEx(slush.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    _, components, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    seeds = components[int(.93 * height):int(.97 * height), int(.39 * width):int(.61 * width)]
    memberships = np.bincount(seeds.ravel(), minlength=len(stats))
    memberships[0] = 0
    component = int(np.argmax(memberships))
    if memberships[component] < seeds.size * .42 or not component:
        return None
    samples = [[], []]
    for ordinate in range(int(.64 * height), int(.96 * height), 2):
        columns = np.flatnonzero(components[ordinate] == component)
        if columns.size < 15 or columns[-1] - columns[0] < width * .055:
            continue
        if columns.size < .75 * (columns[-1] - columns[0]):
            continue
        for side, x in enumerate((columns[0], columns[-1])):
            sign = -1 if side == 0 else 1
            outer = x + sign * np.arange(4, 13)
            if np.any(outer < 0) or np.any(outer >= width):
                continue
            snow = (gray[ordinate, outer] > 193) & (red[ordinate, outer] - blue[ordinate, outer] < 27)
            if snow.mean() >= .56:
                samples[side].append((ordinate, x))
    polylines = []
    for side in samples:
        if len(side) < 10:
            return None
        ordinates, columns = np.asarray(side).T
        if np.ptp(ordinates) < height * .09:
            return None
        curve = np.polynomial.Polynomial.fit(ordinates, columns, deg=2)
        error = abs(curve(ordinates) - columns)
        valid = error < max(6, np.median(error) * 2.8)
        if valid.sum() < 9:
            return None
        ordinates, columns = ordinates[valid], columns[valid]
        if np.ptp(ordinates) < height * .085:
            return None
        curve = np.polynomial.Polynomial.fit(ordinates, columns, deg=2)
        rows = np.linspace(ordinates[0], ordinates[-1], 17)
        vertices = np.column_stack((curve(rows) / (width - 1), rows / (height - 1)))
        if not np.all((vertices[:, 0] > -.05) & (vertices[:, 0] < 1.05)):
            return None
        polylines.append(vertices.clip(0, 1))
    begin = max(edge[0, 1] for edge in polylines)
    end = min(edge[-1, 1] for edge in polylines)
    if end - begin < .065:
        return None
    test_rows = np.linspace(begin, end, 5)
    left, right = [np.interp(test_rows, polyline[:, 1], polyline[:, 0]) for polyline in polylines]
    if np.any(right - left < .09) or (right[-1] - left[-1]) < 1.2 * (right[0] - left[0]):
        return None
    return [edge.round(5).tolist() for edge in polylines]


def ridge_scores(frame):
    width, height = 480, 270
    scaled = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.5)
    score = np.zeros_like(gray)
    for radius in (2, 4, 7):
        nearby = gray[:, radius:-radius]
        contrast = nearby - np.maximum(gray[:, :-2 * radius], gray[:, 2 * radius:])
        score[:, radius:-radius] = np.maximum(score[:, radius:-radius], contrast)
    blue, _, red = cv2.split(scaled.astype(np.float32))
    score[abs(red - blue) > 65] *= .4
    return score


def trace_marking(score, vertices, *, far_limit=.70, near_limit=None):
    """Track a thin bright ridge near the measured curve, allowing paint gaps."""
    height, width = score.shape
    vertices = np.asarray(vertices)
    first_section = float(vertices[0, 1])
    start = max(0, round(max(far_limit, first_section - .075) * (height - 1)))
    end_section = vertices[-1, 1] if near_limit is None else max(vertices[-1, 1], near_limit)
    end = min(height - 1, round(end_section * (height - 1)))
    if end - start < 13:
        return None
    rows = np.arange(start, end + 1, 2)
    mapped = vertices[:, 1] * (height - 1)
    base = np.interp(rows, mapped, vertices[:, 0]) * (width - 1)
    if len(vertices) >= 3:
        slope = (vertices[2, 0] - vertices[0, 0]) * (width - 1) / max(mapped[2] - mapped[0], 1)
        base += np.minimum(rows - mapped[0], 0) * np.clip(slope, -2.3, 2.3)
        slope = (vertices[-1, 0] - vertices[-3, 0]) * (width - 1) / max(mapped[-1] - mapped[-3], 1)
        base += np.maximum(rows - mapped[-1], 0) * np.clip(slope, -2.3, 2.3)
    offsets = np.arange(-38, 39)
    columns = np.rint(base[:, None] + offsets).astype(int)
    offers = score[rows[:, None], columns.clip(0, width - 1)]
    likelihood = np.minimum(offers, 34) / 13 - .027 * abs(offsets)
    likelihood[(columns < 2) | (columns >= width - 2)] = -30
    transitions = -.105 * abs(offsets[:, None] - offsets[None, :])
    transitions[abs(offsets[:, None] - offsets[None, :]) > 8] = -100
    assignment = []
    cumulative = likelihood[0]
    for evidence in likelihood[1:]:
        paths = cumulative[:, None] + transitions
        parent = paths.argmax(axis=0)
        assignment.append(parent)
        cumulative = paths[parent, np.arange(len(offsets))] + evidence
    winner = int(cumulative.argmax())
    sequence = [winner]
    for parent in assignment[::-1]:
        winner = int(parent[winner])
        sequence.append(winner)
    sequence.reverse()
    route = columns[np.arange(len(rows)), sequence]
    direct = offers[np.arange(len(rows)), sequence] >= 8
    if direct.sum() < 6 or direct.mean() < .23:
        return None
    first, last = np.flatnonzero(direct)[[0, -1]]
    if last - first < 7:
        return None
    correction = route - base
    support = np.flatnonzero(direct)
    correction = np.interp(np.arange(len(rows)), support, correction[support])
    padding = np.pad(correction, 2, mode="edge")
    smooth = np.convolve(padding, [.10, .23, .34, .23, .10], mode="valid")
    edge = np.column_stack(((base + smooth) / (width - 1), rows / (height - 1)))
    return edge[first:last + 1].clip(0, 1).round(5).tolist()


def fog_ridge_scores(frame, score, side):
    height, width = score.shape
    scaled = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32)
    gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)
    chroma = scaled.max(axis=2) - scaled.min(axis=2)
    mean = cv2.boxFilter(gray, -1, (7, 3))
    spread = np.sqrt(np.maximum(cv2.boxFilter(gray ** 2, -1, (7, 3)) - mean ** 2, 0))
    interior = 1 if side == 0 else -1
    columns = np.arange(width)
    inside = (columns + interior * 9).clip(0, width - 1)
    outside = (columns - interior * 9).clip(0, width - 1)
    result = score.copy()
    result *= np.clip(1.30 - spread[:, inside] / 17, .15, 1)
    result *= np.clip(1.45 - chroma[:, inside] / 65, .25, 1)
    if side == 1:
        result *= np.clip(.67 + (mean[:, outside] - mean[:, inside]) / 22, .35, 1.2)
    near_weight = np.clip((np.arange(height) - height * .84) / (height * .045), 0, 1)[:, None]
    return result * (1 - near_weight) + score * near_weight


def fog_geometry(edges):
    prepared = [np.asarray(edge) for edge in edges]
    begin = max(poly[0, 1] for poly in prepared)
    end = min(poly[-1, 1] for poly in prepared)
    height = 269
    rows = np.arange(round(begin * height), round(end * height) + 1, 2)
    if len(rows) < 6:
        return None
    lanes = [np.interp(rows / height, poly[:, 1], poly[:, 0]) * 479 for poly in prepared]
    widths = lanes[1] - lanes[0]
    accepted = 0
    for index in range(len(rows) - 1, -1, -1):
        if widths[index] < 7:
            break
        if index + 3 < len(rows):
            if widths[index] > widths[index + 3] + 2.0:
                break
        if index + 4 < len(rows):
            if any(abs(poly[index] - 2 * poly[index + 2] + poly[index + 4]) > 10
                   for poly in lanes):
                break
        accepted += 1
    if accepted < 6:
        return None
    first_supported = rows[len(rows) - accepted] / height
    return [
        poly[poly[:, 1] >= first_supported - 1 / height].round(5).tolist()
        for poly in prepared
    ]


def join_fog_trace(far, near):
    if not far or not near:
        return far or near
    far, near = np.asarray(far), np.asarray(near)
    first = max(far[0, 1], near[0, 1], .83)
    end = min(far[-1, 1], near[-1, 1], first + .035)
    if end - first < .015:
        return near.tolist()
    rows = np.sort(np.unique(np.r_[far[far[:, 1] < end, 1], near[near[:, 1] >= end, 1],
                                    far[far[:, 1] > near[-1, 1], 1]]))
    far_columns = np.interp(rows, far[:, 1], far[:, 0])
    near_columns = np.interp(rows, near[:, 1], near[:, 0])
    weight = np.clip((rows - first) / (end - first), 0, 1)
    weight[rows > near[-1, 1]] = 0
    columns = (1 - weight) * far_columns + weight * near_columns
    return np.column_stack((columns, rows)).tolist()


def follow_fog_marking(frame, vertices, side):
    height, width = 270, 480
    image = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (3, 3), .57)
    score = ridge_scores(frame)
    for radius in (1, 2, 4):
        score[radius:-radius] = np.maximum(score[radius:-radius], .83 * (gray[radius:-radius]
                                              - np.maximum(gray[:-2 * radius], gray[2 * radius:])))
    scores = fog_ridge_scores(frame, score, side)
    edge = np.asarray(vertices)
    stop = min(260, round(edge[-1, 1] * (height - 1)))
    join = max(226, min(245, stop - 14))
    target = np.interp(np.arange(height) / (height - 1), edge[:, 1], edge[:, 0]) * (width - 1)
    initial = int(round(target[join]))
    velocity = int(round(target[join] - target[join + 2]))
    tracks = [(0.0, initial, np.clip(velocity, -12, 12), (), 0)]
    possible = []
    for row in range(join - 2, max(184, round(edge[0, 1] * 269) - 8), -2):
        proposals = {}
        for total, column, previous, history, missed in tracks:
            for step in range(max(-16, previous - 3), min(16, previous + 3) + 1):
                position = column + step
                inner = position + (7 if side == 0 else -7)
                if not 3 < position < width - 4 or not 0 <= inner < width:
                    continue
                difference = abs(position - target[row])
                allowance = 13 + min(32, (join - row) * .85)
                if difference > allowance:
                    continue
                ridge = scores[row, position]
                paint = score[row, position]
                if side == 1 and paint < gray[row, inner] * .032:
                    ridge *= .55
                visible = ridge >= 4.6 and paint >= 5.5
                missing = 0 if visible else missed + 1
                if missing > (5 if side == 0 else 3):
                    continue
                value = (total + min(ridge, 20) * .107 - .32 - .16 * abs(step - previous)
                         - .010 * difference - .07 * missing)
                key = position, step
                item = value, position, step, history + ((row, position, visible),), missing
                if key not in proposals or value > proposals[key][0]:
                    proposals[key] = item
        if not proposals:
            break
        tracks = sorted(proposals.values(), key=lambda item: item[0], reverse=True)[:24]
        possible.extend(item for item in tracks if item[-1] == 0)
    if not possible:
        return vertices
    _, _, _, path, _ = max(possible, key=lambda item: item[0] + .055 * len(item[-2]))
    visible = np.asarray([point[2] for point in path])
    if len(path) < 10 or visible.sum() < 6:
        return vertices
    points = np.asarray(path[::-1])[:, :2]
    rows, columns = points.T
    taper = np.clip((join - rows) / 10, 0, 1)
    columns = target[rows.astype(int)] + taper * (columns - target[rows.astype(int)])
    filtered = np.convolve(np.pad(columns, 2, mode="edge"), [.08, .22, .40, .22, .08], mode="valid")
    trace = np.column_stack((filtered / (width - 1), rows / (height - 1)))
    return np.vstack((trace, edge[edge[:, 1] >= join / (height - 1)])).round(5).tolist()


def fog_refine(frame, record):
    edges = [record[side] for side in ("left", "right")]
    if any(edge is None or len(edge) < 3 for edge in edges):
        return record
    score = ridge_scores(frame)
    near = [trace_marking(score, edge, far_limit=.72) for edge in edges]
    far = [trace_marking(fog_ridge_scores(frame, score, side), edge, far_limit=.70, near_limit=.977)
           for side, edge in enumerate(edges)]
    traced = [join_fog_trace(far_edge, near_edge) for far_edge, near_edge in zip(far, near)]
    confirmed = all(edge is not None for edge in traced)
    if any(edge is None for edge in traced):
        traced = edges
    first = max(edge[0][1] for edge in traced)
    last = min(edge[-1][1] for edge in traced)
    rows = np.linspace(first, last, 8)
    left, right = [np.interp(rows, np.asarray(edge)[:, 1], np.asarray(edge)[:, 0]) for edge in traced]
    if right[-1] - left[-1] > .52:
        inside = np.column_stack(((left + right) * .5, rows))
        divider = trace_marking(score, inside, far_limit=.72)
        if divider:
            inner = np.asarray(divider)
            near = np.interp(min(last, inner[-1, 1]), inner[:, 1], inner[:, 0])
            if left[-1] + .16 < near < right[-1] - .16 and abs(near - .5) > .018:
                traced[int(near >= .5)] = divider
                record = {**record, "offset": None, "state": "inferred"}
    proposed = [follow_fog_marking(frame, trace, side) for side, trace in enumerate(traced)] if confirmed else None
    original = fog_geometry(traced)
    refined = fog_geometry(proposed) if proposed is not None else None
    traced = refined if refined is not None else original
    if traced is None or any(len(edge) < 5 for edge in traced):
        return {**record, "left": None, "right": None, "offset": None, "state": "unavailable"}
    first = max(edge[0][1] for edge in traced)
    last = min(edge[-1][1] for edge in traced)
    offset = None
    reference = (126 + .90 * (539 - 126)) / 539
    if record["state"] == "measured" and first <= reference <= last:
        boundary = [np.interp(reference, np.asarray(edge)[:, 1], np.asarray(edge)[:, 0]) for edge in traced]
        if boundary[1] - boundary[0] > .11:
            offset = round(float(100 * (.5 - np.mean(boundary)) / np.ptp(boundary)), 3)
    return {**record, "left": traced[0], "right": traced[1], "offset": offset, "refined": confirmed}


def fog_gap_seed(frames, index, valid, maximum=14):
    """Make a search window between measured frames; never render the seed."""
    position = int(np.searchsorted(valid, index))
    if position == 0 or position == len(valid):
        return None
    before, after = valid[position - 1], valid[position]
    if max(index - before, after - index) > maximum:
        return None
    weight = (index - before) / (after - before)
    result = {"state": "inferred", "offset": None, "risk": None}
    for side in ("left", "right"):
        earlier, later = (np.asarray(frames[number][side]) for number in (before, after))
        first = max(earlier[0, 1], later[0, 1])
        last = min(earlier[-1, 1], later[-1, 1])
        if last - first < .055:
            return None
        rows = np.linspace(first, last, 12)
        old = np.interp(rows, earlier[:, 1], earlier[:, 0])
        new = np.interp(rows, later[:, 1], later[:, 0])
        if np.max(abs(new - old)) > .16:
            return None
        result[side] = np.column_stack(((1 - weight) * old + weight * new, rows)).tolist()
    return result


def paint_corridor(frame, left, right, *, color=(255, 204, 106)):
    if not left or not right:
        return frame
    result = frame.copy()
    height, width = frame.shape[:2]
    for edge in (left, right):
        points = np.rint(np.asarray(edge) * (width - 1, height - 1)).astype(np.int32)
        cv2.polylines(result, [points], False, (24, 30, 36), 6, cv2.LINE_AA)
        cv2.polylines(result, [points], False, color, 3, cv2.LINE_AA)
    return result
