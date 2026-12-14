from collections import deque
from itertools import combinations
from pathlib import Path
from time import monotonic
from typing import NamedTuple

import cv2
import numpy as np


class Marking(NamedTuple):
    name: str
    anchors: tuple
    spans: tuple
    minimum: int = 5
    flank: int = 6
    brightness: int | None = None
    contrast: float | None = None


class Calibration(NamedTuple):
    size: tuple
    landmarks: tuple
    lines: tuple
    brightness: int = 125
    contrast: int = 12
    across: bool = False


CALIBRATIONS = {
    "roslyn": Calibration((640, 480), ((319, 409, 389, 464), (362, 319, 414, 373), (485, 142, 539, 193)), (
        Marking("median", ((204, 288), (225, 296), (246, 305), (260, 306), (282, 298), (320, 272), (360, 242), (410, 187), (460, 135), (478, 114)),
                ((271, 478),), 9, 10),
        Marking("divider-left", ((224, 310), (248, 317), (269, 321), (290, 314), (333, 295), (374, 272), (426, 239), (453, 217), (479, 200)),
                ((314, 472),), 5, 5),
        Marking("divider-right", ((233, 325), (253, 339), (273, 347), (285, 347), (331, 333), (374, 319), (420, 302), (453, 285), (479, 269)),
                ((307, 472),), 5, 5),
        Marking("shoulder", ((232, 340), (247, 359), (260, 371), (275, 377), (305, 377), (343, 371), (385, 356), (423, 343), (479, 323)),
                ((278, 478),), 8, 6),
    ), 113, 9),
    "cuomo": Calibration((512, 288), ((116, 84, 155, 143), (169, 179, 228, 233), (354, 213, 407, 273)), (
        Marking("median", ((90, 306), (97, 323), (106, 334), (116, 336), (131, 329), (146, 319),
                           (162, 312), (178, 295), (194, 274), (218, 243), (242, 209), (266, 175), (287, 144)),
                ((162, 286),), 9),
        Marking("divider-left", ((94, 327), (103, 343), (115, 351), (137, 350), (159, 335), (178, 320),
                                (196, 301), (218, 276), (228, 266), (253, 235), (264, 222), (287, 195)),
                ((167, 186), (192, 203), (215, 230), (250, 269)), 4),
        Marking("divider-middle", ((97, 353), (110, 369), (132, 375), (152, 365), (175, 348), (195, 332),
                                  (217, 312), (228, 303), (251, 279), (265, 267), (287, 247)),
                ((170, 183), (190, 202), (215, 229), (250, 269)), 4),
        Marking("divider-right", ((111, 385), (126, 383), (151, 383), (174, 375), (194, 363), (215, 350),
                                 (231, 340), (253, 325), (269, 313), (287, 299)),
                ((169, 184), (189, 201), (213, 229), (251, 272)), 4),
        Marking("shoulder", ((211, 388), (222, 385), (239, 377), (263, 366), (287, 354)), ((216, 287),), 8),
    ), 72, 7),
    "ny111": Calibration((768, 432), ((491, 150, 545, 208), (582, 235, 641, 304), (398, 103, 469, 172)), (
        Marking("divider-west", ((231, 57), (263, 70), (305, 100), (332, 120), (363, 142), (396, 165), (426, 183)),
                ((252, 425),), 6, 4),
        Marking("turn-pocket", ((255, 54), (290, 69), (328, 93), (357, 111), (394, 132), (438, 154), (488, 182)),
                ((291, 486),), 7, 4),
        Marking("divider-east", ((292, 57), (330, 76), (382, 103), (442, 128), (494, 155), (541, 177)),
                ((332, 536),), 7, 4),
        Marking("turn-guide", ((485, 324), (532, 317), (580, 310), (625, 298), (663, 280), (696, 259), (712, 231)),
                ((496, 708),), 7, 4),
    ), 55, 6, True),
}

NIGHT_LANDMARKS = {
    "roslyn": ((462, 190, 526, 243), (477, 130, 550, 174), (532, 229, 605, 298)),
    "ny111": ((533, 30, 598, 94), (647, 81, 731, 150), (187, 171, 264, 243)),
}

ROSLYN_ZOOM = Calibration((640, 480), ((286, 356, 379, 440), (455, 355, 553, 439), (555, 238, 622, 311)), (
    Marking("zoom-median", ((54, 325), (74, 350), (95, 362), (117, 360), (155, 342), (198, 321), (237, 301), (273, 285)),
            ((64, 143), (158, 273)), 8, 6),
    Marking("zoom-divider-left", ((58, 361), (80, 388), (103, 402), (128, 399), (155, 389), (202, 373), (239, 358), (273, 347)),
            ((77, 269),), 7, 5),
    Marking("zoom-lane-middle", ((61, 414), (80, 442), (110, 464), (133, 461), (168, 449), (205, 439), (245, 429), (273, 421)),
            ((78, 129), (164, 269)), 7, 6),
    Marking("zoom-divider-right", ((76, 467), (109, 495), (135, 497), (172, 495), (222, 495), (274, 494)),
            ((93, 128), (169, 270)), 5, 4),
    Marking("zoom-shoulder", ((63, 517), (81, 548), (105, 560), (130, 566), (172, 567), (223, 567), (252, 570)),
            ((77, 126), (169, 250)), 8, 6),
), 76, 7)

ROSLYN_OVERPASS = Calibration((640, 480), ((21, 74, 99, 169), (133, 244, 223, 309), (529, 133, 600, 229),
                                             (191, 348, 336, 415)), (
    Marking("outer-median", ((34, 369), (51, 399), (72, 400), (111, 383), (164, 355), (211, 328), (243, 303)), ((54, 243),), 6, 5),
    Marking("inbound-divider", ((43, 326), (63, 355), (86, 351), (131, 326), (180, 295), (237, 267)), ((76, 220),), 6, 5),
    Marking("outbound-divider", ((40, 428), (61, 453), (100, 458), (147, 449), (194, 435), (241, 422)), ((113, 154), (173, 238)), 5, 5),
    Marking("outbound-shoulder", ((41, 477), (75, 518), (123, 548), (169, 559), (212, 566), (240, 580)), ((172, 232),), 5, 5),
    Marking("lower-median", ((417, 251), (443, 253), (479, 253)), ((418, 479),), 6, 6),
    Marking("lower-shoulder", ((416, 460), (440, 467), (479, 489)), ((418, 479),), 6, 5),
), 109, 7)

CUOMO_DAY = CALIBRATIONS["cuomo"]._replace(
    landmarks=((36, 58, 100, 121), (302, 47, 359, 101), (367, 146, 433, 218)),
    lines=(CALIBRATIONS["cuomo"].lines[0]._replace(
        anchors=((90, 306), (97, 323), (106, 334), (116, 336), (131, 329), (146, 319),
                 (162, 315), (178, 296), (194, 275), (218, 244), (242, 211), (266, 176), (287, 147)),
        spans=((150, 286),), minimum=11, brightness=78, contrast=4.0),
        *(mark._replace(brightness=85, contrast=6.0) for mark in CALIBRATIONS["cuomo"].lines[1:4]),
        CALIBRATIONS["cuomo"].lines[4]),
    brightness=98,
)

CUOMO_DAY_LOWER = CUOMO_DAY._replace(
    landmarks=((22, 29, 121, 108), (214, 48, 269, 105), (272, 87, 338, 157), (348, 174, 417, 241)),
    lines=tuple(mark._replace(
        anchors=tuple((row - 14, column) for row, column in mark.anchors),
        spans=((max(127, mark.spans[0][0] - 18), min(273, mark.spans[-1][1] - 10)),),
    ) for mark in CUOMO_DAY.lines),
)

ROSLYN_WIDE = Calibration((640, 480), ((172, 103, 267, 149), (426, 103, 527, 157), (467, 34, 540, 99),
                                      (534, 171, 618, 246)), (
    Marking("north-median", ((146, 317), (171, 316), (201, 298), (236, 258), (275, 200), (322, 122),
                             (345, 81), (369, 40), (384, 15), (392, 0)),
            ((155, 389),), 7, 5),
    Marking("north-divider", ((151, 265), (181, 248), (224, 211), (274, 150), (321, 79), (360, 15)),
            ((157, 355),), 6, 5),
    Marking("south-median", ((146, 374), (177, 395), (205, 399), (239, 385), (282, 353), (335, 307), (400, 244), (479, 166)),
            ((149, 479),), 7, 6),
    Marking("south-divider-left", ((148, 395), (184, 425), (223, 425), (267, 410), (318, 377), (374, 334), (427, 295), (479, 252)),
            ((173, 478),), 5, 5),
    Marking("south-divider-right", ((148, 420), (184, 445), (221, 451), (264, 445), (312, 437), (342, 423),
                                    (381, 402), (413, 386), (479, 351)),
            ((182, 475),), 6, 5),
    Marking("south-shoulder", ((149, 449), (178, 475), (209, 496), (240, 501), (280, 500), (334, 490), (406, 467), (479, 445)),
            ((160, 479),), 7, 6),
), 112, 8)

ROSLYN_WIDE_DAY = ROSLYN_WIDE._replace(
    landmarks=((204, 48, 290, 108), (430, 51, 527, 115), (485, 118, 581, 181), (533, 214, 610, 308)),
    lines=tuple(mark._replace(
        anchors=tuple((row + 11, column) for row, column in mark.anchors),
        spans=tuple((start + 11, min(end + 11, 479)) for start, end in mark.spans),
    ) for mark in ROSLYN_WIDE.lines),
)

ROSLYN_NIGHT_CURVE = Calibration((640, 480), ((202, 25, 276, 93), (431, 25, 499, 94),
                                               (542, 59, 622, 136), (554, 144, 632, 220)), (
    Marking("south-median", ((206, 397), (234, 388), (258, 372), (282, 351), (320, 323),
                             (345, 297), (390, 254), (440, 196), (479, 151)), ((215, 479),), 7, 8),
    Marking("south-divider-left", ((214, 418), (247, 410), (285, 394), (320, 379),
                                   (360, 353), (400, 324), (440, 287), (479, 246)), ((232, 479),), 5, 5),
    Marking("south-divider-right", ((218, 446), (255, 452), (291, 444), (319, 437),
                                    (359, 422), (400, 407), (440, 389), (479, 367)), ((240, 479),), 5, 5),
    Marking("south-shoulder", ((193, 478), (213, 493), (241, 502), (275, 501), (320, 495),
                               (359, 484), (400, 471), (440, 460), (479, 446)), ((211, 479),), 8, 6),
), 104, 8)

NY111_DAY = Calibration((768, 432), ((182, 158, 267, 231), (523, 25, 603, 97), (646, 65, 741, 137),
                                   (268, 238, 375, 288)), (
    Marking("west-divider", ((237, 55), (273, 68), (313, 98), (352, 123), (391, 152), (425, 177)),
            ((250, 423),), 4, 4),
    Marking("turn-pocket", ((263, 54), (306, 68), (351, 92), (398, 120), (442, 146), (488, 173)),
            ((279, 488),), 4, 4),
    Marking("east-divider", ((294, 55), (332, 68), (385, 91), (437, 117), (490, 144), (546, 171)),
            ((298, 541),), 5, 5),
    Marking("turn-guide", ((504, 320), (554, 316), (602, 307), (650, 292), (684, 275), (708, 254), (715, 232)),
            ((507, 714),), 6, 5),
), 70, 7, True)

ALTERNATE_VIEWS = {
    "roslyn": (("roslyn-overpass", ROSLYN_OVERPASS), ("roslyn-wide", ROSLYN_WIDE),
               ("roslyn-wide-day", ROSLYN_WIDE_DAY), ("roslyn-night-curve", ROSLYN_NIGHT_CURVE)),
    "cuomo": (("cuomo-day", CUOMO_DAY), ("cuomo-lower", CUOMO_DAY_LOWER)),
    "ny111": (("ny111-day", NY111_DAY),),
}


def edges(gray):
    smoothed = cv2.GaussianBlur(gray, (5, 5), 0)
    horizontal = cv2.Sobel(smoothed, cv2.CV_32F, 1, 0)
    vertical = cv2.Sobel(smoothed, cv2.CV_32F, 0, 1)
    return np.sqrt(cv2.magnitude(horizontal, vertical))


def sample_route(rows, anchor_rows, anchor_columns):
    slopes = np.diff(anchor_columns) / np.diff(anchor_rows)
    tangents = np.r_[slopes[0], (slopes[:-1] + slopes[1:]) / 2, slopes[-1]]
    flat = slopes[:-1] * slopes[1:] <= 0
    tangents[1:-1][flat] = 0
    index = (np.searchsorted(anchor_rows, rows, side="right") - 1).clip(0, len(slopes) - 1)
    span = anchor_rows[index + 1] - anchor_rows[index]
    progress = ((rows - anchor_rows[index]) / span).clip(0, 1)
    start = anchor_columns[index]
    finish = anchor_columns[index + 1]
    blend = progress ** 2 * (3 - 2 * progress)
    columns = (1 - blend) * start + blend * finish
    columns += span * progress * (1 - progress) * ((1 - progress) * tangents[index] - progress * tangents[index + 1])
    return columns.clip(np.minimum(start, finish), np.maximum(start, finish))


def paint_alignment(light, profile):
    offsets = np.arange(-7, 8)
    shifts = []
    for marking in profile.lines:
        anchor_rows, anchor_columns = np.asarray(marking.anchors).T
        rows = np.concatenate([np.arange(start, end + 1) for start, end in marking.spans])
        columns = np.rint(sample_route(rows, anchor_rows, anchor_columns)).astype(int)
        margin = marking.flank + 7
        valid = (columns >= margin) & (columns < light.shape[1] - margin)
        search = columns[valid, None] + offsets
        sample_rows = rows[valid, None]
        center = light[sample_rows, search]
        sides = np.maximum(light[sample_rows, search - marking.flank],
                           light[sample_rows, search + marking.flank])
        contrast = center - sides
        evidence = np.where((center >= (marking.brightness or profile.brightness))
                            & (contrast >= (marking.contrast or profile.contrast)),
                            np.minimum(contrast, 40), 0)
        votes = evidence.sum(axis=0)
        best = int(np.argmax(votes))
        if np.count_nonzero(evidence[:, best]) >= 9 and votes[best] > 1.4 * np.mean(votes):
            shifts.append(offsets[best])
    if len(shifts) < 3:
        return 0
    median = np.median(shifts)
    if np.count_nonzero(abs(np.asarray(shifts) - median) <= 2) < max(3, .65 * len(shifts)):
        return 0
    return int(np.clip(np.rint(median), -4, 4))


def visible_runs(vertices, visible):
    selected = np.flatnonzero(visible)
    return [vertices[run] for run in np.split(selected, np.flatnonzero(np.diff(selected) > 1) + 1)
            if len(run) >= 2]


def foreground_mask(light, trusted):
    if len(trusted) < 2:
        return None
    changed = np.minimum(abs(light - trusted[0]), abs(light - trusted[1])) >= 34
    mask = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    count, components, stats, _ = cv2.connectedComponentsWithStats(mask)
    selected = np.zeros(count, np.uint8)
    selected[1:] = ((stats[1:, cv2.CC_STAT_AREA] >= 32) & (stats[1:, cv2.CC_STAT_WIDTH] >= 6)
                    & (stats[1:, cv2.CC_STAT_HEIGHT] >= 6))
    return cv2.dilate(selected[components], np.ones((3, 3), np.uint8)).astype(bool)


class CalibratedLanes:
    def __init__(self, name):
        self.profile = CALIBRATIONS[name]
        self.history = deque(maxlen=2)
        self.foreground = None
        self.references = [(self.profile.landmarks, self.read_atlas(f"{name}-landmarks", self.profile.landmarks), self.profile)]
        if name in NIGHT_LANDMARKS:
            regions = NIGHT_LANDMARKS[name]
            self.references.append((regions, self.read_atlas(f"{name}-night-landmarks", regions), self.profile))
        if name == "roslyn":
            regions = ROSLYN_ZOOM.landmarks
            self.references.append((regions, self.read_atlas("roslyn-zoom-landmarks", regions), ROSLYN_ZOOM))
        for atlas, profile in ALTERNATE_VIEWS.get(name, ()):
            self.references.append((profile.landmarks, self.read_atlas(atlas + "-landmarks", profile.landmarks), profile))

    @staticmethod
    def read_atlas(name, regions):
        reference = Path(__file__).resolve().parent / "platform_ui" / f"{name}.png"
        atlas = cv2.imread(str(reference), cv2.IMREAD_GRAYSCALE) if reference.is_file() else None
        shapes = [(bottom - top, right - left) for left, top, right, bottom in regions]
        if atlas is None or atlas.shape != (max(height for height, _ in shapes), sum(width for _, width in shapes)):
            raise RuntimeError(f"Missing camera calibration: {name}")
        markers = []
        start = 0
        for height, width in shapes:
            markers.append(atlas[:height, start:start + width].astype(np.float32))
            start += width
        return markers

    def alignment(self, gray):
        scene = edges(gray)
        simple = self.translation_alignment(scene)
        if simple is not None and np.max(abs(simple[0][:, 2])) <= 2:
            return simple
        alignment = self.similarity_alignment(scene, simple)
        if alignment is not None:
            return alignment
        return self.shadow_translation(scene)

    def shadow_translation(self, scene):
        for regions, markers, profile in self.references:
            if profile is not ROSLYN_WIDE:
                continue
            votes = []
            for (left, top, right, bottom), marker in zip(regions, markers):
                patch = scene[top - 12:bottom + 12, left - 12:right + 12]
                scores = cv2.matchTemplate(patch, marker, cv2.TM_CCOEFF_NORMED)
                _, confidence, _, position = cv2.minMaxLoc(scores)
                if confidence >= .38:
                    votes.append((np.asarray(position) - 12, confidence, top))
            for reference, _, _ in votes:
                agreed = [vote for vote in votes if np.max(abs(vote[0] - reference)) <= 1]
                if len(agreed) < 3 or max(vote[1] for vote in agreed) < .60:
                    continue
                if np.ptp([vote[2] for vote in agreed]) < 100:
                    continue
                shift = np.median([vote[0] for vote in agreed], axis=0)
                return np.column_stack((np.eye(2), shift)), profile
        return None

    def translation_alignment(self, scene):
        margin = 16
        best = 0.0
        alignment = None
        for regions, markers, profile in self.references:
            votes = []
            for (left, top, right, bottom), marker in zip(regions, markers):
                origin_x, origin_y = max(0, left - margin), max(0, top - margin)
                search = scene[origin_y:bottom + margin, origin_x:right + margin]
                scores = cv2.matchTemplate(search, marker, cv2.TM_CCOEFF_NORMED)
                _, confidence, _, (column, row) = cv2.minMaxLoc(scores)
                if confidence >= .52:
                    votes.append((np.array((origin_x + column - left, origin_y + row - top)), confidence))
            for vote, _ in votes:
                matches = [(other, confidence) for other, confidence in votes
                           if np.max(np.abs(vote - other)) <= 2]
                new_view = profile in (CUOMO_DAY_LOWER, ROSLYN_WIDE_DAY, ROSLYN_NIGHT_CURVE)
                required = 3 if new_view else 2
                if len(matches) >= required and (not new_view or max(c for _, c in matches) > .70):
                    shift = np.rint(np.median([other for other, _ in matches], axis=0)).astype(int)
                    score = sum(confidence for _, confidence in matches)
                    if np.max(np.abs(shift)) <= 12 and score > best:
                        alignment, best = (shift, profile), score
        if alignment is not None:
            shift, profile = alignment
            return np.column_stack((np.eye(2), shift)), profile
        return None

    def similarity_alignment(self, scene, simple):
        height, width = scene.shape
        best = simple
        best_score = 0.0
        for regions, markers, profile in self.references:
            votes = []
            for (left, top, right, bottom), marker in zip(regions, markers):
                search_x, search_y = max(0, left - 32), max(0, top - 32)
                search = scene[search_y:min(height, bottom + 32), search_x:min(width, right + 32)]
                scores = cv2.matchTemplate(search, marker, cv2.TM_CCOEFF_NORMED)
                _, confidence, _, (column, row) = cv2.minMaxLoc(scores)
                if confidence >= .36:
                    reference = np.array(((left + right - 1) / 2, (top + bottom - 1) / 2))
                    detected = reference + [search_x + column - left, search_y + row - top]
                    votes.append((reference, detected))
            if len(votes) < 2:
                continue
            center = np.array(((width - 1) / 2, (height - 1) / 2))
            grids = [np.meshgrid(np.arange(left, right, dtype=np.float32), np.arange(top, bottom, dtype=np.float32))
                     for left, top, right, bottom in regions]

            def quality(candidate):
                scores = []
                for (columns, rows), marker in zip(grids, markers):
                    mapped_x = candidate[0, 0] * columns + candidate[0, 1] * rows + candidate[0, 2]
                    mapped_y = candidate[1, 0] * columns + candidate[1, 1] * rows + candidate[1, 2]
                    patch = cv2.remap(scene, mapped_x, mapped_y, cv2.INTER_LINEAR)
                    scores.append(float(cv2.matchTemplate(patch, marker, cv2.TM_CCOEFF_NORMED)[0, 0]))
                return scores

            def plausible(candidate):
                scale = np.hypot(candidate[0, 0], candidate[1, 0])
                angle = abs(np.arctan2(candidate[1, 0], candidate[0, 0]))
                shift = candidate[:, :2] @ center + candidate[:, 2] - center
                return .925 <= scale <= 1.075 and angle <= .045 and np.max(abs(shift)) <= 30

            proposals = []
            for group in (*combinations(votes, 2), votes):
                sources, observed = map(np.asarray, zip(*group))
                matrix, _ = cv2.estimateAffinePartial2D(sources, observed, method=cv2.RANSAC,
                                                        ransacReprojThreshold=3.5)
                if matrix is not None and plausible(matrix):
                    scores = quality(matrix)
                    if sum(score >= .23 for score in scores) >= 3 and np.mean(scores) >= .47:
                        proposals.append((float(np.mean(scores)), matrix))
            if not proposals:
                continue
            _, matrix = max(proposals, key=lambda item: item[0])
            parameters = np.r_[matrix[0, 0], matrix[1, 0], matrix[:, :2] @ center + matrix[:, 2] - center]

            def make_matrix(params):
                zoom, rotation, shift_x, shift_y = params
                linear = np.array(((zoom, -rotation), (rotation, zoom)))
                return np.column_stack((linear, center + [shift_x, shift_y] - linear @ center))

            for steps in ((.006, .006, 1.25, 1.25), (.003, .003, .60, .60), (.0015, .0015, .30, .30)):
                for index, step in enumerate(steps):
                    unit = np.eye(4)[index] * step
                    parameters = max((parameters, parameters + unit, parameters - unit),
                                     key=lambda params: float(np.mean(quality(make_matrix(params)))))
            matrix = make_matrix(parameters)
            if not plausible(matrix):
                continue
            scores = quality(matrix)
            total = float(np.mean(scores))
            if (simple is not None and simple[1] is profile
                    and total < np.mean(quality(simple[0])) + .025):
                continue
            if (sum(score >= .33 for score in scores) >= 3 and sum(score >= .51 for score in scores) >= len(regions) - 1
                    and total >= .59 and total > best_score):
                best, best_score = (matrix, profile), total
        return best

    def detect(self, frame):
        state, paint, _ = self.observe(frame)
        return state, paint

    def observe(self, frame):
        height, width = frame.shape[:2]
        profile = self.profile
        reference_width, reference_height = profile.size
        self.foreground = None
        if abs(width / height - reference_width / reference_height) > 0.02:
            self.history.clear()
            return "view_changed", {}, {}
        resized = cv2.resize(frame, profile.size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        alignment = self.alignment(gray)
        if alignment is None:
            self.history.clear()
            return "view_changed", {}, {}
        matrix, profile = alignment
        if not np.array_equal(matrix, np.eye(2, 3)):
            resized = cv2.warpAffine(resized, matrix, profile.size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        light = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        hue, saturation = hsv[:, :, 0], hsv[:, :, 1]
        paint_color = (saturation < 110) | ((hue >= 14) & (hue <= 45))
        if profile.across:
            light = light.T
            paint_color = paint_color.T
        shift = 0
        if profile is CUOMO_DAY_LOWER or (profile is CUOMO_DAY and np.max(abs(matrix[:, 2])) > 2):
            shift = paint_alignment(light, profile)
        timestamp = monotonic()
        trusted = [prior for tick, old_profile, prior in self.history
                   if old_profile is profile and timestamp - tick < 2.5]
        self.history.append((timestamp, profile, light))
        foreground = foreground_mask(light, trusted)
        if foreground is not None:
            mask = foreground.T if profile.across else foreground
            self.foreground = cv2.warpAffine(mask.astype(np.uint8), matrix, profile.size, flags=cv2.INTER_NEAREST)
        paint = {}
        geometry = {}
        offsets = np.arange(-5, 6)
        scale = np.array((width / reference_width, height / reference_height))

        def to_image(rows, columns):
            vertices = np.column_stack((columns, rows))
            if profile.across:
                vertices = vertices[:, ::-1]
            vertices = vertices @ matrix[:, :2].T + matrix[:, 2]
            return np.rint(vertices * scale).astype(np.int32)

        for marking in profile.lines:
            name, anchors, spans = marking.name, marking.anchors, marking.spans
            minimum, flank = marking.minimum, marking.flank
            contrast_floor = profile.contrast if marking.contrast is None else marking.contrast
            brightness_floor = profile.brightness if marking.brightness is None else marking.brightness
            anchor_rows, anchor_columns = np.asarray(anchors).T
            route_rows = np.arange(anchor_rows[0], anchor_rows[-1] + 1)
            route_columns = sample_route(route_rows, anchor_rows, anchor_columns) + shift
            geometry[name] = to_image(route_rows, route_columns)
            strokes = []
            for start, end in spans:
                rows = np.arange(start, end + 1)
                columns = np.rint(sample_route(rows, anchor_rows, anchor_columns)).astype(int) + shift
                padding = int(offsets[-1]) + flank
                valid = ((rows >= 0) & (rows < light.shape[0]) &
                         (columns >= padding) & (columns < light.shape[1] - padding))
                rows, columns = rows[valid], columns[valid]
                search = columns[:, None] + offsets
                bright = light[rows[:, None], search]
                outer = np.maximum(light[rows[:, None], search - flank], light[rows[:, None], search + flank])
                contrast = bright - outer
                stable_contrast = contrast
                if len(trusted) == 2:
                    evidence = [contrast]
                    for prior in trusted:
                        def sample(columns):
                            return prior[rows[:, None], columns]
                        evidence.append(sample(search) - np.maximum(sample(search - flank), sample(search + flank)))
                    persistent = np.median(evidence, axis=0)
                    stable_contrast = .50 * contrast + .50 * persistent
                candidates = ((stable_contrast >= contrast_floor) & (contrast >= .72 * contrast_floor)
                              & (bright >= brightness_floor) & paint_color[rows[:, None], search])
                scores = np.where(candidates, stable_contrast - 2.5 * abs(offsets), 0)
                if foreground is not None:
                    candidates &= ~foreground[rows[:, None], search]
                    scores = np.where(candidates, scores, 0)
                if profile in (ROSLYN_WIDE, ROSLYN_WIDE_DAY, ROSLYN_NIGHT_CURVE, CUOMO_DAY, CUOMO_DAY_LOWER):
                    support = cv2.boxFilter(scores, -1, (3, 11), normalize=False,
                                            borderType=cv2.BORDER_CONSTANT)
                    strongest = support.argmax(axis=1)
                    local = abs(np.arange(len(offsets))[None, :] - strongest[:, None]) <= 1
                    accepted = np.where(local, scores, 0)
                    peaks = np.argmax(accepted, axis=1)
                    found = np.flatnonzero(accepted.max(axis=1) > 0)
                    cuts = (np.diff(found) > 2) | (abs(np.diff(peaks[found])) > 3)
                    for run in np.split(found, np.flatnonzero(cuts) + 1):
                        if len(run) < minimum:
                            continue
                        local_shift = offsets[peaks[run]]
                        smooth = np.convolve(np.pad(local_shift, 1, mode="edge"), [.25, .5, .25], mode="valid")
                        strokes.append(to_image(rows[run], columns[run] + smooth))
                    continue
                found = np.flatnonzero(scores.max(axis=1) > 0)
                for group in np.split(found, np.flatnonzero(np.diff(found) > 2) + 1):
                    if len(group) < minimum:
                        continue
                    votes = np.sum(scores[group], axis=0)
                    best = int(np.argmax(votes))
                    nearby = slice(max(0, best - 1), best + 2)
                    good = group[np.any(candidates[group, nearby], axis=1)]
                    if len(good) < minimum or len(good) < 0.6 * len(group):
                        continue
                    for run in np.split(good, np.flatnonzero(np.diff(good) > 2) + 1):
                        if len(run) >= minimum:
                            visible = np.arange(run[0], run[-1] + 1)
                            strokes.append(to_image(rows[visible], columns[visible] + offsets[best]))
            if strokes:
                paint[name] = strokes
        state = "calibrated" if len(paint) == len(profile.lines) else "partial" if paint else "geometry_only"
        return state, paint, geometry

    def analyze(self, frame):
        state, count, _, frame = self.analyze_geometry(frame)
        return state, count, frame

    def analyze_geometry(self, frame):
        state, paint, geometry = self.observe(frame)
        if geometry:
            frame = frame.copy()
            obstruction = (None if self.foreground is None else cv2.resize(
                self.foreground, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST))

            def unobstructed(vertices):
                height, width = frame.shape[:2]
                columns, rows = vertices.T
                inside = (columns >= 0) & (columns < width) & (rows >= 0) & (rows < height)
                if obstruction is not None:
                    inside[inside] &= ~obstruction[rows[inside], columns[inside]].astype(bool)
                return inside

            for name, vertices in geometry.items():
                if not self.profile.across and name not in {"lower-median", "lower-shoulder"}:
                    vertices = vertices[round(len(vertices) * .14):]
                distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(vertices, axis=0), axis=1))]
                intervals = (distance // 8).astype(int)
                mapped = visible_runs(vertices, (intervals % 2 == 0) & unobstructed(vertices))
                cv2.polylines(frame, mapped, False, (28, 35, 38), 4, cv2.LINE_AA)
                cv2.polylines(frame, mapped, False, (250, 224, 127), 2, cv2.LINE_AA)
            for strokes in paint.values():
                strokes = [segment for stroke in strokes for segment in visible_runs(stroke, unobstructed(stroke))]
                cv2.polylines(frame, strokes, False, (24, 36, 22), 4, cv2.LINE_AA)
                cv2.polylines(frame, strokes, False, (162, 250, 79), 2, cv2.LINE_AA)
        return state, len(paint), len(geometry), frame


class RoslynLanes(CalibratedLanes):
    def __init__(self):
        super().__init__("roslyn")
