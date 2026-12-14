from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, deque
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from roadvision import ANCHORS, REFERENCE_Y, ClassicalDetector, Estimate, make_tracker, pair
from temporal import CenteredSmoother
from consensus import RISK_THRESHOLD, ConsensusSmoother, EvidenceSmoother
from gap_recovery import GapRecovery
from width_recovery import WidthRecovery


IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MODEL_DIR = Path(__file__).resolve().parent / "models"
UFLD_MODEL = MODEL_DIR / "culane_res18.pth"
HIGHWAY_MODEL = MODEL_DIR / "tusimple_res18.pth"
HEATMAP_MODEL = MODEL_DIR / "vil_lane_heatmap.pth"
DENSE_MODEL = MODEL_DIR / "vil_dense.pth"
REFERENCE_MODEL = MODEL_DIR / "vil_reference.pth"
VERIFICATION_MODEL = MODEL_DIR / "vil_reference_expanded_weather.pth"
MULTIDATA_MODEL = MODEL_DIR / "vil_reference_multidata.pth"
CROSSROAD_MODEL = MODEL_DIR / "vil_crossroad.pth"
REFINEMENT_MODELS = {"resolved": VERIFICATION_MODEL, "adaptive": MULTIDATA_MODEL,
                     "crossroad": MULTIDATA_MODEL, "evidence": MULTIDATA_MODEL, "black": MULTIDATA_MODEL,
                     "ensemble": REFERENCE_MODEL}
VERIFIED_DETECTORS = {"resolved", "adaptive", "crossroad", "evidence", "black"}
STATUSES = {"measured": (175, 230, 74), "inferred": (45, 195, 250),
            "held": (115, 180, 255), "unavailable": (165, 171, 192),
            "uncertain": (112, 137, 255), "suppressed": (112, 137, 255)}


def draw(frame: np.ndarray, lane: Estimate | None, vehicle_x: float, label: str,
         status_override: str | None = None) -> np.ndarray:
    height, width = frame.shape[:2]
    view = frame.copy()
    scale = max(0.42, width / 1280 * 0.85)
    unit = max(1, round(width / 640))
    status = status_override or (lane.status if lane else "unavailable")
    color = STATUSES[status]
    reference_y = round(REFERENCE_Y * (height - 1))
    reference_x = round(vehicle_x * (width - 1))

    if lane is not None:
        visible_rows = np.arange(len(ANCHORS))[lane.visible]
        if len(visible_rows) >= 4:
            visible_rows = visible_rows[1:]

        def pixels(coords: np.ndarray) -> np.ndarray:
            use = visible_rows
            return np.rint(np.column_stack((coords[use] * (width - 1), ANCHORS[use] * (height - 1)))).astype(np.int32)

        left, right, center = map(pixels, (lane.left, lane.right, lane.center))
        overlay = view.copy()
        cv2.fillPoly(overlay, [np.vstack((left, right[::-1]))], color)
        cv2.addWeighted(overlay, 0.19, view, 0.81, 0, view)
        for line in (left, right):
            cv2.polylines(view, [line], False, (20, 27, 38), 4 * unit, cv2.LINE_AA)
            if status == "measured":
                cv2.polylines(view, [line], False, color, 2 * unit, cv2.LINE_AA)
            else:
                for start, end in zip(line[::2], line[1::2]):
                    cv2.line(view, tuple(start), tuple(end), color, 2 * unit, cv2.LINE_AA)
        for point in center:
            cv2.circle(view, tuple(point), 2 * unit, (255, 250, 225), -1, cv2.LINE_AA)
        center_x = round(float(np.interp(REFERENCE_Y, ANCHORS, lane.center)) * (width - 1))
        cv2.line(view, (center_x, reference_y), (reference_x, reference_y), (250, 246, 220), unit, cv2.LINE_AA)
        cv2.circle(view, (center_x, reference_y), 4 * unit, color, -1, cv2.LINE_AA)
    cv2.drawMarker(view, (reference_x, reference_y), (255, 255, 255), cv2.MARKER_CROSS, 13 * unit, unit, cv2.LINE_AA)

    margin = max(8, 10 * unit)
    first = f"ROAD INTELLIGENCE   /   {label}"
    description = {"suppressed": "UNCERTAIN / WITHHELD", "unavailable": "NO LANE ESTIMATE"}.get(status, status.upper())
    offset = f"{lane.offset(vehicle_x):+.1f}%" if lane is not None else "--"
    second = f"{description}   |   Image offset: {offset}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_width = max(cv2.getTextSize(line, font, scale, unit)[0][0] for line in (first, second))
    step = max(18, round(34 * scale))
    cv2.rectangle(view, (margin, margin), (margin * 3 + text_width, margin * 2 + 2 * step), (20, 24, 34), -1)
    cv2.line(view, (margin, margin), (margin, margin * 2 + 2 * step), color, 2 * unit)
    cv2.putText(view, first, (2 * margin, margin + step), font, scale, (240, 245, 252), unit, cv2.LINE_AA)
    cv2.putText(view, second, (2 * margin, margin + 2 * step), font, scale, color, unit, cv2.LINE_AA)
    return view


def render(frame: np.ndarray, raw: Estimate | None, track: Estimate | None,
           vehicle_x: float, compare: bool, single: bool, status: str) -> np.ndarray:
    if not compare:
        return draw(frame, track, vehicle_x, "IMAGE" if single else "TRACKED", status)
    height, width = frame.shape[:2]
    panel_width = min(768, width)
    panel_height = max(2, round(height * panel_width / width) // 2 * 2)
    panel = cv2.resize(frame, (panel_width, panel_height), interpolation=cv2.INTER_AREA)
    tracked = draw(panel, track, vehicle_x, "TRACKED", status)
    tracked[:, :2] = (242, 246, 253)
    return np.hstack((draw(panel, raw, vehicle_x, "RAW"), tracked))


def export_points(lane: Estimate | None, width: int, height: int) -> dict:
    if lane is None:
        return {"left_px": None, "right_px": None, "center_px": None}
    use = lane.visible
    return {name + "_px": [[round(float(x * (width - 1)), 2), round(float(y * (height - 1)), 2)]
                           for x, y in zip(values[use], ANCHORS[use])]
            for name, values in (("left", lane.left), ("right", lane.right), ("center", lane.center))}


def has_visible_detail(frame: np.ndarray) -> bool:
    thumbnail = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    return bool(np.any(np.ptp(thumbnail, axis=(0, 1)) >= 8))


class Metrics:
    def __init__(self):
        self.statuses: Counter[str] = Counter()
        self.raw_count = 0
        self.recent: deque = deque(maxlen=3)
        self.jitter = np.zeros(2, dtype=float)
        self.common = 0

    def add(self, raw: float | None, track: float | None, status: str) -> None:
        self.statuses[status] += 1
        self.raw_count += int(raw is not None)
        if raw is None or track is None or status != "measured":
            self.recent.clear()
            return
        self.recent.append((raw, track))
        if len(self.recent) == 3:
            self.jitter += np.abs(np.diff(np.asarray(self.recent), n=2, axis=0)[0])
            self.common += 1

    def report(self, elapsed: float) -> dict:
        count = sum(self.statuses.values())
        unavailable = self.statuses["unavailable"] + self.statuses["suppressed"]
        return {
            "frames": count,
            "processing_fps": round(count / max(elapsed, 1e-6), 2),
            "raw_coverage_pct": round(100 * self.raw_count / count, 2),
            "tracked_coverage_pct": round(100 * (count - unavailable) / count, 2),
            "status_counts": {status: self.statuses[status] for status in STATUSES},
            "jitter_proxy": {
                "definition": "Mean absolute second difference of offset in percentage points per frame squared, on the same consecutive measured triples; not accuracy.",
                "matched_triples": self.common,
                "raw": round(float(self.jitter[0] / self.common), 4) if self.common else None,
                "tracked": round(float(self.jitter[1] / self.common), 4) if self.common else None,
            },
        }


def process(args: argparse.Namespace, on_frame=None) -> dict:
    source = args.input.resolve()
    if not source.is_file():
        raise ValueError(f"Input does not exist: {source}")
    image = source.suffix.lower() in IMAGE_TYPES
    consensus_modes = ("consensus", "evidence", "recovery", "gap", "refine", "stable")
    if not image and args.uncertainty != "off" and args.temporal not in consensus_modes:
        raise ValueError("Uncertainty policies require a consensus or refinement mode for video.")
    suffix = ".jpg" if image else ".mp4"
    destination = args.output.resolve()
    files = {extension: destination / (source.stem + name + extension)
             for extension, name in [(suffix, "_annotated"), (".csv", "_frames"), (".json", "_summary")]}
    if source in files.values():
        raise ValueError("Output would overwrite the input. Choose a different output directory.")
    destination.mkdir(parents=True, exist_ok=True)
    detector = create_detector(args)
    capture = None
    writer = None
    fps = 25.0
    if image:
        frame = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
    else:
        capture = cv2.VideoCapture(str(source))
        opened, frame = capture.read()
        if not opened:
            capture.release()
            frame = None
        else:
            measured_fps = capture.get(cv2.CAP_PROP_FPS)
            if math.isfinite(measured_fps) and measured_fps > 0:
                fps = measured_fps
    if frame is None:
        raise ValueError(f"Could not decode: {source}")
    flexible = getattr(detector, "flexible", False)
    tracker = make_tracker(detector, fps, args.vehicle_x)
    mode = args.temporal
    if image:
        mode = "image"
    elif mode == "auto":
        mode = "centered" if getattr(detector, "centered_default", False) else "causal"
    smoother = None
    if mode in ("refine", "stable"):
        from reference_recovery import ReferenceRecovery, StabilizedReferenceRecovery
        weights = getattr(args, "refinement_weights", None) or REFINEMENT_MODELS.get(args.detector)
        if weights is None or not weights.is_file():
            raise ValueError(f"Reference refinement requires an ensemble detector and a checkpoint at {weights}.")
        refiner = StabilizedReferenceRecovery if mode == "stable" else ReferenceRecovery
        smoother = refiner(flexible=flexible, vehicle_x=args.vehicle_x, fps=fps, detector=detector, weights=weights)
    elif mode == "gap":
        smoother = GapRecovery(flexible=flexible, vehicle_x=args.vehicle_x, fps=fps, detector=detector)
    elif mode == "recovery":
        smoother = WidthRecovery(flexible=flexible, vehicle_x=args.vehicle_x, fps=fps)
    elif mode in consensus_modes:
        smoother_type = EvidenceSmoother if mode == "evidence" else ConsensusSmoother
        smoother = smoother_type(flexible=flexible, vehicle_x=args.vehicle_x)
    elif mode == "centered":
        smoother = CenteredSmoother(flexible=flexible)

    def estimates(frame):
        for source_index in range(args.limit or sys.maxsize):
            usable = has_visible_detail(frame)
            left, right = detector(frame) if usable else (None, None)
            raw = pair(left, right, flexible=flexible)
            tracked = raw if image else tracker.update_frame(frame, left, right)
            if smoother is not None and getattr(tracker, "scene_cut", False):
                yield from smoother.flush()
            payload = frame, raw, usable
            if mode in consensus_modes:
                context = {"frame": frame} if mode in ("recovery", "gap", "refine", "stable") else {}
                evidence = getattr(detector, "lane_evidence", None) if usable else None
                result = smoother.push(raw, tracked, payload, (left, right), evidence, **context)
            elif smoother is not None:
                result = smoother.push(raw, tracked, payload)
            else:
                result = payload, tracked
            if result is not None:
                yield result
            if image or args.limit == source_index + 1:
                break
            ok, frame = capture.read()
            if not ok:
                break
        if smoother is not None:
            yield from smoother.flush()

    metrics = Metrics()
    started = perf_counter()
    headers = ["frame", "time_s", "status", "risk_score", "offset_pct", "raw_offset_pct",
               "left_px", "right_px", "center_px"]
    try:
        with files[".csv"].open("w", encoding="utf-8", newline="") as stream:
            table = csv.DictWriter(stream, fieldnames=headers)
            table.writeheader()
            for index, ((frame, raw, usable), track) in enumerate(estimates(frame)):
                if not usable:
                    track = None
                status = track.status if track else "unavailable"
                risk = track.risk if track else None
                if risk is not None and risk >= args.risk_threshold and args.uncertainty != "off":
                    if args.uncertainty == "suppress":
                        status = "suppressed"
                        track = None
                    else:
                        status = "uncertain"
                raw_offset = raw.offset(args.vehicle_x) if raw else None
                tracked_offset = track.offset(args.vehicle_x) if track else None
                metrics.add(raw_offset, tracked_offset, status)
                height, width = frame.shape[:2]
                table.writerow({"frame": index, "time_s": round(index / fps, 4), "status": status,
                                "risk_score": round(risk, 6) if risk is not None else None,
                                "offset_pct": tracked_offset, "raw_offset_pct": raw_offset,
                                **{key: json.dumps(value, separators=(",", ":")) if value is not None else ""
                                   for key, value in export_points(track, width, height).items()}})
                annotated = render(frame, raw, track, args.vehicle_x, args.compare and not image, image, status)
                if image:
                    encoded, buffer = cv2.imencode(suffix, annotated)
                    if not encoded:
                        raise ValueError("Failed to encode image")
                    buffer.tofile(files[suffix])
                    break
                if writer is None:
                    out_height, out_width = annotated.shape[:2]
                    writer = cv2.VideoWriter(str(files[suffix]), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps, (out_width - out_width % 2, out_height - out_height % 2))
                    if not writer.isOpened():
                        raise ValueError("Failed to open MP4 video writer")
                writer.write(annotated[:annotated.shape[0] // 2 * 2, :annotated.shape[1] // 2 * 2])
                if on_frame is not None:
                    on_frame(index + 1)
    finally:
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
    report = {"input": source.name, "detector": detector.name, "reference_x_normalized": args.vehicle_x,
              "reference_y_normalized": REFERENCE_Y, "source_fps": None if image else fps,
              "temporal_mode": mode,
              "uncertainty_policy": args.uncertainty if mode in consensus_modes else "off",
              "risk_threshold": args.risk_threshold if mode in consensus_modes and args.uncertainty != "off" else None,
              "lookahead_frames": getattr(smoother, "output_radius", smoother.radius) if smoother is not None else 0,
              **metrics.report(perf_counter() - started)}
    files[".json"].write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for path in files.values():
        print(path)
    return report


def create_detector(args: argparse.Namespace):
    kind = args.detector
    if kind == "auto":
        kind = "precision" if args.model is not None or UFLD_MODEL.is_file() else "opencv"
    if kind == "opencv":
        return ClassicalDetector(args.vehicle_x)
    highway = kind in ("highway", "precision-highway")
    model = args.model or (HIGHWAY_MODEL if highway else UFLD_MODEL)
    if not model.is_file():
        raise ValueError(f"Model not found: {model}")
    try:
        if kind in {"trained", "dense", "ensemble", "paired", "weather"} | VERIFIED_DETECTORS:
            from trained_detector import TrainedDetector
            defaults = {"trained": HEATMAP_MODEL, "crossroad": CROSSROAD_MODEL, "evidence": CROSSROAD_MODEL,
                        "black": CROSSROAD_MODEL}
            heatmap = getattr(args, "heatmap", None) or defaults.get(kind, DENSE_MODEL)
            if not heatmap.is_file():
                raise ValueError(f"Trained lane model not found: {heatmap}")
            if kind in VERIFIED_DETECTORS:
                from ensemble_detector import AdaptiveEnsembleDetector, ResolvedEnsembleDetector
                verification = getattr(args, "verification_weights", None) or REFINEMENT_MODELS[kind]
                if not verification.is_file():
                    raise ValueError(f"Lane verification model not found: {verification}")
                detector = AdaptiveEnsembleDetector if kind == "adaptive" else ResolvedEnsembleDetector
                if kind == "evidence":
                    from evidence_rank import EvidenceRankDetector
                    detector = EvidenceRankDetector
                if kind == "black":
                    from black_detector import BlackDetector, ROAD_SPECIALIST
                    from road_precision import EGO_PRECISION_MODEL, PrecisionRoadDetector
                    detector = BlackDetector
                extra = {"noise_guard": getattr(args, "noise_guard", True),
                         "specialist_weights": getattr(args, "specialist_weights", ROAD_SPECIALIST)} if kind == "black" else {}
                if kind == "black":
                    ego_weights = getattr(args, "ego_weights", EGO_PRECISION_MODEL)
                    if ego_weights is not None and ego_weights.is_file():
                        detector = PrecisionRoadDetector
                        extra["ego_weights"] = ego_weights
                instance = detector(model, args.device, args.vehicle_x, heatmap, verification_weights=verification, **extra)
                if kind == "crossroad":
                    instance.name = f"ufldv2-vil-crossroad/{instance.base.device.type}"
                return instance
            if kind == "weather":
                from ensemble_detector import WeatherEnsembleDetector
                weather = DENSE_MODEL.with_name("vil_weather.pth")
                if not weather.is_file():
                    raise ValueError(f"Weather lane model not found: {weather}")
                return WeatherEnsembleDetector(model, args.device, args.vehicle_x, heatmap, weather)
            if kind in ("ensemble", "paired"):
                from ensemble_detector import EnsembleDetector
                if kind == "paired" and not HEATMAP_MODEL.is_file():
                    raise ValueError(f"Reference lane model not found: {HEATMAP_MODEL}")
                return EnsembleDetector(model, args.device, args.vehicle_x, heatmap,
                                        reference_weights=HEATMAP_MODEL if kind == "paired" else None)
            return TrainedDetector(model, args.device, args.vehicle_x, heatmap)
        if kind in ("precision", "precision-highway"):
            from precision import PrecisionDetector
            return PrecisionDetector(model, args.device, args.vehicle_x, highway=highway)
        if kind in ("geometry", "highway"):
            from geometry import GeometryDetector
            return GeometryDetector(model, args.device, args.vehicle_x, highway=kind == "highway")
        from deep import DeepDetector
    except ImportError as exc:
        if args.detector == "auto":
            print(f"PyTorch unavailable; using OpenCV ({exc})", file=sys.stderr)
            return ClassicalDetector(args.vehicle_x)
        raise ValueError("Install the deep detector dependencies listed in README.md.") from exc
    return DeepDetector(model, args.device)


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect ego-lane boundaries and track image offset in road media.")
    parser.add_argument("input", type=Path, help="Input image or video")
    parser.add_argument("--output", type=Path, default=Path("output"), help="Output directory")
    parser.add_argument("--compare", action="store_true", help="Show raw and tracked estimates side by side for video")
    parser.add_argument("--temporal", choices=("auto", "consensus", "evidence", "recovery", "gap", "refine", "stable", "centered", "causal"), default="auto",
                        help="Offline refinement or stabilization, or causal tracking without lookahead")
    parser.add_argument("--uncertainty", choices=("off", "mark", "suppress"), default="off",
                        help="Flag or withhold high-risk video estimates in consensus or refinement modes")
    parser.add_argument("--risk-threshold", type=float, default=RISK_THRESHOLD,
                        help="Minimum risk score required to flag a frame; not a probability")
    parser.add_argument("--detector", choices=("auto", "trained", "dense", "ensemble", "resolved", "adaptive", "crossroad", "evidence", "black", "paired", "weather", "precision", "precision-highway", "geometry",
                                               "highway", "ufldv2", "opencv"), default="auto")
    parser.add_argument("--model", type=Path, help="Override the checkpoint for the selected detector")
    parser.add_argument("--heatmap", type=Path, help="Override the heatmap checkpoint used by the trained detector")
    parser.add_argument("--refinement-weights", type=Path, help="Override the checkpoint used by --temporal refine or stable")
    parser.add_argument("--verification-weights", type=Path, help="Override the verification checkpoint for resolved or adaptive detection")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--vehicle-x", type=float, default=0.5, help="Normalized image x of the vehicle reference")
    parser.add_argument("--limit", type=int, default=0, help="Maximum number of video frames; 0 reads to the end")
    args = parser.parse_args()
    if args.verification_weights and (args.detector not in VERIFIED_DETECTORS or not args.verification_weights.is_file()):
        parser.error("--verification-weights requires a detector with verification and an existing checkpoint")
    if args.refinement_weights and (args.temporal not in ("refine", "stable")
                                    or args.detector not in REFINEMENT_MODELS):
        parser.error("--refinement-weights requires --temporal refine or stable with an ensemble detector")
    if not 0.0 <= args.vehicle_x <= 1.0 or args.limit < 0:
        parser.error("--vehicle-x must be between 0 and 1; --limit must be nonnegative")
    if not 0 < args.risk_threshold <= 1:
        parser.error("--risk-threshold must be in (0, 1].")
    try:
        report = process(args)
    except (ValueError, OSError, cv2.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"{report['frames']} frame(s) | raw {report['raw_coverage_pct']:.1f}% | "
          f"tracked {report['tracked_coverage_pct']:.1f}% | {report['processing_fps']:.1f} frames/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
