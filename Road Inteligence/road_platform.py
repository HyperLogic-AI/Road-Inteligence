from __future__ import annotations

import argparse
import base64
import io
import json
import mimetypes
import re
import shutil
import subprocess
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output" / "platform"
UPLOAD_LIMIT = 4 * 1024 ** 3
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
JOB_ID = r"[a-f0-9]{32}"
STATIC = {"/": ("platform_ui/black.html", "text/html; charset=utf-8"),
          **{f"/{name}": (f"platform_ui/{name}", mimetypes.guess_type(name)[0] or "application/octet-stream")
             for name in ("black.css", "black.js", "black-scene.js", "coachwork.js", "estate.js")},
          "/challenge.mp4": ("assets/challenge.mp4", "video/mp4")}
ARTIFACTS = {"video.mp4": "video/mp4", "input_frames.csv": "text/csv; charset=utf-8",
             "input_summary.json": "application/json; charset=utf-8"}
MISSION = ROOT / "output" / "mission"
WEATHER = ROOT / "output" / "weather"
EVIDENCE = ROOT / "output" / "evidence"
RANK_MODEL = ROOT / "models" / "evidence-rank.json"
BLACK_MODEL = ROOT / "models" / "black-rank.json"
BLACK_REPORT = ROOT / "output" / "black" / "report.json"
STABILITY_REPORT = ROOT / "output" / "width-correction" / "report.json"
LIVE_REPORT = ROOT / "output" / "live-audit" / "report.json"
CURVE_REPORT = ROOT / "output" / "curve-release" / "report.json"
BOUNDARY_REPORT = ROOT / "output" / "scene-fixes" / "temporal-regression.json"
MISSION_MEDIA = {"original-annotated.mp4", "stress.mp4", "stress-annotated.mp4", "mission-data.json"}
WEATHER_MEDIA = {"weather-data.json": "application/json; charset=utf-8"}
for condition in ("day", "sunny", "night-recorded", "rain-recorded", "snow-recorded", "fog-recorded"):
    WEATHER_MEDIA.update({f"{condition}.mp4": "video/mp4", f"{condition}.jpg": "image/jpeg"})
PROFILES = {"baseline": "crossroad", "evidence": "evidence", "black": "black"}
PUBLIC_CAMERAS = {
    "cuomo": ("I-87: Mario M. Cuomo Bridge", "Elevated view of the curved bridge deck", "s58", "TA_168"),
    "roslyn": ("I-495: Roslyn Road", "Elevated highway view", "s52", "R10_016"),
    "ny111": ("NY-111 near NY-347", "Oblique view of an urban intersection", "s7", "R10_248"),
}


def jpeg_base64(frame, quality=82):
    import cv2

    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Could not encode camera frame")
    return base64.b64encode(encoded).decode("ascii")


class PublicFeed:
    def __init__(self, name, host, channel):
        self.name = name
        self.url = f"https://{host}.nysdot.skyvdn.com/rtplive/{channel}/playlist.m3u8"
        self.lock = threading.Lock()
        self.analysis_lock = threading.Lock()
        self.calibration = None
        self.result = None
        self.worker = None
        self.requested = 0.0
        self.captured = 0.0
        self.sequence = 0
        self.frame = None
        self.state = "connecting"

    def latest(self, after):
        with self.lock:
            now = time.monotonic()
            self.requested = now
            if self.worker is None or not self.worker.is_alive():
                self.frame = None
                self.state = "connecting"
                self.worker = threading.Thread(target=self.read, daemon=True)
                self.worker.start()
            if self.frame is not None and now - self.captured <= 5:
                return "active", self.sequence, self.frame if self.sequence > after else None
            return "reconnecting" if self.frame is not None else self.state, self.sequence, None

    def wanted(self):
        with self.lock:
            return time.monotonic() - self.requested < 12

    def read(self):
        import cv2

        retry = 1
        while self.wanted():
            capture = None
            try:
                capture = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 12500, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5500])
                source_fps = capture.get(cv2.CAP_PROP_FPS) if capture.isOpened() else 0
                interval = 1 / source_fps if 2 <= source_fps <= 60 else 1 / 15
                deadline = time.monotonic()
                while capture.isOpened() and self.wanted():
                    available, frame = capture.read()
                    if not available:
                        break
                    height, width = frame.shape[:2]
                    scale = min(1, 960 / width, 720 / height)
                    if scale < 1:
                        frame = cv2.resize(frame, (round(width * scale), round(height * scale)),
                                           interpolation=cv2.INTER_AREA)
                    with self.lock:
                        self.sequence += 1
                        self.frame = frame
                        self.captured = time.monotonic()
                    retry = 1
                    deadline = max(deadline + interval, time.monotonic())
                    time.sleep(max(0, deadline - time.monotonic()))
            except (cv2.error, OSError):
                pass
            finally:
                if capture is not None:
                    capture.release()
            with self.lock:
                self.state = "reconnecting"
            if self.wanted():
                time.sleep(retry)
                retry = min(6, retry * 2)


def find_ffmpeg():
    installed = shutil.which("ffmpeg")
    if installed:
        return installed
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return None


def options(device, detector="crossroad", **kwargs):
    return argparse.Namespace(detector=detector, device=device, model=None, vehicle_x=0.5,
                              refinement_weights=None, heatmap=None, verification_weights=None,
                              **kwargs)


class Platform:
    def __init__(self, device):
        self.device = device
        self.ffmpeg = find_ffmpeg()
        self.batch = threading.Lock()
        self.engine = threading.Lock()
        self.jobs = {}
        self.detector = None
        self.live_sessions = {}
        self.public = {key: PublicFeed(key, data[2], data[3]) for key, data in PUBLIC_CAMERAS.items()}
    @property
    def recommended(self):
        try:
            if BLACK_MODEL.is_file() and json.loads(BLACK_REPORT.read_text(encoding="utf-8")).get("recommended") == "black":
                return "black"
        except (OSError, ValueError):
            pass
        try:
            verdict = json.loads((EVIDENCE / "release.json").read_text(encoding="utf-8"))
            if verdict.get("recommended") == "evidence" and RANK_MODEL.is_file():
                return "evidence"
        except (OSError, ValueError):
            pass
        return "baseline"

    def analyze(self, job, source):
        folder = source.parent
        try:
            from consensus import RISK_THRESHOLD
            from main import process

            with self.engine:
                self.detector = self.tracker = None
                job.update(state="analyzing")
                args = options(self.device, detector=PROFILES[job["profile"]], input=source, output=folder, compare=False, limit=0,
                               temporal="stable", uncertainty=job["uncertainty"], risk_threshold=RISK_THRESHOLD)
                report = process(args, on_frame=lambda count: job.update(frames=count))
                if not report["frames"]:
                    raise ValueError("No usable video frames")
                job.update(state="encoding")
                raw = folder / "input_annotated.mp4"
                final = folder / "video.mp4"
                pending = folder / "video.encoding.mp4"
                command = [self.ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", str(raw),
                           "-an", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                           "-movflags", "+faststart", str(pending)]
                result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
                if result.returncode:
                    raise RuntimeError("FFmpeg: " + result.stderr.strip()[-400:])
                pending.replace(final)
                raw.unlink()
                job.update(state="done", report=report)
        except (ValueError, RuntimeError, OSError, ImportError) as error:
            job.update(state="error", error=str(error))
        finally:
            try:
                source.unlink(missing_ok=True)
            finally:
                self.batch.release()

    def live(self, token, jpeg, condition=""):
        from PIL import Image
        import cv2
        import numpy as np
        with Image.open(io.BytesIO(jpeg)) as header:
            if header.format != "JPEG" or not (64 <= header.width <= 960 and 64 <= header.height <= 720):
                raise ValueError("Expected a camera JPEG up to 960 × 720")
        frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Could not decode camera frame")
        return self.analyze_frame(token, frame, condition)

    def analyze_frame(self, token, frame, condition=""):
        from main import create_detector, draw
        from roadvision import ANCHORS, make_tracker
        from adverse_road import fog_refine, paint_corridor, snow_corridor
        import numpy as np

        started = time.perf_counter()
        if condition == "snow" and (corridor := snow_corridor(frame)) is not None:
            annotated = paint_corridor(frame, *corridor)
            return {"model": "snow road-edge detection", "state": "road_edge", "offset": None,
                    "left": corridor[0], "right": corridor[1],
                    "ms": round((time.perf_counter() - started) * 1000), "jpeg": jpeg_base64(annotated)}
        if self.detector is None:
            self.detector = create_detector(options(self.device, detector=PROFILES[self.recommended]))
        detector = self.detector
        top = round(frame.shape[0] * (126 / 540)) if condition == "fog" else 0
        session_shape = frame.shape, condition
        self.live_sessions = {key: value for key, value in self.live_sessions.items() if started - value[0] < 1.4}
        session = self.live_sessions.pop(token, None)
        if session is None or session[1] != session_shape:
            tracker = make_tracker(detector, 8, .5, precision=not top)
        else:
            tracker = session[2]
        inference = getattr(detector, "detect_cropped", detector) if top else detector
        lane = tracker.update_frame(frame, *inference(frame[top:]))
        if len(self.live_sessions) >= 12:
            self.live_sessions.pop(next(iter(self.live_sessions)))
        self.live_sessions[token] = (started, session_shape, tracker)
        state = lane.status if lane else "unavailable"
        if state == "held":
            lane, state = None, "withheld"
        offset = lane.offset(0.5) if lane is not None and state == "measured" else None
        cut = top / max(frame.shape[0] - 1, 1)
        ordinates = ANCHORS[lane.visible] * (1 - cut) + cut if lane else None
        record = {"state": state, "offset": offset, "left": None, "right": None}
        if lane is not None:
            record.update(left=np.column_stack((lane.left[lane.visible], ordinates)).tolist(),
                          right=np.column_stack((lane.right[lane.visible], ordinates)).tolist())
        if top and lane is not None:
            record = fog_refine(frame, record)
            color = (146, 231, 247) if record["state"] == "inferred" else (134, 255, 223)
            annotated = paint_corridor(frame, record["left"], record["right"], color=color)
        else:
            annotated = draw(frame, lane, 0.5, "LIVE / CAUSAL")
        model_name = getattr(detector, "cropped_name", detector.name) if top else detector.name
        return {"model": model_name, **record,
                "ms": round((time.perf_counter() - started) * 1000),
                "jpeg": jpeg_base64(annotated)}

    def public_frame(self, camera, after):
        feed = self.public[camera]
        state, sequence, frame = feed.latest(after)
        title, view, _, _ = PUBLIC_CAMERAS[camera]
        reply = {"state": state, "sequence": sequence, "camera_id": camera, "camera": title, "view": view}
        if frame is None:
            return reply
        with feed.analysis_lock:
            if feed.result is not None and sequence == feed.result["sequence"]:
                return feed.result
            reply["source"] = jpeg_base64(frame, quality=77)
            self.analyze_public(feed, frame, reply)
            if feed.result is None or sequence > feed.result["sequence"]:
                feed.result = reply
        return reply

    def analyze_public(self, feed, frame, reply):
        try:
            from public_lanes import CalibratedLanes

            if feed.calibration is None:
                feed.calibration = CalibratedLanes(feed.name)
            started = time.perf_counter()
            state, boundaries, geometry, annotated = feed.calibration.analyze_geometry(frame)
            reply["result"] = {"model": "fixed camera lane mapping and paint detection", "state": state,
                               "boundaries": boundaries, "mapped_boundaries": geometry,
                               "offset": None, "ms": round((time.perf_counter() - started) * 1000),
                               "jpeg": jpeg_base64(annotated) if geometry else None}
        except (ValueError, RuntimeError, OSError, ImportError) as error:
            reply["model_error"] = str(error)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send(self, status, content, kind="application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(content)))
        self.security_headers()
        self.end_headers()
        self.wfile.write(content)

    def security_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; media-src 'self' blob:; img-src 'self' data:; "
                         "base-uri 'none'; frame-ancestors 'none'; object-src 'none'")
        self.send_header("Permissions-Policy", "camera=(self), microphone=()")

    def reply(self, status, body):
        self.send(status, json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8"))

    def same_origin(self):
        host = self.headers.get("Host", "")
        return host in self.server.hosts and self.headers.get("Origin") == f"http://{host}"

    def media(self, path, kind):
        size = path.stat().st_size
        requested = self.headers.get("Range")
        first, last, status = 0, size - 1, 200
        if requested:
            bounds = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
            if bounds and bounds[1]:
                first = int(bounds[1])
                last = min(last, int(bounds[2])) if bounds[2] else last
            elif bounds and bounds[2]:
                first = max(0, size - int(bounds[2]))
            if not bounds or not any(bounds.groups()) or not 0 <= first <= last < size or requested == "bytes=-0":
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            status = 206
        remaining = last - first + 1
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(remaining))
        self.send_header("Accept-Ranges", "bytes")
        if status == 206:
            self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        self.security_headers()
        self.end_headers()
        with path.open("rb") as stream:
            stream.seek(first)
            while remaining:
                part = stream.read(min(remaining, 256 * 1024))
                if not part:
                    break
                self.wfile.write(part)
                remaining -= len(part)

    def do_GET(self):
        route = urlsplit(self.path).path
        platform = self.server.platform
        if self.headers.get("Host", "") not in self.server.hosts:
            self.reply(403, {"error": "This application runs on loopback only"})
        elif route in STATIC:
            name, kind = STATIC[route]
            if kind == "video/mp4":
                self.media(ROOT / name, kind)
            else:
                self.send(200, (ROOT / name).read_bytes(), kind)
        elif (route.startswith("/weather/") and (name := route.removeprefix("/weather/")) in WEATHER_MEDIA
                and (WEATHER / name).is_file()):
            self.media(WEATHER / name, WEATHER_MEDIA[name])
        elif route.removeprefix("/") in MISSION_MEDIA and (MISSION / route.removeprefix("/")).is_file():
            name = route.removeprefix("/")
            self.media(MISSION / name, "video/mp4" if name.endswith(".mp4") else "application/json; charset=utf-8")
        elif route == "/api/black-audit" and BLACK_REPORT.is_file():
            self.media(BLACK_REPORT, "application/json; charset=utf-8")
        elif route == "/api/stability-audit" and STABILITY_REPORT.is_file():
            self.media(STABILITY_REPORT, "application/json; charset=utf-8")
        elif route == "/api/live-audit" and LIVE_REPORT.is_file():
            self.media(LIVE_REPORT, "application/json; charset=utf-8")
        elif route == "/api/curve-audit" and CURVE_REPORT.is_file():
            self.media(CURVE_REPORT, "application/json; charset=utf-8")
        elif route == "/api/boundary-audit" and BOUNDARY_REPORT.is_file():
            self.media(BOUNDARY_REPORT, "application/json; charset=utf-8")
        elif route == "/api/info":
            self.reply(200, {"ffmpeg": bool(platform.ffmpeg),
                             "sample": (ROOT / "assets" / "challenge.mp4").is_file(),
                             "recommended": platform.recommended, "evidence": RANK_MODEL.is_file(), "black": BLACK_MODEL.is_file(),
                             "cameras": [{"id": key, "title": data[0], "view": data[1]}
                                         for key, data in PUBLIC_CAMERAS.items()]})
        elif route == "/sample.mp4" and (ROOT / "assets" / "challenge.mp4").is_file():
            self.media(ROOT / "assets" / "challenge.mp4", "video/mp4")
        elif match := re.fullmatch(fr"/api/job/({JOB_ID})(?:/([a-z0-9_.]+))?", route):
            job_id, artifact = match.groups()
            job = platform.jobs.get(job_id)
            folder = OUTPUT / job_id
            if job is None and all((folder / name).is_file() for name in ARTIFACTS):
                try:
                    report = json.loads((folder / "input_summary.json").read_text(encoding="utf-8"))
                    job = {"id": job_id, "state": "done", "frames": report["frames"], "report": report}
                except (OSError, ValueError, KeyError):
                    pass
            if artifact is None and job is not None:
                self.reply(200, job.copy())
            elif artifact in ARTIFACTS and job is not None and job["state"] == "done":
                self.media(folder / artifact, ARTIFACTS[artifact])
            else:
                self.reply(404, {"error": "Unknown result"})
        else:
            self.reply(404, {"error": "Not found"})

    def length(self):
        digits = self.headers.get("Content-Length", "")
        return int(digits) if digits.isdecimal() and len(digits) <= 12 else 0

    def upload(self, suffix, profile, uncertainty):
        platform = self.server.platform
        if profile == "auto":
            profile = platform.recommended
        if (profile not in PROFILES or profile == "evidence" and not RANK_MODEL.is_file()
                or profile == "black" and not BLACK_MODEL.is_file()):
            self.reply(400, {"error": "Unknown or unavailable analysis engine."})
            return
        if uncertainty not in {"mark", "suppress"}:
            self.reply(400, {"error": "Unknown uncertainty policy."})
            return
        size = self.length()
        if suffix not in VIDEO_EXTENSIONS or not 0 < size <= UPLOAD_LIMIT:
            self.reply(413, {"error": "فایل ویدئویی معتبر تا ۴ گیگابایت انتخاب کن."})
            return
        if not platform.ffmpeg:
            self.reply(503, {"error": "FFmpeg برای آماده‌سازی ویدئو نصب نشده است."})
            return
        if not platform.batch.acquire(blocking=False):
            self.reply(409, {"error": "یک فایل دیگر در حال پردازش است."})
            return
        source, delegated = None, False
        try:
            if shutil.disk_usage(ROOT).free < size * 3 + 256 * 1024 ** 2:
                raise OSError("فضای کافی برای ذخیره ویدئو و خروجی وجود ندارد.")
            job_id = uuid.uuid4().hex
            folder = OUTPUT / job_id
            folder.mkdir(parents=True)
            source = folder / ("input" + suffix)
            self.connection.settimeout(30)
            with source.open("wb") as stream:
                remaining = size
                while remaining:
                    part = self.rfile.read(min(remaining, 1024 * 1024))
                    if not part:
                        raise OSError("بارگذاری ویدئو کامل نشد.")
                    stream.write(part)
                    remaining -= len(part)
            job = {"id": job_id, "state": "queued", "frames": 0, "profile": profile, "uncertainty": uncertainty}
            platform.jobs[job_id] = job
            threading.Thread(target=platform.analyze, args=(job, source), daemon=True).start()
            delegated = True
            self.reply(202, {"id": job_id})
        except OSError as error:
            if not delegated:
                self.reply(422, {"error": str(error)})
        finally:
            if not delegated:
                if source is not None:
                    source.unlink(missing_ok=True)
                platform.batch.release()

    def do_POST(self):
        route = urlsplit(self.path)
        if not self.same_origin():
            self.reply(403, {"error": "Only the local application may submit frames"})
        elif route.path == "/api/upload":
            query = parse_qs(route.query)
            self.upload(query.get("suffix", [""])[0].lower(), query.get("profile", ["auto"])[0],
                        query.get("uncertainty", ["mark"])[0])
        elif route.path == "/api/public":
            token = self.headers.get("X-Stream-Id", "")
            query = parse_qs(route.query)
            after = query.get("after", ["0"])[0]
            camera = query.get("camera", ["roslyn"])[0]
            if camera not in PUBLIC_CAMERAS or not re.fullmatch(JOB_ID, token) or not re.fullmatch(r"[0-9]{1,15}", after):
                self.reply(400, {"error": "Invalid public stream request"})
            else:
                self.reply(200, self.server.platform.public_frame(camera, int(after)))
        elif route.path == "/api/live":
            platform = self.server.platform
            token = self.headers.get("X-Stream-Id", "")
            length = self.length()
            condition = parse_qs(route.query).get("condition", [""])[0]
            if (condition not in ("", "fog", "snow") or not re.fullmatch(JOB_ID, token)
                    or self.headers.get_content_type() != "image/jpeg" or not 0 < length <= 1_000_000):
                self.reply(400, {"error": "Invalid camera frame"})
            elif platform.batch.locked() or not platform.engine.acquire(blocking=False):
                self.reply(409, {"error": "مدل مشغول است؛ تحلیل زنده دوباره تلاش می‌کند."})
            else:
                try:
                    self.connection.settimeout(5)
                    self.reply(200, platform.live(token, self.rfile.read(length), condition))
                except (ValueError, OSError, RuntimeError, ImportError) as error:
                    self.reply(422, {"error": str(error)})
                finally:
                    platform.engine.release()
        else:
            self.reply(404, {"error": "Not found"})

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    parser = argparse.ArgumentParser(description="Run the Road Intelligence video and live camera platform.")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        port = server.server_port
        server.hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        server.platform = Platform(args.device)
        url = f"http://127.0.0.1:{port}/"
        print(f"Road Intelligence: {url}", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
