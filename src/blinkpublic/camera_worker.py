#!/usr/bin/env python3
"""
camera_worker.py — webcam blink detector, runs as a child process of blink.py.

Why a separate process: cv2/mediapipe cost ~400 MB RAM. Running them here
means blink.py can hard-kill this process on workstation lock and respawn it
on unlock, freeing every byte the camera pipeline uses.

Communicates with the parent over a multiprocessing.Queue:
  ("frame", seq, jpeg_bytes, debug_jpeg_bytes_or_None)  ~15 fps
  ("status", dict)                                      ~1 Hz

Blink/no_face/sleep_gap events are inserted straight into blink_data.db —
sqlite handles the concurrent writer fine.

Run standalone for debugging:  python camera_worker.py [--cam N]
"""

import argparse
import collections
import math
import os
import sqlite3
import sys
import time
from datetime import datetime

EAR_THRESHOLD = 0.22
EAR_CONSEC = 2
CAM_W, CAM_H = 640, 480
CAPTURE_W, CAPTURE_H = 960, 720
CAM_FPS = 15
DET_W, DET_H = 320, 240
STREAM_W, STREAM_H = 320, 240
LOST_LIMIT = 15
LOCK_HOLD = 0.35

L_EAR_IDX = [362, 385, 387, 263, 373, 380]
R_EAR_IDX = [33, 160, 158, 133, 153, 144]


def log_error(errors_path, msg):
    line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
    if errors_path:
        try:
            with open(errors_path, "a") as f:
                f.write(line + "\n")
        except OSError:
            pass
    print(line, file=sys.stderr, flush=True)


def db_insert(db_path, session_id, event_type, ear=None, confidence=None,
              detail=None):
    try:
        conn = sqlite3.connect(db_path, timeout=10)
        conn.execute(
            "INSERT INTO events (session_id, ts, event_type, ear_value,"
            " confidence, detail) VALUES (?, ?, ?, ?, ?, ?)",
            (session_id, time.time(), event_type, ear, confidence, detail))
        conn.commit()
        conn.close()
    except Exception as e:
        log_error(None, f"db insert failed ({event_type}): {e}")


def compute_ear(landmarks, indices, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in indices]
    A = math.hypot(pts[1][0] - pts[5][0], pts[1][1] - pts[5][1])
    B = math.hypot(pts[2][0] - pts[4][0], pts[2][1] - pts[4][1])
    C = math.hypot(pts[0][0] - pts[3][0], pts[0][1] - pts[3][1])
    return (A + B) / (2.0 * C) if C else 0.0


def open_camera(index):
    """Open exactly the requested camera — no fallback. Wrong camera =
    wrong data, so fail loudly instead of guessing."""
    import cv2
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        return None, 0, 0
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_H)
    cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return cap, w, h


def jpeg(frame, w=STREAM_W, h=STREAM_H, q=60):
    import cv2
    if frame is None:
        return None
    if frame.shape[1] != w or frame.shape[0] != h:
        frame = cv2.resize(frame, (w, h))
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, q])
    return buf.tobytes() if ok else None


def debug_jpeg(full, det):
    """Side-by-side: [full camera frame] [exact model input]."""
    import cv2
    if full is None or det is None:
        return None
    left = cv2.resize(full, (STREAM_W, STREAM_H))
    right = det if det.shape[1] == STREAM_W else cv2.resize(det, (STREAM_W, STREAM_H))
    for img, label in ((left, "CAMERA"), (right, "MODEL")):
        cv2.putText(img, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", cv2.hconcat([left, right]),
                           [cv2.IMWRITE_JPEG_QUALITY, 60])
    return buf.tobytes() if ok else None


def run(cam_index, db_path, session_id, errors_path, out_q):
    """Entry point for the child process (and standalone debugging)."""
    import cv2
    import mediapipe as mp

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    db_insert(db_path, session_id, "start")

    st = {
        "cam_open": False, "cam_index": cam_index,
        "cam_w": 0, "cam_h": 0,
        "frames": 0, "proc_fps": 0.0, "last_frame_ts": 0.0,
        "face": False, "ear": 0.0,
        "blink_count": 0, "blink_times": collections.deque(),
        "last_blink_ts": 0.0, "ear_counter": 0,
        "last_error": "",
    }

    def err(msg):
        st["last_error"] = msg
        log_error(errors_path, msg)

    cap = None
    no_face_since = None
    stall_reported = False
    face_cx = face_cy = 0.5
    have_lock = False
    lost_frames = 0
    prev_loop_ts = 0.0
    seq = 0
    last_status = 0.0
    last_frames, last_t = 0, time.time()

    while True:
        now = time.time()

        if cap is None:
            cap, w, h = open_camera(cam_index)
            if cap is None:
                err("no camera could be opened — retrying in 10 s")
                time.sleep(10)
                continue
            st.update(cam_open=True, cam_w=w, cam_h=h)
            no_face_since = None
            stall_reported = False

        ok, frame = cap.read()
        now = time.time()

        # sleep/resume: wall clock jumped — reopen camera, mark gap invalid
        if prev_loop_ts and now - prev_loop_ts > 30:
            gap = now - prev_loop_ts
            cap.release()
            cap = None
            db_insert(db_path, session_id, "sleep_gap",
                      confidence=f"{gap:.0f}s")
            continue
        prev_loop_ts = now

        if not ok or frame is None:
            st["cam_open"] = False
            err("camera read failed — reopening")
            cap.release()
            cap = None
            time.sleep(3)
            continue

        st["frames"] += 1
        st["last_frame_ts"] = now

        # ---- face-following crop (detection input only) -----------------
        H, W = frame.shape[:2]
        if have_lock:
            win_w = int(W * 0.75)
            win_h = int(win_w * 3 / 4)
            cx = int(face_cx * W)
            cy = int(face_cy * H)
            x0 = min(max(cx - win_w // 2, 0), W - win_w)
            y0 = min(max(cy - win_h // 2, 0), H - win_h)
            roi = frame[y0:y0 + win_h, x0:x0 + win_w]
            det = cv2.resize(roi, (DET_W, DET_H))
            det_origin = (x0, y0, win_w, win_h)
        else:
            det = cv2.resize(frame, (DET_W, DET_H))
            det_origin = (0, 0, W, H)

        rgb = cv2.cvtColor(det, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        face_found = bool(results.multi_face_landmarks)
        ear_val = 0.0
        blink_now = False

        if face_found:
            lm = results.multi_face_landmarks[0].landmark
            l_ear = compute_ear(lm, L_EAR_IDX, DET_W, DET_H)
            r_ear = compute_ear(lm, R_EAR_IDX, DET_W, DET_H)
            ear_val = (l_ear + r_ear) / 2.0

            xs = [l.x for l in lm]
            ys = [l.y for l in lm]
            bx = (min(xs) + max(xs)) / 2.0
            by = (min(ys) + max(ys)) / 2.0
            ox, oy, ow, oh = det_origin
            fx = (ox + bx * ow) / W
            fy = (oy + by * oh) / H
            if have_lock:
                face_cx += LOCK_HOLD * (fx - face_cx)
                face_cy += LOCK_HOLD * (fy - face_cy)
            else:
                face_cx, face_cy = fx, fy
            have_lock = True
            lost_frames = 0

            if ear_val < EAR_THRESHOLD:
                st["ear_counter"] += 1
            else:
                if st["ear_counter"] >= EAR_CONSEC:
                    blink_now = True
                st["ear_counter"] = 0

            if no_face_since is not None:
                no_face_since = None
        else:
            lost_frames += 1
            if lost_frames > LOST_LIMIT:
                have_lock = False
            if no_face_since is None:
                no_face_since = now
                db_insert(db_path, session_id, "no_face")

        st["face"] = face_found
        st["ear"] = ear_val

        if blink_now:
            st["blink_count"] += 1
            st["blink_times"].append(now)
            st["last_blink_ts"] = now
            db_insert(db_path, session_id, "blink", ear=ear_val,
                      confidence="high")

        if no_face_since and now - no_face_since > 30 and not stall_reported:
            err("no face detected for >30 s — check camera position")
            stall_reported = True
        elif face_found:
            stall_reported = False

        # trim blink history
        cutoff = now - 120
        while st["blink_times"] and st["blink_times"][0] < cutoff:
            st["blink_times"].popleft()

        # ---- publish frame + status ------------------------------------
        seq += 1
        jpg = jpeg(frame)
        dbg = debug_jpeg(frame, det)
        try:
            out_q.put_nowait(("frame", seq, jpg, dbg))
        except Exception:
            pass  # parent behind — drop frame, never block capture

        if now - last_status >= 1.0:
            last_status = now
            st["proc_fps"] = (st["frames"] - last_frames) / max(now - last_t, 0.001)
            last_frames, last_t = st["frames"], now
            try:
                out_q.put_nowait(("status", dict(st)))
            except Exception:
                pass

        time.sleep(0.005)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=1,
                    help="camera index (default: 1 = SK-C201; no fallback)")
    args = ap.parse_args()
    base = os.path.dirname(os.path.abspath(__file__))
    # standalone mode: own session row so events still land somewhere sane
    import sqlite3 as _sq
    conn = _sq.connect(os.path.join(base, "blink_data.db"), timeout=10)
    conn.execute(
        "INSERT INTO sessions (session_id, started_at, mode, notes)"
        " VALUES (?, ?, ?, ?)",
        (f"cam-{int(time.time())}", time.time(), "WEBCAM", "camera_worker standalone"))
    sid = conn.execute("SELECT session_id FROM sessions ORDER BY started_at"
                       " DESC LIMIT 1").fetchone()[0]
    conn.close()
    import multiprocessing as mp
    q = mp.Queue(maxsize=30)
    # drain locally so the queue never fills in standalone mode
    def drain():
        import threading
        while True:
            try:
                q.get(timeout=1)
            except Exception:
                pass
    threading.Thread(target=drain, daemon=True).start()
    run(args.cam, os.path.join(base, "blink_data.db"), sid,
        os.path.join(base, "errors.log"), q)


if __name__ == "__main__":
    main()
