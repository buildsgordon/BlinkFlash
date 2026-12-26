#!/usr/bin/env python3
"""
blink.py — single-process blink-cue study app.

One process does everything:
  - cue scheduler: fullscreen fade overlay on a fixed interval, 2 silent days then
    fades, mega-blink — all timings configurable via the dashboard /settings page
  - camera pipeline: spawns camera_worker.py as a child process (cv2 +
    mediapipe live there, so lock/unlock can free ALL camera RAM)
  - dashboard + settings server at http://127.0.0.1:4759
  - event log: direct sqlite inserts into blink_data.db (same schema/events
    as the old C-exe + log_event.py pipeline, so analyze.py still works)

Run:  python blink.py [--cam N]
Stop: dashboard -> Stop app, or Ctrl+C.
"""

import argparse
import bisect
import collections
import ctypes
import json
import logging
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
import tkinter as tk

import urllib.parse
import webbrowser
import zipfile
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "blink_data.db")
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")
STATE_PATH = os.path.join(BASE_DIR, "study_state.txt")
ERRORS_LOG = os.path.join(BASE_DIR, "errors.log")
APP_LOG = os.path.join(BASE_DIR, "blink.log")
DASHBOARD_HTML = os.path.join(BASE_DIR, "dashboard.html")
WORKER_PATH = os.path.join(BASE_DIR, "camera_worker.py")

HOST, PORT = "127.0.0.1", 4759
CUE_STALE_S = 200
PROTOCOL_VERSION = "blinkpy-7day"
SUMMARY_PATH = os.path.join(BASE_DIR, "summary.txt")
DONE_PATH = os.path.join(BASE_DIR, "summary_sent.txt")

BASELINE_DAYS = 1        # days with no fade
STUDY_DAYS = 7           # popup appears on this day
MIN_TICKS_PER_DAY = 30   # shorter runs don't count as a day
TICKS_BEFORE_POPUP = 60  # use on day 7 before asking

# ------------------------------------------------------------- settings ---
DEFAULT_CONFIG = {
    "fade_in_ms": 400,        # cue fade-in time
    "hold_ms": 1000,          # cue fully-covered hold
    "fade_out_ms": 600,       # cue fade-out time
    "interval_s": 60,         # seconds between ticks (no bounds)
    "mega_min_min": 45,       # mega-blink interval range, minutes
    "mega_max_min": 60,
    "mega_duration_s": 10,    # mega total duration, seconds
    "camera_enabled": True,
}

CONFIG = {}
CONFIG_LOCK = threading.Lock()


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    try:
        with open(CONFIG_PATH) as f:
            cfg.update(json.load(f))
    except (OSError, ValueError):
        pass
    # sanity: numbers must be positive; mega range ordered
    for k in ("fade_in_ms", "fade_out_ms", "interval_s",
              "mega_min_min", "mega_max_min", "mega_duration_s"):
        try:
            cfg[k] = float(cfg[k])
        except (TypeError, ValueError):
            cfg[k] = DEFAULT_CONFIG[k]
        if cfg[k] <= 0:
            cfg[k] = DEFAULT_CONFIG[k]
    cfg["hold_ms"] = max(0.0, float(cfg.get("hold_ms", DEFAULT_CONFIG["hold_ms"])))
    if cfg["mega_min_min"] > cfg["mega_max_min"]:
        cfg["mega_min_min"], cfg["mega_max_min"] = \
            cfg["mega_max_min"], cfg["mega_min_min"]
    cfg["camera_enabled"] = bool(cfg.get("camera_enabled", True))
    return cfg


def save_config(cfg):
    try:
        with open(CONFIG_PATH, "w") as f:
            json.dump(cfg, f, indent=2)
    except OSError:
        pass


def get_cfg(key):
    with CONFIG_LOCK:
        return CONFIG[key]


# ------------------------------------------------------------------ db ----
def init_db():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id  TEXT PRIMARY KEY,
            started_at  REAL NOT NULL,
            mode        TEXT NOT NULL,
            notes       TEXT
        );
        CREATE TABLE IF NOT EXISTS events (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id  TEXT    NOT NULL,
            ts          REAL    NOT NULL,
            event_type  TEXT    NOT NULL,
            ear_value   REAL,
            confidence  TEXT,
            detail      TEXT,
            FOREIGN KEY(session_id) REFERENCES sessions(session_id)
        );
    """)
    conn.commit()
    conn.close()


def db_exec(sql, args=()):
    conn = sqlite3.connect(DB_PATH, timeout=10)
    try:
        conn.execute(sql, args)
        conn.commit()
    finally:
        conn.close()


SESSION_ID = f"app-{int(time.time())}"

def log_event(event_type, detail=None, ear=None, confidence=None):
    try:
        db_exec(
            "INSERT INTO events (session_id, ts, event_type, ear_value,"
            " confidence, detail) VALUES (?, ?, ?, ?, ?, ?)",
            (SESSION_ID, time.time(), event_type, ear, confidence, detail))
        log.info("event: %s", event_type)
    except Exception as e:
        add_error(f"db insert failed ({event_type}): {e}")


def count_recent_events(event_types, window_s):
    try:
        conn = sqlite3.connect(DB_PATH, timeout=5)
        cur = conn.execute(
            "SELECT COUNT(*) FROM events WHERE ts > ? AND event_type IN (%s)"
            % ",".join("?" * len(event_types)),
            (time.time() - window_s, *event_types)
        )
        n = cur.fetchone()[0]
        conn.close()
        return n
    except Exception:
        return -1


# ---------------------------------------------------------------- state ---
STATE = {
    "started": time.time(),
    "cam": {},                 # last status dict from camera_worker
    "frame": None,             # (seq, jpeg_bytes, debug_jpeg_bytes, ts)
    "errors": collections.deque(maxlen=50),
    "locked": False,
    "manual_pause": False,
    "overlay_visible": False,
    "stop_requested": False,
}

def add_error(msg):
    line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
    STATE["errors"].append(line)
    try:
        with open(ERRORS_LOG, "a") as f:
            f.write(line + "\n")
    except OSError:
        pass
    log.error(msg)

_handlers = [logging.FileHandler(APP_LOG, encoding="utf-8")]
if sys.stderr is not None:          # None under pythonw.exe
    _handlers.append(logging.StreamHandler())
logging.basicConfig(level=logging.INFO, handlers=_handlers,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("blink")

MUTEX_NAME = "Global\\BlinkStudySingleInstance"
_mutex_handle = None

def acquire_instance_lock():
    """Named mutex — the real single-instance guard. The HTTP port alone
    does NOT work on Windows (SO_REUSEADDR allows duplicate binds)."""
    global _mutex_handle
    if sys.platform != "win32":
        return True
    _mutex_handle = ctypes.windll.kernel32.CreateMutexW(None, False, MUTEX_NAME)
    if not _mutex_handle:
        return False
    return ctypes.windll.kernel32.GetLastError() != 183  # ERROR_ALREADY_EXISTS

def is_locked():
    """True when the workstation is locked (Windows only; False elsewhere)."""
    if sys.platform != "win32":
        return False
    try:
        u = ctypes.windll.user32
        h = u.OpenInputDesktop(0, False, 0x0001)
        if not h:
            return False
        buf = ctypes.create_unicode_buffer(256)
        needed = ctypes.c_ulong(0)
        u.GetUserObjectInformationW(h, 2, buf,
                                    ctypes.sizeof(buf), ctypes.byref(needed))
        u.CloseDesktop(h)
        return buf.value.strip().lower() != "default"
    except Exception:
        return False

# ------------------------------------------------------------ 7-day study --
def _query(sql, args=()):
    conn = sqlite3.connect(DB_PATH, timeout=10)
    try:
        return conn.execute(sql, args).fetchall()
    finally:
        conn.close()

def ticks_by_date():
    """{'YYYY-MM-DD': number of cue/sham ticks} for this study only."""
    return dict(_query(
        "SELECT date(ts, 'unixepoch', 'localtime'), COUNT(*) FROM events"
        " WHERE event_type IN ('cue', 'sham') AND detail = ? GROUP BY 1",
        (PROTOCOL_VERSION,)))


def study_day():
    """1 on the first day of use; only days with real use move it on."""
    today = datetime.now().strftime("%Y-%m-%d")
    return 1 + sum(1 for d, n in ticks_by_date().items()
                   if d < today and n >= MIN_TICKS_PER_DAY)

def build_summary():
    ticks = _query(
        "SELECT ts, event_type FROM events WHERE event_type IN ('cue', 'sham')"
        " AND detail = ? ORDER BY ts", (PROTOCOL_VERSION,))
    blinks = [r[0] for r in _query(
        "SELECT ts FROM events WHERE event_type = 'blink' ORDER BY ts")]

    def count(a, b):
        return bisect.bisect_right(blinks, b) - bisect.bisect_right(blinks, a)

    lines = [f"Days used: {len(ticks_by_date())}", f"System: {sys.platform}"]
    for kind, label in (("sham", "No fade (days 1-2)"),
                        ("cue", "Fade (day 3 on)")):
        # only ticks where the camera saw a blink in the 30 s beforehand
        seen = [t for t, k in ticks if k == kind and count(t - 30, t)]
        total = sum(1 for _, k in ticks if k == kind)
        if not seen:
            lines.append(f"{label}: no blink data ({total} ticks)")
            continue
        hit = sum(1 for t in seen if count(t, t + 2))
        rate = sum(count(t, t + 60) for t in seen) / len(seen)
        lines.append(
            f"{label}: blinked within 2 s {100 * hit / len(seen):.0f}%, "
            f"about {rate:.1f} blinks/min ({len(seen)} of {total} ticks)")
    return "\n".join(lines)

def export_results():
    """Export study data and supporting files to blink_results.zip."""
    zip_path = os.path.join(BASE_DIR, "blink_results.zip")

    summary = build_summary()
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        f.write(summary + "\n")

    # Make a consistent SQLite backup, even while the app is running.
    backup_path = os.path.join(BASE_DIR, "blink_data_export.db")
    src = sqlite3.connect(DB_PATH, timeout=10)
    dst = sqlite3.connect(backup_path)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    try:
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.write(backup_path, "blink_data.db")
            for path in (CONFIG_PATH, SUMMARY_PATH, ERRORS_LOG, APP_LOG):
                if os.path.isfile(path):
                    z.write(path, os.path.basename(path))
    finally:
        try:
            os.remove(backup_path)
        except OSError:
            pass

    log.info("Study results exported: %s", zip_path)
    return zip_path

def mailto_link():
    recipient = "buildsgordon@gmail.com"
    subject = "Blink Study Results"
    body = (
        "Hi Gordon,\n\n"
        "I've completed the 7-day blink study!\n\n"
        "Please find my blink_results.zip attached.\n\n"
        "Study questions:\n\n"
        "1. How much did it interrupt your work? (1 = not at all, 10 = constantly):\n\n"
        "2. How likely are you to keep using a free version? (1-10):\n\n"
        "3. Did your eyes feel better, the same or worse?\n\n"
        "4. Glasses, contacts or neither?\n\n"
        "Email, only if you want one launch notice (optional):\n\n"
    )
    return (
        f"mailto:{recipient}"
        f"?subject={urllib.parse.quote(subject)}"
        f"&body={urllib.parse.quote(body)}"
    )

QUESTIONS = """
1. How much did it interrupt your work? (1 = not at all, 10 = constantly):
2. How likely are you to keep using a free version? (1-10):
3. Did your eyes feel better, the same or worse?:
4. Glasses, contacts or neither?:
Email, only if you want one launch notice (optional):
"""

_popup = None
def show_popup(root):
    global _popup
    if _popup is not None and _popup.winfo_exists():
        return
    try:
        export_results()
    except Exception as e:
        add_error(f"results export failed: {e}")

    win = _popup = tk.Toplevel(root)
    win.title("Blink study: 7 days done")
    win.attributes("-topmost", True)

    tk.Label(win, justify="left", text=(
        "Thank you! Click 'Open Email & Folder' below.\n"
        "Your email client will open addressed to buildsgordon@gmail.com with the questions.\n"
        "Please attach blink_results.zip from the folder that opens and hit send!"
    )).pack(padx=12, pady=8)

    status = tk.Label(win, text=f"Saved zip to {BASE_DIR}")
    status.pack(pady=4)

    def open_email_and_folder():
        # Open the folder containing blink_results.zip across Windows, macOS, and Linux
        try:
            zip_path = os.path.join(BASE_DIR, "blink_results.zip")
            if sys.platform == "win32":
                subprocess.Popen(["explorer", "/select,", zip_path])
            elif sys.platform == "darwin":
                subprocess.Popen(["open", "-R", zip_path])
            else:
                subprocess.Popen(["xdg-open", BASE_DIR])
        except Exception as e:
            add_error(f"folder open failed: {e}")

        # Open default email client with pre-filled subject and questions
        webbrowser.open(mailto_link())
        try:
            with open(DONE_PATH, "w", encoding="utf-8") as f:
                f.write(datetime.now().isoformat())
            status.config(text="Email draft and folder opened! Don't forget to attach blink_results.zip.")
        except OSError as e:
            add_error(f"done save failed: {e}")

    tk.Button(win, text="Open Email & Folder", command=open_email_and_folder).pack(side="left", padx=12, pady=8)
    tk.Button(win, text="Close", command=win.destroy).pack(side="right", padx=12, pady=8)
    log.info("7-day popup shown")


# ------------------------------------------------------- study scheduler --
def now_ms():
    return int(time.time() * 1000)


def rand_range(lo, span):
    import random
    return lo + random.randrange(span)


class StudyScheduler:
    """Silent baseline then fades + fixed-interval ticks + mega-blink, all driven by
    tkinter after() callbacks on the main thread."""

    def __init__(self, root, overlay):
        self.root = root
        self.overlay = overlay
        self.enabled = True          # manual pause flag (dashboard)
        self.block_on = None         # True once fades have started
        self.next_tick_ms = 0
        self.tick_id = None
        self.mega_id = None
        self.popup_date = None
        self._update_phase()

    def _update_phase(self):
        on = study_day() > BASELINE_DAYS
        if on != self.block_on:
            self.block_on = on
            log_event("block_on" if on else "block_off", PROTOCOL_VERSION)

    def _save(self):
        try:                         # dashboard reads this file's age
            with open(STATE_PATH, "w") as f:
                f.write(f"{1 if self.block_on else 0} 0 {self.next_tick_ms}\n")
        except OSError:
            pass

    def maybe_popup(self):
        today = datetime.now().strftime("%Y-%m-%d")
        if (self.popup_date == today or os.path.exists(DONE_PATH)
                or study_day() < STUDY_DAYS
                or ticks_by_date().get(today, 0) < TICKS_BEFORE_POPUP):
            return
        self.popup_date = today      # once a day until they press Copy
        show_popup(self.root)

    # ---- cue timing helpers ---------------------------------------------
    def cue_timings(self):
        return (get_cfg("fade_in_ms"), get_cfg("hold_ms"),
                get_cfg("fade_out_ms"))

    def mega_timings(self):
        fi = get_cfg("fade_in_ms")
        fo = get_cfg("fade_out_ms")
        hold = max(0.0, get_cfg("mega_duration_s") * 1000 - fi - fo)
        return fi, hold, fo

    def paused(self):
        return STATE["locked"] or STATE["manual_pause"] or not self.enabled

    # ---- timers -----------------------------------------------------------
    def arm_tick(self):
        if self.tick_id is not None:
            self.root.after_cancel(self.tick_id)
            self.tick_id = None
        if self.paused():
            return
        interval_ms = int(get_cfg("interval_s") * 1000)
        self.tick_id = self.root.after(interval_ms, self.on_tick)

    def arm_mega(self):
        if self.mega_id is not None:
            self.root.after_cancel(self.mega_id)
            self.mega_id = None
        lo = get_cfg("mega_min_min") * 60 * 1000
        hi = get_cfg("mega_max_min") * 60 * 1000
        delay = rand_range(int(lo), max(1, int(hi - lo) + 1))
        self.mega_id = self.root.after(delay, self.on_mega)

    def pause_all(self):
        for attr in ("tick_id", "mega_id"):
            tid = getattr(self, attr)
            if tid is not None:
                self.root.after_cancel(tid)
                setattr(self, attr, None)
        self.overlay.hide()

    def resume_all(self):
        self.arm_tick()
        self.arm_mega()

    def on_tick(self):
        self.tick_id = None
        if self.paused():
            return
        self.arm_tick()          # re-arm first so an error can't stop ticks
        self._update_phase()
        if self.block_on:
            fi, hold, fo = self.cue_timings()
            total = fi + hold + fo
            if self.overlay.show(fi, hold, fo):
                log_event("cue", PROTOCOL_VERSION)
            else:
                log_event("sham", PROTOCOL_VERSION)
                add_error("overlay show failed — logged sham")
        else:
            log_event("sham", PROTOCOL_VERSION)
        self.next_tick_ms = now_ms() + int(get_cfg("interval_s") * 1000)
        self._save()
        self.maybe_popup()

    def on_mega(self):
        self.mega_id = None
        self.arm_mega()          # always re-arm first — schedule never dies
        if self.paused() or not self.block_on:
            return
        if self.overlay.visible():
            return               # don't stack on a regular cue
        fi, hold, fo = self.mega_timings()
        if self.overlay.show(fi, hold, fo):
            log_event("mega", "blinkpy-mega")
        else:
            add_error("mega overlay show failed")


# ------------------------------------------------------------- monitors ---
def enable_dpi_awareness():
    """Windows: get real pixel coordinates when monitors are scaled
    differently. Must run before tk.Tk()."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _monitors_windows():
    from ctypes import wintypes
    found = []
    proc_type = ctypes.WINFUNCTYPE(
        wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC,
        ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)

    def cb(_mon, _dc, rect, _data):
        r = rect.contents
        found.append((r.left, r.top, r.right - r.left, r.bottom - r.top))
        return True

    ctypes.windll.user32.EnumDisplayMonitors(None, None, proc_type(cb), 0)
    return found


def _monitors_mac():
    class CGRect(ctypes.Structure):
        _fields_ = [(n, ctypes.c_double) for n in ("x", "y", "w", "h")]

    cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/"
                     "CoreGraphics")
    cg.CGDisplayBounds.restype = CGRect
    cg.CGDisplayBounds.argtypes = [ctypes.c_uint32]
    ids = (ctypes.c_uint32 * 16)()
    n = ctypes.c_uint32()
    cg.CGGetActiveDisplayList(16, ids, ctypes.byref(n))
    rects = [cg.CGDisplayBounds(ids[i]) for i in range(n.value)]
    return [(int(r.x), int(r.y), int(r.w), int(r.h)) for r in rects]


def _monitors_x11():
    out = subprocess.run(["xrandr", "--listmonitors"], capture_output=True,
                         text=True, timeout=2).stdout
    pat = r"(\d+)/\d+x(\d+)/\d+\+(-?\d+)\+(-?\d+)"
    return [(int(x), int(y), int(w), int(h))
            for w, h, x, y in re.findall(pat, out)]


def list_monitors(root):
    """[(x, y, width, height)] for every screen; primary screen if the
    platform query fails. Called per cue, so plugging/unplugging works."""
    try:
        if sys.platform == "win32":
            found = _monitors_windows()
        elif sys.platform == "darwin":
            found = _monitors_mac()
        else:
            found = _monitors_x11()
        if found:
            return found
    except Exception as e:
        log.warning("monitor query failed: %s", e)
    return [(0, 0, root.winfo_screenwidth(), root.winfo_screenheight())]


# ----------------------------------------------------------------- cue ----
class Overlay:
    """Fullscreen black fade via one topmost, translucent tkinter window
    per monitor. Alpha animates 0 -> 1 -> hold -> 0."""

    def __init__(self, root):
        self.root = root
        self.wins = []
        self._anim_id = None
        self._done = None

    def visible(self):
        return any(w.winfo_exists() for w in self.wins)

    def hide(self):
        if self._anim_id is not None:
            self.root.after_cancel(self._anim_id)
            self._anim_id = None
        for win in self.wins:
            try:
                win.destroy()
            except tk.TclError:
                pass
        self.wins = []
        self._done = None

    def show(self, fade_in_ms, hold_ms, fade_out_ms, on_done=None):
        self.hide()
        for x, y, w, h in list_monitors(self.root):
            win = tk.Toplevel(self.root)
            self.wins.append(win)
            win.overrideredirect(True)
            win.attributes("-topmost", True)
            try:
                win.attributes("-alpha", 0.0)
                win.attributes("-disabled", True)   # click-through (Windows)
            except tk.TclError:
                pass
            # "+-1920+0" (not "-1920+0") places a screen left of primary
            win.geometry(f"{w}x{h}+{x}+{y}")
            win.configure(bg="black")
            win.update_idletasks()
        self._done = on_done

        total = fade_in_ms + hold_ms + fade_out_ms
        if total <= 0:
            self.hide()
            return False
        t0 = time.monotonic()
        span_in = max(1.0, fade_in_ms)
        span_out = max(1.0, fade_out_ms)

        def step():
            if not self.visible():
                return
            el = (time.monotonic() - t0) * 1000.0
            if el <= fade_in_ms:
                a = el / span_in
            elif el <= fade_in_ms + hold_ms:
                a = 1.0
            elif el < total:
                a = 1.0 - (el - fade_in_ms - hold_ms) / span_out
            else:
                self.hide()
                if self._done:
                    self._done()
                return
            try:
                for win in self.wins:
                    win.attributes("-alpha", max(0.0, min(1.0, a)))
            except tk.TclError:
                return
            self._anim_id = self.root.after(16, step)

        self._anim_id = self.root.after(16, step)
        return True


# ------------------------------------------------------------ camera sup ---
class CameraSupervisor:
    """Owns the camera_worker child process + its output queue."""

    def __init__(self, cam_index):
        self.cam_index = cam_index
        self.proc = None
        self.q = None
        self.ctx = None
        self.last_spawn = 0.0
        self.started_once = False

    def start(self):
        if self.proc is not None and self.proc.is_alive():
            return
        if time.time() - self.last_spawn < 5:
            return                      # don't crash-loop
        import multiprocessing as mp
        if self.ctx is None:
            self.ctx = mp.get_context("spawn")
            self.q = self.ctx.Queue(maxsize=30)
            threading.Thread(target=self._drain, daemon=True).start()
        self.last_spawn = time.time()
        self.proc = self.ctx.Process(
            target=_worker_entry,
            args=(self.cam_index, DB_PATH, SESSION_ID, ERRORS_LOG, self.q),
            daemon=True)
        try:
            self.proc.start()
            self.started_once = True
        except Exception as e:
            add_error(f"camera worker spawn failed: {e}")
            self.proc = None

    def stop(self, reason=""):
        p = self.proc
        self.proc = None
        if p is not None and p.is_alive():
            if reason:
                log_event("stop")
            p.terminate()
            p.join(timeout=3)
            if p.is_alive():
                p.kill()
                p.join(timeout=2)

    def _drain(self):
        while True:
            try:
                msg = self.q.get(timeout=0.5)
            except Exception:
                continue
            kind = msg[0]
            if kind == "frame":
                STATE["frame"] = msg[1:]
            elif kind == "status":
                STATE["cam"] = msg[1]

    def watchdog_tick(self):
        """Called every 5 s: keep the worker alive iff camera enabled and
        workstation unlocked."""
        want = get_cfg("camera_enabled") and not STATE["locked"]
        if want:
            self.start()
        elif self.proc is not None:
            self.stop()


def _worker_entry(cam_index, db_path, session_id, errors_path, q):
    import camera_worker
    camera_worker.run(cam_index, db_path, session_id, errors_path, q)


CAM = None   # set in main()


# ------------------------------------------------------------- dashboard --
def tail_file(path, n=10):
    try:
        with open(path, "r", errors="replace") as f:
            return f.readlines()[-n:]
    except OSError:
        return []


def build_status():
    cam = STATE["cam"] or {}
    frame = STATE["frame"]
    now = time.time()
    recent_blinks = 0
    bt = cam.get("blink_times") or []
    recent_blinks = sum(1 for t in bt if t > now - 60)

    problems = []
    if STATE["locked"]:
        problems.append("workstation locked — capture paused")
    if get_cfg("camera_enabled"):
        if not cam.get("cam_open"):
            problems.append("camera not open")
        elif cam.get("last_frame_ts") and now - cam["last_frame_ts"] > 5:
            problems.append("camera stalled (>5 s no frames)")
        if not cam.get("face") and now - STATE["started"] > 15:
            problems.append("no face detected")
    ticks = count_recent_events(["cue", "sham"], 90)
    if ticks == 0:
        problems.append("no cue/sham events logged in last 90 s")

    return {
        "ok": len(problems) == 0,
        "problems": problems,
        "errors": list(STATE["errors"])[-10:],
        "uptime_s": int(now - STATE["started"]),
        "camera": {
            "enabled": get_cfg("camera_enabled"),
            "index": cam.get("cam_index"),
            "width": cam.get("cam_w"), "height": cam.get("cam_h"),
            "target_fps": 15,
            "open": bool(cam.get("cam_open")),
        },
        "capture": {
            "frames": cam.get("frames", 0),
            "proc_fps": round(cam.get("proc_fps", 0.0), 1),
            "last_frame_ago_s": round(now - cam["last_frame_ts"], 1)
                                if cam.get("last_frame_ts") else None,
        },
        "face": {"detected": bool(cam.get("face")),
                 "ear": round(cam.get("ear", 0.0), 3)},
        "blinks": {
            "total": cam.get("blink_count", 0),
            "last_ago_s": round(now - cam["last_blink_ts"], 1)
                          if cam.get("last_blink_ts") else None,
            "per_min_60s": recent_blinks,
        },
        "study": {
            "paused": STATE["manual_pause"] or STATE["locked"],
            "manual_pause": STATE["manual_pause"],
            "locked": STATE["locked"],
            "interval_s": get_cfg("interval_s"),
            "ticks_90s": ticks,
            "state_file_age_s": _state_age(),
            "app_errors": tail_file(ERRORS_LOG, 5),
        },
        "streaming": frame is not None,
        "session_id": SESSION_ID,
        "time": datetime.now().isoformat(timespec="seconds"),
    }


def _state_age():
    try:
        return round(time.time() - os.path.getmtime(STATE_PATH), 1)
    except OSError:
        return None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        log.debug("http: " + fmt, *args)

    def _send(self, code, body, ctype):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj), "application/json")

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            try:
                with open(DASHBOARD_HTML, "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            except OSError:
                self._send(500, "dashboard.html missing", "text/plain")
        elif path == "/status":
            self._json(build_status())
        elif path == "/config":
            with CONFIG_LOCK:
                self._json(dict(CONFIG))
        elif path == "/stream":
            self._stream(debug=False)
        elif path == "/stream_debug":
            self._stream(debug=True)
        else:
            self._send(404, "not found", "text/plain")

    def do_POST(self):
        path = self.path.split("?")[0]
        if path == "/api/settings":
            self._handle_settings()
        elif path == "/api/pause":
            self._handle_pause()
        elif path == "/api/stop":
            STATE["stop_requested"] = True
            self._json({"ok": True})
        else:
            self._send(404, "not found", "text/plain")

    def _handle_pause(self):
        # tkinter is not thread-safe — flag it; check_stop() applies on
        # the main thread within ~0.5 s
        STATE["pause_pending"] = not STATE["manual_pause"]
        self._json({"ok": True, "paused": STATE["pause_pending"]})

    def _handle_settings(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
        except (ValueError, OSError):
            self._json({"ok": False, "error": "bad json"}, 400)
            return
        new_cfg = load_config()          # start from persisted+defaults
        new_cfg.update({k: v for k, v in body.items()
                        if k in DEFAULT_CONFIG})
        # validate: timings > 0 (hold may be 0), mega range ordered
        ok = True
        for k in ("fade_in_ms", "fade_out_ms", "interval_s",
                  "mega_min_min", "mega_max_min", "mega_duration_s"):
            try:
                v = float(new_cfg[k])
            except (TypeError, ValueError):
                ok = False
                break
            if v <= 0:
                ok = False
                break
            new_cfg[k] = v
        try:
            new_cfg["hold_ms"] = max(0.0, float(new_cfg["hold_ms"]))
        except (TypeError, ValueError):
            ok = False
        if not isinstance(new_cfg.get("camera_enabled"), bool):
            new_cfg["camera_enabled"] = bool(new_cfg.get("camera_enabled"))
        if ok and new_cfg["mega_min_min"] > new_cfg["mega_max_min"]:
            new_cfg["mega_min_min"], new_cfg["mega_max_min"] = \
                new_cfg["mega_max_min"], new_cfg["mega_min_min"]
        if not ok:
            self._json({"ok": False, "error": "invalid values"}, 400)
            return
        with CONFIG_LOCK:
            CONFIG.clear()
            CONFIG.update(new_cfg)
        save_config(new_cfg)
        # live-apply: watchdog() re-arms mega once on the main thread;
        # tick picks up interval on next fire; camera toggle likewise
        STATE["rearm_mega"] = True
        STATE["rearm_tick"] = True
        self._json({"ok": True, "config": new_cfg})

    def _stream(self, debug):
        self.send_response(200)
        self.send_header("Content-Type",
                         "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        last_seq = -1
        try:
            while not STATE["stop_requested"]:
                frame = STATE["frame"]
                if frame is not None:
                    seq, jpg, dbg = frame
                    data = dbg if (debug and dbg) else jpg
                    if seq != last_seq and data:
                        last_seq = seq
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n")
                        self.wfile.write(data)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                time.sleep(0.05)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


SCHEDULER = None   # set in main()


# ----------------------------------------------------------------- main ---
def main():
    global SCHEDULER, CAM, PORT

    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=1,
                    help="camera index (default: 1 = SK-C201; no fallback)")
    ap.add_argument("--popup", action="store_true",
                    help="preview the 7-day popup now")
    ap.add_argument("--port", type=int, default=PORT,
                    help=f"dashboard port (default: {PORT})")
    ap.add_argument("--test", action="store_true",
        help="accelerated end-to-end study test"
    )
    args = ap.parse_args()
    PORT = args.port

    if not acquire_instance_lock():
        print("another blink.py is already running — exiting", file=sys.stderr)
        return 0

    init_db()
    try:
        db_exec("INSERT INTO sessions (session_id, started_at, mode, notes)"
                " VALUES (?, ?, ?, ?)",
                (SESSION_ID, time.time(), "WEBCAM", "blink.py"))
    except Exception as e:
        add_error(f"session insert failed: {e}")
    log_event("start")

    with CONFIG_LOCK:
        CONFIG.update(load_config())
    if args.test:
        global BASELINE_DAYS, STUDY_DAYS, MIN_TICKS_PER_DAY, TICKS_BEFORE_POPUP
        BASELINE_DAYS = 0
        STUDY_DAYS = 1
        MIN_TICKS_PER_DAY = 1
        TICKS_BEFORE_POPUP = 3
        CONFIG["interval_s"] = 5

    save_config(CONFIG)

    enable_dpi_awareness()
    root = tk.Tk()
    root.withdraw()
    root.title("blink")

    overlay = Overlay(root)
    SCHEDULER = StudyScheduler(root, overlay)
    CAM = CameraSupervisor(args.cam)

    # ---- HTTP server -----------------------------------------------------
    try:
        server = ThreadingHTTPServer((HOST, PORT), Handler)
    except OSError:
        print(f"port {PORT} already in use — another blink.py is running.",
              file=sys.stderr)
        root.destroy()
        return 1
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log.info("dashboard live at http://%s:%d", HOST, PORT)

    # ---- periodic tasks on the main thread -------------------------------
    def poll_lock():
        locked = is_locked()
        if locked != STATE["locked"]:
            STATE["locked"] = locked
            if locked:
                CAM.stop()
                SCHEDULER.pause_all()
                log_event("locked")
                log.info("workstation locked — camera stopped, cue paused")
            else:
                SCHEDULER.resume_all()
                log_event("unlock")
                log.info("workstation unlocked — resuming")
        root.after(2000, poll_lock)

    def watchdog():
        if STATE.pop("rearm_mega", False):
            SCHEDULER.arm_mega()
        CAM.watchdog_tick()
        root.after(5000, watchdog)

    def check_stop():
        pending = STATE.pop("pause_pending", None)
        if pending is not None:
            STATE["manual_pause"] = pending
            if pending:
                SCHEDULER.pause_all()
            else:
                SCHEDULER.resume_all()
            log_event("pause" if pending else "resume")
        if STATE.pop("rearm_tick", False):
            SCHEDULER.arm_tick()
        if STATE["stop_requested"]:
            root.destroy()
            return
        root.after(500, check_stop)

    if args.popup:
        show_popup(root)
    poll_lock()
    watchdog()
    check_stop()
    SCHEDULER.arm_tick()
    SCHEDULER.arm_mega()

    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        STATE["stop_requested"] = True
        CAM.stop()
        try:
            server.shutdown()
            server.server_close()
        except Exception:
            pass
        log_event("stop")
        log.info("blink.py exiting")
    return 0


if __name__ == "__main__":
    sys.exit(main())
