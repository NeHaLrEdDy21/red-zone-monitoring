"""
╔══════════════════════════════════════════════════════════════╗
║   RED ZONE MONITORING SYSTEM (RZMS) - Python + YOLOv8       ║
║   Stack: Python 3.10+ | YOLOv8 | OpenCV | NumPy             ║
║   Run:   python rzms.py                                      ║
╚══════════════════════════════════════════════════════════════╝

INSTALL (run once):
    pip install ultralytics opencv-python numpy

MOBILE CAMERA SETUP (USB wire):
    Android → install "DroidCam" app on phone + DroidCam Windows client
              plug phone via USB → it appears as camera index 1
    iPhone  → install "EpocCam" app on phone + EpocCam Windows driver
              plug phone via USB → it appears as camera index 1
    Then set camera_sources = [0, 1] in CFG below.
"""

import cv2
import numpy as np
import time
import datetime
import csv
import os
import threading
import winsound
from ultralytics import YOLO
from dataclasses import dataclass
from typing import List, Tuple, Optional

# ─────────────────────────────────────────────────────────────
# CONFIG  ← change these if needed
# ─────────────────────────────────────────────────────────────
CFG = {
    "model":          "yolov8n.pt",   # auto-downloads on first run (~6MB)
    "camera_sources": [0, 2],         # CAM1=webcam(0), CAM2=mobile via USB(2)
    "cam_labels":     ["WEBCAM", "MOBILE"],
    "confidence":     0.45,
    "iou":            0.45,
    "alert_cooldown": 3.0,            # seconds between repeated alerts
    "dwell_limit":    30,             # seconds before dwell alert fires
    "log_file":       "rzms_alerts.csv",
    "mirror":         True,
}

# Colors (BGR)
C = {
    "zone_fill":   (0,   0,   180),
    "zone_border": (0,   0,   255),
    "safe_box":    (0,   200, 0),
    "breach_box":  (0,   0,   255),
    "text_white":  (255, 255, 255),
    "yellow":      (0,   200, 220),
}

# ─────────────────────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────────────────────
@dataclass
class Alert:
    alert_id:   int
    ts:         str
    track_id:   int
    confidence: float
    zone_name:  str
    event_type: str = "ZONE_BREACH"

@dataclass
class TrackedPerson:
    track_id:      int
    bbox:          Tuple[int,int,int,int]
    confidence:    float
    in_zone:       bool            = False
    entry_time:    Optional[float] = None
    dwell_alerted: bool            = False

# ─────────────────────────────────────────────────────────────
# CAMERA STREAM  (background thread — non-blocking reads)
# ─────────────────────────────────────────────────────────────
class CameraStream:
    def __init__(self, src: int, label: str):
        self.src    = src
        self.label  = label
        self.opened = False
        self._cap   = None
        self._frame = None
        self._ret   = False
        self._lock  = threading.Lock()
        self._running = False

    def start(self):
        self._cap = cv2.VideoCapture(self.src, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            self._cap = cv2.VideoCapture(self.src)
        if not self._cap.isOpened():
            print(f"  WARNING: Could not open {self.label} (index {self.src})")
            return False
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
        # warm up before starting read thread
        time.sleep(1.5)
        for _ in range(30):
            self._cap.read()
        self._running = True
        self.opened   = True
        threading.Thread(target=self._loop, daemon=True).start()
        print(f"  {self.label} (index {self.src}) opened ✓")
        return True

    def _loop(self):
        while self._running:
            ret, frame = self._cap.read()
            with self._lock:
                self._ret   = ret
                self._frame = frame

    def read(self):
        with self._lock:
            if self._frame is None:
                return False, None
            return self._ret, self._frame.copy()

    def stop(self):
        self._running = False
        if self._cap:
            self._cap.release()

# ─────────────────────────────────────────────────────────────
# ZONE
# ─────────────────────────────────────────────────────────────
class Zone:
    def __init__(self, name="RESTRICTED ZONE"):
        self.name   = name
        self.points: List[Tuple[int,int]] = []
        self.active = False

    def add_point(self, x, y):  self.points.append((x, y))

    def close(self):
        if len(self.points) >= 3:
            self.active = True
            return True
        return False

    def clear(self):
        self.points = []
        self.active = False

    def contains(self, x, y):
        if not self.active or len(self.points) < 3:
            return False
        poly = np.array(self.points, dtype=np.int32)
        return cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0

    def draw(self, frame, breaching=False):
        if not self.points:
            return
        pts   = np.array(self.points, dtype=np.int32)
        color = (0,0,255) if breaching else (0,0,220)

        if self.active:
            overlay = frame.copy()
            cv2.fillPoly(overlay, [pts], C["zone_fill"])
            cv2.addWeighted(overlay, 0.30 if breaching else 0.18,
                            frame, 0.70 if not breaching else 0.82, 0, frame)
            cv2.polylines(frame, [pts], True, color, 3 if breaching else 2, cv2.LINE_AA)
        else:
            for i in range(1, len(self.points)):
                cv2.line(frame, self.points[i-1], self.points[i], C["yellow"], 2)

        for i, p in enumerate(self.points):
            cv2.circle(frame, p, 7, color, -1)
            cv2.circle(frame, p, 7, (255,255,255), 1)
            cv2.putText(frame, str(i+1), (p[0]+10, p[1]-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1, cv2.LINE_AA)

        if self.active and len(self.points) >= 3:
            cx = int(np.mean([p[0] for p in self.points]))
            cy = int(np.mean([p[1] for p in self.points]))
            label = f"  {self.name}  "
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(frame, (cx-lw//2-4, cy-lh-8), (cx+lw//2+4, cy+6), (40,20,20), -1)
            cv2.rectangle(frame, (cx-lw//2-4, cy-lh-8), (cx+lw//2+4, cy+6), color, 1)
            cv2.putText(frame, label, (cx-lw//2, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2, cv2.LINE_AA)

# ─────────────────────────────────────────────────────────────
# ALERT LOGGER
# ─────────────────────────────────────────────────────────────
class AlertLogger:
    def __init__(self, path):
        self.path    = path
        self.alerts: List[Alert] = []
        self.count   = 0
        self._last:  dict = {}
        self._lock   = threading.Lock()
        if not os.path.exists(path):
            with open(path, 'w', newline='') as f:
                csv.writer(f).writerow(
                    ["alert_id","timestamp","track_id","confidence","zone","event_type"])

    def try_alert(self, track_id, confidence, zone_name, event_type="ZONE_BREACH"):
        now = time.time()
        key = f"{track_id}_{zone_name}"
        with self._lock:
            if now - self._last.get(key, 0) < CFG["alert_cooldown"]:
                return None
            self._last[key] = now
            self.count += 1
            ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            a  = Alert(self.count, ts, track_id,
                       round(confidence*100, 1), zone_name, event_type)
            self.alerts.append(a)
            with open(self.path, 'a', newline='') as f:
                csv.writer(f).writerow(
                    [a.alert_id, a.ts, a.track_id,
                     a.confidence, a.zone_name, a.event_type])
            return a

    def recent(self, n=5):
        return self.alerts[-n:][::-1]

# ─────────────────────────────────────────────────────────────
# HUD
# ─────────────────────────────────────────────────────────────
class HUD:
    F = cv2.FONT_HERSHEY_SIMPLEX

    def header(self, frame, mode, fps, persons, in_zone, alerts, cam_idx, cam_label):
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0,0), (w,42), (10,14,20), -1)
        cv2.rectangle(frame, (0,42), (w,43), (48,54,61), -1)
        cv2.rectangle(frame, (8,7), (80,36), (0,0,180), -1)
        cv2.putText(frame, "RZMS", (14,29), self.F, 0.65, (255,255,255), 2, cv2.LINE_AA)
        mcol = (0,200,50) if "DETECT" in mode else \
               (0,200,220) if "DRAW" in mode else (120,130,140)
        cv2.putText(frame, mode, (90,28), self.F, 0.55, mcol, 1, cv2.LINE_AA)
        stats = f"CAM{cam_idx+1}:{cam_label}  FPS:{fps:.0f}  PERSONS:{persons}  IN ZONE:{in_zone}  ALERTS:{alerts}"
        (sw,_),_ = cv2.getTextSize(stats, self.F, 0.46, 1)
        cv2.putText(frame, stats, (w-sw-10,28), self.F, 0.46, (160,170,180), 1, cv2.LINE_AA)

    def cam_tabs(self, frame, active_cam, streams):
        """Camera switcher tab strip just below the header bar."""
        TAB_W, TAB_H = 170, 24
        Y0 = 44
        for i, s in enumerate(streams):
            x0       = i * (TAB_W + 2)
            is_active = (i == active_cam)
            bg     = (0, 100, 180) if is_active else (22, 26, 34)
            border = (0, 160, 255) if is_active else (50, 55, 65)
            dot_col = (0, 220, 80) if s.opened else (80, 80, 100)
            cv2.rectangle(frame, (x0, Y0), (x0+TAB_W, Y0+TAB_H), bg, -1)
            cv2.rectangle(frame, (x0, Y0), (x0+TAB_W, Y0+TAB_H), border, 1)
            # status dot
            cv2.circle(frame, (x0+10, Y0+12), 4, dot_col, -1)
            # label
            txt = f"CAM {i+1}  {s.label}"
            cv2.putText(frame, txt, (x0+20, Y0+17), self.F, 0.40,
                        (255,255,255) if is_active else (110,110,120), 1, cv2.LINE_AA)
            # key hint
            hint = f"[{i+1}]"
            (hw,_),_ = cv2.getTextSize(hint, self.F, 0.35, 1)
            cv2.putText(frame, hint, (x0+TAB_W-hw-6, Y0+17), self.F, 0.35,
                        (180,220,255) if is_active else (60,60,70), 1, cv2.LINE_AA)

    def instructions(self, frame, zone_active, drawing):
        h, w = frame.shape[:2]
        if drawing:
            lines = ["[CLICK] Add point","[C] Close zone","[R] Reset"]
        elif not zone_active:
            lines = ["[D] Draw zone","[1]/[2] Switch cam","[Q] Quit"]
        else:
            lines = ["[SPACE] Start/Stop","[D] Redraw zone",
                     "[R] Reset zone","[1]/[2] Switch cam","[Q] Quit"]
        y = h - 10 - len(lines)*22
        cv2.rectangle(frame, (6, y-10), (240, h-4), (10,14,20), -1)
        cv2.rectangle(frame, (6, y-10), (240, h-4), (48,54,61), 1)
        for i, line in enumerate(lines):
            cv2.putText(frame, line, (14, y+i*22),
                        self.F, 0.46, (160,170,180), 1, cv2.LINE_AA)

    def alert_log(self, frame, alerts):
        if not alerts: return
        h, w = frame.shape[:2]
        px = w - 320
        panel_h = len(alerts)*38 + 20
        y0 = 72
        cv2.rectangle(frame, (px, y0), (w-6, y0+panel_h), (10,14,20), -1)
        cv2.rectangle(frame, (px, y0), (w-6, y0+panel_h), (60,20,20), 1)
        cv2.putText(frame, "ALERT LOG", (px+8, y0+18), self.F, 0.44, (100,100,220), 1, cv2.LINE_AA)
        for i, a in enumerate(alerts):
            y = y0 + 32 + i*38
            cv2.putText(frame, f"#{a.alert_id}  {a.event_type}  [{a.zone_name}]",
                        (px+8,y), self.F, 0.40, (80,80,255), 1, cv2.LINE_AA)
            cv2.putText(frame, f"Track:{a.track_id}  Conf:{a.confidence}%  {a.ts[11:]}",
                        (px+8,y+15), self.F, 0.37, (160,160,160), 1, cv2.LINE_AA)

    def breach_banner(self, frame):
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0,0), (w,h), (0,0,220), 6)
        txt = "!! ZONE BREACH DETECTED !!"
        (bw,bh),_ = cv2.getTextSize(txt, self.F, 1.0, 3)
        bx = (w-bw)//2
        cv2.rectangle(frame, (bx-12,h//2-42), (bx+bw+12,h//2+20), (0,0,180), -1)
        cv2.rectangle(frame, (bx-12,h//2-42), (bx+bw+12,h//2+20), (0,0,255), 2)
        cv2.putText(frame, txt, (bx, h//2), self.F, 1.0, (255,255,255), 3, cv2.LINE_AA)

    def draw_person(self, frame, p: TrackedPerson):
        x1,y1,x2,y2 = p.bbox
        col   = (0,0,255) if p.in_zone else (0,200,0)
        thick = 3 if p.in_zone else 2
        cv2.rectangle(frame, (x1,y1), (x2,y2), col, thick)
        label = f"{'BREACH' if p.in_zone else 'PERSON'} #{p.track_id} {p.confidence*100:.0f}%"
        (lw,lh),_ = cv2.getTextSize(label, self.F, 0.52, 1)
        cv2.rectangle(frame, (x1,y1-lh-10), (x1+lw+8,y1), col, -1)
        cv2.putText(frame, label, (x1+4,y1-5), self.F, 0.52, (255,255,255), 1, cv2.LINE_AA)
        cx,cy = (x1+x2)//2, (y1+y2)//2
        cv2.circle(frame, (cx,cy),  5, col,        -1)
        cv2.circle(frame, (cx,y2),  5, (255,180,0),-1)
        if p.in_zone and p.entry_time:
            dwell = time.time() - p.entry_time
            dcol  = (0,80,255) if dwell > CFG["dwell_limit"] else (180,180,180)
            cv2.putText(frame, f"Dwell:{dwell:.0f}s", (x1+4,y2+18),
                        self.F, 0.45, dcol, 1, cv2.LINE_AA)

    def no_signal(self, frame, label):
        h, w = frame.shape[:2]
        txt = f"NO SIGNAL  —  {label}"
        (tw,_),_ = cv2.getTextSize(txt, self.F, 0.9, 2)
        cv2.putText(frame, txt, ((w-tw)//2, h//2),
                    self.F, 0.9, (55,55,70), 2, cv2.LINE_AA)
        sub = "Connect camera and restart, or change camera_sources in CFG"
        (sw,_),_ = cv2.getTextSize(sub, self.F, 0.42, 1)
        cv2.putText(frame, sub, ((w-sw)//2, h//2+36),
                    self.F, 0.42, (45,45,60), 1, cv2.LINE_AA)

# ─────────────────────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────────────────────
class RZMSApp:
    def __init__(self):
        print("="*60)
        print("  RED ZONE MONITORING SYSTEM — YOLOv8 + OpenCV")
        print("="*60)
        print(f"  Model    : {CFG['model']}")
        for i, (src, lbl) in enumerate(zip(CFG["camera_sources"], CFG["cam_labels"])):
            print(f"  CAM {i+1}    : {lbl}  (index {src})")
        print(f"  Log file : {CFG['log_file']}")
        print("="*60)
        print("  Loading YOLOv8 model...")
        self.model  = YOLO(CFG["model"])
        self.logger = AlertLogger(CFG["log_file"])
        self.hud    = HUD()

        n = len(CFG["camera_sources"])
        self.streams      = [CameraStream(CFG["camera_sources"][i],
                                          CFG["cam_labels"][i]) for i in range(n)]
        self.zones        = [Zone(f"ZONE {i+1}") for i in range(n)]
        self.tracks       = [{} for _ in range(n)]
        self.banner_until = [0.0] * n

        self.active_cam = 0
        self.detecting  = [False] * n   # per-camera, so both can detect simultaneously
        self.drawing    = False
        self.fps        = 0.0
        self._ft        = time.time()
        self._ff        = 0
        print("  Model loaded ✓")
        print("\n  CONTROLS:")
        print("  [1] / [2]  Switch between Camera 1 / Camera 2")
        print("  [D]        Draw restricted zone for active camera")
        print("  [C]        Close polygon  (or right-click)")
        print("  [SPACE]    Start / Stop detection")
        print("  [R]        Reset active zone")
        print("  [Q]        Quit\n")

    def run(self):
        print("  Opening cameras (please wait ~3 seconds)...")
        for s in self.streams:
            s.start()

        if not self.streams[0].opened:
            print("ERROR: Primary camera (CAM1) could not open. Aborting.")
            return

        win = "RZMS - Red Zone Monitor"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1280, 720)
        cv2.setMouseCallback(win, self._mouse)

        blank = np.zeros((720, 1280, 3), dtype=np.uint8)

        while True:
            ci   = self.active_cam
            s    = self.streams[ci]
            zone = self.zones[ci]

            if s.opened:
                ret, frame = s.read()
            else:
                ret, frame = False, None

            if not ret or frame is None or cv2.mean(frame)[0] < 1.0:
                frame = blank.copy()
                self.hud.no_signal(frame, s.label)
                persons, in_zone = [], []
            else:
                if CFG["mirror"]:
                    frame = cv2.flip(frame, 1)

                # FPS
                self._ff += 1
                now = time.time()
                if now - self._ft >= 1.0:
                    self.fps = self._ff / (now - self._ft)
                    self._ff = 0
                    self._ft = now

                persons = self._detect(frame, ci) if (self.detecting[ci] and zone.active) else []
                in_zone = [p for p in persons if p.in_zone]

                zone.draw(frame, breaching=len(in_zone) > 0)
                for p in persons:
                    self.hud.draw_person(frame, p)

                if len(in_zone) > 0 or time.time() < self.banner_until[ci]:
                    self.hud.breach_banner(frame)
                    if len(in_zone) > 0:
                        self.banner_until[ci] = time.time() + 1.5

            mode = ("DETECTING" if self.detecting[ci]
                    else ("DRAWING ZONE" if self.drawing else "IDLE"))
            self.hud.header(frame, mode, self.fps,
                            len(persons), len(in_zone),
                            self.logger.count, ci, s.label)
            self.hud.cam_tabs(frame, self.active_cam, self.streams)
            self.hud.instructions(frame, zone.active, self.drawing)
            self.hud.alert_log(frame, self.logger.recent(4))

            cv2.imshow(win, frame)

            key = cv2.waitKey(1) & 0xFF
            if   key == ord('q'):  break
            elif key == ord('1'):  self._switch_cam(0)
            elif key == ord('2'):  self._switch_cam(1)
            elif key == ord('d'):  self._start_draw()
            elif key == ord('c'):  self._close_zone()
            elif key == ord('r'):  self._reset()
            elif key == ord(' '):  self._toggle_detect()

        for s in self.streams:
            s.stop()
        cv2.destroyAllWindows()
        print(f"\n  Done. Total alerts: {self.logger.count}")
        print(f"  Alerts saved to   : {CFG['log_file']}")

    def _detect(self, frame, ci):
        zone   = self.zones[ci]
        tracks = self.tracks[ci]
        results = self.model.track(
            frame,
            persist = True,
            conf    = CFG["confidence"],
            iou     = CFG["iou"],
            classes = [0],
            tracker = "bytetrack.yaml",
            verbose = False
        )
        persons = []
        if results[0].boxes is None:
            return persons

        for box in results[0].boxes:
            if box.id is None:
                continue
            tid  = int(box.id.item())
            conf = float(box.conf.item())
            x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
            cx,cy = (x1+x2)//2, (y1+y2)//2

            inside = zone.contains(cx, cy) or zone.contains(cx, y2)
            prev   = tracks.get(tid)
            was_inside = prev.in_zone if prev else False

            p = TrackedPerson(tid, (x1,y1,x2,y2), conf, inside)

            if inside:
                p.entry_time    = prev.entry_time    if (prev and prev.entry_time) else time.time()
                p.dwell_alerted = prev.dwell_alerted if prev else False

                if not was_inside:
                    a = self.logger.try_alert(tid, conf, zone.name, "ZONE_BREACH")
                    if a:
                        print(f"  BREACH #{a.alert_id} | CAM{ci+1} | Track:{tid} | Conf:{a.confidence}% | {a.ts}")
                        self._beep()

                if p.entry_time and not p.dwell_alerted:
                    if time.time() - p.entry_time >= CFG["dwell_limit"]:
                        a = self.logger.try_alert(tid, conf, zone.name, "DWELL_EXCEEDED")
                        if a:
                            p.dwell_alerted = True
                            print(f"  DWELL  #{a.alert_id} | CAM{ci+1} | Track:{tid} | {a.ts}")
                            self._beep()

            tracks[tid] = p
            persons.append(p)

        active_ids = {p.track_id for p in persons}
        self.tracks[ci] = {k:v for k,v in tracks.items() if k in active_ids}
        return persons

    def _switch_cam(self, idx):
        if idx == self.active_cam:
            return
        self.drawing    = False   # stop drawing on switch, but keep detecting running
        self.active_cam = idx
        state = "DETECTING" if self.detecting[idx] else "IDLE"
        print(f"  Switched to CAM{idx+1} ({self.streams[idx].label}) — {state}")

    def _mouse(self, event, x, y, flags, param):
        if not self.drawing:
            return
        zone = self.zones[self.active_cam]
        if event == cv2.EVENT_LBUTTONDOWN:
            zone.add_point(x, y)
            print(f"  + Point {len(zone.points)}: ({x}, {y})")
        elif event == cv2.EVENT_RBUTTONDOWN:
            self._close_zone()

    def _start_draw(self):
        if not self.streams[self.active_cam].opened:
            print(f"  CAM{self.active_cam+1} is not available.")
            return
        self.detecting[self.active_cam] = False
        self.drawing   = True
        self.zones[self.active_cam].clear()
        print(f"  Draw mode ON — CAM{self.active_cam+1} — click to place points, [C] to close")

    def _close_zone(self):
        zone = self.zones[self.active_cam]
        if zone.close():
            self.drawing = False
            print(f"  Zone closed ✓  ({len(zone.points)} points)  Press [SPACE] to detect")
        else:
            print("  Need at least 3 points first")

    def _reset(self):
        self.zones[self.active_cam].clear()
        self.tracks[self.active_cam] = {}
        self.drawing                    = False
        self.detecting[self.active_cam] = False
        print(f"  CAM{self.active_cam+1} zone reset.")

    def _toggle_detect(self):
        if not self.zones[self.active_cam].active:
            print("  Draw a zone first! Press [D]")
            return
        self.detecting[self.active_cam] = not self.detecting[self.active_cam]
        state = "STARTED" if self.detecting[self.active_cam] else "STOPPED"
        print(f"  Detection {state} on CAM{self.active_cam+1}")

    def _beep(self):
        def _play():
            winsound.Beep(1000, 800)
        threading.Thread(target=_play, daemon=True).start()


# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    RZMSApp().run()
