#!/usr/bin/env python3
"""Gesture bridge: detects wave/point/hands_up from skeleton tracking data.

Subscribes to gk/body/tracking (5Hz), maintains per-track rolling windows of
joint positions, and publishes gk/body/gesture on detection with per-track
per-gesture cooldown.

Joint coordinate convention (Kinect v2 world space, meters):
  X = left/right (positive = right from sensor's POV)
  Y = up/down (positive = UP — this is world-space, not image-space)
  Z = depth (positive = away from sensor)

So wrist_above_shoulder means wrist.y > shoulder.y.

Expected skeleton format in pose.skeleton list — each joint is a dict:
  {"name": "wrist_right", "x": 0.12, "y": 0.45, "z": 1.8, "confidence": 0.9}

If skeleton is empty or joints are missing, all gesture checks are skipped for
that frame (resilient to partial skeleton).
"""

from __future__ import annotations

import logging
import math
import pathlib
import sys
import time
from collections import deque
from typing import Optional

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from glados_kinect.bus import MqttBus
from glados_kinect.config import MqttConfig
from glados_kinect.topics import TOPICS

_LOG = logging.getLogger(__name__)

# Rolling window duration: keep 3s at 5Hz = ~15 frames
_WINDOW_S = 3.0
_TRACK_HZ = 5.0
_WINDOW_MAXLEN = int(_WINDOW_S * _TRACK_HZ) + 5  # slight margin

# Stale track cleanup: remove tracks not seen for > 10s
_STALE_TRACK_S = 10.0

# Per-track per-gesture cooldown
_COOLDOWN_S = 3.0

# Wave detection parameters
_WAVE_WINDOW_S = 1.5       # oscillation window
_WAVE_MIN_REVERSALS = 2    # direction reversals in X within window

# Point detection parameters
_POINT_FOREARM_RATIO = 0.7   # elbow-wrist / shoulder-elbow must exceed this
_POINT_VERTICAL_SLACK = 0.3  # wrist vertical offset allowed (fraction of upper-arm)
_POINT_HOLD_S = 0.5          # sustained duration


def _ts() -> float:
    return time.time()


def _joint(skeleton: list[dict], name: str) -> Optional[dict]:
    """Return a joint dict by name from a skeleton list, or None if absent."""
    for j in skeleton:
        if j.get("name") == name:
            return j
    return None


def _dist3(a: dict, b: dict) -> float:
    dx = float(a["x"]) - float(b["x"])
    dy = float(a["y"]) - float(b["y"])
    dz = float(a["z"]) - float(b["z"])
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _detect_wave(frames: deque, now: float) -> bool:
    """
    Wave: wrist raised above shoulder (y > shoulder.y in world space) AND
    >= WAVE_MIN_REVERSALS X-axis direction reversals within WAVE_WINDOW_S.
    Checks right wrist first, then left wrist.
    """
    for side in ("right", "left"):
        wrist_name = f"wrist_{side}"
        shoulder_name = f"shoulder_{side}"

        # Collect recent frames within the wave window
        cutoff = now - _WAVE_WINDOW_S
        recent = [f for f in frames if f["ts"] >= cutoff]
        if len(recent) < 4:
            continue

        # Check that wrist is consistently above shoulder
        raised_count = 0
        wrist_x_series = []
        for frame in recent:
            sk = frame.get("skeleton", [])
            w = _joint(sk, wrist_name)
            s = _joint(sk, shoulder_name)
            if w is None or s is None:
                continue
            if float(w["y"]) > float(s["y"]):
                raised_count += 1
            wrist_x_series.append(float(w["x"]))

        if raised_count < max(2, len(recent) // 2):
            continue

        if len(wrist_x_series) < 4:
            continue

        # Count direction reversals in the X series
        reversals = 0
        prev_dir = 0
        for i in range(1, len(wrist_x_series)):
            delta = wrist_x_series[i] - wrist_x_series[i - 1]
            if abs(delta) < 0.01:  # ignore sub-centimeter noise
                continue
            cur_dir = 1 if delta > 0 else -1
            if prev_dir != 0 and cur_dir != prev_dir:
                reversals += 1
            prev_dir = cur_dir

        if reversals >= _WAVE_MIN_REVERSALS:
            return True

    return False


def _detect_point(frames: deque, now: float) -> bool:
    """
    Point: elbow-to-wrist distance > 0.7 × upper-arm (shoulder-to-elbow),
    wrist approximately at shoulder height (±0.3 × upper-arm length vertically),
    sustained for >= POINT_HOLD_S.
    """
    cutoff = now - _POINT_HOLD_S
    recent = [f for f in frames if f["ts"] >= cutoff]
    if not recent:
        return False

    # All recent frames must satisfy the condition
    for side in ("right", "left"):
        wrist_name = f"wrist_{side}"
        elbow_name = f"elbow_{side}"
        shoulder_name = f"shoulder_{side}"

        sustained = 0
        checked = 0
        for frame in recent:
            sk = frame.get("skeleton", [])
            w = _joint(sk, wrist_name)
            e = _joint(sk, elbow_name)
            s = _joint(sk, shoulder_name)
            if w is None or e is None or s is None:
                continue
            checked += 1
            upper_arm = _dist3(s, e)
            forearm = _dist3(e, w)
            if upper_arm < 0.05:  # degenerate joint data
                continue
            extended = forearm > _POINT_FOREARM_RATIO * upper_arm
            slack = _POINT_VERTICAL_SLACK * upper_arm
            wrist_near_shoulder_height = abs(float(w["y"]) - float(s["y"])) <= slack
            if extended and wrist_near_shoulder_height:
                sustained += 1

        if checked > 0 and sustained >= checked:
            return True

    return False


def _detect_hands_up(frames: deque) -> bool:
    """
    Hands up: both wrists above head (wrist.y > head.y in world space).
    Only needs to be true for the most recent frame.
    """
    if not frames:
        return False
    frame = frames[-1]
    sk = frame.get("skeleton", [])

    head = _joint(sk, "head")
    if head is None:
        # Try spine_shoulder as a fallback reference for "above head"
        head = _joint(sk, "spine_shoulder")
    if head is None:
        return False

    wrist_r = _joint(sk, "wrist_right")
    wrist_l = _joint(sk, "wrist_left")
    if wrist_r is None or wrist_l is None:
        return False

    head_y = float(head["y"])
    return float(wrist_r["y"]) > head_y and float(wrist_l["y"]) > head_y


class GestureBridge:
    def __init__(self) -> None:
        self._bus = MqttBus(MqttConfig(), "gesture")
        # per track_id: deque of {"ts": float, "skeleton": list}
        self._windows: dict[str, deque] = {}
        # per track_id: last seen ts (for stale cleanup)
        self._last_seen: dict[str, float] = {}
        # cooldown: {(track_id, gesture): last_published_ts}
        self._cooldown: dict[tuple[str, str], float] = {}

        # point hold: track when a point was first detected per track/side
        # (handled implicitly by the window-based check)

    def _get_window(self, track_id: str) -> deque:
        if track_id not in self._windows:
            self._windows[track_id] = deque(maxlen=_WINDOW_MAXLEN)
        return self._windows[track_id]

    def _cleanup_stale(self, now: float) -> None:
        stale = [tid for tid, ts in self._last_seen.items() if (now - ts) > _STALE_TRACK_S]
        for tid in stale:
            self._windows.pop(tid, None)
            self._last_seen.pop(tid, None)
            # clean cooldown entries for this track
            keys = [k for k in self._cooldown if k[0] == tid]
            for k in keys:
                del self._cooldown[k]

    def _cooldown_ok(self, track_id: str, gesture: str, now: float) -> bool:
        key = (track_id, gesture)
        last = self._cooldown.get(key, 0.0)
        return (now - last) >= _COOLDOWN_S

    def _emit(self, track_id: str, gesture: str, confidence: float, now: float) -> None:
        self._cooldown[(track_id, gesture)] = now
        self._bus.publish_json(
            TOPICS["gesture"],
            {
                "type": "gesture.v1",
                "ts": now,
                "source": "gesture-bridge",
                "gesture": gesture,
                "confidence": confidence,
                "track_id": track_id,
            },
        )
        _LOG.info("gesture detected: %s track=%s conf=%.2f", gesture, track_id, confidence)

    def on_tracking(self, event: dict) -> None:
        now = _ts()

        target = event.get("target") or {}
        track_id = str(target.get("id") or target.get("track_id") or "").strip()
        if not track_id:
            return

        confidence = float(target.get("confidence") or 0.0)
        if confidence < 0.2:
            return

        pose = event.get("pose") or {}
        skeleton = pose.get("skeleton") or []

        # Always record the frame (even with empty skeleton) to keep timing
        window = self._get_window(track_id)
        window.append({"ts": now, "skeleton": skeleton})
        self._last_seen[track_id] = now

        # If skeleton is empty, nothing to detect
        if not skeleton:
            return

        self._cleanup_stale(now)

        # --- Hands up (single-frame check, highest confidence) ---
        if self._cooldown_ok(track_id, "hands_up", now):
            try:
                if _detect_hands_up(window):
                    self._emit(track_id, "hands_up", 0.90, now)
                    return  # one gesture per frame
            except Exception:
                pass

        # --- Wave ---
        if self._cooldown_ok(track_id, "wave", now):
            try:
                if _detect_wave(window, now):
                    self._emit(track_id, "wave", 0.85, now)
                    return
            except Exception:
                pass

        # --- Point ---
        if self._cooldown_ok(track_id, "point", now):
            try:
                if _detect_point(window, now):
                    self._emit(track_id, "point", 0.75, now)
            except Exception:
                pass

    def run(self) -> None:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        if not self._bus.connect():
            self._bus.connect_async()
        self._bus.loop_start()
        self._bus.subscribe_json(TOPICS["tracking"], self.on_tracking)
        _LOG.info("gesture_bridge started, subscribing to %s", TOPICS["tracking"])
        self._bus.loop_forever()


def main() -> None:
    GestureBridge().run()


if __name__ == "__main__":
    main()
