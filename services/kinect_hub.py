#!/usr/bin/env python3
"""Kinect body hub with MQTT, identity lock, and debug UI."""

from __future__ import annotations

import argparse
from collections import deque
import ctypes
import importlib.util
import json
import os
import pathlib
import platform
import sys
import threading
import time
from typing import Optional

import cv2
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, Response, StreamingResponse

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from glados_kinect.bus import MqttBus
from glados_kinect.config import BodyConfig, MqttConfig
from glados_kinect.kinect_sources import Track, make_source
from glados_kinect.tracking_core import SingleTargetTracker, TrackingDebug
from glados_kinect.topics import TOPICS

app = FastAPI()

_lock = threading.Lock()
_running = False
_last_frame = None
_last_tracks: list[Track] = []
_last_source_name = "none"
_look_mode = "default"
_lock_identity: Optional[str] = None
_lock_until = 0.0
_identity_to_track: dict[str, str] = {}
_last_target_id = ""
_bus: Optional[MqttBus] = None
_cfg = BodyConfig()
_source = None
_fallback_camera_index = 0
_source_note = ""
_last_seen_source = "none"
_last_seen_ts = 0.0
_servo_stub = {
    "enabled": True,
    "pan_deg": 90.0,
    "tilt_deg": 90.0,
    "target_xy": [0, 0],
    "command_xy": [0, 0],
    "error_xy": [0.0, 0.0],
    "updated_ts": 0.0,
}
_servo_last_update_ts = 0.0
_servo_cmd_xy_f = [0.0, 0.0]
_overlay = {
    "target": True,
    "boxes": True,
    "detector_boxes": True,
    "track_ids": True,
    "center_crosshair": True,
    "servo_vector": True,
    "pi_crop": False,
}
_preview_max_width = 1280
_preview_cfg = {"max_fps": 6.0, "grayscale": False}
_pi_feed_cfg = {"max_fps": 4.0, "width_ratio": 0.55, "target_y_ratio": 0.30}
_pi_feed_runtime = {"state": "search", "width_ratio": 0.90, "lost_since": 0.0}
_pi_debug_cfg = {"enabled": False, "max_fps": 4.0, "overlay": True}
_real_fps_ema = 0.0
_preview_fps_ema = 0.0
_pi_feed_fps_ema = 0.0
_pi_debug_fps_ema = 0.0
_last_capture_ts = 0.0
_last_preview_ts = 0.0
_last_pi_preview_ts = 0.0
_last_pi_debug_ts = 0.0
_perf_lock = threading.Lock()
_perf_breakdown = {
    "capture_read_ms": 0.0,
    "tracker_update_ms": 0.0,
    "tracker_detect_ms": 0.0,
    "tracker_detect_p50_ms": 0.0,
    "tracker_detect_p95_ms": 0.0,
    "tracker_gate_rank_ms": 0.0,
    "tracker_depth_fusion_ms": 0.0,
    "tracker_motion_ms": 0.0,
    "publish_ms": 0.0,
    "draw_ms": 0.0,
    "jpeg_preview_ms": 0.0,
    "jpeg_pi_ms": 0.0,
    "draw_pi_debug_ms": 0.0,
    "jpeg_pi_debug_ms": 0.0,
}
_detect_history_ms = deque(maxlen=180)
_tracker = SingleTargetTracker()
_tracking_debug = TrackingDebug()
_face_hint = {"ts": 0.0, "bbox_xyxy": [], "center_xy": [], "name": "", "confidence": 0.0}
_pi_face_state = {
    "ts": 0.0,
    "name": "",
    "confidence": 0.0,
    "expression": "",
    "expression_confidence": 0.0,
    "expression_stale": False,
    "expression_observed_ts": 0.0,
}
_capture_buf_lock = threading.Lock()
_capture_latest_frame = None
_capture_latest_tracks: list[Track] = []
_capture_latest_depth = None
_capture_latest_seq = 0
_last_pi_crop_xyxy = [0, 0, 0, 0]
_pi_debug_rect_f = [0.0, 0.0, 0.0, 0.0]
_identity_profiles_path = pathlib.Path(__file__).resolve().parents[1] / "config" / "identities.json"
_enrolled_identities: set[str] = set()
_active_identities: dict[str, float] = {}
_identity_candidate = {"name": "", "since_ts": 0.0, "confidence": 0.0}
_last_unknown_pub_ts = 0.0
_identity_active_hold_s = float(os.getenv("GK_IDENTITY_ACTIVE_HOLD_S", "7200") or "7200")
_identity_candidate_stable_s = float(os.getenv("GK_IDENTITY_CANDIDATE_STABLE_S", "0.8") or "0.8")
_identity_unknown_cooldown_s = float(os.getenv("GK_IDENTITY_UNKNOWN_COOLDOWN_S", "8.0") or "8.0")
_identity_samples_root = pathlib.Path(__file__).resolve().parents[1] / "data" / "identity_samples"
_enroll = {
    "state": "idle",
    "name": "",
    "requested_ts": 0.0,
    "confirmed_ts": 0.0,
    "sample_target": 8,
    "sample_count": 0,
    "last_sample_ts": 0.0,
    "samples_dir": "",
    "prompt": "",
}


def _ts() -> float:
    return time.time()


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _perf_set(name: str, value_ms: float) -> None:
    with _perf_lock:
        old = float(_perf_breakdown.get(name, 0.0))
        _perf_breakdown[name] = (value_ms if old <= 0 else ((0.85 * old) + (0.15 * value_ms)))


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    if q <= 0:
        return float(min(values))
    if q >= 100:
        return float(max(values))
    s = sorted(float(v) for v in values)
    rank = ((len(s) - 1) * q) / 100.0
    lo = int(rank)
    hi = min(lo + 1, len(s) - 1)
    frac = rank - lo
    return (s[lo] * (1.0 - frac)) + (s[hi] * frac)


def _publish_status(state: str) -> None:
    if _bus is None:
        return
    _bus.publish_json(
        TOPICS["body_status"],
        {
            "type": "body_status.v1",
            "ts": _ts(),
            "source": _cfg.source_name,
            "state": state,
            "video_source": _last_source_name,
            "mode": _current_mode(),
        },
    )


def _current_mode() -> str:
    if _last_source_name == "kinect_v2":
        return "kinect"
    if _last_source_name == "opencv_webcam":
        return "fallback_cam"
    return "idle"


def _load_identity_profiles() -> None:
    global _enrolled_identities
    try:
        if not _identity_profiles_path.exists():
            _identity_profiles_path.parent.mkdir(parents=True, exist_ok=True)
            _identity_profiles_path.write_text(json.dumps({"enrolled": []}, indent=2), encoding="utf-8")
            _enrolled_identities = set()
            return
        payload = json.loads(_identity_profiles_path.read_text(encoding="utf-8"))
        enrolled = payload.get("enrolled") or []
        if not isinstance(enrolled, list):
            enrolled = []
        _enrolled_identities = {str(v).strip() for v in enrolled if str(v).strip()}
    except Exception:
        _enrolled_identities = set()


def _save_identity_profiles() -> None:
    try:
        _identity_profiles_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"enrolled": sorted(list(_enrolled_identities))}
        _identity_profiles_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        return


def _identity_active_cleanup(now_ts: float) -> None:
    stale = [name for name, ts in _active_identities.items() if (now_ts - float(ts)) > _identity_active_hold_s]
    for name in stale:
        _active_identities.pop(name, None)


def _identity_set_lock(identity: str, ttl_s: float, track_id: str = "track_0") -> None:
    global _lock_identity, _lock_until
    if not identity:
        return
    now_ts = _ts()
    _lock_identity = identity
    _lock_until = now_ts + max(5.0, float(ttl_s))
    _identity_to_track[identity] = track_id
    _active_identities[identity] = now_ts
    _identity_candidate["name"] = ""
    _identity_candidate["since_ts"] = 0.0
    _identity_candidate["confidence"] = 0.0


def _identity_publish_state(identity: str, state: str, extra: Optional[dict] = None) -> None:
    if _bus is None:
        return
    payload = {
        "type": "identity_state.v1",
        "ts": _ts(),
        "source": _cfg.source_name,
        "identity": identity,
        "state": state,
        "ttl_s": int(max(0.0, _lock_until - _ts())) if identity else 0,
    }
    if isinstance(extra, dict):
        payload.update(extra)
    _bus.publish_json(TOPICS["identity_state"], payload)


def _identity_publish_unknown(target: Optional[Track]) -> None:
    global _last_unknown_pub_ts
    if _bus is None or target is None:
        return
    now_ts = _ts()
    if (now_ts - _last_unknown_pub_ts) < _identity_unknown_cooldown_s:
        return
    _last_unknown_pub_ts = now_ts
    _bus.publish_json(
        TOPICS["identity_unknown"],
        {
            "type": "identity_unknown.v1",
            "ts": now_ts,
            "source": _cfg.source_name,
            "track_id": str(target.person_id),
            "bbox_xyxy": list(target.bbox_xyxy) if target.bbox_xyxy else [],
            "confidence": float(target.confidence),
            "hook": "who_is_this",
            "snapshot_url": "/preview.jpg",
        },
    )


def _enroll_publish_state(state: str, reason: str = "") -> None:
    if _bus is None:
        return
    payload = {
        "type": "identity_enroll_state.v1",
        "ts": _ts(),
        "source": _cfg.source_name,
        "name": str(_enroll.get("name") or ""),
        "state": state,
        "prompt": str(_enroll.get("prompt") or ""),
        "progress": int(_enroll.get("sample_count") or 0),
        "target_count": int(_enroll.get("sample_target") or 0),
        "samples_dir": str(_enroll.get("samples_dir") or ""),
    }
    if reason:
        payload["reason"] = reason
    _bus.publish_json(TOPICS["identity_enroll_state"], payload)


def _enroll_start(name: str, sample_count: int = 8) -> None:
    n = str(name or "").strip()
    if not n:
        return
    _enroll["state"] = "pending_consent"
    _enroll["name"] = n
    _enroll["requested_ts"] = _ts()
    _enroll["confirmed_ts"] = 0.0
    _enroll["sample_target"] = int(_clamp(sample_count, 3, 30))
    _enroll["sample_count"] = 0
    _enroll["last_sample_ts"] = 0.0
    _enroll["samples_dir"] = str(_identity_samples_root / n.lower())
    _enroll["prompt"] = (
        f"Understood. Hi {n}. I am going to enroll you so I can remember you. "
        "If that is okay, please give a thumbs up."
    )
    _enroll_publish_state("pending_consent")


def _enroll_confirm() -> None:
    if _enroll.get("state") != "pending_consent":
        return
    _enroll["state"] = "capturing"
    _enroll["confirmed_ts"] = _ts()
    _enroll["prompt"] = f"Thanks. Capturing samples for {_enroll.get('name')}. Please hold still briefly."
    _enroll_publish_state("capturing")


def _enroll_cancel(reason: str = "cancelled") -> None:
    _enroll["state"] = "idle"
    _enroll["prompt"] = ""
    _enroll_publish_state("cancelled", reason=reason)


def _capture_reader_loop() -> None:
    global _capture_latest_frame, _capture_latest_tracks, _capture_latest_depth, _capture_latest_seq
    while True:
        with _lock:
            running = _running
            source = _source
        if not running or source is None:
            time.sleep(0.05)
            continue
        t0 = _ts()
        frame, raw_tracks = source.read()
        _perf_set("capture_read_ms", (_ts() - t0) * 1000.0)
        if frame is None:
            time.sleep(0.002)
            continue
        depth_frame = None
        try:
            depth_frame = source.read_depth()
        except Exception:
            depth_frame = None
        with _capture_buf_lock:
            _capture_latest_frame = frame
            _capture_latest_tracks = list(raw_tracks or [])
            _capture_latest_depth = depth_frame
            _capture_latest_seq += 1
        time.sleep(0.001)


def _choose_target(tracks: list[Track]) -> Optional[Track]:
    global _lock_identity, _lock_until, _last_target_id
    if not tracks:
        return None

    now = _ts()
    if now > _lock_until:
        _lock_identity = None

    if _lock_identity:
        wanted = _identity_to_track.get(_lock_identity, "")
        if wanted:
            for tr in tracks:
                if tr.person_id == wanted:
                    _last_target_id = tr.person_id
                    return tr
        center = min(tracks, key=lambda t: abs(t.center_xy[0] - 960))
        _identity_to_track[_lock_identity] = center.person_id
        _last_target_id = center.person_id
        return center

    for tr in tracks:
        if tr.person_id == "track_0":
            _last_target_id = tr.person_id
            return tr

    if _last_target_id:
        for tr in tracks:
            if tr.person_id == _last_target_id:
                return tr
    chosen = tracks[0]
    _last_target_id = chosen.person_id
    return chosen


def _publish_tracking(frame, tracks: list[Track]) -> None:
    global _last_seen_source, _last_seen_ts, _lock_identity
    target = _choose_target(tracks)
    if _bus is None or frame is None or target is None:
        return
    now_ts = _ts()
    _identity_active_cleanup(now_ts)
    if _lock_identity and (now_ts > _lock_until):
        _lock_identity = None

    # Discovery policy:
    # - if locked, skip recognition work and keep active identity warm
    # - if unlocked, only accept non-active enrolled identities from face hint
    if _lock_identity:
        _active_identities[_lock_identity] = now_ts
    else:
        hint_name = str((_face_hint or {}).get("name") or "").strip()
        hint_conf = float((_face_hint or {}).get("confidence") or 0.0)
        hint_fresh = (now_ts - float((_face_hint or {}).get("ts", 0.0))) <= 0.8
        active_set = set(_active_identities.keys())
        free_identities = [name for name in sorted(_enrolled_identities) if name not in active_set]
        if free_identities and hint_fresh and hint_name and (hint_conf >= 0.6) and (hint_name in _enrolled_identities):
            if hint_name in active_set:
                pass
            else:
                if _identity_candidate["name"] != hint_name:
                    _identity_candidate["name"] = hint_name
                    _identity_candidate["since_ts"] = now_ts
                    _identity_candidate["confidence"] = hint_conf
                else:
                    _identity_candidate["confidence"] = float(
                        (0.75 * float(_identity_candidate.get("confidence", 0.0))) + (0.25 * hint_conf)
                    )
                    if (now_ts - float(_identity_candidate.get("since_ts") or now_ts)) >= _identity_candidate_stable_s:
                        _identity_set_lock(hint_name, _cfg.lock_ttl_s, track_id=str(target.person_id))
                        _identity_publish_state(hint_name, "locked", {"reason": "discovery_match"})
        else:
            _identity_candidate["name"] = ""
            _identity_candidate["since_ts"] = 0.0
            _identity_candidate["confidence"] = 0.0
            if not free_identities:
                _identity_publish_unknown(target)

    _last_seen_source = "kinect"
    _last_seen_ts = now_ts
    _update_servo_stub(frame, target)
    h, w = frame.shape[:2]
    _bus.publish_json(
        TOPICS["tracking"],
        {
            "type": "tracking.v1",
            "ts": _ts(),
            "source": _cfg.source_name,
            "frame": {"w": int(w), "h": int(h)},
            "target": {
                "track_id": 0,
                "id": target.person_id,
                "center_xy": [int(target.center_xy[0]), int(target.center_xy[1])],
                "depth_m": float(target.depth_m),
                "confidence": float(target.confidence),
                "bbox_xyxy": list(target.bbox_xyxy) if target.bbox_xyxy else [],
            },
            "pose": {"skeleton": [], "facing": "front"},
            "identity": {
                "locked": bool(_lock_identity),
                "label": _lock_identity or "",
                "lock_ttl_s": int(max(0.0, _lock_until - _ts())) if _lock_identity else 0,
            },
            "servo_stub": dict(_servo_stub),
            "tracking_debug": {
                "source_mode": _tracking_debug.source_mode,
                "state": _tracking_debug.state,
                "occluded": bool(_tracking_debug.occluded),
                "predicted": bool(_tracking_debug.predicted),
                "fused_confidence": float(_tracking_debug.fused_confidence),
                "reacquire_reason": _tracking_debug.reacquire_reason,
                "gating_result": _tracking_debug.gating_result,
            },
        },
    )


def _enroll_tick(frame, tracks: list[Track]) -> None:
    if frame is None:
        return
    state = str(_enroll.get("state") or "idle")
    if state != "capturing":
        return
    name = str(_enroll.get("name") or "").strip()
    if not name:
        _enroll_cancel("missing_name")
        return
    target = _choose_target(tracks)
    if target is None:
        return
    now_ts = _ts()
    if (now_ts - float(_enroll.get("last_sample_ts") or 0.0)) < 1.0:
        return
    h, w = frame.shape[:2]
    # Prefer tight face crop for enrollment samples.
    hint_bb = list((_face_hint or {}).get("bbox_xyxy") or [])
    hint_age = now_ts - float((_face_hint or {}).get("ts", 0.0))
    if len(hint_bb) == 4 and hint_age <= 1.2:
        fx1, fy1, fx2, fy2 = [int(v) for v in hint_bb]
        fw = max(2, fx2 - fx1)
        fh = max(2, fy2 - fy1)
        # Add small margin so samples include full head context.
        x1 = int(fx1 - (0.25 * fw))
        y1 = int(fy1 - (0.28 * fh))
        x2 = int(fx2 + (0.25 * fw))
        y2 = int(fy2 + (0.18 * fh))
    elif getattr(target, "bbox_xyxy", None):
        tx1, ty1, tx2, ty2 = [int(v) for v in target.bbox_xyxy]
        tw = max(2, tx2 - tx1)
        th = max(2, ty2 - ty1)
        # Fallback: upper body box -> head-focused crop.
        x1 = int(tx1 + (0.18 * tw))
        x2 = int(tx2 - (0.18 * tw))
        y1 = int(ty1 + (0.02 * th))
        y2 = int(ty1 + (0.42 * th))
    else:
        cx, cy = int(target.center_xy[0]), int(target.center_xy[1])
        bw, bh = int(w * 0.12), int(h * 0.18)
        x1, y1, x2, y2 = cx - bw, cy - bh, cx + bw, cy + int(bh * 0.55)
    x1 = int(_clamp(x1, 0, w - 2))
    y1 = int(_clamp(y1, 0, h - 2))
    x2 = int(_clamp(x2, x1 + 2, w - 1))
    y2 = int(_clamp(y2, y1 + 2, h - 1))
    crop = frame[y1:y2, x1:x2]
    if crop is None or crop.size <= 0:
        return
    sample_dir = pathlib.Path(str(_enroll.get("samples_dir") or "")).resolve()
    sample_dir.mkdir(parents=True, exist_ok=True)
    idx = int(_enroll.get("sample_count") or 0) + 1
    fname = f"{int(now_ts * 1000)}_{idx:02d}.jpg"
    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        return
    (sample_dir / fname).write_bytes(bytes(buf))
    _enroll["sample_count"] = idx
    _enroll["last_sample_ts"] = now_ts
    _enroll_publish_state("capturing")

    if idx >= int(_enroll.get("sample_target") or 8):
        _enrolled_identities.add(name)
        _save_identity_profiles()
        _identity_set_lock(name, _cfg.lock_ttl_s, track_id=str(target.person_id))
        _enroll["state"] = "completed"
        _enroll["prompt"] = f"Enrollment complete. Hi {name}."
        _enroll_publish_state("completed")


def _update_servo_stub(frame, target: Track) -> None:
    global _servo_last_update_ts, _servo_cmd_xy_f
    if frame is None or target is None:
        return
    h, w = frame.shape[:2]
    if w <= 1 or h <= 1:
        return
    tx, ty = int(target.center_xy[0]), int(target.center_xy[1])
    prev_xy = _servo_stub.get("target_xy") or [0, 0]
    prev_ts = float(_servo_last_update_ts or 0.0)
    now_ts = _ts()
    if prev_ts > 0 and prev_xy[0] > 0 and prev_xy[1] > 0:
        dt = max(0.001, now_ts - prev_ts)
        max_jump = 240.0 + (180.0 * dt)
        jump = ((tx - prev_xy[0]) ** 2 + (ty - prev_xy[1]) ** 2) ** 0.5
        # Reject implausible jumps (common with false-positive face fallback).
        if jump > max_jump:
            return
        # Ignore tiny target jitter so pan/tilt doesn't buzz constantly.
        jitter_px_x = max(8, int(w * 0.010))
        jitter_px_y = max(8, int(h * 0.012))
        if abs(tx - int(prev_xy[0])) <= jitter_px_x and abs(ty - int(prev_xy[1])) <= jitter_px_y:
            tx, ty = int(prev_xy[0]), int(prev_xy[1])
    ex = _clamp((tx - (w / 2.0)) / (w / 2.0), -1.0, 1.0)
    ey = _clamp((ty - (h / 2.0)) / (h / 2.0), -1.0, 1.0)
    deadband = 0.07
    ex_cmd = 0.0 if abs(ex) < deadband else ex
    ey_cmd = 0.0 if abs(ey) < deadband else ey

    # Stub mapping only: converts tracking error to would-be pan/tilt commands.
    curr_pan = float(_servo_stub.get("pan_deg", 90.0))
    curr_tilt = float(_servo_stub.get("tilt_deg", 90.0))
    desired_pan = curr_pan if ex_cmd == 0.0 else (90.0 + (ex_cmd * 60.0))
    desired_tilt = curr_tilt if ey_cmd == 0.0 else (90.0 + (ey_cmd * 45.0))
    # Servo hold threshold to avoid tiny 0.1/0.2 degree oscillations.
    if abs(desired_pan - curr_pan) < 0.6:
        desired_pan = curr_pan
    if abs(desired_tilt - curr_tilt) < 0.6:
        desired_tilt = curr_tilt
    dt = max(0.01, min(0.08, now_ts - prev_ts)) if prev_ts > 0 else 0.05
    pan_rate = 120.0  # deg/s
    tilt_rate = 100.0  # deg/s
    max_pan_step = pan_rate * dt
    max_tilt_step = tilt_rate * dt
    pan_deg = curr_pan + _clamp(desired_pan - curr_pan, -max_pan_step, max_pan_step)
    tilt_deg = curr_tilt + _clamp(desired_tilt - curr_tilt, -max_tilt_step, max_tilt_step)
    pan_deg = round(pan_deg * 2.0) / 2.0
    tilt_deg = round(tilt_deg * 2.0) / 2.0

    _servo_stub["pan_deg"] = round(_clamp(pan_deg, 0.0, 180.0), 1)
    _servo_stub["tilt_deg"] = round(_clamp(tilt_deg, 0.0, 180.0), 1)
    _servo_stub["target_xy"] = [tx, ty]
    cmd_x = float((w / 2.0) + (((_servo_stub["pan_deg"] - 90.0) / 60.0) * (w / 2.0)))
    cmd_y = float((h / 2.0) + (((_servo_stub["tilt_deg"] - 90.0) / 45.0) * (h / 2.0)))
    if _servo_cmd_xy_f[0] <= 0 and _servo_cmd_xy_f[1] <= 0:
        _servo_cmd_xy_f = [cmd_x, cmd_y]
    glide = 0.22
    _servo_cmd_xy_f[0] = _servo_cmd_xy_f[0] + ((cmd_x - _servo_cmd_xy_f[0]) * glide)
    _servo_cmd_xy_f[1] = _servo_cmd_xy_f[1] + ((cmd_y - _servo_cmd_xy_f[1]) * glide)
    _servo_stub["command_xy"] = [
        int(_clamp(_servo_cmd_xy_f[0], 0, w - 1)),
        int(_clamp(_servo_cmd_xy_f[1], 0, h - 1)),
    ]
    _servo_stub["error_xy"] = [round(ex_cmd, 3), round(ey_cmd, 3)]
    _servo_stub["updated_ts"] = now_ts
    _servo_last_update_ts = now_ts


def _tick_servo_idle(frame) -> None:
    global _servo_last_update_ts, _servo_cmd_xy_f
    if frame is None:
        return
    h, w = frame.shape[:2]
    now_ts = _ts()
    prev_ts = float(_servo_last_update_ts or 0.0)
    dt = max(0.01, min(0.08, now_ts - prev_ts)) if prev_ts > 0 else 0.05
    curr_pan = float(_servo_stub.get("pan_deg", 90.0))
    curr_tilt = float(_servo_stub.get("tilt_deg", 90.0))
    pan_rate = 40.0
    tilt_rate = 35.0
    pan_deg = curr_pan + _clamp(90.0 - curr_pan, -pan_rate * dt, pan_rate * dt)
    tilt_deg = curr_tilt + _clamp(90.0 - curr_tilt, -tilt_rate * dt, tilt_rate * dt)
    _servo_stub["pan_deg"] = round(pan_deg, 1)
    _servo_stub["tilt_deg"] = round(tilt_deg, 1)
    cmd_x = float((w / 2.0) + (((_servo_stub["pan_deg"] - 90.0) / 60.0) * (w / 2.0)))
    cmd_y = float((h / 2.0) + (((_servo_stub["tilt_deg"] - 90.0) / 45.0) * (h / 2.0)))
    if _servo_cmd_xy_f[0] <= 0 and _servo_cmd_xy_f[1] <= 0:
        _servo_cmd_xy_f = [cmd_x, cmd_y]
    glide = 0.16
    _servo_cmd_xy_f[0] = _servo_cmd_xy_f[0] + ((cmd_x - _servo_cmd_xy_f[0]) * glide)
    _servo_cmd_xy_f[1] = _servo_cmd_xy_f[1] + ((cmd_y - _servo_cmd_xy_f[1]) * glide)
    _servo_stub["command_xy"] = [
        int(_clamp(_servo_cmd_xy_f[0], 0, w - 1)),
        int(_clamp(_servo_cmd_xy_f[1], 0, h - 1)),
    ]
    _servo_stub["updated_ts"] = now_ts
    _servo_last_update_ts = now_ts


def _draw_overlays(frame, tracks: list[Track]):
    if frame is None:
        return frame
    out = frame.copy()
    h, w = out.shape[:2]

    with _lock:
        flags = dict(_overlay)
        target_id = _last_target_id
        servo = dict(_servo_stub)
        debug = _tracking_debug

    if flags.get("center_crosshair", True):
        cx, cy = int(w / 2), int(h / 2)
        cv2.line(out, (cx - 16, cy), (cx + 16, cy), (120, 120, 120), 1)
        cv2.line(out, (cx, cy - 16), (cx, cy + 16), (120, 120, 120), 1)

    if flags.get("target", True):
        for tr in tracks:
            color = (0, 200, 255) if tr.person_id == target_id else (60, 160, 60)
            cv2.circle(out, (int(tr.center_xy[0]), int(tr.center_xy[1])), 12, color, 2)
            if flags.get("boxes", True) and getattr(tr, "bbox_xyxy", None):
                x1, y1, x2, y2 = tr.bbox_xyxy
                bcol = (0, 180, 255) if tr.person_id == target_id else (60, 170, 80)
                cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), bcol, 2)

    if flags.get("track_ids", True):
        for tr in tracks:
            cv2.putText(
                out,
                tr.person_id,
                (int(tr.center_xy[0]) + 8, int(tr.center_xy[1]) - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )

    if flags.get("detector_boxes", True):
        for bb in (debug.detector_boxes_xyxy or []):
            if not isinstance(bb, list) or len(bb) != 4:
                continue
            x1, y1, x2, y2 = [int(v) for v in bb]
            cv2.rectangle(out, (x1, y1), (x2, y2), (180, 90, 255), 1)
            cv2.putText(
                out,
                "person",
                (x1 + 2, max(14, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (200, 120, 255),
                1,
                cv2.LINE_AA,
            )
        sel = debug.detector_selected_xyxy or []
        if isinstance(sel, list) and len(sel) == 4:
            x1, y1, x2, y2 = [int(v) for v in sel]
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(
                out,
                "selected",
                (x1 + 2, max(14, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

    if flags.get("servo_vector", True):
        txy = servo.get("target_xy") or [0, 0]
        cxy = servo.get("command_xy") or [0, 0]
        cx, cy = int(w / 2), int(h / 2)
        tx, ty = int(txy[0]), int(txy[1])
        px, py = int(cxy[0]), int(cxy[1])
        if px > 0 and py > 0:
            cv2.drawMarker(out, (px, py), (255, 170, 70), cv2.MARKER_CROSS, 18, 2)
            if tx > 0 and ty > 0:
                cv2.arrowedLine(out, (px, py), (tx, ty), (255, 150, 0), 2, tipLength=0.2)
            else:
                cv2.arrowedLine(out, (cx, cy), (px, py), (255, 150, 0), 2, tipLength=0.2)
        if tx > 0 and ty > 0:
            cv2.circle(out, (tx, ty), 6, (120, 230, 255), 2)
            cv2.putText(
                out,
                f"pan={servo.get('pan_deg',90):.1f} tilt={servo.get('tilt_deg',90):.1f}",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 200, 120),
                2,
                cv2.LINE_AA,
            )

    if flags.get("pi_crop", True):
        with _lock:
            px1, py1, px2, py2 = [int(v) for v in (_last_pi_crop_xyxy or [0, 0, 0, 0])]
        if px2 > px1 and py2 > py1:
            cv2.rectangle(out, (px1, py1), (px2, py2), (0, 120, 255), 2)
            cv2.putText(
                out,
                "pi crop",
                (px1 + 2, max(14, py1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (0, 120, 255),
                1,
                cv2.LINE_AA,
            )

    cv2.putText(
        out,
        f"tracks={len(tracks)} source={_last_source_name} state={debug.state} mode={debug.source_mode}",
        (10, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    if len(tracks) == 0:
        cv2.putText(
            out,
            "No body track (step back / full upper body in frame)",
            (10, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (140, 200, 255),
            1,
            cv2.LINE_AA,
        )
    else:
        cv2.putText(
            out,
            f"conf={debug.fused_confidence:.2f} gate={debug.gating_result} reacq={debug.reacquire_reason or '-'}",
            (10, 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (170, 210, 255),
            1,
            cv2.LINE_AA,
        )

    return out


def _publish_vision_result(request_id: str, frame, tracks: list[Track]) -> None:
    if _bus is None:
        return
    summary = f"mode={_look_mode}, people={len(tracks)}, source={_last_source_name}"
    _bus.publish_json(
        TOPICS["vision_result"],
        {
            "type": "vision_result.v1",
            "ts": _ts(),
            "source": _cfg.source_name,
            "request_id": request_id,
            "status": "final",
            "summary": summary,
            "objects": [],
            "actions": [],
            "confidence": 0.75 if tracks else 0.3,
            "artifacts": {"snapshot_url": "/preview.jpg", "crop_url": ""},
            "error": {"code": "", "message": ""},
        },
    )


def _capture_loop() -> None:
    global _last_frame, _last_tracks, _running, _tracking_debug, _real_fps_ema, _last_capture_ts
    hz = max(1.0, _cfg.track_hz)
    sleep_s = 1.0 / hz
    last_seq = -1
    while True:
        loop_t0 = _ts()
        with _lock:
            running = _running
            source = _source
        if not running or source is None:
            time.sleep(0.15)
            continue
        with _capture_buf_lock:
            seq = int(_capture_latest_seq)
            frame = _capture_latest_frame
            raw_tracks = list(_capture_latest_tracks)
            depth_frame = _capture_latest_depth
        if frame is None or seq == last_seq:
            time.sleep(min(0.02, sleep_s * 0.25))
            continue
        last_seq = seq
        now_ts = _ts()
        if _last_capture_ts > 0:
            dt = max(1e-3, now_ts - _last_capture_ts)
            inst = 1.0 / dt
            _real_fps_ema = inst if _real_fps_ema <= 0 else ((0.88 * _real_fps_ema) + (0.12 * inst))
        _last_capture_ts = now_ts
        tracks = raw_tracks
        if frame is not None:
            try:
                t1 = _ts()
                hint = None
                with _lock:
                    if (_ts() - float(_face_hint.get("ts", 0.0))) <= 0.5:
                        hint = {
                            "bbox_xyxy": list(_face_hint.get("bbox_xyxy") or []),
                            "center_xy": list(_face_hint.get("center_xy") or []),
                            "name": str(_face_hint.get("name") or ""),
                            "confidence": float(_face_hint.get("confidence") or 0.0),
                        }
                tracks, _tracking_debug = _tracker.update(frame, raw_tracks, depth_frame, face_hint=hint, ts=_ts())
                _perf_set("tracker_update_ms", (_ts() - t1) * 1000.0)
                detect_ms = float(_tracking_debug.detect_ms)
                _perf_set("tracker_detect_ms", detect_ms)
                if detect_ms > 0:
                    with _perf_lock:
                        _detect_history_ms.append(detect_ms)
                        hist = list(_detect_history_ms)
                    _perf_set("tracker_detect_p50_ms", _percentile(hist, 50.0))
                    _perf_set("tracker_detect_p95_ms", _percentile(hist, 95.0))
                _perf_set("tracker_gate_rank_ms", float(_tracking_debug.gate_rank_ms))
                _perf_set("tracker_depth_fusion_ms", float(_tracking_debug.depth_fusion_ms))
                _perf_set("tracker_motion_ms", float(_tracking_debug.motion_ms))
            except Exception:
                tracks = raw_tracks
        with _lock:
            _last_frame = frame
            _last_tracks = tracks
        if frame is not None:
            try:
                _enroll_tick(frame, tracks)
            except Exception:
                pass
            t2 = _ts()
            _publish_tracking(frame, tracks)
            _perf_set("publish_ms", (_ts() - t2) * 1000.0)
            if not tracks:
                _tick_servo_idle(frame)
        elapsed = _ts() - loop_t0
        if elapsed < sleep_s:
            time.sleep(sleep_s - elapsed)


def start_capture(prefer_kinect: bool, fallback_index: int, allow_fallback: bool = True) -> dict:
    global _source, _running, _last_source_name, _source_note, _tracking_debug
    global _capture_latest_frame, _capture_latest_tracks, _capture_latest_depth, _capture_latest_seq
    with _lock:
        if _running:
            return {"ok": True, "state": "already_running", "source": _last_source_name}
        try:
            _source = make_source(
                prefer_kinect=prefer_kinect,
                fallback_index=fallback_index,
                allow_fallback=allow_fallback,
            )
        except Exception as exc:
            _source_note = str(exc)
            return {"ok": False, "state": "error", "error": _source_note}
        _last_source_name = _source.name
        _source_note = str(getattr(_source, "fallback_reason", "") or "")
        _running = True
        _tracker.reset()
        _tracking_debug = TrackingDebug()
        _identity_candidate["name"] = ""
        _identity_candidate["since_ts"] = 0.0
        _identity_candidate["confidence"] = 0.0
        _enroll["state"] = "idle"
        _enroll["prompt"] = ""
        with _perf_lock:
            _detect_history_ms.clear()
        with _capture_buf_lock:
            _capture_latest_frame = None
            _capture_latest_tracks = []
            _capture_latest_depth = None
            _capture_latest_seq = 0
    _publish_status("running")
    return {"ok": True, "state": "running", "source": _last_source_name, "note": _source_note}


def stop_capture() -> dict:
    global _source, _running, _last_source_name, _source_note, _tracking_debug
    global _capture_latest_frame, _capture_latest_tracks, _capture_latest_depth, _capture_latest_seq
    with _lock:
        if not _running:
            return {"ok": True, "state": "already_stopped", "source": _last_source_name}
        _running = False
        if _source is not None:
            try:
                _source.stop()
            except Exception:
                pass
        _source = None
        _last_source_name = "none"
        _source_note = ""
        _tracker.reset()
        _tracking_debug = TrackingDebug()
        _identity_candidate["name"] = ""
        _identity_candidate["since_ts"] = 0.0
        _identity_candidate["confidence"] = 0.0
        _enroll["state"] = "idle"
        _enroll["prompt"] = ""
        with _perf_lock:
            _detect_history_ms.clear()
        with _capture_buf_lock:
            _capture_latest_frame = None
            _capture_latest_tracks = []
            _capture_latest_depth = None
            _capture_latest_seq = 0
    _publish_status("stopped")
    return {"ok": True, "state": "stopped", "source": _last_source_name}


def switch_camera_index(new_index: int, restart: bool = True) -> dict:
    global _fallback_camera_index
    idx = max(0, int(new_index))
    _fallback_camera_index = idx
    if restart:
        was_running = False
        with _lock:
            was_running = bool(_running)
        if was_running:
            stop_capture()
            # Prefer Kinect first; fallback index applies to webcam fallback.
            result = start_capture(
                prefer_kinect=True,
                fallback_index=_fallback_camera_index,
                allow_fallback=True,
            )
            result["camera_index"] = _fallback_camera_index
            return result
    return {"ok": True, "state": "updated", "camera_index": _fallback_camera_index}


def _subscribe_events() -> None:
    assert _bus is not None

    def on_identity_lock(event: dict) -> None:
        identity = str(event.get("identity") or "").strip()
        if not identity:
            return
        ttl = float(event.get("ttl_s") or _cfg.lock_ttl_s)
        _identity_set_lock(identity, ttl, track_id=_identity_to_track.get(identity, "track_0"))
        _identity_publish_state(identity, "locked", {"reason": "external_lock"})

    def on_look_command(event: dict) -> None:
        global _look_mode
        mode = str(event.get("kind") or "default")
        _look_mode = mode
        if mode == "look_me":
            identity = str(event.get("identity") or "").strip()
            if identity:
                on_identity_lock({"identity": identity, "ttl_s": event.get("ttl_s", _cfg.lock_ttl_s)})

    def on_vision_request(event: dict) -> None:
        request_id = str(event.get("request_id") or "req-local")
        with _lock:
            frame = None if _last_frame is None else _last_frame.copy()
            tracks = list(_last_tracks)
        _publish_vision_result(request_id=request_id, frame=frame, tracks=tracks)

    def on_power_state(event: dict) -> None:
        state = str(event.get("state") or "")
        device = str(event.get("device") or "")
        if device and device != "kinect-body":
            return
        if state in ("waking", "awake"):
            start_capture(prefer_kinect=True, fallback_index=_fallback_camera_index)
        elif state in ("cooldown", "sleep"):
            stop_capture()

    def on_presence(event: dict) -> None:
        global _last_seen_source, _last_seen_ts
        try:
            present = bool(event.get("presence"))
            source = str(event.get("source") or "").strip()
            if present:
                _last_seen_source = "pi" if source.startswith("pi") else (source or "pi")
                _last_seen_ts = _ts()
        except Exception:
            return

    def on_face_hint(event: dict) -> None:
        global _face_hint
        try:
            face = event.get("face") or {}
            bb = face.get("bbox_xyxy") or []
            cc = face.get("center_xy") or []
            if len(bb) != 4 or len(cc) != 2:
                return
            with _lock:
                _face_hint = {
                    "ts": float(event.get("ts") or _ts()),
                    "bbox_xyxy": [int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3])],
                    "center_xy": [int(cc[0]), int(cc[1])],
                    "name": str(face.get("name") or ""),
                    "confidence": float(face.get("confidence") or 0.0),
                }
        except Exception:
            return

    def on_face_state(event: dict) -> None:
        global _pi_face_state
        try:
            face = event.get("face") or {}
            with _lock:
                _pi_face_state = {
                    "ts": float(event.get("ts") or _ts()),
                    "name": str(face.get("name") or ""),
                    "confidence": float(face.get("confidence") or 0.0),
                    "expression": str(face.get("expression") or ""),
                    "expression_confidence": float(face.get("expression_confidence") or 0.0),
                    "expression_stale": bool(face.get("expression_stale") or False),
                    "expression_observed_ts": float(face.get("expression_observed_ts") or 0.0),
                }
        except Exception:
            return

    def on_identity_enroll_request(event: dict) -> None:
        try:
            name = str(event.get("name") or "").strip()
            if not name:
                return
            sample_count = int(event.get("sample_count") or 8)
            _enroll_start(name, sample_count=sample_count)
        except Exception:
            return

    def on_gesture(event: dict) -> None:
        try:
            gesture = str(event.get("gesture") or "").strip().lower()
            conf = float(event.get("confidence") or 0.0)
            if gesture == "thumbs_up" and conf >= 0.65:
                _enroll_confirm()
        except Exception:
            return

    _bus.subscribe_json(TOPICS["identity_lock"], on_identity_lock)
    _bus.subscribe_json(TOPICS["identity_enroll_request"], on_identity_enroll_request)
    _bus.subscribe_json(TOPICS["look_command"], on_look_command)
    _bus.subscribe_json(TOPICS["vision_request"], on_vision_request)
    _bus.subscribe_json(TOPICS["power_state"], on_power_state)
    _bus.subscribe_json(TOPICS["presence"], on_presence)
    _bus.subscribe_json(TOPICS["face_hint"], on_face_hint)
    _bus.subscribe_json(TOPICS["face_state"], on_face_state)
    _bus.subscribe_json(TOPICS["gesture"], on_gesture)


def _encode_jpeg(frame) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return b""
    return bytes(buf)


def _prepare_preview(frame, tracks):
    drawn = _draw_overlays(frame, tracks)
    if drawn is None:
        return drawn
    h, w = drawn.shape[:2]
    if w > _preview_max_width:
        scale = float(_preview_max_width) / float(w)
        nh = max(180, int(h * scale))
        drawn = cv2.resize(drawn, (_preview_max_width, nh), interpolation=cv2.INTER_AREA)
    if _preview_cfg.get("grayscale", False):
        g = cv2.cvtColor(drawn, cv2.COLOR_BGR2GRAY)
        drawn = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    return drawn


def _primary_track(tracks: list[Track]) -> Optional[Track]:
    for tr in tracks:
        if tr.person_id == "track_0":
            return tr
    if tracks:
        return tracks[0]
    return None


def _update_pi_feed_runtime() -> None:
    now = _ts()
    state = _tracking_debug.state
    mode = _tracking_debug.source_mode
    base = float(_pi_feed_cfg.get("width_ratio", 0.55))
    if state == "tracking" and mode in ("rgb_detector", "rgb_tracker", "depth_fallback", "face_hint"):
        _pi_feed_runtime["state"] = "locked"
        _pi_feed_runtime["lost_since"] = 0.0
        _pi_feed_runtime["width_ratio"] = float(_clamp((_pi_feed_runtime.get("width_ratio", base) * 0.82) + (base * 0.18), base, 1.0))
        return
    if _pi_feed_runtime.get("lost_since", 0.0) <= 0.0:
        _pi_feed_runtime["lost_since"] = now
    lost_for = now - float(_pi_feed_runtime.get("lost_since", now))
    if lost_for < 0.8:
        _pi_feed_runtime["state"] = "recover"
        target = min(0.80, max(base, base + 0.20))
    else:
        _pi_feed_runtime["state"] = "search"
        target = 0.95
    _pi_feed_runtime["width_ratio"] = float(_clamp((_pi_feed_runtime.get("width_ratio", target) * 0.84) + (target * 0.16), base, 1.0))


def _compute_pi_crop_rect(frame, tracks) -> tuple[int, int, int, int]:
    global _last_pi_crop_xyxy
    if frame is None:
        return (0, 0, 0, 0)
    h, w = frame.shape[:2]
    tr = _primary_track(tracks)
    tx = int(tr.center_xy[0]) if tr is not None else int(w / 2)
    ty = int(tr.center_xy[1]) if tr is not None else int(h / 2)

    _update_pi_feed_runtime()
    ratio = float(_pi_feed_runtime.get("width_ratio", _pi_feed_cfg.get("width_ratio", 0.55)))
    y_ratio = float(_pi_feed_cfg.get("target_y_ratio", 0.30))
    # During enrollment, practice tighter "focus on face" behavior for Pi preview.
    enrolling = str(_enroll.get("state") or "idle") in ("pending_consent", "capturing")
    hint_bb = list((_face_hint or {}).get("bbox_xyxy") or [])
    hint_age = _ts() - float((_face_hint or {}).get("ts", 0.0))
    if enrolling and len(hint_bb) == 4 and hint_age <= 1.2:
        fx1, fy1, fx2, fy2 = [int(v) for v in hint_bb]
        tx = int((fx1 + fx2) * 0.5)
        ty = int((fy1 + fy2) * 0.5)
        fw = max(2, fx2 - fx1)
        # Tighten ratio based on detected face size (still clamped).
        face_ratio = (fw * 5.2) / float(max(1, w))
        ratio = float(_clamp(face_ratio, 0.30, 0.55))
        y_ratio = 0.38
    ratio = _clamp(ratio, 0.30, 1.0)
    crop_w = int(max(320, min(w, w * ratio)))
    crop_h = int(max(180, min(h, crop_w * 9 / 16)))
    if crop_h > h:
        crop_h = h
        crop_w = int(max(320, min(w, crop_h * 16 / 9)))

    y_ratio = _clamp(y_ratio, 0.20, 0.50)

    x1 = int(tx - (crop_w / 2))
    y1 = int(ty - (crop_h * y_ratio))
    x1 = int(_clamp(x1, 0, max(0, w - crop_w)))
    y1 = int(_clamp(y1, 0, max(0, h - crop_h)))
    x2 = x1 + crop_w
    y2 = y1 + crop_h
    with _lock:
        _last_pi_crop_xyxy = [int(x1), int(y1), int(x2), int(y2)]
    return (x1, y1, x2, y2)


def _prepare_pi_feed(frame, tracks):
    if frame is None:
        return frame
    x1, y1, x2, y2 = _compute_pi_crop_rect(frame, tracks)
    out = frame[y1:y2, x1:x2]
    if out.size == 0:
        return frame
    return out


def _stabilize_debug_crop_rect(rect: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    global _pi_debug_rect_f
    x1, y1, x2, y2 = [float(v) for v in rect]
    if x2 <= x1 or y2 <= y1:
        return rect
    if _pi_debug_rect_f[2] <= _pi_debug_rect_f[0] or _pi_debug_rect_f[3] <= _pi_debug_rect_f[1]:
        _pi_debug_rect_f = [x1, y1, x2, y2]
        return (int(x1), int(y1), int(x2), int(y2))
    # Human-facing stabilization only (does not affect actual Pi feed crop).
    alpha = 0.20
    nx1 = (_pi_debug_rect_f[0] * (1.0 - alpha)) + (x1 * alpha)
    ny1 = (_pi_debug_rect_f[1] * (1.0 - alpha)) + (y1 * alpha)
    nx2 = (_pi_debug_rect_f[2] * (1.0 - alpha)) + (x2 * alpha)
    ny2 = (_pi_debug_rect_f[3] * (1.0 - alpha)) + (y2 * alpha)
    # Deadband to avoid tiny jitter.
    db = 3.0
    if abs(nx1 - _pi_debug_rect_f[0]) < db:
        nx1 = _pi_debug_rect_f[0]
    if abs(ny1 - _pi_debug_rect_f[1]) < db:
        ny1 = _pi_debug_rect_f[1]
    if abs(nx2 - _pi_debug_rect_f[2]) < db:
        nx2 = _pi_debug_rect_f[2]
    if abs(ny2 - _pi_debug_rect_f[3]) < db:
        ny2 = _pi_debug_rect_f[3]
    _pi_debug_rect_f = [nx1, ny1, nx2, ny2]
    return (int(nx1), int(ny1), int(nx2), int(ny2))


def _draw_pi_debug_overlays(crop, crop_rect, tracks: list[Track], debug: TrackingDebug):
    if crop is None:
        return crop
    out = crop.copy()
    x1, y1, x2, y2 = [int(v) for v in crop_rect]
    h, w = out.shape[:2]
    if w <= 1 or h <= 1:
        return out
    # center crosshair
    cx, cy = int(w / 2), int(h / 2)
    cv2.line(out, (cx - 14, cy), (cx + 14, cy), (120, 120, 120), 1)
    cv2.line(out, (cx, cy - 14), (cx, cy + 14), (120, 120, 120), 1)

    # transformed tracking boxes/center
    for tr in tracks:
        color = (0, 200, 255) if tr.person_id == "track_0" else (60, 160, 60)
        tx = int(tr.center_xy[0]) - x1
        ty = int(tr.center_xy[1]) - y1
        if 0 <= tx < w and 0 <= ty < h:
            cv2.circle(out, (tx, ty), 9, color, 2)
        if getattr(tr, "bbox_xyxy", None):
            bx1, by1, bx2, by2 = [int(v) for v in tr.bbox_xyxy]
            bx1 -= x1
            by1 -= y1
            bx2 -= x1
            by2 -= y1
            if bx2 > 0 and by2 > 0 and bx1 < w and by1 < h:
                cv2.rectangle(out, (max(0, bx1), max(0, by1)), (min(w - 1, bx2), min(h - 1, by2)), color, 2)

    # detector debug boxes
    for bb in (debug.detector_boxes_xyxy or []):
        if not isinstance(bb, list) or len(bb) != 4:
            continue
        bx1, by1, bx2, by2 = [int(v) for v in bb]
        bx1 -= x1
        by1 -= y1
        bx2 -= x1
        by2 -= y1
        if bx2 > 0 and by2 > 0 and bx1 < w and by1 < h:
            cv2.rectangle(out, (max(0, bx1), max(0, by1)), (min(w - 1, bx2), min(h - 1, by2)), (180, 90, 255), 1)
    sel = debug.detector_selected_xyxy or []
    if isinstance(sel, list) and len(sel) == 4:
        bx1, by1, bx2, by2 = [int(v) for v in sel]
        bx1 -= x1
        by1 -= y1
        bx2 -= x1
        by2 -= y1
        if bx2 > 0 and by2 > 0 and bx1 < w and by1 < h:
            cv2.rectangle(out, (max(0, bx1), max(0, by1)), (min(w - 1, bx2), min(h - 1, by2)), (0, 255, 255), 2)

    cv2.putText(
        out,
        "pi debug",
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    return out


def _package_version(name: str) -> str:
    try:
        from importlib.metadata import version

        return str(version(name))
    except Exception:
        return ""


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return """
<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>Kinect Hub Debug</title>
  <style>
    body{font-family:Segoe UI,Arial,sans-serif;background:#0f1218;color:#e9edf5;margin:24px}
    .row{display:flex;gap:10px;align-items:center;margin-bottom:10px}
    button{padding:8px 12px;border:0;border-radius:8px;cursor:pointer}
    #start{background:#2f9d44;color:white}
    #stop{background:#c53d3d;color:white}
    #status{padding:6px 10px;background:#1d2430;border-radius:8px}
    #health{margin-top:14px;padding:10px;background:#141a24;border:1px solid #2b3444;border-radius:10px}
    #health pre{margin:8px 0 0 0;white-space:pre-wrap;font-size:12px;line-height:1.4}
    #panels{display:flex;gap:12px;flex-wrap:wrap;align-items:stretch}
    #health,#perfBox{flex:1;min-width:320px}
    #perfBox{margin-top:14px;padding:10px;background:#141a24;border:1px solid #2b3444;border-radius:10px}
    #perfText{margin:8px 0 0 0;white-space:pre-wrap;font-size:12px;line-height:1.4}
    #servo{margin-top:14px;padding:10px;background:#141a24;border:1px solid #2b3444;border-radius:10px}
    #enroll{margin-top:14px;padding:10px;background:#141a24;border:1px solid #2b3444;border-radius:10px}
    #servoGrid{display:grid;grid-template-columns:46px 46px 46px;grid-template-rows:34px 34px 34px;gap:6px;align-items:center;justify-items:center;margin-top:8px}
    .cell{width:46px;height:34px;border-radius:6px;background:#1d2430;display:flex;align-items:center;justify-content:center;color:#8aa1bf}
    .cell.active{background:#2563eb;color:#fff}
    #servoMeta{font-size:12px;margin-top:8px;color:#c8d4e8}
    .checks{display:flex;gap:10px;flex-wrap:wrap;font-size:13px;margin-top:10px}
    .checks label{display:flex;align-items:center;gap:4px}
    .views{display:flex;gap:10px;flex-wrap:wrap;align-items:flex-start}
    .view{display:flex;flex-direction:column;gap:6px}
    .view .cap{font-size:12px;color:#c8d4e8}
    img{width:min(900px,95vw);border-radius:10px;border:1px solid #2b3444}
  </style>
</head>
<body>
  <div class="row">
    <button id="start" onclick="act('start')">Start Kinect</button>
    <button onclick="act('start_kinect_only')">Start Kinect Only</button>
    <button id="stop" onclick="act('stop')">Stop Kinect</button>
    <input id="camidx" type="number" min="0" step="1" value="0" style="width:70px;padding:7px;border-radius:8px;border:1px solid #2b3444;background:#0f1218;color:#e9edf5" />
    <button onclick="setCam()">Set Cam</button>
    <input id="pvfps" type="number" min="1" max="20" step="1" value="6" style="width:66px;padding:7px;border-radius:8px;border:1px solid #2b3444;background:#0f1218;color:#e9edf5" />
    <label style="font-size:13px"><input id="pvgray" type="checkbox" onchange="setPreviewCfg()" /> gray</label>
    <button onclick="setPreviewCfg()">Set Preview</button>
    <label style="font-size:13px"><input id="pidbgOn" type="checkbox" onchange="setPiDebugCfg()" /> pi debug</label>
    <input id="pidbgFps" type="number" min="1" max="12" step="1" value="4" style="width:60px;padding:7px;border-radius:8px;border:1px solid #2b3444;background:#0f1218;color:#e9edf5" />
    <label style="font-size:13px"><input id="pidbgOv" type="checkbox" checked onchange="setPiDebugCfg()" /> pi ov</label>
    <button onclick="health(true)">Kinect Health</button>
    <div id="status">Loading...</div>
  </div>
  <div class="views">
    <div class="view">
      <div class="cap">Kinect View</div>
      <img src="/preview.mjpeg" />
    </div>
    <div class="view" id="piDebugPane" style="display:none">
      <div class="cap">Pi Debug View (cropped)</div>
      <img id="piDebugImg" src="" />
    </div>
  </div>
  <div id="panels">
    <div id="health">
      <div>Kinect health (quick checks + optional deep probe)</div>
      <pre id="healthText">Not checked yet.</pre>
    </div>
    <div id="perfBox">
      <div>Performance Breakdown (ms)</div>
      <pre id="perfText">Loading...</pre>
    </div>
  </div>
  <div id="servo">
    <div>Servo Stub (no hardware actuation)</div>
    <div id="servoGrid">
      <div class="cell"></div>
      <div class="cell" id="arrU">↑</div>
      <div class="cell"></div>
      <div class="cell" id="arrL">←</div>
      <div class="cell" id="arrC">•</div>
      <div class="cell" id="arrR">→</div>
      <div class="cell"></div>
      <div class="cell" id="arrD">↓</div>
      <div class="cell"></div>
    </div>
    <div id="servoMeta">waiting...</div>
    <div class="checks">
      <label><input id="ovTarget" type="checkbox" checked onchange="setOverlay()"> target</label>
      <label><input id="ovBoxes" type="checkbox" checked onchange="setOverlay()"> boxes</label>
      <label><input id="ovDet" type="checkbox" checked onchange="setOverlay()"> detector</label>
      <label><input id="ovIds" type="checkbox" checked onchange="setOverlay()"> ids</label>
      <label><input id="ovCenter" type="checkbox" checked onchange="setOverlay()"> center</label>
      <label><input id="ovServo" type="checkbox" checked onchange="setOverlay()"> servo vector</label>
      <label><input id="ovPiCrop" type="checkbox" checked onchange="setOverlay()"> pi crop</label>
    </div>
  </div>
  <div id="enroll">
    <div>Identity Enrollment</div>
    <div class="row" style="margin-top:8px">
      <input id="enrollName" type="text" placeholder="Name" style="width:120px;padding:7px;border-radius:8px;border:1px solid #2b3444;background:#0f1218;color:#e9edf5" />
      <input id="enrollCount" type="number" min="3" max="30" step="1" value="8" style="width:70px;padding:7px;border-radius:8px;border:1px solid #2b3444;background:#0f1218;color:#e9edf5" />
      <button onclick="enrollStart()">Start</button>
      <button onclick="enrollConfirm()">Confirm</button>
      <button onclick="enrollCancel()">Cancel</button>
    </div>
    <pre id="enrollText" style="margin:8px 0 0 0;white-space:pre-wrap;font-size:12px;line-height:1.4">Loading...</pre>
  </div>
  <script>
    async function act(kind){
      await fetch('/api/'+kind,{method:'POST'});
      await refresh();
    }
    async function refresh(){
      const r=await fetch('/api/status');
      const j=await r.json();
      document.getElementById('camidx').value = j.camera_index;
      const td = j.tracking_debug || {};
      const pf = j.perf || {};
      const pif = j.pi_feed || {};
      const pdc = j.pi_debug || {};
      const pfs = j.pi_face_state || {};
      const ie = j.identity_enroll || {};
      document.getElementById('pvfps').value = Number(pf.preview_max_fps || 6);
      document.getElementById('pvgray').checked = !!pf.preview_grayscale;
      document.getElementById('pidbgOn').checked = !!pdc.enabled;
      document.getElementById('pidbgFps').value = Number(pdc.max_fps || 4);
      document.getElementById('pidbgOv').checked = !!pdc.overlay;
      const pane=document.getElementById('piDebugPane');
      const img=document.getElementById('piDebugImg');
      if(!!pdc.enabled){
        pane.style.display='flex';
        if(!img.src || !img.src.includes('/preview_pi_debug.mjpeg')) img.src='/preview_pi_debug.mjpeg';
      } else {
        pane.style.display='none';
        img.src='';
      }
      const conf=Number(td.fused_confidence || 0).toFixed(2);
      document.getElementById('status').innerText=`state=${j.state} mode=${j.mode} source=${j.source} cam=${j.camera_index} tracks=${j.track_count} fused=${j.track_fused_count||0} body=${j.track_body_count||0} face=${j.track_face_count||0} tmode=${j.track_mode||'none'} src=${td.source_mode||'none'} det=${td.detector_backend||'-'} conf=${conf} gate=${td.gating_result||'-'} reacq=${td.reacquire_reason||'-'} crop=${pif.state||'search'}(${Number(pif.width_ratio||0).toFixed(2)}) pi_face=${pfs.name||'-'}(${Number(pfs.confidence||0).toFixed(2)}) expr=${pfs.expression||'-'}(${Number(pfs.expression_confidence||0).toFixed(2)}) stale=${!!pfs.expression_stale} expr_age=${Number(pfs.expression_observed_age_s||-1)}s seen=${j.last_seen_source||'none'}(${j.last_seen_age_s}s) real_fps=${Number(pf.real_fps||0).toFixed(1)} preview_fps=${Number(pf.preview_fps||0).toFixed(1)} pi_fps=${Number(pf.pi_feed_fps||0).toFixed(1)} pi_dbg_fps=${Number(pf.pi_debug_fps||0).toFixed(1)} lock=${j.locked_identity||'none'} ${j.source_note?('note='+j.source_note):''}`;
      renderServo(j.servo_stub || {});
      applyOverlay(j.overlay || {});
      document.getElementById('perfText').innerText = JSON.stringify(j.perf_breakdown || {}, null, 2);
      renderEnroll(ie);
    }
    async function setCam(){
      const idx = parseInt(document.getElementById('camidx').value || '0', 10);
      await fetch('/api/camera',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({index:idx,restart:true})});
      await refresh();
    }
    async function setPreviewCfg(){
      const fps = parseFloat(document.getElementById('pvfps').value || '6');
      const gray = !!document.getElementById('pvgray').checked;
      await fetch('/api/preview',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({max_fps:fps,grayscale:gray})});
      await refresh();
    }
    async function setPiDebugCfg(){
      const enabled=!!document.getElementById('pidbgOn').checked;
      const max_fps=parseFloat(document.getElementById('pidbgFps').value||'4');
      const overlay=!!document.getElementById('pidbgOv').checked;
      await fetch('/api/pi_debug',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({enabled,max_fps,overlay})});
      await refresh();
    }
    async function health(deep=false){
      const r = await fetch('/api/health?deep=' + (deep ? '1':'0'));
      const j = await r.json();
      document.getElementById('healthText').innerText = JSON.stringify(j, null, 2);
    }
    async function enrollStart(){
      const name=(document.getElementById('enrollName').value||'').trim();
      const sample_count=parseInt(document.getElementById('enrollCount').value||'8',10);
      if(!name) return;
      await fetch('/api/identity/enroll/start',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name,sample_count})});
      await refresh();
    }
    async function enrollConfirm(){
      await fetch('/api/identity/enroll/confirm',{method:'POST'});
      await refresh();
    }
    async function enrollCancel(){
      await fetch('/api/identity/enroll/cancel',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({reason:'ui_cancel'})});
      await refresh();
    }
    function applyOverlay(ov){
      document.getElementById('ovTarget').checked = !!ov.target;
      document.getElementById('ovBoxes').checked = !!ov.boxes;
      document.getElementById('ovDet').checked = !!ov.detector_boxes;
      document.getElementById('ovIds').checked = !!ov.track_ids;
      document.getElementById('ovCenter').checked = !!ov.center_crosshair;
      document.getElementById('ovServo').checked = !!ov.servo_vector;
      document.getElementById('ovPiCrop').checked = !!ov.pi_crop;
    }
    async function setOverlay(){
      const payload = {
        target: document.getElementById('ovTarget').checked,
        boxes: document.getElementById('ovBoxes').checked,
        detector_boxes: document.getElementById('ovDet').checked,
        track_ids: document.getElementById('ovIds').checked,
        center_crosshair: document.getElementById('ovCenter').checked,
        servo_vector: document.getElementById('ovServo').checked,
        pi_crop: document.getElementById('ovPiCrop').checked
      };
      await fetch('/api/overlay',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
      await refresh();
    }
    function setActive(id, on){
      const el=document.getElementById(id);
      if(!el) return;
      if(on) el.classList.add('active');
      else el.classList.remove('active');
    }
    function renderServo(s){
      const err=(s.error_xy||[0,0]);
      const ex=Number(err[0]||0), ey=Number(err[1]||0);
      const dead=0.15;
      setActive('arrL', ex < -dead);
      setActive('arrR', ex > dead);
      setActive('arrU', ey < -dead);
      setActive('arrD', ey > dead);
      setActive('arrC', Math.abs(ex)<=dead && Math.abs(ey)<=dead);
      const t=s.target_xy||[0,0];
      const c=s.command_xy||[0,0];
      const pan=Number(s.pan_deg||90).toFixed(1);
      const tilt=Number(s.tilt_deg||90).toFixed(1);
      document.getElementById('servoMeta').innerText =
        `enabled=${!!s.enabled} pan=${pan} tilt=${tilt} target=[${t[0]},${t[1]}] cmd=[${c[0]},${c[1]}] error=[${ex.toFixed(3)},${ey.toFixed(3)}]`;
    }
    function renderEnroll(e){
      const state=String(e.state||'idle');
      const name=String(e.name||'');
      const c=Number(e.sample_count||0);
      const t=Number(e.sample_target||0);
      const p=String(e.prompt||'');
      document.getElementById('enrollText').innerText =
        `state=${state} name=${name||'-'} samples=${c}/${t}\\n${p||''}`;
    }
    setInterval(refresh,1200);
    refresh();
    health(false);
  </script>
</body>
</html>
"""


@app.post("/api/start")
async def api_start() -> dict:
    return start_capture(prefer_kinect=True, fallback_index=_fallback_camera_index, allow_fallback=True)


@app.post("/api/start_kinect_only")
async def api_start_kinect_only() -> dict:
    return start_capture(prefer_kinect=True, fallback_index=_fallback_camera_index, allow_fallback=False)


@app.post("/api/stop")
async def api_stop() -> dict:
    return stop_capture()


@app.get("/api/status")
async def api_status() -> dict:
    with _lock:
        count = len(_last_tracks)
        body_count = sum(1 for t in _last_tracks if getattr(t, "kind", "") == "body")
        face_count = sum(1 for t in _last_tracks if "face" in str(getattr(t, "kind", "")))
        fused_count = sum(1 for t in _last_tracks if getattr(t, "kind", "") == "fused")
        source = _last_source_name
        state = "running" if _running else "stopped"
    return {
        "state": state,
        "mode": _current_mode(),
        "source": source,
        "track_count": count,
        "track_body_count": body_count,
        "track_face_count": face_count,
        "track_fused_count": fused_count,
        "track_mode": ("fused" if fused_count > 0 else ("body" if body_count > 0 else ("face_fallback" if face_count > 0 else "none"))),
        "tracking_debug": {
            "track_id": int(_tracking_debug.track_id),
            "state": _tracking_debug.state,
            "source_mode": _tracking_debug.source_mode,
            "reacquire_reason": _tracking_debug.reacquire_reason,
            "gating_result": _tracking_debug.gating_result,
            "fused_confidence": float(_tracking_debug.fused_confidence),
            "tracker_score": float(_tracking_debug.tracker_score),
            "detector_agree": float(_tracking_debug.detector_agree),
            "depth_score": float(_tracking_debug.depth_score),
            "depth_blob_confidence": float(_tracking_debug.depth_blob_confidence),
            "bad_update_streak": int(_tracking_debug.bad_update_streak),
            "occluded": bool(_tracking_debug.occluded),
            "predicted": bool(_tracking_debug.predicted),
            "depth_m": float(_tracking_debug.depth_m),
            "detector_count": int(_tracking_debug.detector_count),
            "detector_backend": _tracking_debug.detector_backend,
            "detector_boxes_xyxy": list(_tracking_debug.detector_boxes_xyxy or []),
            "detector_selected_xyxy": list(_tracking_debug.detector_selected_xyxy or []),
            "detect_ms": float(_tracking_debug.detect_ms),
            "gate_rank_ms": float(_tracking_debug.gate_rank_ms),
            "depth_fusion_ms": float(_tracking_debug.depth_fusion_ms),
            "motion_ms": float(_tracking_debug.motion_ms),
        },
        "look_mode": _look_mode,
        "locked_identity": _lock_identity or "",
        "lock_ttl_s": int(max(0.0, _lock_until - _ts())) if _lock_identity else 0,
        "identity": {
            "enrolled": sorted(list(_enrolled_identities)),
            "active": sorted(list(_active_identities.keys())),
            "candidate": {
                "name": str(_identity_candidate.get("name") or ""),
                "confidence": float(_identity_candidate.get("confidence") or 0.0),
                "age_s": int(max(0.0, _ts() - float(_identity_candidate.get("since_ts") or 0.0)))
                if float(_identity_candidate.get("since_ts") or 0.0) > 0
                else -1,
            },
        },
        "identity_enroll": dict(_enroll),
        "camera_index": int(_fallback_camera_index),
        "source_note": _source_note,
        "last_seen_source": _last_seen_source,
        "last_seen_age_s": int(max(0.0, _ts() - _last_seen_ts)) if _last_seen_ts > 0 else -1,
        "face_hint": {
            "age_s": int(max(0.0, _ts() - float(_face_hint.get("ts", 0.0)))) if float(_face_hint.get("ts", 0.0)) > 0 else -1,
            "name": str(_face_hint.get("name") or ""),
            "confidence": float(_face_hint.get("confidence") or 0.0),
        },
        "pi_face_state": {
            "age_s": int(max(0.0, _ts() - float(_pi_face_state.get("ts", 0.0)))) if float(_pi_face_state.get("ts", 0.0)) > 0 else -1,
            "name": str(_pi_face_state.get("name") or ""),
            "confidence": float(_pi_face_state.get("confidence") or 0.0),
            "expression": str(_pi_face_state.get("expression") or ""),
            "expression_confidence": float(_pi_face_state.get("expression_confidence") or 0.0),
            "expression_stale": bool(_pi_face_state.get("expression_stale") or False),
            "expression_observed_age_s": int(max(0.0, _ts() - float(_pi_face_state.get("expression_observed_ts", 0.0))))
            if float(_pi_face_state.get("expression_observed_ts", 0.0)) > 0
            else -1,
        },
        "pi_feed": dict(_pi_feed_runtime),
        "pi_debug": dict(_pi_debug_cfg),
        "servo_stub": dict(_servo_stub),
        "overlay": dict(_overlay),
        "perf": {
            "real_fps": round(float(_real_fps_ema), 2),
            "preview_fps": round(float(_preview_fps_ema), 2),
            "pi_feed_fps": round(float(_pi_feed_fps_ema), 2),
            "pi_debug_fps": round(float(_pi_debug_fps_ema), 2),
            "preview_max_fps": float(_preview_cfg.get("max_fps", 6.0)),
            "preview_grayscale": bool(_preview_cfg.get("grayscale", False)),
            "pi_feed_max_fps": float(_pi_feed_cfg.get("max_fps", 4.0)),
        },
        "perf_breakdown": {k: round(float(v), 2) for k, v in _perf_breakdown.items()},
    }


@app.get("/api/identity/status")
async def api_identity_status() -> dict:
    now_ts = _ts()
    _identity_active_cleanup(now_ts)
    free = [name for name in sorted(_enrolled_identities) if name not in _active_identities]
    return {
        "ok": True,
        "locked_identity": _lock_identity or "",
        "lock_ttl_s": int(max(0.0, _lock_until - now_ts)) if _lock_identity else 0,
        "enrolled": sorted(list(_enrolled_identities)),
        "active": sorted(list(_active_identities.keys())),
        "free": free,
        "candidate": {
            "name": str(_identity_candidate.get("name") or ""),
            "confidence": float(_identity_candidate.get("confidence") or 0.0),
            "age_s": int(max(0.0, now_ts - float(_identity_candidate.get("since_ts") or 0.0)))
            if float(_identity_candidate.get("since_ts") or 0.0) > 0
            else -1,
        },
    }


@app.post("/api/identity/label")
async def api_identity_label(payload: dict) -> dict:
    if not isinstance(payload, dict):
        return {"ok": False, "error": "invalid_payload"}
    name = str(payload.get("name") or "").strip()
    if not name:
        return {"ok": False, "error": "missing_name"}
    do_lock = bool(payload.get("lock", True))
    ttl = float(payload.get("ttl_s") or _cfg.lock_ttl_s)

    _enrolled_identities.add(name)
    _save_identity_profiles()

    track_id = "track_0"
    if do_lock:
        with _lock:
            tr = _choose_target(list(_last_tracks))
            if tr is not None:
                track_id = str(tr.person_id)
        _identity_set_lock(name, ttl, track_id=track_id)
        _identity_publish_state(name, "locked", {"reason": "manual_label"})

    return {
        "ok": True,
        "name": name,
        "locked": bool(do_lock),
        "track_id": track_id if do_lock else "",
        "enrolled": sorted(list(_enrolled_identities)),
    }


@app.post("/api/identity/clear_lock")
async def api_identity_clear_lock() -> dict:
    global _lock_identity, _lock_until
    prev = _lock_identity or ""
    _lock_identity = None
    _lock_until = 0.0
    if prev:
        _identity_publish_state(prev, "unlocked", {"reason": "manual_clear"})
    return {"ok": True, "previous": prev}


@app.get("/api/identity/enroll/status")
async def api_identity_enroll_status() -> dict:
    return {"ok": True, "enroll": dict(_enroll)}


@app.post("/api/identity/enroll/start")
async def api_identity_enroll_start(payload: dict) -> dict:
    if not isinstance(payload, dict):
        return {"ok": False, "error": "invalid_payload"}
    name = str(payload.get("name") or "").strip()
    if not name:
        return {"ok": False, "error": "missing_name"}
    sample_count = int(payload.get("sample_count") or 8)
    _enroll_start(name=name, sample_count=sample_count)
    return {"ok": True, "enroll": dict(_enroll)}


@app.post("/api/identity/enroll/confirm")
async def api_identity_enroll_confirm() -> dict:
    _enroll_confirm()
    return {"ok": True, "enroll": dict(_enroll)}


@app.post("/api/identity/enroll/cancel")
async def api_identity_enroll_cancel(payload: Optional[dict] = None) -> dict:
    reason = ""
    if isinstance(payload, dict):
        reason = str(payload.get("reason") or "").strip()
    _enroll_cancel(reason=reason or "manual_cancel")
    return {"ok": True, "enroll": dict(_enroll)}


@app.post("/api/camera")
async def api_camera(payload: dict) -> dict:
    if not isinstance(payload, dict):
        return {"ok": False, "error": "invalid_payload"}
    try:
        idx = int(payload.get("index", _fallback_camera_index))
    except Exception:
        return {"ok": False, "error": "invalid_index"}
    restart = bool(payload.get("restart", True))
    return switch_camera_index(new_index=idx, restart=restart)


@app.get("/api/overlay")
async def api_overlay_get() -> dict:
    with _lock:
        return {"overlay": dict(_overlay)}


@app.post("/api/overlay")
async def api_overlay_set(payload: dict) -> dict:
    if not isinstance(payload, dict):
        return {"ok": False, "error": "invalid_payload"}
    with _lock:
        for key in list(_overlay.keys()):
            if key in payload:
                _overlay[key] = bool(payload[key])
        ov = dict(_overlay)
    return {"ok": True, "overlay": ov}


@app.get("/api/preview")
async def api_preview_get() -> dict:
    return {"ok": True, "preview": dict(_preview_cfg)}


@app.post("/api/preview")
async def api_preview_set(payload: dict) -> dict:
    if not isinstance(payload, dict):
        return {"ok": False, "error": "invalid_payload"}
    if "max_fps" in payload:
        try:
            _preview_cfg["max_fps"] = float(_clamp(float(payload["max_fps"]), 1.0, 20.0))
        except Exception:
            return {"ok": False, "error": "invalid_max_fps"}
    if "grayscale" in payload:
        _preview_cfg["grayscale"] = bool(payload["grayscale"])
    return {"ok": True, "preview": dict(_preview_cfg)}


@app.get("/api/pi_feed")
async def api_pi_feed_get() -> dict:
    return {"ok": True, "pi_feed": dict(_pi_feed_cfg)}


@app.post("/api/pi_feed")
async def api_pi_feed_set(payload: dict) -> dict:
    if not isinstance(payload, dict):
        return {"ok": False, "error": "invalid_payload"}
    if "max_fps" in payload:
        try:
            _pi_feed_cfg["max_fps"] = float(_clamp(float(payload["max_fps"]), 1.0, 15.0))
        except Exception:
            return {"ok": False, "error": "invalid_max_fps"}
    if "width_ratio" in payload:
        try:
            _pi_feed_cfg["width_ratio"] = float(_clamp(float(payload["width_ratio"]), 0.30, 1.0))
        except Exception:
            return {"ok": False, "error": "invalid_width_ratio"}
    if "target_y_ratio" in payload:
        try:
            _pi_feed_cfg["target_y_ratio"] = float(_clamp(float(payload["target_y_ratio"]), 0.20, 0.50))
        except Exception:
            return {"ok": False, "error": "invalid_target_y_ratio"}
    return {"ok": True, "pi_feed": dict(_pi_feed_cfg)}


@app.get("/api/pi_debug")
async def api_pi_debug_get() -> dict:
    return {"ok": True, "pi_debug": dict(_pi_debug_cfg)}


@app.post("/api/pi_debug")
async def api_pi_debug_set(payload: dict) -> dict:
    if not isinstance(payload, dict):
        return {"ok": False, "error": "invalid_payload"}
    if "enabled" in payload:
        _pi_debug_cfg["enabled"] = bool(payload["enabled"])
    if "overlay" in payload:
        _pi_debug_cfg["overlay"] = bool(payload["overlay"])
    if "max_fps" in payload:
        try:
            _pi_debug_cfg["max_fps"] = float(_clamp(float(payload["max_fps"]), 1.0, 12.0))
        except Exception:
            return {"ok": False, "error": "invalid_max_fps"}
    return {"ok": True, "pi_debug": dict(_pi_debug_cfg)}


@app.get("/api/health")
async def api_health(deep: int = 0) -> dict:
    info = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "python_exe": sys.executable,
        "kinect20_dll": False,
        "pykinect2_installed": False,
        "pykinect2_version": _package_version("pykinect2"),
        "comtypes_version": _package_version("comtypes"),
        "running": bool(_running),
        "source": _last_source_name,
        "body_camera_index": int(_fallback_camera_index),
    }

    try:
        ctypes.WinDLL("Kinect20.dll")
        info["kinect20_dll"] = True
    except Exception as exc:
        info["kinect20_error"] = str(exc)

    spec = importlib.util.find_spec("pykinect2")
    info["pykinect2_installed"] = bool(spec)

    if deep:
        if _running and _last_source_name == "kinect_v2":
            info["deep_probe"] = "skipped_while_running"
        else:
            try:
                from pykinect2 import PyKinectRuntime, PyKinectV2

                k = PyKinectRuntime.PyKinectRuntime(
                    PyKinectV2.FrameSourceTypes_Color | PyKinectV2.FrameSourceTypes_Body
                )
                k.close()
                info["deep_probe"] = "ok"
            except Exception as exc:
                info["deep_probe"] = "error"
                info["deep_probe_error"] = str(exc)

    env_mqtt = os.environ.get("MQTT_HOST", "").strip()
    if env_mqtt:
        info["mqtt_host"] = env_mqtt
    return info


@app.get("/preview.jpg")
async def preview_jpg() -> Response:
    with _lock:
        frame = None if _last_frame is None else _last_frame.copy()
        tracks = list(_last_tracks)
    if frame is None:
        return Response(status_code=404, content=b"")
    t0 = _ts()
    frame = _prepare_preview(frame, tracks)
    _perf_set("draw_ms", (_ts() - t0) * 1000.0)
    t1 = _ts()
    payload = _encode_jpeg(frame)
    _perf_set("jpeg_preview_ms", (_ts() - t1) * 1000.0)
    return Response(content=payload, media_type="image/jpeg")


@app.get("/preview.mjpeg")
async def preview_mjpeg() -> StreamingResponse:
    boundary = "frame"

    def gen():
        global _preview_fps_ema, _last_preview_ts
        while True:
            with _lock:
                frame = None if _last_frame is None else _last_frame.copy()
                tracks = list(_last_tracks)
            if frame is None:
                time.sleep(0.1)
                continue
            start = _ts()
            t0 = _ts()
            frame = _prepare_preview(frame, tracks)
            _perf_set("draw_ms", (_ts() - t0) * 1000.0)
            t1 = _ts()
            jpg = _encode_jpeg(frame)
            _perf_set("jpeg_preview_ms", (_ts() - t1) * 1000.0)
            if not jpg:
                time.sleep(0.05)
                continue
            yield (b"--" + boundary.encode() + b"\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
            if _last_preview_ts > 0:
                dt = max(1e-3, start - _last_preview_ts)
                inst = 1.0 / dt
                _preview_fps_ema = inst if _preview_fps_ema <= 0 else ((0.85 * _preview_fps_ema) + (0.15 * inst))
            _last_preview_ts = start
            max_fps = float(_preview_cfg.get("max_fps", 6.0))
            target_dt = 1.0 / max(1.0, max_fps)
            elapsed = _ts() - start
            if elapsed < target_dt:
                time.sleep(target_dt - elapsed)

    return StreamingResponse(gen(), media_type=f"multipart/x-mixed-replace; boundary={boundary}")


@app.get("/preview_pi.mjpeg")
async def preview_pi_mjpeg() -> StreamingResponse:
    boundary = "frame"

    def gen():
        global _pi_feed_fps_ema, _last_pi_preview_ts
        while True:
            with _lock:
                frame = None if _last_frame is None else _last_frame.copy()
                tracks = list(_last_tracks)
            if frame is None:
                time.sleep(0.1)
                continue
            start = _ts()
            cropped = _prepare_pi_feed(frame, tracks)
            t1 = _ts()
            jpg = _encode_jpeg(cropped)
            _perf_set("jpeg_pi_ms", (_ts() - t1) * 1000.0)
            if not jpg:
                time.sleep(0.05)
                continue
            yield (
                b"--" + boundary.encode() + b"\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            )
            if _last_pi_preview_ts > 0:
                dt = max(1e-3, start - _last_pi_preview_ts)
                inst = 1.0 / dt
                _pi_feed_fps_ema = inst if _pi_feed_fps_ema <= 0 else ((0.85 * _pi_feed_fps_ema) + (0.15 * inst))
            _last_pi_preview_ts = start
            max_fps = float(_pi_feed_cfg.get("max_fps", 4.0))
            target_dt = 1.0 / max(1.0, max_fps)
            elapsed = _ts() - start
            if elapsed < target_dt:
                time.sleep(target_dt - elapsed)

    return StreamingResponse(gen(), media_type=f"multipart/x-mixed-replace; boundary={boundary}")


@app.get("/preview_pi_debug.mjpeg")
async def preview_pi_debug_mjpeg() -> StreamingResponse:
    boundary = "frame"

    def gen():
        global _pi_debug_fps_ema, _last_pi_debug_ts
        while True:
            if not bool(_pi_debug_cfg.get("enabled", False)):
                time.sleep(0.2)
                continue
            with _lock:
                frame = None if _last_frame is None else _last_frame.copy()
                tracks = list(_last_tracks)
                debug = _tracking_debug
            if frame is None:
                time.sleep(0.1)
                continue
            start = _ts()
            t0 = _ts()
            rect = _compute_pi_crop_rect(frame, tracks)
            rect = _stabilize_debug_crop_rect(rect)
            x1, y1, x2, y2 = rect
            crop = frame[y1:y2, x1:x2]
            if crop is None or crop.size == 0:
                crop = frame
            if bool(_pi_debug_cfg.get("overlay", True)):
                crop = _draw_pi_debug_overlays(crop, rect, tracks, debug)
            _perf_set("draw_pi_debug_ms", (_ts() - t0) * 1000.0)
            t1 = _ts()
            jpg = _encode_jpeg(crop)
            _perf_set("jpeg_pi_debug_ms", (_ts() - t1) * 1000.0)
            if not jpg:
                time.sleep(0.05)
                continue
            yield (
                b"--" + boundary.encode() + b"\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            )
            if _last_pi_debug_ts > 0:
                dt = max(1e-3, start - _last_pi_debug_ts)
                inst = 1.0 / dt
                _pi_debug_fps_ema = inst if _pi_debug_fps_ema <= 0 else ((0.85 * _pi_debug_fps_ema) + (0.15 * inst))
            _last_pi_debug_ts = start
            max_fps = float(_pi_debug_cfg.get("max_fps", 4.0))
            target_dt = 1.0 / max(1.0, max_fps)
            elapsed = _ts() - start
            if elapsed < target_dt:
                time.sleep(target_dt - elapsed)

    return StreamingResponse(gen(), media_type=f"multipart/x-mixed-replace; boundary={boundary}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9070)
    parser.add_argument("--autostart", action="store_true")
    parser.add_argument("--fallback-camera-index", type=int, default=0)
    args = parser.parse_args()
    global _fallback_camera_index
    _fallback_camera_index = int(args.fallback_camera_index)

    global _bus
    _bus = MqttBus(MqttConfig(), "kinect-hub")
    if not _bus.connect():
        _bus.connect_async()
    _bus.loop_start()
    _load_identity_profiles()
    _subscribe_events()

    capture_thread = threading.Thread(target=_capture_loop, daemon=True)
    capture_thread.start()
    reader_thread = threading.Thread(target=_capture_reader_loop, daemon=True)
    reader_thread.start()

    if args.autostart:
        start_capture(prefer_kinect=True, fallback_index=args.fallback_camera_index)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
