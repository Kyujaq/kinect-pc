#!/usr/bin/env python3
"""Head bridge: polls pi-vision, publishes presence/power events, requests body wake."""

from __future__ import annotations

import pathlib
import socket
import sys
import threading
import time
import os
from typing import Optional

import requests

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from glados_kinect.bus import MqttBus
from glados_kinect.config import HeadConfig, MqttConfig
from glados_kinect.topics import TOPICS


def now() -> float:
    return time.time()


def target_present(pose: dict) -> bool:
    max_age_s = float(os.getenv("HEAD_POSE_MAX_AGE_S", "1.5") or "1.5")
    ts = float(pose.get("ts") or 0.0)
    if ts > 0 and (now() - ts) > max_age_s:
        return False
    return bool(pose.get("faces") or pose.get("people") or (pose.get("roi") or {}).get("xyxy"))


def wake_on_lan(mac: str, broadcast: str) -> bool:
    if not mac:
        return False
    try:
        parts = mac.replace("-", ":").split(":")
        if len(parts) != 6:
            return False
        hw = bytes(int(x, 16) for x in parts)
        packet = b"\xff" * 6 + hw * 16
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.sendto(packet, (broadcast, 9))
        return True
    except Exception:
        return False


def fetch_pose(pose_url: str, timeout_s: float = 1.2) -> Optional[dict]:
    try:
        response = requests.get(pose_url, timeout=timeout_s)
        response.raise_for_status()
        return response.json()
    except Exception:
        return None


def set_runtime(runtime_url: str, infer_fps: float, enabled: bool) -> None:
    payload = {
        "infer_fps": infer_fps,
        "preview_max_fps": infer_fps,
        "inference_enabled": enabled,
    }
    requests.post(runtime_url, json=payload, timeout=1.5)


def main() -> None:
    head = HeadConfig()
    bus = MqttBus(MqttConfig(), "head")
    if not bus.connect():
        bus.connect_async()
    bus.loop_start()

    body_seen_lock = threading.Lock()
    body_seen_ts = 0.0

    def on_body_tracking(event: dict) -> None:
        nonlocal body_seen_ts
        try:
            target = event.get("target") or {}
            confidence = float(target.get("confidence") or 0.0)
            target_id = str(target.get("id") or "").strip()
            if target_id and confidence >= 0.2:
                with body_seen_lock:
                    body_seen_ts = now()
        except Exception:
            return

    bus.subscribe_json(TOPICS["tracking"], on_body_tracking)

    def on_gesture(event: dict) -> None:
        gesture = str(event.get("gesture") or "")
        source = str(event.get("source") or "")
        if source == head.source_name:
            return  # ignore own events
        if gesture == "wave":
            # Wave wakes kinect — same as PIR trigger
            bus.publish_json(
                TOPICS["power_state"],
                {
                    "type": "power_state.v1",
                    "ts": now(),
                    "source": head.source_name,
                    "device": "kinect-body",
                    "state": "alert",
                    "reason": "gesture:wave",
                },
            )

    bus.subscribe_json(TOPICS["gesture"], on_gesture)

    last_seen_ts = 0.0
    body_awake = False
    last_mode = "idle"

    while True:
        ts = now()
        pose = fetch_pose(head.pose_url)
        present = target_present(pose or {})
        if pose:
            faces = pose.get("faces") or []
            focus_face = pose.get("focus_face") or {}
            frame = pose.get("frame") or {}
            fw = int(frame.get("w") or 0)
            fh = int(frame.get("h") or 0)
            if faces and fw > 0 and fh > 0:
                best = max(faces, key=lambda f: float(f.get("conf", 0.0) or 0.0))
                fbb = focus_face.get("bbox_xyxy") or []
                if isinstance(fbb, list) and len(fbb) == 4:
                    best = dict(best)
                    best["bbox_xyxy"] = list(fbb)
                    if focus_face.get("name"):
                        best["name"] = str(focus_face.get("name") or "")
                    fem = focus_face.get("emotion") or {}
                    if isinstance(fem, dict):
                        best["emotion"] = dict(fem)
                bb = best.get("bbox_xyxy") or []
                if isinstance(bb, list) and len(bb) == 4:
                    x1, y1, x2, y2 = [int(v) for v in bb]
                    cx = int((x1 + x2) * 0.5)
                    cy = int((y1 + y2) * 0.5)
                    emotion = best.get("emotion") or {}
                    expr = str(best.get("expression") or best.get("emotion") or emotion.get("label") or "").strip()
                    expr_stale = bool(emotion.get("stale")) if isinstance(emotion, dict) else False
                    expr_observed_ts = float(emotion.get("observed_ts") or 0.0) if isinstance(emotion, dict) else 0.0
                    expr_conf = 0.0
                    try:
                        expr_conf = float(
                            best.get("expression_confidence")
                            or best.get("emotion_confidence")
                            or emotion.get("conf")
                            or 0.0
                        )
                    except Exception:
                        expr_conf = 0.0
                    bus.publish_json(
                        TOPICS["face_hint"],
                        {
                            "type": "face_hint.v1",
                            "ts": ts,
                            "source": head.source_name,
                            "frame": {"w": fw, "h": fh},
                            "face": {
                                "center_xy": [cx, cy],
                                "bbox_xyxy": [x1, y1, x2, y2],
                                "confidence": float(best.get("conf", 0.0) or 0.0),
                                "name": str(best.get("name") or ""),
                            },
                        },
                    )
                    bus.publish_json(
                        TOPICS["face_state"],
                        {
                            "type": "face_state.v1",
                            "ts": ts,
                            "source": head.source_name,
                            "frame": {"w": fw, "h": fh},
                            "face": {
                                "center_xy": [cx, cy],
                                "bbox_xyxy": [x1, y1, x2, y2],
                                "confidence": float(best.get("conf", 0.0) or 0.0),
                                "name": str(best.get("name") or ""),
                                "expression": expr,
                                "expression_confidence": expr_conf,
                                "expression_stale": bool(expr_stale),
                                "expression_observed_ts": expr_observed_ts,
                            },
                        },
                    )
        if present:
            last_seen_ts = ts
        with body_seen_lock:
            if body_seen_ts > last_seen_ts:
                last_seen_ts = body_seen_ts

        active = present or ((ts - last_seen_ts) <= head.active_hold_s)
        should_sleep = (ts - last_seen_ts) > head.idle_to_sleep_s

        if active and not body_awake:
            woke = wake_on_lan(head.wol_mac, head.wol_broadcast)
            bus.publish_json(
                TOPICS["power_state"],
                {
                    "type": "power_state.v1",
                    "ts": ts,
                    "source": head.source_name,
                    "device": "kinect-body",
                    "state": "waking" if woke else "awake",
                    "reason": "presence",
                    "ttl_s": int(head.active_hold_s),
                },
            )
            body_awake = True

        if should_sleep and body_awake:
            bus.publish_json(
                TOPICS["power_state"],
                {
                    "type": "power_state.v1",
                    "ts": ts,
                    "source": head.source_name,
                    "device": "kinect-body",
                    "state": "cooldown",
                    "reason": "timeout",
                    "ttl_s": int(head.idle_to_sleep_s),
                },
            )
            body_awake = False

        mode = "active" if active else "idle"
        if mode != last_mode:
            try:
                if mode == "active":
                    set_runtime(head.runtime_url, infer_fps=8.0, enabled=True)
                else:
                    set_runtime(head.runtime_url, infer_fps=2.0, enabled=False)
            except Exception:
                pass
            last_mode = mode

        bus.publish_json(
            TOPICS["presence"],
            {
                "type": "presence.v1",
                "ts": ts,
                "source": head.source_name,
                "camera_id": "head_cam_0",
                "presence": present,
                "confidence": 0.9 if present else 0.1,
                "motion": {"detected": present, "level": 0.8 if present else 0.0},
                "hints": {"direction": "unknown"},
            },
        )
        time.sleep(head.poll_s)


if __name__ == "__main__":
    main()
