#!/usr/bin/env python3
"""Body tracker service with identity lock semantics."""

from __future__ import annotations

import pathlib
import sys
import time
from typing import Optional

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from glados_kinect.bus import MqttBus
from glados_kinect.config import BodyConfig, MqttConfig
from glados_kinect.topics import TOPICS


def _ts() -> float:
    return time.time()


def main() -> None:
    cfg = BodyConfig()
    bus = MqttBus(MqttConfig(), "body")
    if not bus.connect():
        bus.connect_async()
    bus.loop_start()

    lock_identity: Optional[str] = None
    lock_until = 0.0

    def on_identity_lock(event: dict) -> None:
        nonlocal lock_identity, lock_until
        identity = str(event.get("identity") or "").strip()
        ttl = float(event.get("ttl_s") or cfg.lock_ttl_s)
        if not identity:
            return
        lock_identity = identity
        lock_until = _ts() + max(5.0, ttl)
        bus.publish_json(
            TOPICS["identity_state"],
            {
                "type": "identity_state.v1",
                "ts": _ts(),
                "source": cfg.source_name,
                "identity": lock_identity,
                "state": "locked",
                "ttl_s": int(max(0.0, lock_until - _ts())),
            },
        )

    def on_vision_request(event: dict) -> None:
        request_id = str(event.get("request_id") or "req-local")
        bus.publish_json(
            TOPICS["vision_result"],
            {
                "type": "vision_result.v1",
                "ts": _ts(),
                "source": cfg.source_name,
                "request_id": request_id,
                "status": "pending",
                "summary": "Vision processing started",
                "objects": [],
                "actions": [],
                "confidence": 0.0,
                "artifacts": {"snapshot_url": "", "crop_url": ""},
                "error": {"code": "", "message": ""},
            },
        )

    bus.subscribe_json(TOPICS["identity_lock"], on_identity_lock)
    bus.subscribe_json(TOPICS["vision_request"], on_vision_request)

    dt = 1.0 / max(1.0, cfg.track_hz)
    x = 320.0
    y = 180.0
    direction = 1.0

    while True:
        now = _ts()
        if now > lock_until:
            lock_identity = None

        x += 8.0 * direction
        if x > 580:
            direction = -1.0
        if x < 60:
            direction = 1.0

        bus.publish_json(
            TOPICS["tracking"],
            {
                "type": "tracking.v1",
                "ts": now,
                "source": cfg.source_name,
                "frame": {"w": 640, "h": 360},
                "target": {
                    "id": "person_locked" if lock_identity else "person_0",
                    "center_xy": [int(x), int(y)],
                    "depth_m": 1.8,
                    "confidence": 0.88 if lock_identity else 0.7,
                },
                "pose": {"skeleton": [], "facing": "front"},
                "identity": {
                    "locked": bool(lock_identity),
                    "label": lock_identity or "",
                    "lock_ttl_s": int(max(0.0, lock_until - now)) if lock_identity else 0,
                },
            },
        )
        time.sleep(dt)


if __name__ == "__main__":
    main()
