#!/usr/bin/env python3
"""Vision result bridge: subscribes to vision requests, calls omni/observe, publishes results."""

from __future__ import annotations

import base64
import os
import pathlib
import sys
import time

import requests

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from glados_kinect.bus import MqttBus
from glados_kinect.config import MqttConfig
from glados_kinect.topics import TOPICS

KINECT_HUB_URL = os.getenv("KINECT_HUB_URL", "http://localhost:9070")
OMNI_URL = os.getenv("OMNI_URL", "http://192.168.2.242:9909")
THROTTLE_S = 15.0


def now() -> float:
    return time.time()


def fetch_snapshot(timeout_s: float = 3.0) -> bytes | None:
    try:
        resp = requests.get(f"{KINECT_HUB_URL}/preview.jpg", timeout=timeout_s)
        resp.raise_for_status()
        return resp.content
    except Exception:
        return None


def observe(image_bytes: bytes, timeout_s: float = 30.0) -> str | None:
    image_b64 = base64.b64encode(image_bytes).decode("ascii")
    try:
        resp = requests.post(
            f"{OMNI_URL}/omni/observe",
            json={"image_b64": image_b64},
            timeout=timeout_s,
        )
        if resp.status_code == 200:
            return resp.json().get("observation") or ""
        # 409 = model busy, 503 = model not loaded — drop silently
        return None
    except Exception:
        return None


def main() -> None:
    bus = MqttBus(MqttConfig(), "vision-result")
    if not bus.connect():
        bus.connect_async()
    bus.loop_start()

    last_ok_ts: float = 0.0

    def on_vision_request(_event: dict) -> None:
        nonlocal last_ok_ts
        ts = now()
        if (ts - last_ok_ts) < THROTTLE_S:
            return

        image_bytes = fetch_snapshot()
        if not image_bytes:
            return

        observation = observe(image_bytes)
        if not observation:
            return

        last_ok_ts = now()
        bus.publish_json(
            TOPICS["vision_result"],
            {
                "type": "vision_result.v1",
                "ts": last_ok_ts,
                "source": "vision-result-bridge",
                "summary": observation,
                "status": "final",
                "confidence": 0.8,
            },
        )

    bus.subscribe_json(TOPICS["vision_request"], on_vision_request)

    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()
