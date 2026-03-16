#!/usr/bin/env python3
"""Head bridge: publishes presence/power events from body tracking MQTT."""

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


KINECT_HUB_URL = os.getenv("KINECT_HUB_URL", "http://localhost:9070")
HA_URL        = os.getenv("HA_URL", "http://192.168.2.205:9123")
HA_TOKEN      = os.getenv("HA_TOKEN", "")
HA_TOGGLE     = "input_boolean.kinect_room_occupied"


def _ha_set_toggle(state: str) -> None:
    if not HA_TOKEN:
        return
    try:
        requests.post(
            f"{HA_URL}/api/services/input_boolean/turn_{state}",
            headers={"Authorization": f"Bearer {HA_TOKEN}"},
            json={"entity_id": HA_TOGGLE},
            timeout=2,
        )
    except Exception:
        pass


def ha_toggle_on() -> bool:
    """Return True if the HA kinect_room_occupied toggle is on (or HA unreachable)."""
    if not HA_TOKEN:
        return True  # no token configured — default to always run
    try:
        r = requests.get(
            f"{HA_URL}/api/states/{HA_TOGGLE}",
            headers={"Authorization": f"Bearer {HA_TOKEN}"},
            timeout=2,
        )
        return r.json().get("state", "on") == "on"
    except Exception:
        return True  # fail open — don't kill kinect if HA is unreachable


def now() -> float:
    return time.time()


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


def kinect_start() -> bool:
    try:
        r = requests.post(f"{KINECT_HUB_URL}/api/start_kinect_only", timeout=3)
        return r.json().get("ok", False)
    except Exception:
        return False


def kinect_stop() -> bool:
    try:
        r = requests.post(f"{KINECT_HUB_URL}/api/stop", timeout=3)
        return r.json().get("ok", False)
    except Exception:
        return False


def kinect_hub_state() -> str:
    try:
        r = requests.get(f"{KINECT_HUB_URL}/api/status", timeout=3)
        return r.json().get("state", "unknown")
    except Exception:
        return "unknown"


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

    # PIR / external power_state: on alert from another source -> wake up
    def on_pir_power_state(event: dict) -> None:
        source = str(event.get("source", ""))
        if source == head.source_name:
            return  # ignore own events
        state = str(event.get("state", ""))
        if state in ("alert", "awake", "waking"):
            _ha_set_toggle("on")
            kinect_start()

    bus.subscribe_json(TOPICS["power_state"], on_pir_power_state)

    # Gesture: wave wakes kinect — same as PIR trigger
    def on_gesture(event: dict) -> None:
        gesture = str(event.get("gesture") or "")
        source = str(event.get("source") or "")
        if source == head.source_name:
            return  # ignore own events
        if gesture == "wave":
            _ha_set_toggle("on")
            kinect_start()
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

    # Watchdog: HA toggle is the only authority on whether kinect should run
    # toggle ON  -> restart kinect if stopped
    # toggle OFF -> stop kinect if running
    # head_bridge only sets toggle ON (when it detects someone)
    # turning it OFF is HA's job (automations: watch sleep, other room, manual)
    def watchdog_loop() -> None:
        time.sleep(15)  # let kinect_hub initialise first
        while True:
            try:
                toggle = ha_toggle_on()
                state = kinect_hub_state()
                if toggle and state == "stopped":
                    kinect_start()
                elif not toggle and state == "running":
                    kinect_stop()
            except Exception:
                pass
            time.sleep(30)

    threading.Thread(target=watchdog_loop, daemon=True, name="kinect-watchdog").start()

    body_awake = False
    last_mode = "idle"

    while True:
        ts = now()

        # presence from body tracking MQTT
        with body_seen_lock:
            present = body_seen_ts > 0 and (now() - body_seen_ts) <= head.active_hold_s

        if present and not body_awake:
            _ha_set_toggle("on")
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

        if not present and body_awake:
            body_awake = False

        mode = "active" if present else "idle"
        if mode != last_mode:
            pass  # set_runtime disabled -- pi_vision runtime URL offline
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
