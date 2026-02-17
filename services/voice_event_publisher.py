#!/usr/bin/env python3
"""Command hook for linux-voice-assistant STT lifecycle."""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from glados_kinect.bus import MqttBus
from glados_kinect.config import MqttConfig
from glados_kinect.intent_parser import parse_identity_enroll_command, parse_look_command
from glados_kinect.topics import TOPICS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--event", choices=["stt_start", "stt_stop", "wakeword"], required=True)
    parser.add_argument("--identity", default="")
    parser.add_argument("--text", default="")
    args = parser.parse_args()

    bus = MqttBus(MqttConfig(), "voice-hook")
    connected = bus.connect()
    if not connected:
        bus.connect_async()
    bus.loop_start()
    if not connected:
        # Give async connect a short window for one-shot publish.
        time.sleep(0.25)

    ts = time.time()
    if args.event in ("stt_start", "wakeword"):
        bus.publish_json(
            TOPICS["vision_request"],
            {
                "type": "vision_request.v1",
                "ts": ts,
                "source": "pi-head",
                "request_id": f"voice-{int(ts)}",
                "mode": "rich",
                "reason": args.event,
                "target_hint": {"center_xy": [0, 0], "bbox_xyxy": [0, 0, 0, 0]},
                "tasks": ["describe_scene"],
            },
        )

    phrase = args.text.strip()
    if phrase:
        parsed = parse_look_command(phrase)
        if parsed.get("kind") != "none":
            identity = args.identity.strip() or os.getenv("DEFAULT_IDENTITY", "").strip()
            payload = {
                "type": "look_command.v1",
                "ts": ts,
                "source": "pi-head",
                "kind": parsed["kind"],
                "text": phrase,
                "tasks": parsed.get("tasks", []),
                "identity": identity,
                "ttl_s": 120,
            }
            bus.publish_json(TOPICS["look_command"], payload)
            if parsed["kind"] == "look_me" and identity:
                bus.publish_json(
                    TOPICS["identity_lock"],
                    {
                        "type": "identity_lock.v1",
                        "ts": ts,
                        "source": "pi-head",
                        "identity": identity,
                        "reason": "voice",
                        "ttl_s": 120,
                    },
                )

        enroll = parse_identity_enroll_command(phrase)
        if enroll.get("kind") == "identity_introduce":
            name = str(enroll.get("name") or "").strip()
            if name:
                bus.publish_json(
                    TOPICS["identity_enroll_request"],
                    {
                        "type": "identity_enroll_request.v1",
                        "ts": ts,
                        "source": "pi-head",
                        "name": name,
                        "text": phrase,
                        "consent_required": True,
                        "confirm_via": "thumbs_up",
                        "sample_count": 8,
                    },
                )

    if args.identity:
        bus.publish_json(
            TOPICS["identity_lock"],
            {
                "type": "identity_lock.v1",
                "ts": ts,
                "source": "pi-head",
                "identity": args.identity,
                "reason": args.event,
                "ttl_s": 120,
            },
        )

    bus.stop()


if __name__ == "__main__":
    main()
