#!/usr/bin/env python3
"""Publish parsed look command from raw text."""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from glados_kinect.bus import MqttBus
from glados_kinect.config import MqttConfig
from glados_kinect.intent_parser import parse_look_command
from glados_kinect.topics import TOPICS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True)
    parser.add_argument("--identity", default="")
    args = parser.parse_args()

    parsed = parse_look_command(args.text)
    if parsed.get("kind") == "none":
        print("no-op: text does not match look command")
        return

    bus = MqttBus(MqttConfig(), "look-command")
    connected = bus.connect()
    if not connected:
        bus.connect_async()
    bus.loop_start()
    if not connected:
        time.sleep(0.25)
    ts = time.time()

    bus.publish_json(
        TOPICS["look_command"],
        {
            "type": "look_command.v1",
            "ts": ts,
            "source": "manual",
            "kind": parsed["kind"],
            "text": args.text,
            "tasks": parsed.get("tasks", []),
            "identity": args.identity.strip(),
            "ttl_s": 120,
        },
    )
    if parsed["kind"] == "look_me" and args.identity.strip():
        bus.publish_json(
            TOPICS["identity_lock"],
            {
                "type": "identity_lock.v1",
                "ts": ts,
                "source": "manual",
                "identity": args.identity.strip(),
                "reason": "manual",
                "ttl_s": 120,
            },
        )
    bus.stop()
    print(f"published: {parsed['kind']}")


if __name__ == "__main__":
    main()
