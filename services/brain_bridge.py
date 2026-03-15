#!/usr/bin/env python3
"""Brain bridge: issue vision requests, consume results, write Letta memory."""

from __future__ import annotations

import json
import pathlib
import sys
import time
import urllib.parse
from typing import Any

import requests

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from glados_kinect.bus import MqttBus
from glados_kinect.config import BrainConfig, MqttConfig
from glados_kinect.topics import TOPICS


def update_letta_block(cfg: BrainConfig, payload: dict[str, Any]) -> None:
    if not cfg.letta_url or not cfg.agent_id or not cfg.block_label:
        return
    encoded = urllib.parse.quote(cfg.block_label, safe="")
    url = f"{cfg.letta_url}/v1/agents/{cfg.agent_id}/core-memory/blocks/{encoded}"
    requests.patch(url, json={"value": json.dumps(payload, separators=(",", ":"))}, timeout=cfg.timeout_s)


def main() -> None:
    cfg = BrainConfig()
    bus = MqttBus(MqttConfig(), "brain")
    if not bus.connect():
        bus.connect_async()
    bus.loop_start()

    last_req_ts = 0.0

    def on_presence(event: dict) -> None:
        nonlocal last_req_ts
        if not bool(event.get("presence")):
            return
        now = time.time()
        if (now - last_req_ts) < 5.0:
            return
        last_req_ts = now
        request_id = f"req-{int(now)}"
        bus.publish_json(
            TOPICS["vision_request"],
            {
                "type": "vision_request.v1",
                "ts": now,
                "source": "server-brain",
                "request_id": request_id,
                "mode": "rich",
                "reason": "wakeword",
                "target_hint": {"center_xy": [0, 0], "bbox_xyxy": [0, 0, 0, 0]},
                "tasks": ["detect_objects", "describe_scene"],
            },
        )
        update_letta_block(cfg, {"ts": now, "status": "pending"})

    def on_vision_result(event: dict) -> None:
        payload = {
            "ts": event.get("ts", time.time()),
            "status": event.get("status", "final"),
            "summary": event.get("summary", ""),
            "actions": event.get("actions", []),
            "conf": event.get("confidence", 0.0),
        }
        update_letta_block(cfg, payload)

    def on_gesture(event: dict) -> None:
        gesture = str(event.get("gesture") or "")
        confidence = float(event.get("confidence") or 0.0)
        if not gesture:
            return
        update_letta_block(cfg, {
            "ts": event.get("ts", time.time()),
            "status": "gesture",
            "summary": f"[Gesture] {gesture} detected",
            "conf": confidence,
        })

    bus.subscribe_json(TOPICS["presence"], on_presence)
    bus.subscribe_json(TOPICS["vision_result"], on_vision_result)
    bus.subscribe_json(TOPICS["gesture"], on_gesture)
    bus.loop_forever()


if __name__ == "__main__":
    main()
