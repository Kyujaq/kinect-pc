"""Environment configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return int(value)


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return float(value)


@dataclass(frozen=True)
class MqttConfig:
    host: str = _env("MQTT_HOST", "127.0.0.1")
    port: int = _env_int("MQTT_PORT", 1883)
    username: str = _env("MQTT_USERNAME", "")
    password: str = _env("MQTT_PASSWORD", "")
    client_prefix: str = _env("MQTT_CLIENT_PREFIX", "glados-kinect")


@dataclass(frozen=True)
class HeadConfig:
    source_name: str = _env("HEAD_SOURCE_NAME", "pi-head")
    pose_url: str = _env("PI_VISION_POSE_URL", "http://127.0.0.1:9020/snapshot_pose")
    runtime_url: str = _env("PI_VISION_RUNTIME_URL", "http://127.0.0.1:9020/runtime")
    poll_s: float = _env_float("HEAD_POLL_S", 0.5)
    active_hold_s: float = _env_float("ACTIVE_HOLD_S", 10.0)
    idle_to_sleep_s: float = _env_float("IDLE_TO_SLEEP_S", 90.0)
    wol_mac: str = _env("BODY_WOL_MAC", "")
    wol_broadcast: str = _env("BODY_WOL_BROADCAST", "255.255.255.255")


@dataclass(frozen=True)
class BrainConfig:
    letta_url: str = _env("LETTA_URL", "")
    agent_id: str = _env("LETTA_AGENT_ID", "")
    block_label: str = _env("LETTA_BLOCK_LABEL", "vision.latest")
    timeout_s: float = _env_float("LETTA_TIMEOUT_S", 8.0)


@dataclass(frozen=True)
class BodyConfig:
    source_name: str = _env("BODY_SOURCE_NAME", "kinect-body")
    track_hz: float = _env_float("BODY_TRACK_HZ", 8.0)
    lock_ttl_s: float = _env_float("IDENTITY_LOCK_TTL_S", 120.0)

