#!/usr/bin/env python3
"""Identity bridge: face recognition + introduction trigger.

Subscribes to gk/body/identity/unknown, fetches the snapshot from kinect_hub,
runs face_recognition against reference images in config/identity_references/,
then either publishes a face_hint (known person) or a vision_result with
needs_intro: true (unknown person).
"""

from __future__ import annotations

import io
import logging
import os
import pathlib
import sys
import threading
import time
from typing import Optional

import requests

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from glados_kinect.bus import MqttBus
from glados_kinect.config import MqttConfig
from glados_kinect.topics import TOPICS

_LOG = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config from environment
# ---------------------------------------------------------------------------
KINECT_HUB_URL = os.getenv("KINECT_HUB_URL", "http://localhost:9070").rstrip("/")
IDENTITY_REFS_DIR = os.getenv(
    "IDENTITY_REFS_DIR",
    str(pathlib.Path(__file__).resolve().parents[1] / "config" / "identity_references"),
)
MATCH_THRESHOLD = float(os.getenv("IDENTITY_MATCH_THRESHOLD", "0.5"))
TRACK_COOLDOWN_S = float(os.getenv("IDENTITY_TRACK_COOLDOWN_S", "30.0"))
REFS_RELOAD_INTERVAL_S = float(os.getenv("IDENTITY_REFS_RELOAD_S", "60.0"))

# ---------------------------------------------------------------------------
# face_recognition import guard
# ---------------------------------------------------------------------------
try:
    import face_recognition  # type: ignore
    import numpy as np  # type: ignore
    _FR_AVAILABLE = True
except ImportError:
    _LOG.warning(
        "face_recognition library not installed — identity_bridge cannot run. "
        "Install with: pip install face_recognition"
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
# Reference encodings (hot-reloadable)
# ---------------------------------------------------------------------------
_refs_lock = threading.Lock()
_known_encodings: dict[str, "np.ndarray"] = {}
_refs_mtime: float = 0.0
_refs_last_check_ts: float = 0.0


def _load_references(ref_dir: str) -> dict[str, "np.ndarray"]:
    """Load face encodings from *.jpg files in ref_dir.

    The stem of each filename becomes the person name.
    Only the first detected face per image is used.
    """
    result: dict[str, "np.ndarray"] = {}
    p = pathlib.Path(ref_dir)
    if not p.is_dir():
        _LOG.warning("identity_references dir not found: %s", ref_dir)
        return result
    for img_path in p.glob("*.jpg"):
        name = img_path.stem
        try:
            img = face_recognition.load_image_file(str(img_path))
            encs = face_recognition.face_encodings(img)
            if encs:
                result[name] = encs[0]
                _LOG.debug("Loaded reference: %s", name)
            else:
                _LOG.warning("No face found in reference image: %s", img_path)
        except Exception as exc:
            _LOG.warning("Failed to load reference %s: %s", img_path, exc)
    _LOG.info("Loaded %d identity reference(s) from %s", len(result), ref_dir)
    return result


def _refs_dir_mtime(ref_dir: str) -> float:
    p = pathlib.Path(ref_dir)
    try:
        return p.stat().st_mtime
    except Exception:
        return 0.0


def _maybe_reload_refs() -> None:
    """Reload reference encodings if dir mtime changed or reload interval elapsed."""
    global _known_encodings, _refs_mtime, _refs_last_check_ts
    now = time.time()
    if (now - _refs_last_check_ts) < REFS_RELOAD_INTERVAL_S:
        return
    _refs_last_check_ts = now
    mtime = _refs_dir_mtime(IDENTITY_REFS_DIR)
    if mtime != _refs_mtime:
        new_encodings = _load_references(IDENTITY_REFS_DIR)
        with _refs_lock:
            _known_encodings = new_encodings
            _refs_mtime = mtime
        _LOG.info("Reloaded %d reference(s) (mtime changed)", len(new_encodings))


# ---------------------------------------------------------------------------
# Face matching
# ---------------------------------------------------------------------------
def _match_face(snapshot_bytes: bytes) -> tuple[Optional[str], float]:
    """Return (name, confidence) for the best match, or (None, 0.0) if unknown."""
    with _refs_lock:
        known = dict(_known_encodings)
    if not known:
        return None, 0.0

    try:
        img = face_recognition.load_image_file(io.BytesIO(snapshot_bytes))
    except Exception as exc:
        _LOG.warning("Failed to decode snapshot: %s", exc)
        return None, 0.0

    encs = face_recognition.face_encodings(img)
    if not encs:
        _LOG.debug("No face found in snapshot")
        return None, 0.0

    face_enc = encs[0]
    best_name: Optional[str] = None
    best_distance: float = 1.0

    for name, ref_enc in known.items():
        distance = float(face_recognition.face_distance([ref_enc], face_enc)[0])
        if distance < best_distance:
            best_distance = distance
            best_name = name

    if best_distance < MATCH_THRESHOLD:
        confidence = float(1.0 - best_distance)
        _LOG.debug("Matched: %s (distance=%.3f, confidence=%.3f)", best_name, best_distance, confidence)
        return best_name, confidence

    _LOG.debug("No match (best distance=%.3f)", best_distance)
    return None, 0.0


# ---------------------------------------------------------------------------
# Snapshot fetch
# ---------------------------------------------------------------------------
def _fetch_snapshot(snapshot_url: str, timeout_s: float = 3.0) -> Optional[bytes]:
    """Fetch snapshot bytes from kinect_hub. snapshot_url may be relative (e.g. /preview.jpg)."""
    if snapshot_url.startswith("/"):
        url = f"{KINECT_HUB_URL}{snapshot_url}"
    else:
        url = snapshot_url
    try:
        resp = requests.get(url, timeout=timeout_s)
        resp.raise_for_status()
        return resp.content
    except Exception as exc:
        _LOG.warning("Failed to fetch snapshot from %s: %s", url, exc)
        return None


# ---------------------------------------------------------------------------
# Per-track cooldown
# ---------------------------------------------------------------------------
_track_cooldown: dict[str, float] = {}
_track_cooldown_lock = threading.Lock()


def _should_skip(track_id: str) -> bool:
    now = time.time()
    with _track_cooldown_lock:
        last_ts = _track_cooldown.get(track_id, 0.0)
        if (now - last_ts) < TRACK_COOLDOWN_S:
            return True
        _track_cooldown[track_id] = now
        return False


# ---------------------------------------------------------------------------
# Event handler
# ---------------------------------------------------------------------------
def _on_identity_unknown(event: dict, bus: MqttBus) -> None:
    """Handle gk/body/identity/unknown events."""
    _maybe_reload_refs()

    track_id = str(event.get("track_id") or "")
    if not track_id:
        return

    if _should_skip(track_id):
        _LOG.debug("Skipping track_id=%s (cooldown)", track_id)
        return

    snapshot_url = str(event.get("snapshot_url") or "/preview.jpg")
    snapshot_bytes = _fetch_snapshot(snapshot_url)
    if not snapshot_bytes:
        return

    ts = time.time()
    name, confidence = _match_face(snapshot_bytes)

    if name is not None:
        # Known person — publish face_hint
        bus.publish_json(
            TOPICS["face_hint"],
            {
                "type": "face_hint.v1",
                "ts": ts,
                "source": "identity-bridge",
                "bbox_xyxy": list(event.get("bbox_xyxy") or []),
                "center_xy": [],
                "name": name,
                "confidence": confidence,
            },
        )
        _LOG.info("Identified %s (confidence=%.2f) for track_id=%s", name, confidence, track_id)
    else:
        # Unknown person — trigger introduction flow
        bus.publish_json(
            TOPICS["vision_result"],
            {
                "type": "vision_result.v1",
                "ts": ts,
                "source": "identity-bridge",
                "summary": "Unknown person in room",
                "status": "unknown",
                "needs_intro": True,
                "confidence": 0.0,
            },
        )
        _LOG.info("Unknown person for track_id=%s — needs_intro published", track_id)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    # Load references at startup
    global _known_encodings, _refs_mtime, _refs_last_check_ts
    _known_encodings = _load_references(IDENTITY_REFS_DIR)
    _refs_mtime = _refs_dir_mtime(IDENTITY_REFS_DIR)
    _refs_last_check_ts = time.time()

    bus = MqttBus(MqttConfig(), "identity")
    if not bus.connect():
        bus.connect_async()
    bus.loop_start()

    bus.subscribe_json(TOPICS["identity_unknown"], lambda event: _on_identity_unknown(event, bus))
    _LOG.info(
        "identity_bridge running — hub=%s refs=%s threshold=%.2f cooldown=%.0fs",
        KINECT_HUB_URL,
        IDENTITY_REFS_DIR,
        MATCH_THRESHOLD,
        TRACK_COOLDOWN_S,
    )

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        bus.stop()
        _LOG.info("identity_bridge stopped")


if __name__ == "__main__":
    main()
