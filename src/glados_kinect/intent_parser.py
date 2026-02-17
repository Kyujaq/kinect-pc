"""Simple look-command parser for voice text."""

from __future__ import annotations

import re
from typing import Any


def parse_look_command(text: str) -> dict[str, Any]:
    raw = (text or "").strip().lower()
    normalized = re.sub(r"\s+", " ", raw)

    if not normalized:
        return {"kind": "none"}

    hold_patterns = [
        "look at what i'm holding",
        "look at what im holding",
        "look what i'm holding",
        "look what im holding",
        "what am i holding",
    ]
    if any(p in normalized for p in hold_patterns):
        return {"kind": "look_holding", "tasks": ["detect_objects", "describe_scene"]}

    if "look at me" in normalized or normalized == "look me":
        return {"kind": "look_me", "tasks": ["track_identity"]}

    if "look at her" in normalized:
        return {"kind": "look_her", "tasks": ["track_secondary_person"]}

    if "look at him" in normalized:
        return {"kind": "look_him", "tasks": ["track_secondary_person"]}

    if "look around" in normalized or "scan the room" in normalized:
        return {"kind": "look_room", "tasks": ["describe_scene"]}

    if normalized.startswith("look"):
        return {"kind": "look_generic", "tasks": ["describe_scene"]}

    return {"kind": "none"}

