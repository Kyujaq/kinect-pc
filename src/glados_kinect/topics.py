"""MQTT topic map shared across head/body/brain."""

TOPICS = {
    "presence": "gk/head/presence",
    "face_hint": "gk/head/face_hint",
    "tracking": "gk/body/tracking",
    "power_state": "gk/head/power_state",
    "vision_request": "gk/brain/vision/request",
    "vision_result": "gk/body/vision/result",
    "identity_lock": "gk/brain/identity/lock",
    "identity_state": "gk/body/identity/state",
    "look_command": "gk/brain/look/command",
    "body_status": "gk/body/status",
}
