"""MQTT topic map shared across head/body/brain."""

TOPICS = {
    "presence": "gk/head/presence",
    "face_hint": "gk/head/face_hint",
    "face_state": "gk/head/face_state",
    "tracking": "gk/body/tracking",
    "power_state": "gk/head/power_state",
    "vision_request": "gk/brain/vision/request",
    "vision_result": "gk/body/vision/result",
    "identity_lock": "gk/brain/identity/lock",
    "identity_state": "gk/body/identity/state",
    "identity_unknown": "gk/body/identity/unknown",
    "identity_enroll_request": "gk/brain/identity/enroll/request",
    "identity_enroll_state": "gk/body/identity/enroll/state",
    "gesture": "gk/body/gesture",
    "gesture_attention": "gk/gesture/attention",
    "audio_beam": "gk/body/audio_beam",
    "look_command": "gk/brain/look/command",
    "body_status": "gk/body/status",
}
