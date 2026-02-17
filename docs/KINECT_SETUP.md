# Kinect Setup

## Goal

Run `services/kinect_hub.py` on the Windows mini PC with Kinect v2, with webcam fallback if Kinect runtime is unavailable.

## Prerequisites (Windows, Kinect PC)

1. Kinect v2 sensor + USB3 adapter.
2. Kinect for Windows Runtime 2.0 installed.
3. Python 3.10+ installed.
4. In repo:
`pip install -e .`

Optional real Kinect package:
`pip install pykinect2`

If `pykinect2` cannot initialize, service falls back to `opencv_webcam`.

## Recommended Dedicated Environment

Use a dedicated Python 3.10 venv for Kinect wrappers:

`powershell -ExecutionPolicy Bypass -File scripts/setup-kinect-venv.ps1`

Check setup:

`powershell -ExecutionPolicy Bypass -File scripts/check-kinect-venv.ps1`

This writes `KINECT_PYTHON=...` into `.env`.
`control_panel.py` uses that interpreter for the `body` service.

## Run

`python services/kinect_hub.py --host 0.0.0.0 --port 9070`

Open:
`http://localhost:9070`

## Behavior

1. Service starts in stopped state (low resource).
2. Click `Start Kinect` to begin capture/processing.
3. Click `Stop Kinect` to release capture resources.
4. Service publishes:
- `tracking.v1`
- `vision_result.v1` on request
- `identity_state.v1` on lock events
- `body_status.v1` on start/stop

## MQTT-Controlled Power

`kinect_hub` also reacts to `power_state.v1`:
- `waking` or `awake` -> starts capture
- `cooldown` or `sleep` -> stops capture
