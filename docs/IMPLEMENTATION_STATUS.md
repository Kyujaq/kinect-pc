# Implementation Status

## Implemented

1. MQTT event contracts for presence/tracking/vision/power/identity/look.
2. `head_bridge` for Pi-vision polling and power-state publishing.
3. `brain_bridge` for vision request generation and Letta block updates.
4. `kinect_hub` body service:
- real Kinect v2 input path (`pykinect2` when available)
- webcam fallback path
- identity lock handling
- power-state reactive start/stop
- debug UI with live MJPEG and controls
5. Voice command hooks:
- `voice_event_publisher.py` for STT/wakeword hooks
- phrase parsing for "look at me/her/him/what im holding/look around"

## Pending (Next Iteration)

1. Replace simple face detections with robust re-identification model stack.
2. Replace placeholder vision result generation with actual YOLO/VLM call chain.
3. Add Bluetooth identity confidence input adapter.
4. Add persistent track IDs from Kinect body/skeleton frames with stronger reassociation.
