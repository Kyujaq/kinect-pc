# Glados-Kinect Handoff (2026-02-17)

## Scope of this checkpoint
- Kinect PC tracking was moved to a YOLO-first pipeline and stabilized vs prior CSRT drift.
- Control panel and preview/debug features were expanded so you can run and inspect the stack without CLI commands.
- Identity/gesture/enrollment scaffolding is in place (topics + contracts + API routes), ready for iterative tuning.

## Current architecture (high-level)
- `Kinect PC (this repo)`: wide-angle perception, person detection/tracking, publish state/events, UI/control panel.
- `Pi stack (separate repos on Z:)`: face-focused processing, expression/gesture specialization, Home Assistant satellite behavior.
- `MQTT broker`: running on server `192.168.2.205:1883` and used as the event bus.

## Key files changed in this checkpoint
- `services/kinect_hub.py`: tracking behavior, perf instrumentation, preview/pi debug, identity enrollment hooks.
- `services/head_bridge.py`: face/emotion state handling with freshness/staleness support.
- `services/voice_event_publisher.py`: identity-intro intent wiring.
- `src/glados_kinect/intent_parser.py`: identity-related intent parsing.
- `src/glados_kinect/topics.py`: new topic constants.
- `docs/ARCHITECTURE.md`: architecture updates.
- `docs/IDENTITY_TRACKING.md`: identity flow details.
- `contracts/events/*.json`: event contracts added for identity/gesture/face-state.

## Event contracts added
- `contracts/events/identity_unknown.v1.json`
- `contracts/events/identity_enroll_request.v1.json`
- `contracts/events/identity_enroll_state.v1.json`
- `contracts/events/gesture.v1.json`
- `contracts/events/face_state.v1.json`

## Runtime notes
- Main branch currently assumes the YOLO detector path (with OpenVINO/ONNX options tested).
- `data/identity_samples/` now ignored from git for local enrollment captures.
- Local identity config template is in `config/identities.example.json`; actual `config/identities.json` stays local.

## Known state / risks
- Detection/tracking is significantly improved, but identity tuning (angles, re-acquire policy, enrollment quality) still needs iteration.
- CPU load can still be high on laptop-class hardware when full preview/debug is enabled.
- Pi-side changes were made in mapped drives (`Z:\pi-vision`, `Z:\linux-voice-assistant`) and are not versioned in this repo.

## Cross-repo dependency note (important)
The following are expected to stay aligned with this repo:
- `Z:\pi-vision\app.py` (face/emotion/gesture publish behavior, focus face payload)
- `Z:\linux-voice-assistant\voice_event_publisher.py` (identity intro publish)

## Bring-up checklist on another machine
1. Install Kinect prerequisites per `docs/KINECT_SETUP.md`.
2. Clone this repo and create Python env(s) as documented.
3. Configure MQTT/env vars to point to `192.168.2.205:1883`.
4. Start control panel and verify UI access.
5. Verify detector + preview + publish paths in control panel.
6. Verify identity endpoints and MQTT event flow.

## Suggested immediate next steps after transfer
1. Re-validate end-to-end latency/FPS on target machine with perf panel.
2. Complete identity lock policy tuning (`unknown`, `reacquire`, stale windows).
3. Reconnect Pi-focused face/expression loop and validate with real Pi camera once available.
4. Add regression checklist script for startup sanity (MQTT, Kinect source, model path, UI reachability).
