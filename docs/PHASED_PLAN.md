# Phased Plan

## Phase 0: Baseline Capture (Now)

Hardware:
- Pi 4 + USB webcam
- Kinect v2 + Windows mini PC
- Existing server stack

Deliverables:
1. Freeze event contracts in `contracts/events`.
2. Head/Body/Brain topics and message schemas agreed.
3. Pi 4 runs voice + wakeword + low-cost presence.
4. Kinect PC wakes on event and publishes tracking.

Exit criteria:
- End-to-end: wakeword -> body wake -> tracking event -> memory update.

## Phase 1: Integrate Existing Code

Use current projects as sources:
- `pi-vision` for pose/ROI/action and runtime controls
- `linux-voice-assistant` for wakeword/HA satellite hooks

Deliverables:
1. Move/adapt key modules into this repo behind new contracts.
2. Replace hardcoded URLs/IDs with env config.
3. Keep event-first design (JSON + still images only when needed).

Exit criteria:
- No hardcoded host IPs or Letta IDs in runtime scripts.

## Phase 2: Power and Presence Hardening

Deliverables:
1. Body wake/sleep manager with timeouts and retries.
2. Coarse presence confidence model on head.
3. Event throttling and backoff under noisy scenes.

Exit criteria:
- Body uptime reduced during inactive windows.

## Phase 3: Pi 5 Upgrade Path (When Hardware Arrives)

New hardware:
- Pi 5
- Autofocus camera
- AI Hat+
- PIR and GPIO modules

Deliverables:
1. Switch profile to `pi5-target.env`.
2. Add autofocus control service interface.
3. Add PIR/GPIO adapter service feeding same `presence` contract.
4. Optional on-head accelerated models without changing upstream contracts.

Exit criteria:
- Existing automations and events continue to work unchanged.

## Non-Goals (for now)

- Continuous full video streaming to server.
- Tight coupling between actuator code and HA automations.
- Hardware-specific logic leaked into core message schema.
