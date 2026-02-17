# Glados-Kinect

Distributed satellite stack for a Home Assistant + local-LLM assistant:
- `head` = Raspberry Pi (always-on voice + sentinel)
- `body` = Kinect mini PC (heavy vision + tracking when awake)
- `brain` = server (Lettabot/HA orchestration and memory)

Current development target:
- Pi 4 + USB webcam
- No ESP32, no PIR, no Pi 5 AI Hat+ yet

Future hardware target:
- Pi 5 + autofocus camera + AI Hat+
- PIR and other GPIO sensors
- Kinect v2 on Windows mini PC

## Repository Layout

- `docs/ARCHITECTURE.md`: component split, data flow, power states
- `docs/PHASED_PLAN.md`: staged delivery plan (now vs future hardware)
- `docs/MIGRATION_NOTES.md`: what exists in your current Pi repos and how to port
- `docs/IDENTITY_TRACKING.md`: stronger recognition + target lock policy
- `docs/KINECT_SETUP.md`: Windows Kinect v2 runtime/setup and service behavior
- `docs/VOICE_INTEGRATION.md`: voice command hook and phrase intent wiring
- `docs/IMPLEMENTATION_STATUS.md`: implemented vs pending items
- `docs/CONTROL_PANEL.md`: one UI to start/stop services and inspect logs
- `contracts/events/`: JSON event contracts between head/body/brain
- `config/profiles/`: runtime profiles for Pi4-dev and Pi5-target
- `services/`: runnable adapters (`head_bridge`, `kinect_hub`, `brain_bridge`, hooks)
- `src/glados_kinect/`: shared topic map, bus, config

## Core Rules

1. Keep interfaces stable across hardware upgrades.
2. Keep Pi always-on and lightweight.
3. Run heavy vision on Kinect PC when awake.
4. Trigger rich analysis only on events.

## Quick Start (Dev)

1. Create venv and install:
`pip install -e .`
2. Configure env:
`copy .env.example .env` and adjust values.
3. Start services:
- `powershell -ExecutionPolicy Bypass -File scripts/run-head.ps1`
- `powershell -ExecutionPolicy Bypass -File scripts/run-body.ps1`
- `powershell -ExecutionPolicy Bypass -File scripts/run-brain.ps1`

4. Open body debug UI:
- `http://<kinect-pc-ip>:9070`

5. Use Start/Stop buttons to control Kinect capture and RAM usage.

## Voice Hook Usage

Use `services/voice_event_publisher.py` from `linux-voice-assistant` command hooks.

Examples:
- `--stt-start-command "python3 /srv/voice_event_publisher.py --event stt_start"`
- manual phrase parse:
`python3 services/voice_event_publisher.py --event wakeword --text "look at me" --identity quentin`

Supported phrase intents:
- `look at me`
- `look at her` / `look at him`
- `look at what im holding`
- `look around`

## Body Modes

- `scripts/run-body.ps1`: real body service with Kinect/Webcam source + UI.
- `scripts/run-body-sim.ps1`: simulator-only tracker for offline testing.

## One-UI Control

Run:
- `powershell -ExecutionPolicy Bypass -File scripts/run-control.ps1`
- auto-start on login:
`powershell -ExecutionPolicy Bypass -File scripts/install-control-panel-autostart.ps1`

Open:
- `http://localhost:9080`

From that UI, you can start/stop all core services and check logs.

## Kinect Python Split

`body` can run on a dedicated interpreter set in `.env`:

`KINECT_PYTHON=C:\\Users\\Q\\Glados-Kinect\\.venv-kinect\\Scripts\\python.exe`

Set it automatically:

`powershell -ExecutionPolicy Bypass -File scripts/setup-kinect-venv.ps1`

