# Migration Notes

## Current Source Projects

- `Z:\pi-vision`
- `Z:\linux-voice-assistant`

## Observed Useful Components

From `pi-vision`:
- `app.py`: snapshot, runtime tuning, preview/crop APIs
- `pir_gate.py`: dynamic runtime control + hint channel
- `servo_track.py`: tracking loop and fallback behavior

From `linux-voice-assistant`:
- `linux_voice_assistant/__main__.py`: runtime args and wakeword setup
- `linux_voice_assistant/satellite.py`: STT lifecycle events and command hooks
- `vision_push.py`: memory-update pattern for pending/final vision state

## Gaps To Resolve During Port

1. `vision_push.py` uses hardcoded network addresses/IDs.
2. Existing flow references `:9030/summary`, while `pi-vision` exposes `:9020` APIs.
3. `.rej` files exist in `linux-voice-assistant` and should be cleaned after merge validation.
4. ESP32-related pathing should be removed from active design.

## Porting Strategy

1. Port behavior, not file structure.
2. Keep adapters for old APIs while introducing new contracts.
3. Treat Pi4 profile as default and Pi5 profile as feature flags.
