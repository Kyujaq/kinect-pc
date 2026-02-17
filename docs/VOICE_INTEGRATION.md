# Voice Integration

## Goal

Support directives like:
- "look at me"
- "look at her"
- "look at what I'm holding"

using MQTT events that the body service consumes.

## Hook Script

Use:
`services/voice_event_publisher.py`

This script can:
1. Publish a generic `vision_request.v1` on `stt_start`/`wakeword`.
2. Parse phrase text and publish `look_command.v1`.
3. Publish `identity_lock.v1` for `look_me`.

## linux-voice-assistant Integration

Baseline command hook:
`--stt-start-command "python3 /srv/voice_event_publisher.py --event stt_start"`

If you have access to the recognized text in automation/pipeline, call:
`python3 /srv/voice_event_publisher.py --event wakeword --text \"look at me\" --identity quentin`

## Manual Test

`python services/look_command.py --text "look at what im holding" --identity quentin`

Expected:
1. `look_command.v1` published.
2. `kinect_hub` switches look mode.
3. On next vision request, result summary includes active mode.
