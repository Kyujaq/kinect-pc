# Control Panel

## Purpose

Single UI to start/stop stack services so you do not need to remember commands.

## Run

`powershell -ExecutionPolicy Bypass -File scripts/run-control.ps1`

Open:
`http://localhost:9080`

## Features

1. Start/stop all (`head`, `body`, `brain`).
2. Start/stop each service independently.
3. Optional simulator service (`body_sim`).
4. Service status with PID.
5. Recent logs per service.
6. Link to body debug UI (`http://localhost:9070`) when `body` runs.

## Auto Start (Windows)

Install auto-start + auto-restart task:

`powershell -ExecutionPolicy Bypass -File scripts/install-control-panel-autostart.ps1`

Check status:

`powershell -ExecutionPolicy Bypass -File scripts/status-control-panel-autostart.ps1`

Remove task:

`powershell -ExecutionPolicy Bypass -File scripts/remove-control-panel-autostart.ps1`

## Notes

1. `body` and `body_sim` are mutually exclusive.
2. Environment variables are loaded from `.env` and passed to child services.
3. Logs are written to `logs/*.log`.
4. `body` uses `KINECT_PYTHON` from `.env` when set, otherwise it uses the control panel Python interpreter.
