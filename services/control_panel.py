#!/usr/bin/env python3
"""Control panel UI for starting/stopping Glados-Kinect services."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import threading
import time
from typing import Dict

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

ROOT = pathlib.Path(__file__).resolve().parents[1]
SERVICES_DIR = ROOT / "services"
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

app = FastAPI()
_lock = threading.Lock()
_procs: Dict[str, subprocess.Popen] = {}
_log_handles: Dict[str, object] = {}


def _service_cmd(name: str) -> list[str]:
    env = _load_env()
    body_python = env.get("KINECT_PYTHON", "").strip() or sys.executable
    body_cam_index = env.get("BODY_CAMERA_INDEX", "0").strip() or "0"
    if name == "head":
        return [sys.executable, str(SERVICES_DIR / "head_bridge.py")]
    if name == "body":
        return [
            body_python,
            str(SERVICES_DIR / "kinect_hub.py"),
            "--host",
            "0.0.0.0",
            "--port",
            "9070",
            "--fallback-camera-index",
            body_cam_index,
        ]
    if name == "brain":
        return [sys.executable, str(SERVICES_DIR / "brain_bridge.py")]
    if name == "body_sim":
        return [sys.executable, str(SERVICES_DIR / "body_tracker.py")]
    raise KeyError(name)


def _known_services() -> list[str]:
    return ["head", "body", "brain", "body_sim"]


def _is_running(name: str) -> bool:
    proc = _procs.get(name)
    return bool(proc and proc.poll() is None)


def _load_env() -> dict:
    env = dict(os.environ)
    env_path = ROOT / ".env"
    if not env_path.exists():
        return env
    for line in env_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#") or "=" not in raw:
            continue
        key, value = raw.split("=", 1)
        env[key.strip()] = value.strip()
    return env


def _start(name: str) -> dict:
    with _lock:
        if _is_running(name):
            return {"ok": True, "state": "already_running", "name": name, "pid": _procs[name].pid}
        if name not in _known_services():
            raise HTTPException(status_code=404, detail="unknown_service")
        if name == "body_sim" and _is_running("body"):
            return {"ok": False, "state": "blocked", "detail": "body is running; stop body first"}
        if name == "body" and _is_running("body_sim"):
            return {"ok": False, "state": "blocked", "detail": "body_sim is running; stop body_sim first"}

        log_path = LOG_DIR / f"{name}.log"
        handle = open(log_path, "a", encoding="utf-8")
        cmd = _service_cmd(name)
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=_load_env(),
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        _procs[name] = proc
        _log_handles[name] = handle
        time.sleep(0.35)
        if proc.poll() is not None:
            code = proc.returncode
            return {"ok": False, "state": "crashed", "name": name, "exit_code": code}
        return {"ok": True, "state": "started", "name": name, "pid": proc.pid}


def _stop(name: str) -> dict:
    with _lock:
        if name not in _known_services():
            raise HTTPException(status_code=404, detail="unknown_service")
        proc = _procs.get(name)
        if not proc or proc.poll() is not None:
            return {"ok": True, "state": "already_stopped", "name": name}
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
            proc.wait(timeout=3)
        handle = _log_handles.pop(name, None)
        if handle:
            try:
                handle.close()
            except Exception:
                pass
        return {"ok": True, "state": "stopped", "name": name}


def _status(name: str) -> dict:
    proc = _procs.get(name)
    return {
        "name": name,
        "running": bool(proc and proc.poll() is None),
        "pid": proc.pid if proc and proc.poll() is None else None,
        "log_path": str(LOG_DIR / f"{name}.log"),
    }


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return """
<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>Glados-Kinect Control Panel</title>
  <style>
    body{font-family:Segoe UI,Arial,sans-serif;background:#111723;color:#e8edf8;margin:24px}
    .top{display:flex;gap:10px;align-items:center;margin-bottom:16px}
    button{padding:8px 12px;border:0;border-radius:8px;cursor:pointer}
    .ok{background:#2d9d44;color:#fff}
    .warn{background:#ca4040;color:#fff}
    .row{display:grid;grid-template-columns:120px 130px 130px 180px 1fr;gap:10px;align-items:center;padding:8px 0;border-bottom:1px solid #263146}
    .mono{font-family:Consolas,monospace}
    .logs{margin-top:16px}
    textarea{width:100%;height:220px;background:#0c111b;color:#dce6f5;border:1px solid #28344a;border-radius:8px;padding:8px}
    a{color:#89b4ff}
  </style>
</head>
<body>
  <div class="top">
    <button class="ok" onclick="startAll()">Start All</button>
    <button class="warn" onclick="stopAll()">Stop All</button>
    <span id="msg"></span>
  </div>
  <div class="row mono"><b>Service</b><b>Status</b><b>PID</b><b>Actions</b><b>Links</b></div>
  <div id="tbl"></div>
  <div class="logs">
    <div class="mono">Recent Logs</div>
    <div style="display:flex;gap:8px;margin:8px 0">
      <select id="svc"></select>
      <button onclick="loadLogs()">Refresh Logs</button>
    </div>
    <textarea id="logs" readonly></textarea>
  </div>
  <script>
    const names=['head','body','brain','body_sim'];
    function svcLink(name){
      if(name==='body') return '<a href="http://localhost:9070" target="_blank">Body UI</a>';
      return '';
    }
    async function getStatus(){
      const r=await fetch('/api/services');
      return await r.json();
    }
    async function render(){
      const data=await getStatus();
      const t=document.getElementById('tbl');
      const s=document.getElementById('svc');
      t.innerHTML='';
      s.innerHTML='';
      for(const row of data.services){
        const d=document.createElement('div');
        d.className='row mono';
        d.innerHTML=`<div>${row.name}</div><div>${row.running?'running':'stopped'}</div><div>${row.pid||'-'}</div>
          <div><button class="ok" onclick="act('${row.name}','start')">Start</button> <button class="warn" onclick="act('${row.name}','stop')">Stop</button></div>
          <div>${svcLink(row.name)}</div>`;
        t.appendChild(d);
        const opt=document.createElement('option');
        opt.value=row.name; opt.textContent=row.name; s.appendChild(opt);
      }
    }
    async function act(name,action){
      const r=await fetch(`/api/services/${name}/${action}`,{method:'POST'});
      const j=await r.json();
      document.getElementById('msg').innerText=JSON.stringify(j);
      await render();
      await loadLogs();
    }
    async function startAll(){
      const r=await fetch('/api/start-all',{method:'POST'});
      document.getElementById('msg').innerText=JSON.stringify(await r.json());
      await render();
    }
    async function stopAll(){
      const r=await fetch('/api/stop-all',{method:'POST'});
      document.getElementById('msg').innerText=JSON.stringify(await r.json());
      await render();
    }
    async function loadLogs(){
      const name=document.getElementById('svc').value || 'head';
      const r=await fetch(`/api/logs/${name}?lines=120`);
      const j=await r.json();
      document.getElementById('logs').value=(j.lines||[]).join('\\n');
    }
    setInterval(render,1500);
    render().then(loadLogs);
  </script>
</body>
</html>
"""


@app.get("/api/services")
async def api_services() -> dict:
    return {"services": [_status(name) for name in _known_services()]}


@app.post("/api/services/{name}/start")
async def api_start_service(name: str) -> dict:
    return _start(name)


@app.post("/api/services/{name}/stop")
async def api_stop_service(name: str) -> dict:
    return _stop(name)


@app.post("/api/start-all")
async def api_start_all() -> dict:
    order = ["head", "body", "brain"]
    results = []
    for name in order:
        results.append(_start(name))
        time.sleep(0.2)
    return {"ok": True, "results": results}


@app.post("/api/stop-all")
async def api_stop_all() -> dict:
    order = ["brain", "head", "body", "body_sim"]
    results = []
    for name in order:
        results.append(_stop(name))
    return {"ok": True, "results": results}


@app.get("/api/logs/{name}")
async def api_logs(name: str, lines: int = Query(default=120, ge=1, le=1000)) -> dict:
    if name not in _known_services():
        raise HTTPException(status_code=404, detail="unknown_service")
    path = LOG_DIR / f"{name}.log"
    if not path.exists():
        return {"name": name, "lines": []}
    content = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    return {"name": name, "lines": content[-lines:]}


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=9080, log_level="info")


if __name__ == "__main__":
    main()
