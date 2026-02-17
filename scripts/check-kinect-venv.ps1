$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$envFile = Join-Path $repoRoot ".env"
if (-not (Test-Path $envFile)) {
    Write-Host ".env missing"
    exit 1
}

$kinectPy = (Get-Content $envFile | Where-Object { $_ -match '^KINECT_PYTHON=' } | Select-Object -Last 1)
if (-not $kinectPy) {
    Write-Host "KINECT_PYTHON is not set in .env"
    exit 1
}

$exe = $kinectPy.Split("=",2)[1]
if (-not (Test-Path $exe)) {
    Write-Host "KINECT_PYTHON path not found: $exe"
    exit 1
}

Write-Host "KINECT_PYTHON: $exe"
& $exe --version
& $exe -c "import importlib.util; print('pykinect2', bool(importlib.util.find_spec('pykinect2')))"
& $exe -c "from pykinect2 import PyKinectRuntime, PyKinectV2; k=PyKinectRuntime.PyKinectRuntime(PyKinectV2.FrameSourceTypes_Color|PyKinectV2.FrameSourceTypes_Body); print('kinect_init', True); k.close()"
