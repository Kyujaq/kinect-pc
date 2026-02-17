$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$venvDir = Join-Path $repoRoot ".venv-kinect"
$envFile = Join-Path $repoRoot ".env"
$reqFile = Join-Path $repoRoot "requirements-kinect.txt"

function Find-Python310 {
    $candidates = @(
        "python3.10",
        "C:\Python310\python.exe",
        "$env:LocalAppData\Programs\Python\Python310\python.exe"
    )
    foreach ($candidate in $candidates) {
        try {
            if ($candidate -like "*.exe") {
                if (Test-Path $candidate) {
                    $ver = & $candidate --version 2>$null
                    if ($LASTEXITCODE -eq 0 -and $ver -match "3\.10") { return $candidate }
                }
            } else {
                $ver = & $candidate --version 2>$null
                if ($LASTEXITCODE -eq 0 -and $ver -match "3\.10") { return $candidate }
            }
        } catch {}
    }
    return $null
}

$py310 = Find-Python310
if (-not $py310) {
    Write-Host "Python 3.10 not found. Install one of these first:"
    Write-Host "  winget install Python.Python.3.10"
    Write-Host "Then rerun: scripts/setup-kinect-venv.ps1"
    exit 1
}

Write-Host "Using Python 3.10: $py310"
if (-not (Test-Path $venvDir)) {
    & $py310 -m venv $venvDir
}

$venvPy = Join-Path $venvDir "Scripts\python.exe"
& $venvPy -m pip install --upgrade pip setuptools wheel
& $venvPy -m pip install -r $reqFile

# Optional Kinect wrapper install. This can fail on some Python builds.
try {
    & $venvPy -m pip install pykinect2
} catch {
    Write-Host "Optional install failed: pykinect2"
}

# Apply compatibility fixes for newer Python/comtypes behavior.
& $venvPy -c @"
from pathlib import Path
import importlib.util

spec = importlib.util.find_spec("pykinect2")
if not spec or not spec.origin:
    print("pykinect2 not installed, skipping patch")
    raise SystemExit(0)

pkg = Path(spec.origin).parent
v2 = pkg / "PyKinectV2.py"
rt = pkg / "PyKinectRuntime.py"

if v2.exists():
    t = v2.read_text(encoding="utf-8")
    t = t.replace(
        "assert sizeof(tagSTATSTG) == 72, sizeof(tagSTATSTG)",
        "assert sizeof(tagSTATSTG) in (72, 80), sizeof(tagSTATSTG)",
    )
    t = t.replace(
        "from comtypes import _check_version; _check_version('')",
        "# patched: skip strict comtypes version check",
    )
    v2.write_text(t, encoding="utf-8")

if rt.exists():
    t = rt.read_text(encoding="utf-8")
    t = t.replace("time.clock()", "time.perf_counter()")
    t = t.replace("                _last_color_frame_access = time.perf_counter()", "                self._last_color_frame_access = time.perf_counter()")
    t = t.replace("                _last_depth_frame_access = time.perf_counter()", "                self._last_depth_frame_access = time.perf_counter()")
    t = t.replace("                _last_body_index_frame_access = time.perf_counter()", "                self._last_body_index_frame_access = time.perf_counter()")
    t = t.replace("                _last_body_frame_access = time.perf_counter()", "                self._last_body_frame_access = time.perf_counter()")
    rt.write_text(t, encoding="utf-8")

print("Applied pykinect2 compatibility patch")
"@

# Ensure .env exists
if (-not (Test-Path $envFile)) {
    Copy-Item (Join-Path $repoRoot ".env.example") $envFile
}

$envLines = Get-Content $envFile
$envLines = @($envLines | Where-Object { $_ -notmatch '^KINECT_PYTHON=' })
$envLines += ("KINECT_PYTHON=" + $venvPy)
Set-Content $envFile $envLines

Write-Host "Kinect venv ready: $venvPy"
Write-Host "Control panel body service will use KINECT_PYTHON from .env."
