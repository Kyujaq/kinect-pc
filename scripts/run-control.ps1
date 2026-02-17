$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$scriptPath = Join-Path $repoRoot "services\control_panel.py"
$envPath = Join-Path $repoRoot ".env"

Set-Location $repoRoot

$pythonExe = "python"
if (Test-Path $envPath) {
    $line = Get-Content $envPath | Where-Object { $_ -match '^KINECT_PYTHON=' } | Select-Object -Last 1
    if ($line) {
        $candidate = ($line.Split("=",2)[1]).Trim()
        if ($candidate -and (Test-Path $candidate)) {
            $pythonExe = $candidate
        }
    }
}

& $pythonExe $scriptPath
