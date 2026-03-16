$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$currentUser = (whoami).Trim()

$bridges = @(
    @{ Name = "GladosKinect-VisionResultBridge"; Script = "run-vision-result.ps1" },
    @{ Name = "GladosKinect-IdentityBridge";     Script = "run-identity.ps1" },
    @{ Name = "GladosKinect-GestureBridge";      Script = "run-gesture.ps1" }
)

foreach ($b in $bridges) {
    $runner = Join-Path $repoRoot "scripts\$($b.Script)"

    if (-not (Test-Path $runner)) {
        throw "Missing runner script: $runner"
    }

    $action = New-ScheduledTaskAction `
        -Execute "powershell.exe" `
        -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$runner`"" `
        -WorkingDirectory $repoRoot

    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $currentUser

    $settings = New-ScheduledTaskSettingsSet `
        -AllowStartIfOnBatteries `
        -DontStopIfGoingOnBatteries `
        -StartWhenAvailable `
        -RestartCount 999 `
        -RestartInterval (New-TimeSpan -Minutes 1) `
        -MultipleInstances IgnoreNew

    $principal = New-ScheduledTaskPrincipal `
        -UserId $currentUser `
        -LogonType Interactive `
        -RunLevel Limited

    Register-ScheduledTask `
        -TaskName $b.Name `
        -Action $action `
        -Trigger $trigger `
        -Settings $settings `
        -Principal $principal `
        -Force | Out-Null

    Start-ScheduledTask -TaskName $b.Name
    Write-Host "Installed and started task: $($b.Name)"
}

Write-Host ""
Write-Host "All perception bridges registered."
Write-Host "Note: identity_bridge requires 'face_recognition' to be installed:"
Write-Host "  .venv-kinect\Scripts\pip install face_recognition"
Write-Host ""
Write-Host "Reference images go in: config\identity_references\{name}.jpg"
