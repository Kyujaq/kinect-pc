$ErrorActionPreference = "Stop"
$taskName = "GladosKinect-ControlPanel"

$task = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
if (-not $task) {
    Write-Host "Task not found: $taskName"
    exit 0
}

$info = Get-ScheduledTaskInfo -TaskName $taskName
[PSCustomObject]@{
    TaskName     = $task.TaskName
    State        = $info.State
    LastRunTime  = $info.LastRunTime
    LastTaskResult = $info.LastTaskResult
    NextRunTime  = $info.NextRunTime
} | Format-List
