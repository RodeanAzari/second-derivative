# Register the two scheduled ingestion jobs in Windows Task Scheduler (docs/operations.md).
# Times are Windows local time, which must be Eastern (America/New_York).
#   powershell.exe -ExecutionPolicy Bypass -File register-tasks.ps1 -Repo /home/<you>/SecondDerivative
# Remove them with: Unregister-ScheduledTask -TaskPath "\SecondDerivative\" -TaskName ingest-daily
param(
    [Parameter(Mandatory = $true)][string]$Repo,   # the repository's path inside WSL
    [string]$Distro = "Ubuntu"
)
$ErrorActionPreference = "Stop"
if ((Get-TimeZone).Id -ne "Eastern Standard Time") {
    throw "Windows time zone is $((Get-TimeZone).Id); the jobs are scheduled in Eastern time"
}
# Run a missed job as soon as the PC is back on; never two at once; stop after 2 hours. Run on
# battery too: the defaults kept a laptop from starting a run, or killed one, when unplugged.
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Hours 2) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$jobs = @(
    @{ Name = "daily";  Trigger = New-ScheduledTaskTrigger -Weekly -At 18:30 `
        -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday },
    @{ Name = "weekly"; Trigger = New-ScheduledTaskTrigger -Weekly -At 10:00 -DaysOfWeek Saturday }
)
foreach ($job in $jobs) {
    # A headless console: wsl.exe in a visible window was closed mid-run (result 0xC000013A).
    $action = New-ScheduledTaskAction -Execute "conhost.exe" `
        -Argument "--headless wsl.exe -d $Distro -- $Repo/ops/run-job.sh $($job.Name)"
    Register-ScheduledTask -TaskPath "\SecondDerivative\" -TaskName "ingest-$($job.Name)" `
        -Action $action -Trigger $job.Trigger -Settings $settings -Force | Out-Null
    Write-Output "registered \SecondDerivative\ingest-$($job.Name)"
}
