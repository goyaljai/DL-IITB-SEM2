# Waits until the main job has finished the GPU memory study (its log reaches the next plan), then runs the forgetting
# study as a second GPU job (~2 GB). Log: results\forgetting_job.log
Set-Location $PSScriptRoot
$env:FOR_DISABLE_CONSOLE_CTRL_HANDLER = "1"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$py = "C:\Users\mdlte\venvs\dl-iitb\Scripts\python.exe"
function Log($msg) { cmd /c "echo $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg>> results\finalize.log" }
$start = (Get-Content "results\full_job.log").Count
while ($true) {
    $new = Get-Content "results\full_job.log" | Select-Object -Skip $start
    if ($new | Select-String -Pattern "========== (virtual_tokens|rank|low_data|latency|forgetting)" -Quiet) { break }
    if (-not (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'run_full\.ps1|run_now\.ps1' })) { Log "parallel forgetting: main job not running, not started"; exit }
    Start-Sleep -Seconds 15
}
Log "memory study finished: starting forgetting study in parallel"
cmd /c "`"$py`" -u train_full.py forgetting >> results\forgetting_job.log 2>&1"
Log "parallel forgetting job ended"

