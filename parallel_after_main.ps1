# Waits until the main job finishes the seed runs (its log reaches the ChEBI pilot), then starts the forgetting study
# as a second GPU job. Forgetting only scores saved models (~2 GB of GPU memory). Log: results\forgetting_job.log
Set-Location $PSScriptRoot
$env:FOR_DISABLE_CONSOLE_CTRL_HANDLER = "1"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$py = "C:\Users\mdlte\venvs\dl-iitb\Scripts\python.exe"
function Log($msg) { cmd /c "echo $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg>> results\finalize.log" }
while (-not (Select-String -Path "results\full_job.log" -Pattern "========== molecule_pilot" -Quiet)) {
    if (-not (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'run_full\.ps1' })) { Log "parallel forgetting: main job not running, not started"; exit }
    Start-Sleep -Seconds 20
}
Log "main table finished: starting forgetting study in parallel"
cmd /c "`"$py`" -u train_full.py forgetting >> results\forgetting_job.log 2>&1"
Log "parallel forgetting job ended"
