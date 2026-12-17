# Waits for the main job (memory + rank) to end, then runs the rest of the forgetting study alone on the GPU.
# Named run_side.ps1 so the finisher keeps waiting while it runs. Log: results\forgetting_job.log
Set-Location $PSScriptRoot
$env:FOR_DISABLE_CONSOLE_CTRL_HANDLER = "1"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$py = "C:\Users\mdlte\venvs\dl-iitb\Scripts\python.exe"
function Log($msg) { cmd /c "echo $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg>> results\finalize.log" }
while (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'run_now\.ps1' }) { Start-Sleep -Seconds 10 }
Log "rank study finished: running the rest of the forgetting study"
cmd /c "`"$py`" -u train_full.py forgetting >> results\forgetting_job.log 2>&1"
Log "forgetting job ended"
