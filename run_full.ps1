# Seeds 43/44 and side studies. Log: results\full_job.log. Safe to restart: finished runs are skipped.
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$py = "C:\Users\mdlte\venvs\dl-iitb\Scripts\python.exe"
$log = "results\full_job.log"

function Log($msg) { cmd /c "echo $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg>> $log" }

Log "JOB START"
cmd /c "`"$py`" -u train_full.py >> $log 2>&1"
Log "JOB DONE"
