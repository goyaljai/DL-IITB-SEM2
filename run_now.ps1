# Runs the named plans of train_full.py in the background. Log: results\full_job.log
param([string]$Plans = "memory rank")
Set-Location $PSScriptRoot
$env:FOR_DISABLE_CONSOLE_CTRL_HANDLER = "1"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$py = "C:\Users\mdlte\venvs\dl-iitb\Scripts\python.exe"
cmd /c "`"$py`" -u train_full.py $Plans >> results\full_job.log 2>&1"
