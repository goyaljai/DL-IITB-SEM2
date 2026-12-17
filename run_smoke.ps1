# Smoke checks only, then refresh .pkl files, report and zip. Log: results\smoke_job.log
Set-Location $PSScriptRoot
$env:FOR_DISABLE_CONSOLE_CTRL_HANDLER = "1"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$py = "C:\Users\mdlte\venvs\dl-iitb\Scripts\python.exe"
$report = "C:\Users\mdlte\OneDrive\Desktop\FLAN-T5 Results Report.docx"
function Log($msg) { cmd /c "echo $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg>> results\smoke_job.log" }
Log "SMOKE START"
for ($i = 0; $i -lt 25; $i++) { $before = (Get-Content results\runs.jsonl).Count; cmd /c "`"$py`" -u train_full.py smoke >> results\smoke_job.log 2>&1"; if ((Get-Content results\runs.jsonl).Count -eq $before) { break } }
Log "smoke runs finished; refreshing .pkl, report, zip"
cmd /c "`"$py`" -u export_pkl.py >> results\smoke_job.log 2>&1"
cmd /c "`"$py`" -u make_report.py `"$report`" >> results\smoke_job.log 2>&1"
cmd /c "`"$py`" -u make_zip.py `"C:\Users\mdlte\DL-IITB-SEM2-release.zip`" `"$report`" >> results\smoke_job.log 2>&1"
Log "SMOKE JOB DONE"

