# Evening session: finishes every unfinished run (finished runs are skipped), then executes notebook 4 (smoke checks)
# and notebook 5, exports .pkl files, rebuilds the report and the zip. Right-click -> Run with PowerShell. ~1 hour.
Set-Location $PSScriptRoot
$env:FOR_DISABLE_CONSOLE_CTRL_HANDLER = "1"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$py = "C:\Users\mdlte\venvs\dl-iitb\Scripts\python.exe"
Write-Host "Finishing the remaining runs (log: results\full_job.log). Keep this window open and the laptop plugged in."
cmd /c "`"$py`" -u train_full.py >> results\full_job.log 2>&1"
Write-Host "Training done. Building .pkl files, notebooks 4 and 5, report and zip (log: results\finalize.log)..."
& "$PSScriptRoot\finalize.ps1" -Deadline "23:59"
Write-Host ""
Write-Host "ALL DONE. Report: Desktop\FLAN-T5 Results Report.docx   Zip: C:\Users\mdlte\DL-IITB-SEM2-release.zip"
Read-Host "Press Enter to close"
