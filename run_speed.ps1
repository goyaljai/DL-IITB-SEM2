# Speed study, alone on the GPU, with a hard stop; then refresh report and zip. Log: results\speed_job.log
param([string]$StopAt = "16:20")
Set-Location $PSScriptRoot
$env:FOR_DISABLE_CONSOLE_CTRL_HANDLER = "1"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$py = "C:\Users\mdlte\venvs\dl-iitb\Scripts\python.exe"
$report = "C:\Users\mdlte\OneDrive\Desktop\FLAN-T5 Results Report.docx"
function Log($msg) { cmd /c "echo $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg>> results\speed_job.log" }
while (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'run_smoke\.ps1' }) { Start-Sleep -Seconds 5 }
Log "SPEED START (stop at $StopAt)"
$p = Start-Process cmd -ArgumentList "/c `"`"$py`" -u train_full.py latency >> results\speed_job.log 2>&1`"" -WindowStyle Hidden -PassThru
$stop = [datetime]::ParseExact($StopAt, "HH:mm", $null)
while (-not $p.HasExited) {
    if ((Get-Date) -ge $stop) {
        Log "hard stop reached: stopping speed study"
        Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'train_full\.py latency' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        break
    }
    Start-Sleep -Seconds 10
}
Log "refreshing report and zip"
cmd /c "`"$py`" -u export_pkl.py >> results\speed_job.log 2>&1"
cmd /c "`"$py`" -u make_report.py `"$report`" >> results\speed_job.log 2>&1"
cmd /c "`"$py`" -u make_zip.py `"C:\Users\mdlte\DL-IITB-SEM2-release.zip`" `"$report`" >> results\speed_job.log 2>&1"
Log "SPEED JOB DONE"
