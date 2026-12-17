# Waits for the training jobs to finish (or stops them at the deadline), then exports .pkl files, builds the report,
# runs notebook 4 (smoke checks; finished plans are skipped) and notebook 5, and refreshes the .pkl files and report.
# Works without internet. Log: results\finalize.log
param([string]$Deadline = "15:30", [switch]$NoNb4)
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$py = "C:\Users\mdlte\venvs\dl-iitb\Scripts\python.exe"
$jup = "C:\Users\mdlte\venvs\dl-iitb\Scripts\jupyter.exe"
$log = "results\finalize.log"
$report = "C:\Users\mdlte\OneDrive\Desktop\FLAN-T5 Results Report.docx"
function Log($msg) { cmd /c "echo $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg>> $log" }
function Training { Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'train_full\.py|run_full\.ps1|run_side\.ps1' } }
function RunNotebook($nb, $timeout) {
    Log "running $nb"
    cmd /c "`"$jup`" nbconvert --to notebook --execute --inplace --allow-errors --ExecutePreprocessor.kernel_name=dl-iitb --ExecutePreprocessor.timeout=$timeout $nb >> results\nbconvert.log 2>&1"
}

$stop = [datetime]::ParseExact($Deadline, "HH:mm", $null)
$cut = $false
Log "FINALIZE waiting for training (deadline $Deadline)"
while (Training) {
    if ((Get-Date) -ge $stop) {
        Log "deadline reached: stopping training"
        $cut = $true
        Training | Where-Object { $_.Name -eq 'powershell.exe' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        Training | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        break
    }
    Start-Sleep -Seconds 60
}
Log "training finished; exporting .pkl files"
cmd /c "`"$py`" -u export_pkl.py >> $log 2>&1"
Log "building report"
cmd /c "`"$py`" -u make_report.py `"$report`" >> $log 2>&1"
if ($cut -or $NoNb4) { Log "training was cut at the deadline: skipping notebook 4 (it would run the unfinished studies)" }
else { RunNotebook "4_experiments.ipynb" 1200 }
RunNotebook "5_results.ipynb" 900
Log "refreshing .pkl files and report"
cmd /c "`"$py`" -u export_pkl.py >> $log 2>&1"
cmd /c "`"$py`" -u make_report.py `"$report`" >> $log 2>&1"
Log "zipping the project folder (outside OneDrive)"
$zip = "C:\Users\mdlte\DL-IITB-SEM2-release.zip"
cmd /c "`"$py`" -u make_zip.py `"$zip`" `"$report`" >> $log 2>&1"
if (Test-Path $zip) {
    $ws = New-Object -ComObject WScript.Shell
    $lnk = $ws.CreateShortcut("C:\Users\mdlte\OneDrive\Desktop\DL-IITB-SEM2-release.zip - shortcut.lnk")
    $lnk.TargetPath = $zip
    $lnk.Save()
    Log "zip ready: $zip (shortcut on Desktop)"
}
Log "FINALIZE DONE"

