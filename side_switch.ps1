# When the side job reaches the ChEBI pilot (full fine-tuning, too much GPU memory next to the main job), stop it and
# restart the side job with only the forgetting study. The main job runs the pilot later on its own.
Set-Location $PSScriptRoot
$log = "results\side_job.log"
function Log($msg) { cmd /c "echo $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg>> results\finalize.log" }
while ($true) {
    if (Select-String -Path $log -Pattern "========== molecule_pilot" -Quiet) { break }
    if (-not (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'run_side\.ps1' })) { exit }
    Start-Sleep -Seconds 3
}
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'run_side\.ps1' -and $_.Name -eq 'powershell.exe' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'train_full\.py virtual_tokens' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 5
$env:PYTHONUTF8 = "1"; $env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUNBUFFERED = "1"
$py = "C:\Users\mdlte\venvs\dl-iitb\Scripts\python.exe"
Log "side job: pilot left to the main job; restarting side job with forgetting only"
Start-Process powershell -WindowStyle Minimized -ArgumentList '-NoProfile', '-Command',
    "Set-Location '$PSScriptRoot'; `$env:PYTHONUTF8='1'; `$env:PYTHONIOENCODING='utf-8'; `$env:PYTHONUNBUFFERED='1'; cmd /c '`"$py`" -u train_full.py forgetting >> results\side_job.log 2>&1'"
